import os

os.environ['MUJOCO_GL'] = 'egl'

from functools import partial
from pathlib import Path

import hydra
import lightning as pl
import stable_pretraining as spt
import stable_worldmodel as swm
import numpy as np
import torch
from loguru import logger as logging
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from hjepa_utils import create_world_model, hjepa_forward
from utils import (
    ModelObjectCallBack,
    DebugArtifactCleanupCallback,
    PlanningEvalCallback,
    ResumeCheckpoint,
)
from final_probing_decoding_eval import FinalProbingDecodingEvalCallback
from data import (
    Compose,
    build_normalizer_artifact,
    build_hdf5_dataset,
    get_column_normalizer,
    save_normalizer_artifact,
)

# uuid
import uuid
from datetime import datetime


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class GradClipModule(spt.Module):
    def clip_gradients(self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None):
        if not self._train_cfg.get("grad_clip_per_level", False):
            return super().clip_gradients(optimizer, gradient_clip_val, gradient_clip_algorithm)
        # grad_clip_per_level: each param group (level{N}) gets its own norm budget.
        for group in optimizer.param_groups:
            params = [p for p in group["params"] if p.grad is not None]
            if params:
                torch.nn.utils.clip_grad_norm_(params, float(gradient_clip_val))


class ResumableManager(spt.Manager):
    """spt.Manager that resumes from the run dir's `ResumeCheckpoint` file.

    With `resume_file` set, any start (new job id or SLURM requeue) loads it with full state
    when it exists and otherwise starts fresh (from `ckpt_path` if given). spt's own requeue
    index is never used then: it is keyed by SLURM job id, so a second run inside the same job
    would restore the first run's state. With `resume_file=None`, spt decides, except that a
    requeue preempted before spt's first epoch-end checkpoint starts fresh instead of raising.
    """

    def __init__(self, *args, resume_file: Path | None, **kwargs):
        super().__init__(*args, **kwargs)
        self.resume_file = None if resume_file is None else Path(resume_file)

    def _resolve_load_path(self, run_dir):
        if self.resume_file is not None:
            if self.resume_file.is_file():
                logging.info(f"Resuming full training state from {self.resume_file}")
                return str(self.resume_file), False
            logging.info(f"No resume file at {self.resume_file}; starting from ckpt_path={self.ckpt_path}")
            return (str(self.ckpt_path), self.weights_only) if self.ckpt_path else (None, None)
        try:
            return super()._resolve_load_path(run_dir)
        except RuntimeError as e:
            if "no last.ckpt" not in str(e):
                raise
            logging.warning(f"Requeue with nothing to resume from; starting fresh ({e})")
            return None, None


def _build_hjepa_optimizer_factory(model, cfg):
    optimizer_cfg = OmegaConf.to_container(cfg.optimizer, resolve=True)
    optimizer_cfg.pop("warmup_ratio", None)

    def optimizer_factory(params):
        param_groups = []
        for level in range(1, int(cfg.num_levels) + 1):
            level_params = [
                param for param in model.get_level(level).parameters() if param.requires_grad
            ]
            param_groups.append(
                {
                    "params": level_params,
                    "lr": cfg[f"level{level}"].lr,
                    "name": f"level{level}",
                }
            )

        rows = [
            (group["name"], group["lr"], len(group["params"]))
            for group in param_groups
        ]
        logging.info(f"HJEPA optimizer parameter groups: {rows}")
        return spt.optim.create_optimizer(param_groups, optimizer_cfg)

    return optimizer_factory


def _configure_runtime_performance():
    torch.set_float32_matmul_precision("high")

    if not torch.cuda.is_available():
        return

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def _normalize_uint8_images_on_device(batch):
    for key, value in list(batch.items()):
        if not key.startswith("pixels"):
            continue
        if not torch.is_tensor(value) or value.dtype != torch.uint8:
            continue
        if value.ndim < 4 or value.size(-3) != 3:
            raise ValueError(
                f"Expected uint8 pixel tensor '{key}' to have channel-first RGB "
                f"shape (..., 3, H, W), got {tuple(value.shape)}"
            )

        view_shape = [1] * value.ndim
        view_shape[-3] = 3
        mean = value.new_tensor(IMAGENET_MEAN, dtype=torch.float32).view(*view_shape)
        std = value.new_tensor(IMAGENET_STD, dtype=torch.float32).view(*view_shape)
        batch[key] = value.float().div(255.0).sub(mean).div(std)


class SegmentRefresh(pl.Callback):
    """At the end of every epoch, recompute the segment table with the current weights and hand it to the training dataset
    (the loaders are rebuilt each epoch, so the next epoch samples from the new table); stats go to <run_dir>/segments."""

    def __init__(self, seg_cfg, train_dataset, episodes, level=2, level_stride=1):
        super().__init__()
        self.seg_cfg, self.ds, self.eps, self.level, self.level_stride = seg_cfg, train_dataset, episodes, int(level), int(level_stride)

    def on_train_epoch_end(self, trainer, pl_module):
        from segmentation import build_table
        if not trainer.is_global_zero:
            return
        model = pl_module.model; was_training = model.training; model.eval()
        table = build_table(self.seg_cfg, model, self.ds.base, self.eps, device=pl_module.device, normalize=_normalize_uint8_images_on_device, prev=self.ds.table, level=self.level, level_stride=self.level_stride)
        model.train(was_training)
        self.ds.set_table(table)
        d = Path(getattr(self, "run_dir", ".")) / "segments"; d.mkdir(parents=True, exist_ok=True)
        table.save(d / f"train_ep{trainer.current_epoch + 1}.npz")
        stats = table.stats(); stats["meta"] = table.meta
        (d / f"stats_ep{trainer.current_epoch + 1}.json").write_text(__import__("json").dumps(stats, indent=1))
        logging.info(f"segment refresh after epoch {trainer.current_epoch + 1}: {stats}")


class L1SegmentRefresh(pl.Callback):
    """Segmented level 1: redraw the level-1 block table (and the level-2 table over its blocks) at the end of every epoch with a
    fresh seed, so random-length arms see new boundaries each epoch like SegmentRefresh gives the level-2-only arms."""

    def __init__(self, cfg1, cfg2, train_dataset, n_env_steps, seed, cfg3=None):
        super().__init__(); self.cfg1, self.cfg2, self.cfg3, self.ds, self.n_env, self.seed = cfg1, cfg2, cfg3, train_dataset, n_env_steps, int(seed)

    def on_train_epoch_end(self, trainer, pl_module):
        from seg_data import level1_table, level2_table_over_blocks
        if not trainer.is_global_zero:
            return
        ep = trainer.current_epoch + 1
        t1 = level1_table(self.cfg1.mode, self.n_env, self.cfg1.get("hist"), self.cfg1.get("stride", 5), self.seed + 1000 * ep)
        t2 = None if self.cfg2 is None else level2_table_over_blocks(self.cfg2.mode, t1, self.cfg2.get("hist"), self.cfg2.get("stride", 2), self.seed + 1000 * ep + 1)
        t3 = None if (self.cfg3 is None or t2 is None) else level2_table_over_blocks(self.cfg3.mode, t2, self.cfg3.get("hist"), self.cfg3.get("stride", 2), self.seed + 1000 * ep + 2)
        self.ds.set_tables(t1, t2, t3)
        d = Path(getattr(self, "run_dir", ".")) / "segments"; d.mkdir(parents=True, exist_ok=True)
        t1.save(d / f"train_l1_ep{ep}.npz"); stats = {"level1": t1.stats()}
        if t2 is not None: t2.save(d / f"train_l2_ep{ep}.npz"); stats["level2"] = t2.stats()
        if t3 is not None: t3.save(d / f"train_l3_ep{ep}.npz"); stats["level3"] = t3.stats()
        (d / f"stats_ep{ep}.json").write_text(__import__("json").dumps(stats, indent=1))
        logging.info(f"segment refresh after epoch {ep}: {stats}; {len(self.ds)} training samples")


class MemDiag(pl.Callback):
    """HJEPA_MEMDIAG=<dump step>: print allocated/reserved GPU memory every 50 steps; at the dump step write an allocator snapshot
    (torch.cuda.memory._dump_snapshot) next to the run and stop.  HJEPA_OOMDIAG=1: additionally log allocated/peak/gc every 10 steps
    and attach an out-of-memory observer that, at the moment of the OOM, summarises the live blocks by allocation stack, writes the
    snapshot, and reports how much a gc.collect() frees.  Diagnostic only."""

    def __init__(self, dump_step):
        super().__init__(); self.dump_step = int(dump_step); self._started = False
        self.oom = bool(os.environ.get("HJEPA_OOMDIAG")); self._prev = None

    def _tag(self): return os.environ.get("HJEPA_MEMDIAG_TAG", "run")

    def _oom_observer(self, device, alloc, device_alloc, device_free):
        import gc, collections, pickle, traceback
        try:
            print(f"OOMDIAG observer: request {alloc/2**20:.0f} MiB, device allocated {device_alloc/2**30:.2f} GiB, free {device_free/2**30:.2f} GiB, "
                  f"torch allocated {torch.cuda.memory_allocated()/2**30:.2f} GiB; gc counts {gc.get_count()} gen2 collections {gc.get_stats()[2]['collections']}", flush=True)
            print("OOMDIAG python stack at OOM:\n" + "".join(traceback.format_stack(limit=25)), flush=True)
            snap = torch.cuda.memory._snapshot()
            by = collections.Counter(); n = collections.Counter(); total = 0
            for seg in snap["segments"]:
                for b in seg["blocks"]:
                    if b.get("state") != "active_allocated": continue
                    total += b["size"]; fr = b.get("frames") or []
                    user = [f for f in fr if "H-JEPA_official" in f["filename"] or "stable_" in f["filename"]]
                    leaf = fr[0] if fr else {"filename": "?", "line": 0, "name": "?"}
                    key = " <- ".join(f'{os.path.basename(f["filename"])}:{f["line"]} {f["name"]}' for f in user[:4]) + " | leaf " + f'{os.path.basename(leaf["filename"])}:{leaf["line"]} {leaf["name"]}'
                    by[key] += b["size"]; n[key] += 1
            print(f"OOMDIAG live blocks total {total/2**30:.2f} GiB; top sites:", flush=True)
            for k, v in by.most_common(25): print(f"  {v/2**30:7.2f} GiB  x{n[k]:5d}  {k}", flush=True)
            out = os.path.join(os.environ.get("HJEPA_HOME", "."), f"oomdiag_snapshot_{self._tag()}.pickle")
            with open(out, "wb") as f: pickle.dump(snap, f)
            print(f"OOMDIAG snapshot written to {out}", flush=True)
            cuda_t = collections.Counter(); cuda_n = 0
            for o in gc.get_objects():
                try:
                    if torch.is_tensor(o) and o.is_cuda:
                        cuda_n += 1; cuda_t[(tuple(o.shape), str(o.dtype), bool(o.requires_grad), o.grad_fn is not None)] += o.numel() * o.element_size()
                except Exception: pass
            print(f"OOMDIAG {cuda_n} cuda tensors reachable from gc; largest groups:", flush=True)
            for k, v in cuda_t.most_common(15): print(f"  {v/2**30:7.2f} GiB  shape={k[0]} {k[1]} req_grad={k[2]} has_grad_fn={k[3]}", flush=True)
            before = torch.cuda.memory_allocated(); gc.collect(); after = torch.cuda.memory_allocated()
            print(f"OOMDIAG gc.collect freed {(before-after)/2**30:.2f} GiB (allocated {before/2**30:.2f} -> {after/2**30:.2f} GiB); gc.garbage {len(gc.garbage)}", flush=True)
        except Exception as e:
            print(f"OOMDIAG observer failed: {e!r}", flush=True)

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if not self._started:
            torch.cuda.memory._record_memory_history(max_entries=200000); self._started = True
            if self.oom:
                torch._C._cuda_attach_out_of_memory_observer(self._oom_observer); print("OOMDIAG observer attached", flush=True)
        if self.oom: torch.cuda.reset_peak_memory_stats()

    def _cycle_report(self, batch_idx):
        """Allocated memory grew at a batch end: dump the allocator snapshot (what the retained blocks are, by allocation stack)
        and run a collection with DEBUG_SAVEALL so the unreachable cycle's objects can be listed by type."""
        import gc, collections, pickle
        try:
            snap = torch.cuda.memory._snapshot(); by = collections.Counter()
            for seg in snap["segments"]:
                for b in seg["blocks"]:
                    if b.get("state") != "active_allocated": continue
                    fr = b.get("frames") or []; user = [f for f in fr if "H-JEPA_official" in f["filename"] or "stable_" in f["filename"] or "lightning" in f["filename"]]
                    by[" <- ".join(f'{os.path.basename(f["filename"])}:{f["line"]} {f["name"]}' for f in user[:5])] += b["size"]
            print(f"CYCLEDIAG step {batch_idx}: live blocks by stack (top 12):", flush=True)
            for k, v in by.most_common(12): print(f"  {v/2**30:7.2f} GiB  {k}", flush=True)
            if not getattr(self, "_snap_done", False):
                out = os.path.join(os.environ.get("HJEPA_HOME", "."), f"cyclediag_snapshot_{self._tag()}.pickle")
                with open(out, "wb") as f: pickle.dump(snap, f)
                self._snap_done = True; print(f"CYCLEDIAG snapshot written to {out}", flush=True)
            before = torch.cuda.memory_allocated()
            gc.set_debug(gc.DEBUG_SAVEALL); n = gc.collect(); gc.set_debug(0)
            after = torch.cuda.memory_allocated()
            types = collections.Counter(type(o).__module__ + "." + type(o).__name__ for o in gc.garbage)
            tens = [(o.numel() * o.element_size(), tuple(o.shape), str(o.dtype), o.grad_fn is not None) for o in gc.garbage if torch.is_tensor(o) and o.is_cuda]
            print(f"CYCLEDIAG gc.collect found {n} unreachable, {len(gc.garbage)} saved, allocated {before/2**30:.2f} -> {after/2**30:.2f} GiB; object types (top 25): {types.most_common(25)}", flush=True)
            print(f"CYCLEDIAG cuda tensors in garbage: {len(tens)}, total {sum(t[0] for t in tens)/2**30:.2f} GiB; largest: {sorted(tens, reverse=True)[:10]}", flush=True)
            import types as _t
            for o in gc.garbage:
                if isinstance(o, _t.FrameType): print(f"CYCLEDIAG frame {o.f_code.co_filename}:{o.f_lineno} {o.f_code.co_name}", flush=True)
                elif isinstance(o, BaseException): print(f"CYCLEDIAG exception {type(o).__name__}: {str(o)[:200]}", flush=True)
            for o in gc.garbage:
                if isinstance(o, _t.TracebackType):
                    tb = o; chain = []
                    while tb is not None: chain.append(f"{os.path.basename(tb.tb_frame.f_code.co_filename)}:{tb.tb_lineno} {tb.tb_frame.f_code.co_name}"); tb = tb.tb_next
                    print("CYCLEDIAG traceback " + " -> ".join(chain), flush=True); break
            gc.garbage.clear()
        except Exception as e:
            print(f"CYCLEDIAG failed: {e!r}", flush=True)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if self.oom:
            import gc
            a = torch.cuda.memory_allocated() / 2**30
            if batch_idx % 10 == 0 or (self._prev is not None and abs(a - self._prev) > 0.5):
                print(f"MEMDIAG step {batch_idx} allocated {a:.2f} GiB peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB reserved {torch.cuda.memory_reserved()/2**30:.2f} GiB gc {gc.get_count()} gen2 {gc.get_stats()[2]['collections']}", flush=True)
            if self._prev is not None and a - self._prev > 0.5 and os.environ.get("HJEPA_CYCLEDIAG"):
                self._cycle_report(batch_idx); a = torch.cuda.memory_allocated() / 2**30
            self._prev = a
        elif batch_idx % 50 == 0:
            print(f"MEMDIAG step {batch_idx} allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB reserved {torch.cuda.memory_reserved() / 2**30:.2f} GiB max {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
        if batch_idx == self.dump_step:
            out = os.path.join(os.environ.get("HJEPA_HOME", "."), "memdiag_snapshot_" + self._tag() + ".pickle")
            torch.cuda.memory._dump_snapshot(out); print(f"MEMDIAG snapshot written to {out}", flush=True); trainer.should_stop = True


class PeriodicGC(pl.Callback):
    """Force a full cyclic garbage collection every `every` train batches (HJEPA_GC_EVERY, default 5; 0 disables).

    Segmented Push-T training leaves a ~1.3 GiB GPU-tensor object in a reference cycle on a random fraction of steps; the
    young-generation collector frees most of them within a few steps, but any that get promoted to generation 2 wait for a
    full collection, which CPython schedules rarely once the long-lived heap is large (the dataset's item table).  Without this
    they accumulate until the card is full (2026-10-21: OOM at random steps on 44/80/140 GB cards).  gc.freeze() at train start
    moves the long-lived heap out of the collector's way so the forced collections stay cheap."""

    def __init__(self, every):
        super().__init__(); self.every = int(every); self._reported = False

    def on_train_start(self, trainer, pl_module):
        import gc; gc.collect(); gc.freeze(); logging.info(f"PeriodicGC: gc.freeze() after setup, full collection every {self.every} train batches")

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if self.every and batch_idx % self.every == 0:
            import gc, time; t0 = time.perf_counter(); n = gc.collect(); dt = time.perf_counter() - t0
            if not self._reported: logging.info(f"PeriodicGC: first forced collection took {dt*1000:.1f} ms ({n} unreachable objects)"); self._reported = True


def _hjepa_training_forward(self, batch, stage, cfg):
    return hjepa_forward(
        self,
        batch,
        stage,
        cfg,
        normalize_batch=_normalize_uint8_images_on_device,
    )


@hydra.main(version_base=None, config_path="config/train", config_name=None)
def run(cfg):
    #########################
    ##       dataset       ##
    #########################

    _configure_runtime_performance()

    cache_dir = os.environ.get("HJEPA_HOME", None)

    dataset_cfg = {k: v for k, v in cfg.data.dataset.items() if k != "val_name"}
    val_total_transitions = dataset_cfg.pop("val_total_transitions", None)
    val_name = cfg.data.dataset.get("val_name", None)
    train_dataset = build_hdf5_dataset(dataset_cfg, cache_dir=cache_dir)

    val_dataset_cfg = {
        k: v for k, v in dataset_cfg.items()
        if k not in ("total_transitions", "data_path")
    }
    val_dataset_cfg["name"] = val_name
    if val_total_transitions is not None:
        val_dataset_cfg["total_transitions"] = int(val_total_transitions)
    val_dataset = build_hdf5_dataset(val_dataset_cfg, cache_dir=cache_dir)

    # Stored images already match img_size; uint8 pixels are normalized on device.
    extra_transforms = [
        get_column_normalizer(train_dataset, col, col)
        for col in cfg.data.dataset.keys_to_load
        if not col.startswith("pixels")
    ]
    transform = Compose(*extra_transforms)
    train_dataset.transform = transform
    val_dataset.transform = transform

    seg_level = next((L for L in range(2, int(cfg.num_levels) + 1) if "segmentation" in cfg.get(f"level{L}", {})), None)
    seg_cfg = None if seg_level is None else cfg[f"level{seg_level}"].segmentation
    seg_stride = 1 if seg_level is None else int(np.prod([int(cfg[f"level{L}"].stride) for L in range(2, seg_level)]))   # level-1 steps per table unit
    seg_callbacks = []
    l1_cfg = cfg.level1.get("segmentation", None)
    if l1_cfg is not None:
        # Variable-length level-1 blocks (env steps), with an optional segmented level 2 on top of them (level-1 blocks).
        # Tables are random or fixed and are redrawn every epoch; validation uses fixed blocks of `stride` (the paper's 5)
        # and, if level 2 is segmented, fixed stride-2 level-2 segments, so losses stay comparable across arms.
        from seg_data import L1SegmentClipDataset, level1_table, level2_table_over_blocks
        fs = train_dataset.level1["frameskip"]
        train_eps = sorted({ep for ep, _ in train_dataset.clip_indices}); val_eps = sorted({ep for ep, _ in val_dataset.clip_indices})
        if l1_cfg.get("max_episodes", None):
            train_eps = train_eps[: int(l1_cfg.max_episodes)]; val_eps = val_eps[: int(l1_cfg.max_episodes)]
        n_env_tr = {int(e): int(train_dataset.lengths[e]) for e in train_eps}; n_env_va = {int(e): int(val_dataset.lengths[e]) for e in val_eps}
        if seg_cfg is not None and seg_level != 2:
            raise ValueError("a segmented level 1 supports a segmented level 2 only")
        seg3_cfg = cfg.get("level3", {}).get("segmentation", None) if int(cfg.num_levels) >= 3 else None     # Oct 26: level 3 over level-2 segments
        if seg3_cfg is not None and seg_cfg is None:
            raise ValueError("a segmented level 3 on a segmented level 1 needs a segmented level 2 in between")
        from seg_data import table_over_units
        t1 = level1_table(l1_cfg.mode, n_env_tr, l1_cfg.get("hist"), l1_cfg.get("stride", 5), int(l1_cfg.get("seed", cfg.seed)))
        v1 = level1_table("fixed", n_env_va, stride=fs)
        t2 = v2 = t3 = v3 = None
        if seg_cfg is not None:
            t2 = level2_table_over_blocks(seg_cfg.mode, t1, seg_cfg.get("hist"), seg_cfg.get("stride", 2), int(seg_cfg.get("seed", cfg.seed)) + 1)
            v2 = level2_table_over_blocks("fixed", v1, stride=2)
        if seg3_cfg is not None:
            t3 = table_over_units(seg3_cfg.mode, t2, seg3_cfg.get("hist"), seg3_cfg.get("stride", 2), int(seg3_cfg.get("seed", cfg.seed)) + 2)
            v3 = table_over_units("fixed", v2, stride=2)
        n_frames = int(train_dataset.last_level["span"]) // fs                               # level-1 frames the clip loader would give
        d2 = 0 if seg_cfg is None else int(seg_cfg.d_max); d3 = 0 if seg3_cfg is None else int(seg3_cfg.d_max)
        train_dataset = L1SegmentClipDataset(train_dataset, t1, int(l1_cfg.d_max), n_frames, t2, d2, table3=t3, d3_max=d3)
        val_dataset = L1SegmentClipDataset(val_dataset, v1, int(l1_cfg.d_max), n_frames, v2, d2, table3=v3, d3_max=d3)
        train_dataset.transform = transform; val_dataset.transform = transform
        logging.info(f"segmented level 1 ({l1_cfg.mode}, blocks {l1_cfg.d_min}-{l1_cfg.d_max} env steps): {t1.stats()}; "
                     f"level 2 {'not segmented' if t2 is None else seg_cfg.mode + ' ' + str(t2.stats())}; "
                     f"level 3 {'not segmented' if t3 is None else seg3_cfg.mode + ' ' + str(t3.stats())}; {train_dataset.n_frames} frames per item; {len(train_dataset)} training samples")
        if l1_cfg.get("refresh", True):
            seg_callbacks.append(L1SegmentRefresh(l1_cfg, seg_cfg, train_dataset, n_env_tr, int(l1_cfg.get("seed", cfg.seed)), cfg3=seg3_cfg))
        if int(os.environ.get("HJEPA_GC_EVERY", "5")): seg_callbacks.append(PeriodicGC(os.environ.get("HJEPA_GC_EVERY", "5")))
        seg_cfg = seg_cfg if seg_cfg is not None else l1_cfg                                 # the loader below treats both the same way
    elif seg_cfg is not None:
        # Variable-length segments: level 2 trains on boundary quadruples from a table that model-based rules refresh
        # every epoch; validation uses the fixed stride-2 grid for every arm so the level-2 losses stay comparable.
        from segmentation import BoundaryTable, build_table
        from seg_data import SegmentClipDataset
        fs = train_dataset.level1["frameskip"]
        train_eps = sorted({ep for ep, _ in train_dataset.clip_indices}); val_eps = sorted({ep for ep, _ in val_dataset.clip_indices})
        if seg_cfg.get("max_episodes", None):                        # smoke tests: a subset of episodes
            train_eps = train_eps[: int(seg_cfg.max_episodes)]; val_eps = val_eps[: int(seg_cfg.max_episodes)]
        init_mode = "fixed" if seg_cfg.mode in ("rule", "split") else seg_cfg.mode
        init_cfg = OmegaConf.create({**OmegaConf.to_container(seg_cfg, resolve=True), "mode": init_mode, "stride": int(seg_cfg.get("stride", 2))})
        train_table = build_table(init_cfg, None, train_dataset, train_eps, level=seg_level, level_stride=seg_stride)
        val_table = BoundaryTable.fixed({int(e): (int(val_dataset.lengths[e]) // fs - 1) // seg_stride + 1 for e in val_eps}, 2)
        train_dataset = SegmentClipDataset(train_dataset, train_table, int(seg_cfg.d_max), level_stride=seg_stride)
        val_dataset = SegmentClipDataset(val_dataset, val_table, int(seg_cfg.d_max), level_stride=seg_stride)
        train_dataset.transform = transform; val_dataset.transform = transform
        logging.info(f"segmentation {seg_cfg.mode} at level {seg_level} (table unit = {seg_stride} level-1 steps): initial table {train_table.stats()}; {len(train_dataset)} training samples")
        if seg_cfg.mode in ("rule", "split", "random") and seg_cfg.get("refresh", True):
            seg_callbacks.append(SegmentRefresh(seg_cfg, train_dataset, train_eps, level=seg_level, level_stride=seg_stride))
        if os.environ.get("HJEPA_MEMDIAG"): seg_callbacks.append(MemDiag(os.environ["HJEPA_MEMDIAG"]))
        if int(os.environ.get("HJEPA_GC_EVERY", "5")): seg_callbacks.append(PeriodicGC(os.environ.get("HJEPA_GC_EVERY", "5")))
    else:                                                                                # Dec 5: the unsegmented configs had no forced collection; Reacher filled a 40 GB card near step 700 at batch 128 and at batch 64
        if os.environ.get("HJEPA_MEMDIAG"): seg_callbacks.append(MemDiag(os.environ["HJEPA_MEMDIAG"]))
        if int(os.environ.get("HJEPA_GC_EVERY", "5")): seg_callbacks.append(PeriodicGC(os.environ.get("HJEPA_GC_EVERY", "5")))
    loader_cfg = OmegaConf.to_container(cfg.loader, resolve=True)
    if seg_cfg is not None:
        loader_cfg["persistent_workers"] = False                   # workers re-fork each epoch and see the refreshed table

    rnd_gen = torch.Generator().manual_seed(cfg.seed)
    train_sampler = None
    if seg_cfg is not None:
        # Same gradient budget as the paper's clip loader: one epoch = as many boundary samples (drawn with replacement)
        # as the clip dataset has clips, instead of one pass over the (far fewer) boundary quadruples.
        n_clips = len(train_dataset.base.clip_indices)
        train_sampler = torch.utils.data.RandomSampler(train_dataset, replacement=True, num_samples=n_clips, generator=rnd_gen)
        loader_cfg["shuffle"] = False
        logging.info(f"segment loader: {n_clips} samples per epoch (with replacement) over {len(train_dataset)} boundary quadruples")
    train = DataLoader(
        train_dataset,
        **loader_cfg,
        generator=rnd_gen,
        sampler=train_sampler,
    )
    val_cfg = dict(loader_cfg)
    val_cfg["shuffle"] = True
    val_cfg["drop_last"] = False
    val = DataLoader(val_dataset, **val_cfg)

    ##############################
    ##       model / optim      ##
    ##############################

    normalizer_artifact = build_normalizer_artifact(cfg, train_dataset)
    world_model, losses = create_world_model(cfg)
    world_model.normalizer_artifact = normalizer_artifact
    models = {
        "model": world_model,
    }

    optimizers = {}
    hjepa_optimizer = _build_hjepa_optimizer_factory(world_model, cfg)
    scheduler = {"type": "LinearWarmupCosineAnnealingLR"}
    warmup_ratio = cfg.optimizer.get("warmup_ratio", None)
    if warmup_ratio is not None:
        def scheduler(optimizer, module):
            total_steps = int(module.trainer.estimated_stepping_batches)
            return spt.optim.create_scheduler(
                optimizer,
                {
                    "type": "LinearWarmupCosineAnnealingLR",
                    "warmup_steps": max(1, round(float(warmup_ratio) * total_steps)),
                    "max_steps": total_steps,
                },
                module,
            )

    for model_name in models.keys():
        optimizers[f"{model_name}_opt"] = {
            "modules": str(model_name),
            "optimizer": hjepa_optimizer,
            "scheduler": scheduler,
            "interval": "epoch",
        }

    data_module = spt.data.DataModule(train=train, val=val)
    world_model = GradClipModule(
        **models,
        **losses,
        forward=partial(_hjepa_training_forward, cfg=cfg),
        optim=optimizers,
    )
    if os.environ.get("HJEPA_LOAD_NONSTRICT"):                     # staged fine-tuning: start from a weights checkpoint whose level 1 / level 2 modules differ (new segment heads)
        world_model.strict_loading = False; logging.info("HJEPA_LOAD_NONSTRICT: loading the start checkpoint with strict=False")
    world_model._train_cfg = cfg
    world_model._output_model_name = cfg.output_model_name

    ##########################
    ##       training       ##
    ##########################

    # run_id = cfg.get("subdir") or ""

    # use rand_str to ensure unique run_dir for each run if subdir is not specified in cfg.
    rand_str = f"{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}"
    run_id = cfg.get("subdir") or rand_str

    ckpt_root = Path(os.getenv("HJEPA_HOME", str(swm.data.utils.get_cache_dir()))) / "ckpts"
    run_dir = ckpt_root / run_id
    spt.set(cache_dir=str(run_dir / "spt"))
    logging.info(f"🫆🫆🫆 Run ID: {run_id} 🫆🫆🫆")

    logger = None
    if cfg.wandb.enabled and not cfg.get("quick_debug", False):
        from lightning.pytorch.loggers import WandbLogger
        logger = WandbLogger(**cfg.wandb.config)
        logger.log_hyperparams(OmegaConf.to_container(cfg))
    else:
        # Without an explicit logger, Lightning defaults the CSVLogger to the cwd,
        # so concurrent jobs sharing one snapshot dir all write the same
        # lightning_logs/version_0/metrics.csv and corrupt each other's header
        # rewrites. Root it at the per-run run_dir instead.
        from lightning.pytorch.loggers import CSVLogger
        logger = CSVLogger(save_dir=str(run_dir), name="lightning_logs")

    run_dir.mkdir(parents=True, exist_ok=True)
    for cb in seg_callbacks:
        cb.run_dir = run_dir
        if seg_cfg is not None:                                      # record the initial table too
            d = run_dir / "segments"; d.mkdir(parents=True, exist_ok=True); train_dataset.table.save(d / "train_init.npz")
            (d / "stats_init.json").write_text(__import__("json").dumps({**train_dataset.table.stats(), "meta": train_dataset.table.meta}, indent=1))
    with open(run_dir / "config.yaml", "w") as f:
        OmegaConf.save(cfg, f)
    normalizer_path = save_normalizer_artifact(normalizer_artifact, run_dir)
    logging.info(f"Saved training normalizer artifact to {normalizer_path}")

    lr_callback = pl.pytorch.callbacks.LearningRateMonitor(logging_interval="step")
    object_dump_callback = ModelObjectCallBack(
        dirpath=run_dir,
        filename=cfg.output_model_name,
        epoch_interval=int(cfg.save_every_n_epochs),
    )
    debug_cleanup_callback = DebugArtifactCleanupCallback(
        enabled=bool(cfg.get("quick_debug", False)),
        run_dir=run_dir,
    )
    _pe = cfg.planning_eval
    planning_eval_callback = PlanningEvalCallback(
        enabled=bool(_pe.enabled),
        eval_cfg=_pe,
        run_dir=run_dir,
        seed=cfg.seed,
        output_subdir=_pe.output_subdir,
        run_on_train_end=bool(_pe.run_on_train_end),
        every_n_epochs=int(_pe.every_n_epochs),
    )
    final_probing_decoding_eval_cfg = cfg.final_probing_decoding_eval
    final_probing_decoding_eval_callback = FinalProbingDecodingEvalCallback(
        eval_cfg=final_probing_decoding_eval_cfg,
        run_dir=run_dir,
        output_subdir=final_probing_decoding_eval_cfg.get(
            "output_subdir",
            "final_probing_decoding_eval",
        ),
    )

    resume_file = run_dir / "lightning_resume" / "last.ckpt"
    resume_every = cfg.get("resume_every_n_steps", 2000)
    resume_callbacks = [ResumeCheckpoint(resume_file, resume_every)] if resume_every else []
    spt.set(requeue_checkpoint=not resume_every)  # lightning_resume/ already holds the full state

    trainer_kwargs = OmegaConf.to_container(cfg.trainer, resolve=True)
    if seg_callbacks:
        trainer_kwargs["reload_dataloaders_every_n_epochs"] = 1
    trainer = pl.Trainer(
        **trainer_kwargs,
        callbacks=[
        *seg_callbacks,
        *resume_callbacks,
        debug_cleanup_callback,
        object_dump_callback,
        planning_eval_callback,
        final_probing_decoding_eval_callback,
        lr_callback,
        ],
        logger=logger,
        enable_checkpointing=False,
    )

    manager_ckpt_path = run_dir / f"{cfg.output_model_name}_weights.ckpt"
    if cfg.get("quick_debug", False) or not manager_ckpt_path.exists():
        manager_ckpt_path = None
    if manager_ckpt_path is not None and not (resume_every and resume_file.exists()):
        # Staged fine-tuning (Oct 27): a weights-only start checkpoint. Lightning's fit(ckpt_path=...) insists on restoring the
        # optimizer state, so the weights are loaded here instead and the trainer starts a fresh run (optimizer, schedule, epoch 0).
        _sd = torch.load(manager_ckpt_path, map_location="cpu", weights_only=False)
        _sd = _sd.get("state_dict", _sd); _strict = not os.environ.get("HJEPA_LOAD_NONSTRICT")
        _res = world_model.load_state_dict(_sd, strict=_strict)
        logging.info(f"start weights loaded in-process from {manager_ckpt_path} (strict={_strict}): missing {len(_res.missing_keys)} unexpected {len(_res.unexpected_keys)}"
                     + (f"; missing e.g. {_res.missing_keys[:6]}" if _res.missing_keys else ""))
        manager_ckpt_path = None

    manager = ResumableManager(
        resume_file=resume_file if resume_every else None,
        trainer=trainer,
        module=world_model,
        data=data_module,
        seed=int(os.environ.get("TRAIN_SEED") or cfg.seed),       # M7 (Nov 2): TRAIN_SEED changes only the training randomness; data split, tables and output dir keep cfg.seed
        ckpt_path=manager_ckpt_path,
    )

    manager()
    return


if __name__ == "__main__":
    run()
