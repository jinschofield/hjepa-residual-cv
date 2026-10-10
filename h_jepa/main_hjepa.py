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
    if seg_cfg is not None:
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

    manager = ResumableManager(
        resume_file=resume_file if resume_every else None,
        trainer=trainer,
        module=world_model,
        data=data_module,
        seed=cfg.seed,
        ckpt_path=manager_ckpt_path,
    )

    manager()
    return


if __name__ == "__main__":
    run()
