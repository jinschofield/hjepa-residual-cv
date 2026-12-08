"""Cache the frozen levels 1-2 of a pretrained H-JEPA over every episode of a split: level-2 states (embed) and level-2
macro-action embeddings (action_0 of level 2) at level-2 resolution, fp16, as one flat tensor per stream with per-episode
offsets.  train_l3.py trains a third level on this cache instead of re-encoding pixels every step.

    python l3_cache.py --split train --pretrained $HJEPA_HOME/ckpts/ant/ant_hjepa_l2/seed42/ant_hjepa_l2_object.ckpt
"""
import argparse, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from omegaconf import OmegaConf
from hydra import compose, initialize_config_dir
import main_hjepa as M


def load_train_config(name_or_path):
    """A training config: a config.yaml path, or a config/train name composed with hydra (the HF checkpoints ship none)."""
    if os.path.isfile(name_or_path): return OmegaConf.load(name_or_path)
    cfg_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config", "train")
    with initialize_config_dir(config_dir=cfg_dir, version_base=None):
        return compose(config_name=name_or_path)


def build_datasets(cfg, cache_dir):
    dataset_cfg = {k: v for k, v in cfg.data.dataset.items() if k != "val_name"}
    val_total = dataset_cfg.pop("val_total_transitions", None); val_name = cfg.data.dataset.get("val_name", None)
    train = M.build_hdf5_dataset(dataset_cfg, cache_dir=cache_dir)
    val_cfg = {k: v for k, v in dataset_cfg.items() if k not in ("total_transitions", "data_path")}; val_cfg["name"] = val_name
    if val_total is not None: val_cfg["total_transitions"] = int(val_total)
    val = M.build_hdf5_dataset(val_cfg, cache_dir=cache_dir)
    transform = M.Compose(*[M.get_column_normalizer(train, c, c) for c in cfg.data.dataset.keys_to_load if not c.startswith("pixels")])
    train.transform = transform; val.transform = transform
    return train, val


@torch.no_grad()
def encode_level2_episodes(model, dataset, episodes, device, batch_eps=8, normalize=None, log_every=50, level=2):
    """{episode: (embed2 (T2, D) fp16, action2 (T2, Da) fp16)} with the official level-2 chunking (stride s2, window w2)."""
    jepa1 = model.get_level(1); jepa2 = model.get_level(2) if int(getattr(model, "num_levels", 2)) >= 2 else None; fs = dataset.level1["frameskip"]   # Nov 15: one-level (flat) models for level-1 streams
    s2, w2 = (int(jepa2.temporal_stride), int(jepa2.temporal_window_size)) if jepa2 is not None else (1, 1); out = {}; t0 = time.time()
    for i in range(0, len(episodes), batch_eps):
        eps = episodes[i : i + batch_eps]; Ts = [int(dataset.lengths[e]) // fs for e in eps]; Tm = max(Ts)
        items = [dataset.load_chunk(np.array([e]), np.array([0]), np.array([T * fs]))[0] for e, T in zip(eps, Ts)]
        batch = {}
        for k in ("pixels", "proprio", "action"):
            if k not in items[0]: continue
            xs = []
            for it, T in zip(items, Ts):
                x = torch.as_tensor(it[k]); x = x.reshape(T, -1) if k == "action" else x
                xs.append(torch.cat([x, x[-1:].expand(Tm - T, *x.shape[1:])], 0) if T < Tm else x)
            batch[k] = torch.stack(xs).to(device)
        if normalize is not None: normalize(batch)
        info1 = jepa1.encode(dict(batch))
        if level == 1:                                              # level-1 streams (for refitting a segmented level 2)
            for j, (e, T) in enumerate(zip(eps, Ts)): out[int(e)] = (info1["embed_0"][j, :T].half().cpu(), info1["action_0"][j, :T].half().cpu())
            continue
        info2 = jepa2.encode({"embed_1": info1["embed_0"], "action": info1["action_0"]}, key="embed_1", chunk_temporal_inputs=True)
        emb2, act2 = info2["embed_0"], info2["action_0"]
        if level == 3:                                              # level-3 streams (Oct 30: for fitting a segmented level 4 on a frozen 3-level base)
            jepa3 = model.get_level(3); s3, w3 = int(jepa3.temporal_stride), int(jepa3.temporal_window_size)
            info3 = jepa3.encode({"embed_2": emb2, "action": act2}, key="embed_2", chunk_temporal_inputs=True)
            for j, (e, T) in enumerate(zip(eps, Ts)):
                T2 = (T - w2) // s2 + 1; T3 = (T2 - w3) // s3 + 1
                out[int(e)] = (info3["embed_0"][j, :T3].half().cpu(), info3["action_0"][j, :T3].half().cpu())
            continue
        for j, (e, T) in enumerate(zip(eps, Ts)):
            T2 = (T - w2) // s2 + 1
            out[int(e)] = (emb2[j, :T2].half().cpu(), act2[j, :T2].half().cpu())
        if (i // batch_eps) % log_every == 0:
            print(f"  {i + len(eps)}/{len(episodes)} episodes  {time.time() - t0:.0f}s", flush=True)
    return out


def pack(per_ep):
    eps = sorted(per_ep); T2 = np.array([per_ep[e][0].shape[0] for e in eps]); off = np.concatenate([[0], np.cumsum(T2)])
    return {"eps": np.array(eps), "T2": T2, "offsets": off,
            "emb": torch.cat([per_ep[e][0] for e in eps]), "act": torch.cat([per_ep[e][1] for e in eps])}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val"], required=True)
    ap.add_argument("--pretrained", required=True)
    ap.add_argument("--config", default="ant_hjepa_l2", help="config/train name, or a config.yaml path")
    ap.add_argument("--out", default=None, help="default $HJEPA_HOME/l3cache/<split>.pt")
    ap.add_argument("--max_episodes", type=int, default=0)
    ap.add_argument("--batch_eps", type=int, default=8); ap.add_argument("--level", type=int, default=2, help="2: level-2 streams (default); 1: level-1 streams; 3: level-3 streams of a 3-level base")
    a = ap.parse_args()
    home = os.environ["HJEPA_HOME"]; ck = a.pretrained
    cfg = load_train_config(a.config)
    train, val = build_datasets(cfg, home); ds = train if a.split == "train" else val
    eps = sorted({ep for ep, _ in ds.clip_indices})
    if a.max_episodes: eps = eps[: a.max_episodes]
    dev = os.environ.get("TL_DEV", "cuda")  # Dec 5: TL_DEV=cpu builds the cache on a CPU node
    model = torch.load(ck, map_location="cpu", weights_only=False).to(dev).eval()
    print(f"{a.split}: {len(eps)} episodes; levels {model.num_levels}; frameskip {ds.level1['frameskip']}", flush=True)
    per_ep = encode_level2_episodes(model, ds, eps, dev, a.batch_eps, M._normalize_uint8_images_on_device, level=a.level)
    out = a.out or os.path.join(home, "l3cache", f"{'l1_' if a.level == 1 else ''}{a.split}{'_' + str(a.max_episodes) if a.max_episodes else ''}.pt")
    os.makedirs(os.path.dirname(out), exist_ok=True); packed = pack(per_ep); torch.save(packed, out)
    print(f"saved {out}: {len(packed['eps'])} episodes, {packed['emb'].shape} states, {packed['act'].shape} actions, "
          f"T2 mean {packed['T2'].mean():.1f}", flush=True)
