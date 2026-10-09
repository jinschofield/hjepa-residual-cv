"""Is latent distance temporal (path length) or spuriously spatial (straight line)?  Visual AntMaze, pretrained H-JEPA.

For random pairs of validation states: squared latent distance at level 1 / level 2 (/ level 3 of a 3-level model) against the
straight-line xy distance and the maze geodesic (BFS over the medium maze's cells).  The decisive subset is pairs that are close
in xy but far by path (across a wall): a temporal latent puts them far apart, a spatial one close.  Writes a JSON report.

    python probe_latent_distance.py --ckpt $HJEPA_HOME/ckpts/ant/ant_hjepa_l2/seed42/ant_hjepa_l2_object.ckpt --episodes 300
"""
import argparse, inspect, json, os, re, sys, time
from collections import deque
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import main_hjepa as M
from l3_cache import build_datasets, load_train_config

UNIT, OFF = 4.0, 4.0                                                     # ogbench locomaze: maze_unit 4, offsets 4


def medium_map():
    import ogbench.locomaze.maze as mz
    src = inspect.getsource(mz); i = src.index("maze_type == 'medium'"); body = src[i:]; body = body[body.index("maze_map = [") + len("maze_map = ["):]
    rows = re.findall(r"\[([01, ]+)\]", body[: body.index("]\n")]); return np.array([[int(c) for c in r.split(",")] for r in rows])


def xy_to_ij(xy):
    return int((xy[1] + OFF + 0.5 * UNIT) / UNIT), int((xy[0] + OFF + 0.5 * UNIT) / UNIT)


def all_pairs_bfs(m):
    R, C = m.shape; cells = [(i, j) for i in range(R) for j in range(C) if m[i, j] == 0]; idx = {c: k for k, c in enumerate(cells)}
    D = np.full((len(cells), len(cells)), np.inf)
    for s, c0 in enumerate(cells):
        D[s, s] = 0; q = deque([c0])
        while q:
            i, j = q.popleft()
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n = (i + di, j + dj)
                if n in idx and D[s, idx[n]] == np.inf: D[s, idx[n]] = D[s, idx[(i, j)]] + 1; q.append(n)
    return cells, idx, D * UNIT


@torch.no_grad()
def encode_episodes(model, ds, eps, dev, batch_eps=8):
    """Per level: list of (latents (T_L, D), xy (T_L, 2), t (T_L,) level-1 steps, episode id)."""
    jepas = [model.get_level(L) for L in range(1, model.num_levels + 1)]; fs = ds.level1["frameskip"]; out = {L: [] for L in range(1, model.num_levels + 1)}
    for i in range(0, len(eps), batch_eps):
        es = eps[i : i + batch_eps]; Ts = [int(ds.lengths[e]) // fs for e in es]; Tm = max(Ts)
        items = [ds.load_chunk(np.array([e]), np.array([0]), np.array([T * fs]))[0] for e, T in zip(es, Ts)]
        batch = {}
        for k in ("pixels", "proprio", "action"):
            if k not in items[0]: continue
            xs = []
            for it, T in zip(items, Ts):
                x = torch.as_tensor(it[k]); x = x.reshape(T, -1) if k == "action" else x
                xs.append(torch.cat([x, x[-1:].expand(Tm - T, *x.shape[1:])], 0) if T < Tm else x)
            batch[k] = torch.stack(xs).to(dev)
        M._normalize_uint8_images_on_device(batch)
        info = jepas[0].encode(dict(batch)); emb, act = info["embed_0"], info["action_0"]; stride = 1
        for L, jepa in enumerate(jepas, start=1):
            if L > 1:
                info = jepa.encode({f"embed_{L-1}": emb, "action": act}, key=f"embed_{L-1}", chunk_temporal_inputs=True); emb, act = info["embed_0"], info["action_0"]
                stride *= int(jepa.temporal_stride)
            for j, (e, T) in enumerate(zip(es, Ts)):
                TL = (T - 1) // stride + 1; t = np.arange(TL) * stride
                raw = ds._load_slice(e, 0, T * fs, frameskip=fs, apply_transform=False)["xy"]          # raw metres: the transform standardises xy
                xy = np.asarray(raw).reshape(-1, raw.shape[-1])[:T, :2][t]
                out[L].append((emb[j, :TL].float().cpu().numpy(), xy, t, int(e)))
    return out


def analyse(level_data, cells, idx, Dgeo, n_pairs, rng):
    Z = np.concatenate([d[0] for d in level_data]); XY = np.concatenate([d[1] for d in level_data]); T = np.concatenate([d[2] for d in level_data])
    EP = np.concatenate([np.full(len(d[2]), d[3]) for d in level_data]); N = len(Z)
    cell = np.array([idx.get(xy_to_ij(p), -1) for p in XY]); ok = cell >= 0
    a = rng.integers(0, N, n_pairs); b = rng.integers(0, N, n_pairs); keep = ok[a] & ok[b] & (a != b); a, b = a[keep], b[keep]
    d_lat = ((Z[a] - Z[b]) ** 2).mean(1); d_xy = np.linalg.norm(XY[a] - XY[b], axis=1); d_geo = Dgeo[cell[a], cell[b]]
    same = EP[a] == EP[b]; d_t = np.abs(T[a] - T[b]).astype(float)
    from scipy.stats import spearmanr
    def partial(x, y, z):                                   # Spearman of x and y after rank-regressing both on z
        rx, ry, rz = [np.argsort(np.argsort(v)).astype(float) for v in (x, y, z)]
        res = lambda u: u - np.polyval(np.polyfit(rz, u, 1), rz)
        return float(np.corrcoef(res(rx), res(ry))[0, 1])
    rep = dict(n_pairs=int(len(a)), rho_xy=float(spearmanr(d_lat, d_xy)[0]), rho_geo=float(spearmanr(d_lat, d_geo)[0]),
               rho_geo_given_xy=partial(d_lat, d_geo, d_xy), rho_xy_given_geo=partial(d_lat, d_xy, d_geo))
    if same.sum() > 100:
        rep.update(same_episode_pairs=int(same.sum()), rho_time_same_ep=float(spearmanr(d_lat[same], d_t[same])[0]),
                   rho_time_given_xy_same_ep=partial(d_lat[same], d_t[same], d_xy[same]))
    # wall test: close in xy (< 1.5 units) but far by path (geodesic >= 3x straight line) vs open pairs in the same xy bins
    wall = (d_xy < 1.5 * UNIT) & (d_geo >= 3 * d_xy) & (d_geo < np.inf); open_ = (d_xy < 1.5 * UNIT) & (d_geo <= 1.25 * d_xy + 1e-6)
    bins = np.digitize(d_xy, np.linspace(0, 1.5 * UNIT, 7)); ratios = []
    for bn in np.unique(bins):
        w, o = wall & (bins == bn), open_ & (bins == bn)
        if w.sum() >= 20 and o.sum() >= 20: ratios.append((float(d_lat[w].mean() / d_lat[o].mean()), int(w.sum()), int(o.sum())))
    rep.update(wall_pairs=int(wall.sum()), open_pairs=int(open_.sum()), wall_over_open_latent_ratio_by_xy_bin=ratios,
               wall_over_open_latent_ratio=float(np.mean([r[0] for r in ratios])) if ratios else None,
               mean_latent_wall=float(d_lat[wall].mean()) if wall.any() else None, mean_latent_open=float(d_lat[open_].mean()) if open_.any() else None)
    return rep


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--pairs", type=int, default=400000); ap.add_argument("--out", default=None); ap.add_argument("--split", default="val"); a = ap.parse_args()
    home = os.environ["HJEPA_HOME"]; cfg = load_train_config("ant_hjepa_l2"); train, val = build_datasets(cfg, home); ds = val if a.split == "val" else train
    eps = sorted({ep for ep, _ in ds.clip_indices})[: a.episodes]
    model = torch.load(a.ckpt, map_location="cpu", weights_only=False).cuda().eval(); t0 = time.time()
    data = encode_episodes(model, ds, eps, "cuda"); print(f"encoded {len(eps)} episodes through {model.num_levels} levels in {time.time() - t0:.0f}s", flush=True)
    m = medium_map(); cells, idx, Dgeo = all_pairs_bfs(m); rng = np.random.default_rng(0)
    xy_all = np.concatenate([d[1] for d in data[1]]); in_cell = np.mean([idx.get(xy_to_ij(p), -1) >= 0 for p in xy_all])
    print(f"xy range x [{xy_all[:,0].min():.1f}, {xy_all[:,0].max():.1f}] y [{xy_all[:,1].min():.1f}, {xy_all[:,1].max():.1f}]; fraction of states in free cells {in_cell:.3f}", flush=True)
    rep = {"ckpt": a.ckpt, "episodes": len(eps), "maze_cells": len(cells), "states_in_free_cells": float(in_cell), "levels": {}}
    for L, ld in data.items():
        rep["levels"][L] = analyse(ld, cells, idx, Dgeo, a.pairs, rng); print(f"level {L}: {json.dumps(rep['levels'][L])}", flush=True)
    # control: the raw xy "latent" (purely spatial by construction) and the geodesic itself, same pairs machinery
    xy_only = [(d[1], d[1], d[2], d[3]) for d in data[1]]; rep["control_xy_as_latent"] = analyse(xy_only, cells, idx, Dgeo, a.pairs, rng)
    print("control (xy as latent):", json.dumps(rep["control_xy_as_latent"]), flush=True)
    out = a.out or os.path.join(home, "results", "probe_latent_distance", os.path.basename(os.path.dirname(os.path.dirname(a.ckpt))) + ".json")
    os.makedirs(os.path.dirname(out), exist_ok=True); json.dump(rep, open(out, "w"), indent=1); print("saved", out)


if __name__ == "__main__":
    main()
