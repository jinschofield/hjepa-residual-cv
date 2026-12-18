"""Data-split check for the LeWAM baseline: the training file a model is trained on must not contain our task episodes.

For each environment:
  1. Fingerprint of the training file and the validation file: sha256 over ep_offset, ep_len, the action column and
     the pixel shape (fast; the pixel bytes themselves are not hashed). With --ref, compared with the fingerprints
     computed on Torch, so the Bursting copy is shown to be the same split.
  2. sha256 of our task file.
  3. Leakage: the first K consecutive actions of every task (float32, exact bit match) are searched for in the
     training file and in the validation file. Expected: found in validation, found in training for 0 tasks.
     Uniform-random (Reacher), noisy-expert and scripted-with-noise action streams do not repeat by chance over
     K=8 steps, so a hit in the training file means the task episode is in the training file.

Reads files only. Needs numpy, h5py (+hdf5plugin) and torch (to read the .pt task files).
Usage: python check_splits.py [--env pusht fourroom ...] [--out file.json] [--ref split_hashes_torch.json]
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

H = Path(os.environ.get("HJEPA_HOME", "/scratch/js16012/hjepa_home"))
K = 8
# env: (training file, validation file, task file under H/eval_trajs)
ENVS = {
    "pusht":    ("pusht_expert_train", "pusht_expert_val", "pusht/goal_offset_75_val.pt"),
    "fourroom": ("fourroom_tp35_d1", "fourroom_tp35_d1_val", "fourroom/fourroom_tp35_cross2_goal75_n50_d1.pt"),
    "cube":     ("cube_single_expert_train", "cube_single_expert_val", "ogbench/goal_offset_20_pickup_val.pt"),
    "reacher":  ("reacher_train", "reacher_val", "reacher/goal_offset_25_val.pt"),
    "scene":    ("visual_scene_play_train", "visual_scene_play_val", "scene/goal_offset_20_val.pt"),
    "ant":      ("visual_antmaze_medium_explore_stitch_train", "visual_antmaze_medium_stitch_val", "ant/expert_grid_d3_n50.pt"),
}


def sha_file(path: Path, limit: int | None = None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def rowhash(x: np.ndarray) -> np.ndarray:
    xi = np.ascontiguousarray(x.astype(np.float32)).view(np.uint32).astype(np.uint64)
    h = np.full(xi.shape[0], 1469598103934665603, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for k in range(xi.shape[1]):
            h = (h ^ xi[:, k]) * np.uint64(1099511628211)
    return h


def read_h5(stem: str):
    import h5py
    import hdf5plugin  # noqa: F401
    path = H / f"{stem}.h5"
    if not path.exists():
        return None
    with h5py.File(path, "r") as f:
        act = np.asarray(f["action"][:], dtype=np.float32)
        act = act.reshape(act.shape[0], -1)
        off = np.asarray(f["ep_offset"][:]).reshape(-1)
        ln = np.asarray(f["ep_len"][:]).reshape(-1)
        px = tuple(int(s) for s in f["pixels"].shape)
    h = hashlib.sha256()
    for a in (off.astype(np.int64), ln.astype(np.int64), act):
        h.update(np.ascontiguousarray(a).tobytes())
    h.update(str(px).encode())
    fp = dict(file=str(path), bytes=path.stat().st_size, episodes=int(len(ln)), frames=int(px[0]), pixels=list(px),
              fingerprint=h.hexdigest())
    return fp, act


def find(act: np.ndarray, hashes: np.ndarray, q: np.ndarray) -> int:
    """Number of positions where the K rows of q appear consecutively in act."""
    pos = np.nonzero(hashes == rowhash(q[:1])[0])[0]
    n = 0
    for p in pos:
        w = act[p:p + len(q)]
        if len(w) == len(q) and np.array_equal(w.view(np.uint32), q.view(np.uint32)):
            n += 1
    return n


def task_actions(payload) -> list:
    out = []
    for ep in payload["data"]:
        a = ep.get("action") if isinstance(ep, dict) else None
        if a is None:
            out.append(None); continue
        a = a.numpy() if hasattr(a, "numpy") else np.asarray(a)
        a = np.asarray(a, dtype=np.float32).reshape(len(a), -1)
        ok = np.isfinite(a).all(1)
        start = next((i for i in range(len(a) - K + 1) if ok[i:i + K].all()), None)
        out.append(None if start is None else np.ascontiguousarray(a[start:start + K]))
    return out


def check(env: str) -> dict:
    import torch
    tr, va, tf = ENVS[env]
    r = {"env": env, "train": None, "val": None, "tasks": None}
    t0 = time.time()
    trd, vad = read_h5(tr), read_h5(va)
    tpath = H / "eval_trajs" / tf
    if trd: r["train"] = trd[0]
    if vad: r["val"] = vad[0]
    if not tpath.exists():
        r["verdict"] = f"task file missing: {tpath}"; return r
    payload = torch.load(tpath, map_location="cpu", weights_only=False)
    qs = task_actions(payload)
    n = len(qs); nq = sum(q is not None for q in qs)
    r["tasks"] = dict(file=str(tpath), sha256=sha_file(tpath), n_tasks=n, n_with_actions=nq,
                      episodes_idx=[int(e) for e in (payload.get("episodes_idx") or [])][:n])
    in_tr = in_va = None
    if trd and nq:
        h = rowhash(trd[1]); hits = [find(trd[1], h, q) if q is not None else 0 for q in qs]
        in_tr = sum(x > 0 for x in hits); r["tasks"]["train_hits_per_task"] = hits
    if vad and nq:
        h = rowhash(vad[1]); hits = [find(vad[1], h, q) if q is not None else 0 for q in qs]
        in_va = sum(x > 0 for x in hits); r["tasks"]["val_hits_per_task"] = hits
    r["tasks"]["found_in_train"], r["tasks"]["found_in_val"] = in_tr, in_va
    if nq == 0:
        v = "tasks carry no actions; leakage not testable by action match"
    elif in_tr is None:
        v = "training file not here; leakage not tested on this machine"
    elif in_tr > 0:
        v = f"LEAK: {in_tr}/{nq} task action sequences occur in the training file"
    elif in_va is not None and in_va < nq:
        v = (f"OK (no task in the training file); {in_va}/{nq} found in the validation file "
             f"(the rest are not dataset episodes or the validation file is not here)")
    else:
        v = f"OK: 0/{nq} tasks in the training file, {in_va}/{nq} in the validation file"
    r["verdict"] = v
    r["seconds"] = round(time.time() - t0, 1)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", nargs="*", default=list(ENVS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--ref", default=None, help="fingerprints from Torch to compare with")
    a = ap.parse_args()
    ref = {e["env"]: e for e in json.loads(Path(a.ref).read_text())} if a.ref and Path(a.ref).exists() else {}
    res, bad = [], 0
    for env in a.env:
        r = check(env); res.append(r)
        print(f"[{env}] {r['verdict']}", flush=True)
        for part in ("train", "val"):
            d = r.get(part)
            if not d:
                print(f"   {part}: file not here"); continue
            line = f"   {part}: {Path(d['file']).name} {d['episodes']} episodes {d['frames']} frames fingerprint {d['fingerprint'][:16]}"
            rd = (ref.get(env) or {}).get(part)
            if rd:
                same = rd["fingerprint"] == d["fingerprint"] and rd["bytes"] == d["bytes"]
                line += "  SAME as Torch" if same else f"  DIFFERENT from Torch ({rd['fingerprint'][:16]}, {rd['bytes']} bytes)"
                bad += 0 if same else 1
            print(line)
        t = r.get("tasks")
        if t:
            line = f"   tasks: {Path(t['file']).name} sha256 {t['sha256'][:16]}"
            rt = (ref.get(env) or {}).get("tasks")
            if rt:
                same = rt["sha256"] == t["sha256"]; bad += 0 if same else 1
                line += "  SAME as Torch" if same else "  DIFFERENT from Torch"
            print(line)
        bad += 1 if r["verdict"].startswith("LEAK") else 0
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
        print("wrote", a.out)
    print("SPLITCHECK", "FAIL" if bad else "PASS", f"({bad} problem(s))")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
