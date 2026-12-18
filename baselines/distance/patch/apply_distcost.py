"""Dec 11: insert the DISTCOST planner-score hook into h_jepa/hierarchical_solver.py, directly after the POSCOST term (same place,
same start scaling).  Env-gated: with DISTCOST unset (or DISTCOST_W unset/0) the inserted code does nothing.

  python3 apply_distcost.py <path to hierarchical_solver.py>            # dry run: prints the diff, changes nothing
  python3 apply_distcost.py <path to hierarchical_solver.py> --apply    # writes <file>.bak_distcost once, then the patched file
Idempotent (a second --apply reports "already patched").  Refuses if the anchor (the last POSCOST line) is not found exactly once.
No torch import here; plain Python 3."""
import difflib, os, shutil, sys

ANCHOR = "            cost = cost + _w * (_lat0 / _pos0 * _pcost).reshape(cost.shape)\n"
MARK = "# DISTCOST hook (baselines/distance, Dec 11)"
BLOCK = '''        _dcp = os.environ.get("DISTCOST")                                                               # DISTCOST hook (baselines/distance, Dec 11): learned goal distance
        if _dcp and float(os.environ.get("DISTCOST_W", 0)) != 0 and self.level == int(os.environ.get("DISTCOST_LEVEL", 2)):   # (CRL / QRL / HILP head on frozen level-2 latents)
            if not hasattr(self, "_dc"):
                import importlib.util as _ilu
                _lib = os.environ.get("DISTCOST_LIB", "/scratch/js16012/burst_dist/code/heads.py"); _sp = _ilu.spec_from_file_location("_distheads", _lib)
                _m = _ilu.module_from_spec(_sp); _sp.loader.exec_module(_m)
                self._dc, _ck = _m.load_head(_dcp, kind=os.environ.get("DISTCOST_KIND") or None)
                print(f"distance head: {_ck['kind']} from {_dcp} | encoder hash {_ck['enc_hash']} | lib {_lib}", flush=True)
            self._dc.to(cost.device); _pw = float(os.environ.get("DISTCOST_POW", 2))
            _end, _st = pred_for_cost[:, :, -1].float(), pred_for_cost[:, :, 0].float()                    # (B, S, D): plan end, start state (history 1)
            _g = cost_info["goal_embed_0"][..., -1, :].float()                                          # (B, 1, D)
            _dcost = self._dc.distance(_end, _g.expand_as(_end)) ** _pw                                 # (B, S) learned distance of the plan end to the goal
            with torch.no_grad():                                                                       # scale so that at the start the head term equals the state-space term
                _lat0 = ((_st - _g) ** 2).sum(-1); _d0 = (self._dc.distance(_st, _g.expand_as(_st)) ** _pw).clamp_min(1e-9)
            _w = float(os.environ["DISTCOST_W"]); _term = (_lat0 / _d0 * _dcost).reshape(cost.shape)
            if not getattr(self, "_dc_said", False):
                self._dc_said = True; print(f"distance cost: level {self.level} weight {_w} pow {_pw} only {os.environ.get('DISTCOST_ONLY', '0')} | goal cost mean {float(cost.mean()):.4f} | start-goal head distance {float(_d0.mean() ** (1 / _pw)):.3f} | head term mean {float(_term.mean()):.4f} | shapes {tuple(cost.shape)} {tuple(_dcost.shape)}", flush=True)
            cost = _w * _term if os.environ.get("DISTCOST_ONLY") == "1" else cost + _w * _term
'''


def main():
    path = sys.argv[1]; apply = "--apply" in sys.argv[2:]
    src = open(path).read()
    if MARK in src: print(f"already patched: {path}"); return 0
    n = src.count(ANCHOR)
    if n != 1: print(f"REFUSED: anchor (last POSCOST line) found {n} times in {path}; expected 1"); return 2
    new = src.replace(ANCHOR, ANCHOR + BLOCK)
    diff = "".join(difflib.unified_diff(src.splitlines(True), new.splitlines(True), "a/h_jepa/hierarchical_solver.py", "b/h_jepa/hierarchical_solver.py"))
    if not apply: print(diff); print("dry run: nothing written (add --apply)"); return 0
    bak = path + ".bak_distcost"
    if not os.path.exists(bak): shutil.copy2(path, bak); print(f"backup {bak}")
    compile(new, path, "exec")                                                                          # syntax check before writing
    tmp = path + ".tmp_distcost"; open(tmp, "w").write(new); os.replace(tmp, path); print(f"patched {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
