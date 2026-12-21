"""Dec 8: runs h_jepa/eval.py unchanged, but first wraps the solver constructors so the log states which solver class was BUILT for
each level, with its population and rounds (the silent-config-drop check). Usage: python cem_eval_wrap.py <eval.py args...> (cwd h_jepa)."""
import os, runpy, sys
sys.path.insert(0, os.getcwd())
import stable_worldmodel.solver as S
from stable_worldmodel.solver.cem import CEMSolver
def wrap(cls):
    orig = cls.__init__
    def init(self, *a, **k):
        orig(self, *a, **k)
        print(f"BUILT solver {type(self).__name__} num_samples={getattr(self, 'num_samples', k.get('num_samples'))} n_steps={getattr(self, 'n_steps', k.get('n_steps'))} elite_frac={getattr(self, 'elite_frac', '-')}", flush=True)
    cls.__init__ = init
wrap(S.GradientSolver); wrap(CEMSolver)
sys.argv = ["eval.py"] + sys.argv[1:]
runpy.run_path(os.path.join(os.getcwd(), "eval.py"), run_name="__main__")
