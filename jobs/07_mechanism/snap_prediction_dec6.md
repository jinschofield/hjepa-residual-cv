# Dec 6 prediction, before results: theme-1 causal test in every environment (CODE_SNAP=1).
Intervention: after the top-level search, every code is replaced by its nearest real training code (state-blind, no retraining),
then the best plan is chosen among the snapped plans. Arms: plain (l2o_fixed2) and residual (l2o_fact_fixed2_resid), 3 training seeds
(Scene: 1, 80-step goals), planner seed 42, CPU.
If off-data codes cause plain's failures: snapping raises plain toward the residual, and changes the residual little (it already saturates).
Gap closed = (plain_snap - plain) / (resid - plain). Expected: Push-T large (the bound recovered most of it); others unknown.
If snapping lowers both arms equally, snapping costs precision and the test is uninformative there; the residual-arm change is the control for that.
Normal success (3 seeds): plain/resid AntMaze 35.1/49.1, FourRoom 70.0/99.8, Push-T 39.3/47.5, Cube 43.1/56.0; Scene 80: 12.0/16.0.
