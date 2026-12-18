Dec 9 (filed 17:30 ET, before any transplant number was computed): latent-action transplant test.

Hypothesis H: in the plain level-2 predictor (next = P(s, z)) the latent action z encodes WHERE TO END UP (an absolute destination);
in the residual predictor (next = s + P(s, z), factored mode "resid") it encodes a CHANGE from the current state.

Test (script /scratch/js16012/tmp/bypass/transplant_dec9.py, CPU only, frozen checkpoints, nothing trained):
- Data: the level-1 validation cache that diag_why.py / diag_anchor_k.py use (l3cache/<env>_l1_val.pt, l1_val.pt for AntMaze);
  fixed length-2 level-2 segments, as diag_why.py. No evaluation-task episodes.
- Pairs (A, B) of segments from different episodes, drawn once per environment (seed 0), the same pairs for every model.
- Per model: s, s_end from the model's own level-2 encoder; z_A from A's real action segment through the model's action encoder.
  p = step(s_B, z_A); m = median ||s_end - s|| over the sampled segments.
  d_dest = ||p - s_A_end|| / m;  d_move = ||p - (s_B + (s_A_end - s_A))|| / m;  d_self = ||step(s_A, z_A) - s_A_end|| / m.
  Per pair D = d_move / (d_dest + d_move); reported = MEDIAN over pairs. Far = top half of pairs by ||s_A - s_B|| (per model), near = bottom half.
- Models: plain l2o_fixed2 vs residual l2o_fact_fixed2_resid, seeds 42/43/44 (Scene: seed 42 only, the only one that exists).
- Per environment, a model's D = mean over its seeds of the per-seed median D.

Decision rule (environments FourRoom, AntMaze, Push-T, Cube; Scene is reported but not counted):
- H PASSES if, in at least 3 of 4 environments, plain's far-pair D > 0.5 AND plain's far-pair D >= residual's far-pair D + 0.2.
- H FAILS if plain's far-pair D <= residual's far-pair D in 2 or more environments.
- Otherwise: inconclusive.

Secondary (not part of the rule): ridge probe (inputs standardised, lambda 10, fitted on 80% of training-cache episodes, scored on the other 20%)
from z to s_end (absolute) and to s_end - s (displacement); H predicts plain R2(abs) > R2(disp) and the residual the reverse.

Example (FourRoom, seed 42, chosen by rule, not by outcome): the first far pair in sampling order whose A move in xy and whose A-B xy distance are
both at or above their 75th percentiles. Positions: true xy of s_A, s_A_end, s_B, s_B_end from the validation h5; plain's and residual's p decoded
with a ridge position probe per model (fit_posprobe.py recipe, refitted inside the script on training episodes; nothing written to ckpts/).

Outcome (Dec 9 17:37, jobs 26151016 ant + 26151017 rest; table transplant_table_dec9_out.txt; json transplant_dec9_ant.json, transplant_dec9_rest.json):
H NOT SUPPORTED. By the filed rule the verdict is INCONCLUSIVE: the pass criterion holds in 0 of 4 environments, and plain <= residual holds in 0 of 4
(plain is higher by only 0.002-0.015). Far-pair D, plain vs residual (mean of 3 seeds): FourRoom 0.36/0.36, AntMaze 0.37/0.37, Push-T 0.39/0.38,
Cube 0.41/0.39; Scene (seed 42 only) 0.15/0.15. Both models read as a CHANGE (D < 0.5 everywhere) and cannot be told apart. The transplanted
prediction lands about 0.6-1.2 m from s_B (d_stay) and about 1.1-1.5 m from s_B + A's move. FourRoom in xy (3000 pairs): the prediction is closer
to s_B + A's move than to A's end in 98% of pairs for both models; cos(predicted move, A's move) has median 0.77 for plain and 0.81 for residual.
Probe: R2 from z to s_end, to s_end - s, and to s is <= 0.09 for every model. z alone carries neither the absolute destination nor the latent displacement linearly.
