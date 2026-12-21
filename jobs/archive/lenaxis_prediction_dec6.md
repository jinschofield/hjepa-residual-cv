# Why does knowing the length make the search start from bigger moves? Predictions before results (Dec 6, 21:03 EST, from `date`)
The user's question on slide 14: "there is a jump from 1 to 2 where i dont know why they use bigger moves due to the length being known".
Fixed facts (lenmech_*_l.json): with a REAL latent action every model imagines a full-size move (step_true_action 1.00 to 1.11). The search starts at
queue mean + noise. At the queue mean the imagined move is plain 0.18 FourRoom / 0.62 AntMaze, length loss 0.72 / 0.92, no-head control 0.16 / 0.75.
Best starting plans: plain 0.87 / 0.42, length loss 1.08 / 0.87, control 0.83 / 0.43. Nov 29 (lenaxis_<env>.json): with the length loss a length change
moves every latent action the same way (consistency 0.96 to 0.99; control 0.10 to 0.61), but the 1-to-2 and 2-to-3 moves are not parallel.

Hypothesis H: the length head forces a direction-independent "how far" part into the latent action. Around the queue mean the direction of travel
cancels but "how far" stays near the middle length, so the predictor imagines near-full-size moves there.

Method (diag_lenaxis2.py; the Nov 29 file diag_lenaxis.py already existed, so the new script and its outputs carry a 2: results/diag/lenaxis2_<env>_l.json).
Length subspace P = span(mu_2 - mu_1, mu_3 - mu_2) of the class means of TRAINING latent actions (3000 training windows from 400 training episodes, each cut at
lengths 1, 2, 3). Nothing is fitted on validation or evaluation trajectories; they are used only to measure. Length input held at 2 everywhere (as at evaluation).
Arms: length loss l2o_rand_uni (3 seeds), no-head control l2o_rand_uni_nd_ts43/_ts44; AntMaze and FourRoom. Search = diag_lenmech.py's (32 starts, 50 tasks).

Predictions if H holds (pass / fail thresholds):
- D0 (true latent action of a length-L segment, length input held at 2). Length loss: imag_fd2 rises with L, imag_fd2(3) / imag_fd2(1) >= 1.5 in every seed and
  environment. Control: ratio < 1.25 (its latent action does not say how far; the held length input does).
- D1 (class means). Length loss: dprime >= 2 and step_mu(3) / step_mu(1) >= 1.3. Control: dprime <= 1.
- T1 (starts shifted inside P to the class-L position). Length loss, in each environment and in at least 2 of 3 seeds:
  start_step(sL3) >= 1.25 x start_step(sL1); arrive(sL3) - arrive(sL1) >= 0.15;
  start_step(sL1) within 0.15 of plain's start_step (FourRoom 0.87, AntMaze 0.42) and arrive(sL1) <= plain's arrive + 0.10 (FourRoom 0.02, AntMaze 0.19);
  the random-subspace shifts of the same size (rL1, rL3) change start_step and arrive by less than half of the sL1-to-sL3 change.
  Check that the shift happened: the nearest-class-mean read-out of the shifted starts moves toward L (share read as L up by >= 0.2 against base), and the head's too.
- T2 (P-coordinates of every latent action clamped during the whole search). Length loss: c1 gives arrive <= base - 0.15 and found_step <= 0.85 x base;
  the random-subspace clamp (cr) keeps arrive within 0.10 of base. c3 and cq are reported without a threshold (cq tells if the location or the spread matters).
Falsifiers of H: D0 ratio < 1.25 for the length loss; or T1 has no dose response (start_step(sL3) < 1.1 x start_step(sL1)); or the random shift does as much;
or c1 leaves arrive within 0.10 of base.
Known weak points written now: (1) the starts carry noise of 1 queue-std per dimension, so the read-out of single starts may stay mixed after the shift;
(2) start_step is the step of the BEST of 32 noisy starts, as in diag_lenmech.py, not of the mean start (start_step_all is also saved);
(3) a shift can leave the planner's box (2 to 98% of training latent actions); the box clamp is applied after the shift, as the planner does.

## Added Dec 6, 21:19 EST: the coordinator's simpler account and its D0 prediction (timing stated honestly)
Account: training has segments of 1, 2 and 3 lower-level steps; planning holds the length INPUT at 2. If length lives only in the input (no-head control),
every latent action is decoded as a length-2 move; if the latent action carries its own length (length loss), a length-3 latent action still decodes as a longer move.
Prediction: length loss: imagined size (length input held at 2) rises with k and tracks the real size (imagined / real 0.8 to 1.2 at k = 3, and size at k = 3
>= 1.25 x size at k = 2). Control: imagined size at k = 3 within 10% of k = 2 (imagined / real near 0.67 at k = 3).
Falsifier: the control's imagined size also rises with k like the length loss, or the length loss does not rise.
TIMING: this prediction reached me after the ten jobs had started (submitted 21:03, D0 is their first output). When I wrote it down I had already seen the
smoke D0 (60 windows; one length-loss seed per environment, one control seed) and it pointed AGAINST the prediction. So it is not a blind prediction. The blind
one is my own D0 line above (written 21:03): "length loss imag_fd2(3) / imag_fd2(1) >= 1.5; control < 1.25".
How D0 is cut: 400 validation starts; from each start the first segment is cut at k = 1, 2, 3 lower-level steps (the same start state for the three lengths),
its TRUE latent action is encoded, and the predictor runs with the duration embedding of 2 added to the latent action's embedding, as the planner does under force_dur = 2.
Reference arm l2o_fixed2 (plain) added as a D0-only job; it was trained at length 2 only, so k = 1 and 3 are out of its training range.

## Results (read Dec 6, 22:40 EST; AntMaze 3 length-loss seeds + 2 controls; FourRoom length-loss seeds 42 and 43 + 2 controls; FourRoom seed 44 timed out
at 90 minutes without finishing its first search on a slow node and is resubmitted). Full per-seed table: lenaxis2_table_out.txt; files results/diag/lenaxis2_<env>_l.json, lenaxis2_<env>_d0ref.json, qdist_<env>_l.json.
D0 (true latent action of a length-k segment, length input held at 2; imagined size in real length-2 steps, seed mean and range; real size; imagined / real). 400 validation starts.
- AntMaze length loss: k=1 1.20 (1.16-1.24), real 0.67, 1.80 | k=2 0.92 (0.90-0.94), 1.05, 0.88 | k=3 0.84 (0.81-0.88), 1.12, 0.75. Control: 0.97 | 0.96 | 0.93. Plain (k=1 out of range): 0.90 | 0.95.
- FourRoom length loss: k=1 1.06 (0.92-1.18), 0.58, 1.84 | k=2 1.03 (1.00-1.08), 1.03, 1.00 | k=3 1.06 (1.00-1.11), 1.42, 0.74. Control: 1.02 | 1.02 | 1.00. Plain: 1.02 | 1.01.
- With each segment's own length input both varied-length models track the real size (FourRoom k=3: 1.34 length loss, 1.38 control, real 1.42).
VERDICT D0: FAILS for my blind prediction (k3 / k1 >= 1.5; measured 0.68 to 1.21) and for the coordinator's (k3 >= 1.25 x k2; measured 0.91x and 1.03x). Held at 2, the length INPUT
sets the size of the move in every model; the length-loss latent action does not carry "how far". Verified: every _fd2 twin has force_dur = 2; the planner adds the duration
embedding of 2 to the latent action's embedding (models/jepa.py embed_actions).
D1: the length classes are far apart with the loss (d' 11.6 to 18.3; control 0.07 to 0.67). Imagined move at the class means k = 1 / 2 / 3: AntMaze 1.08 / 0.83 / 0.78
(control 0.72 flat); FourRoom seed 42 0.21 / 0.15 / 0.22 with 0.57 at the queue mean (control 0.16). VERDICT D1: d' holds; "step rises with k" FAILS (falls in AntMaze).
T1 (starts shifted to the class-k position; start_step, arrive; seed mean):
- AntMaze: base 0.87, 0.66 | sL1 0.88, 0.63 | sL2 0.74, 0.57 | sL3 0.57 (0.55-0.59), 0.41 | random 0.81, 0.53 and 0.97, 0.60. Controls: no change (0.43, 0.20-0.21 everywhere).
- FourRoom (2 seeds): base 1.09, 0.33 (0.24-0.42) | sL1 0.96 (0.77-1.16), 0.30 | sL2 1.00, 0.13 | sL3 1.00, 0.25 (0.18-0.32) | random 0.85, 0.26 and 0.75, 0.18. Controls: no change.
- The shift took effect: nearest-class-mean read-out of the starts moves to 0.72-0.88 for the target class (base 0.28-0.44), and the head agrees.
VERDICT T1: FAILS in both environments, every seed. No rise toward long; in AntMaze the moves SHRINK toward long (as D0 predicts: length-3 latent actions decode smaller at input 2).
T2 (length subspace clamped for the whole search; arrive): AntMaze c1 0.34, c3 0.18, cq 0.35, random clamp 0.36 (base 0.66); FourRoom c1 0.13 (0.00-0.26), c3 0.00, cq 0.18 (0.04-0.32),
random 0.11 (base 0.33). VERDICT T2: uninformative. The latent action has only 4 dimensions, so a 2-D clamp removes half the space; the random clamp costs as much, and the control
loses under every clamp as well.
Distance (qdist): queue mean to the nearest real latent action, queue-std units: AntMaze plain 0.55, length loss 0.51, control 0.48; FourRoom 0.54, 0.84, 0.63. A start (mean + noise)
to its nearest real latent action: 0.49 to 0.53 in every arm.
OVERALL: hypothesis H fails. What remains measured: at the queue mean the length-loss predictor imagines a bigger move than plain or the control (AntMaze 0.92 vs 0.62 / 0.75;
FourRoom 0.72 vs 0.18 / 0.16), with no noise and no real latent action involved. Why is not explained by a length direction. Next test: diag_startnoise.py (startnoise_prediction_dec6.md).
