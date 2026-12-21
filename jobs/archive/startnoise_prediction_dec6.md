# Does the size of the start noise explain the bigger starting moves of the length-loss model? Predictions before results (Dec 6, 22:24 EST, from `date`)
The user asked for this test ("Yeah can we try this"). Candidate C (the coordinator's, to be tested): the planner scales its start noise by the queue's
per-dimension std; the length loss pulls the three length classes apart (d' 12 to 18), which inflates that std; so the starting plans get larger kicks in
absolute terms and the predictor answers with bigger imagined moves. It would explain why the length-2-only queue removes the gain (task success AntMaze 61 to 14,
plain 38, partial; FourRoom 91 to 71, plain 66): that queue has no between-class spread.

The planner's own recipe, read from stable_worldmodel/solver/gd.py and config/eval/{ant,fourroom}_l2(_seg).yaml (level 2): mean = queue.mean(0);
std = queue.std(0, unbiased=False).clamp_min(1e-4), PER DIMENSION (the latent action has 4 dimensions); var_scale = 1.0; every plan position starts at the mean;
sample 0 is the mean itself, every other sample adds N(0, 1) * std; the starts are NOT clipped; after every optimiser step every latent action is clipped per
dimension to the 2% .. 98% quantiles of the queue (action_clip_sigma is unset); AdamW lr 0.1, 90 steps, 200 samples at evaluation.
diag_startnoise.py follows that recipe with 32 samples and 50 tasks (as diag_lenmech.py part B; that file also clipped the starts, this one does not).

Numbers I had ALREADY SEEN when writing this (so the predictions are not blind to them):
- diag_lenmech (starts clipped): start_step plain 0.87 FourRoom / 0.42 AntMaze, length loss 1.08 / 0.87, control 0.83 / 0.43; arrive 0.02 / 0.19, 0.32 / 0.66, 0.02 / 0.21.
- qdist_<env>_l.json (one step on validation states): at the queue mean (s = 0) plain 0.18 / 0.62, length loss 0.72 / 0.92, control 0.16 / 0.75;
  at queue mean + noise (s = 1) plain 0.89 / 0.73, length loss 1.09 / 0.94, control 0.79 / 0.79. So two points of N1 are known, and in AntMaze the gap is
  already there with no noise at all.
- lenaxis2: clamping the length subspace for the whole search (not only the start noise) lowers arrive (AntMaze 0.66 to 0.35, FourRoom 0.42 to 0.04, one seed),
  but a random clamp costs about as much; D0: held at 2, the length input sets the move size in every model.
- Not seen: N2, N3, N4, and every C1 / C2 / C3 number.

Predictions if C holds (pass thresholds; per environment, length loss in at least 2 of 3 seeds, plain in at least 2 of 3, control in both):
- C1 (length loss; start noise inside the length subspace shrunk to the within-class std, all else unchanged): start_step <= plain's base start_step + 0.15 and
  arrive <= plain's base arrive + 0.10 (plain's base from this file's own runs). The reference C1r (the same factors applied to the rest of the noise) keeps
  arrive within 0.10 of the length-loss base; if C1r costs as much as C1, the effect is not specific to the length directions.
- C2 (plain and control; start noise multiplied to the length-loss model's size in within-class-std units): start_step >= own base + half of the gap to the
  matched length-loss base, and arrive >= own base + 0.15.
- C3 (length loss): C3a (noise std from the length-2-only queue; mean and box from the full queue) loses at least half of the arrive that q2 loses against base;
  C3b (noise std from the full queue; mean and box from the length-2-only queue) keeps at least half of it. C3 is uninformative if q2 loses < 0.15 arrive here.
Falsifiers of C: C1 leaves start_step and arrive within 0.10 of base; or C2 moves start_step by < 0.05 and arrive by < 0.05; or C3a keeps arrive while C3b loses it
(then the location or the box matters, not the kick).
My own expectation, written before the results: C fails at least in AntMaze (the s = 0 gap above needs no noise), and C2 will raise plain's start_step in FourRoom
somewhat (plain already goes from 0.18 to 0.89 with its own noise) without raising arrive.

## Follow-up: mean or clip box? (prediction written 03:33 EST, 07 Dec 2026, before the split jobs were submitted)
Seen before writing this: every C1 / C1r / C2 / C3a / C3b / q2 number above (C3a keeps the gain, C3b loses it, in both environments), and that the moves in the
found plan fall with the length-2 mean and box (AntMaze 1.17 to 0.85, FourRoom 1.19 to 1.00).
Two extra searches per length-loss arm, same seed and tasks: Mq2 = only the start mean from the length-2 queue (noise and box from the full queue);
Bq2 = only the clip box from the length-2 queue (mean and noise from the full queue).
Prediction: the BOX carries it. Bq2 loses at least half of the arrive that q2 loses against base in both environments; Mq2 loses less than half.
Falsifier: Mq2 loses at least half and Bq2 less than half (then the start mean matters), or both lose less than half (then only the pair does).

## Results of N1, N2, N4 and C1 to C3 (appended 03:34 EST, 7 Dec 2026; tables in startnoise_N_table_out.txt and startnoise_C_table_out.txt)
(Placed after the follow-up prediction above only because that was written first; these numbers were seen before it, as it says.)
N2 start noise in within-length std units: plain 1.02 / 1.03 (AntMaze / FourRoom), control 1.02 / 1.02, length loss 2.96 (2.24-3.40) / 1.73 (1.55-1.91); 1.11 / 1.16 with the length-2 queue.
N1 imagined move at queue mean + s x noise (s = 0 | 1 | 2): AntMaze plain 0.62 | 0.74 | 0.85, control 0.75 | 0.77 | 0.84, length loss 0.92 | 0.94 | 0.94 (length-2 queue 0.89 flat);
   FourRoom plain 0.18 | 0.91 | 1.35, control 0.16 | 0.84 | 1.34, length loss 0.72 | 1.12 | 1.16 (length-2 queue 0.21 | 0.85 | 1.18).
N4 top sensitivity per unit of planner noise at the queue mean: 0.45 | 0.40 | 0.89 AntMaze, 0.98 | 0.88 | 2.04 FourRoom; per within-length std 0.44 | 0.39 | 0.46 and 0.95 | 0.86 | 1.28.
Causal (arrive, seed mean): AntMaze length loss base 0.66, C1 0.57, C1r 0.59, C3a 0.59, C3b 0.37, q2 0.34; plain base 0.24, C2 0.40; control (1 seed) 0.26, C2 0.50.
   FourRoom length loss base 0.24, C1 0.33, C1r 0.26, C3a 0.33, C3b 0.09, q2 0.03; plain base 0.03, C2 0.09.
Verdict: Candidate C FAILS in both environments.  C1 leaves arrive within 0.10 of base and C1r costs as much (AntMaze) or C1 raises arrive (FourRoom);
C3a keeps the gain while C3b loses it: the filed falsifier ("the location or the box matters, not the kick").  C2 passes in AntMaze only (plain 0.24 to 0.40), fails in FourRoom (+0.06).
My written expectation held: C fails in AntMaze; C2 raises plain's start move in FourRoom without raising arrive.

## Result of the mean-or-box follow-up (appended 03:40 EST, 7 Dec 2026; files results/diag/startnoise_<env>_x__<arm>.json)
Arrive, seed mean (range), length-loss arms.  Mq2 = only the start mean from the length-2 queue; Bq2 = only the clip box from it.
- AntMaze: base 0.66 (0.40-0.80) | Mq2 0.57 (0.48-0.66) | Bq2 0.46 (0.40-0.50) | both (C3b) 0.37 (0.30-0.42) | q2 0.34.  q2 loses 0.32; Bq2 loses 0.20 (more than half),
  Mq2 0.09 (less than half).  Prediction HOLDS on the seed mean.  Seed 42 is uninformative (base 0.40, q2 0.34).  Moves in the found plan: 1.17 | 1.13 | 0.94 | 0.85 | 0.78.
- FourRoom: base 0.24 (0.18-0.30) | Mq2 0.13 (0.10-0.18) | Bq2 0.26 (0.20-0.32) | both 0.09 (0.08-0.10) | q2 0.03.  q2 loses 0.21; Mq2 loses 0.11 (half), Bq2 loses nothing.
  Prediction FAILS: in FourRoom the start mean matters, not the box (the filed falsifier).  Moves in the found plan: 1.19 | 1.09 | 1.17 | 1.00 | 0.94.
Reading: both are properties of the stored set that the separation of lengths changes (mean shift 1.5 to 1.9 length-2 stds, box 1.7 to 2.7 times wider, qviz_<env>.json).
Which one matters differs by environment.  Undoing both removes 0.29 of the 0.42 gain over plain in AntMaze and 0.15 of 0.21 in FourRoom.
Limit: "arrive" is the imagined end of the best of 32 candidates within 0.3 of the way, on 50 tasks; it is not task success.
