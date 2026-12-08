# Why does the length-loss model's search reach far goals? Predictions before results (Dec 6, about 23:00)
Fixed facts: the evaluation holds the length input at 2 for every arm; the planner's distance curve is the same in all arms (within 0.03), so the
distance is NOT learned; the length-loss gain needs the long latent actions (q2 test, FourRoom 91 to 69, plain 66).
The user's two candidates: (A) bigger moves amplify the weak slope of the score; (B) the distance is learned. B is already ruled out.
A third candidate (C): bigger moves are simply where the search starts (the queue mean of a varied-length model is a long move), nothing is chosen.
Predictions if A holds:
- box_max (largest imagined move the search box allows) is clearly larger for the length loss than for plain and for the no-head control (>= 1.5x).
- found_step > start_step for the length loss (the search grows the moves), and drop03 / drop1 (relative fall of the score for one fixed-size
  step down the gradient, from the starting plans on far tasks) are larger for the length loss than for plain.
- CAUSAL: with imagined steps capped at one true length-2 step, the length-loss search stalls like plain (cap_arrive near plain's arrive).
If C holds instead: start_step is already as large as found_step and start_left is already low for the length loss.
Falsifier of A: drop03/drop1 equal across arms, or the capped search still arrives.

(Clock note added 19:30: the "about HH:MM" times in the headings of this file were my estimates and run up to four hours ahead of the real clock. The order of the entries is right; each prediction was written before its jobs were submitted. File and job submit times are the record.)

## Results (read Dec 6, about 20:05 real time; jobs 25862344 ant, 25862345 fourroom; 3 seeds plain and length loss, 2 seeds no-head control)
Per seed, plain | length loss | no-head control.
- start_step (imagined move of the starting plans / real length-2 step): FourRoom 0.83 0.92 0.86 | 1.12 1.07 1.04 | 0.82 0.84. AntMaze 0.44 0.45 0.38 | 0.79 0.89 0.94 | 0.46 0.40.
- found_step: FourRoom 0.95 1.02 0.99 | 1.28 1.16 1.20 | 0.91 0.92. AntMaze 0.66 0.59 0.50 | 0.97 1.28 1.35 | 0.64 0.53.
- step at the queue-mean latent action: FourRoom 0.23 0.18 0.13 | 0.57 1.02 0.57 | 0.15 0.17. AntMaze 0.64 0.65 0.56 | 0.93 0.88 0.95 | 0.77 0.72.
- box_max: FourRoom 1.88 1.85 1.85 | 1.90 1.97 1.99 | 1.94 1.96 (prediction ">= 1.5x" FAILED). AntMaze 1.59 1.55 1.25 | 1.76 1.87 2.04 | 1.56 1.32 (1.1x to 1.6x).
- drop03: FourRoom 0.039 0.047 0.028 | 0.033 0.036 0.059 | 0.038 0.031. AntMaze 0.043 0.033 0.046 | 0.031 0.036 0.039 | 0.042 0.041. EQUAL across arms: the falsifier of A (amplification) fires at the small step.
- drop1: FourRoom 0.001 0.011 0.000 | 0.023 0.019 0.052 | -0.013 -0.017. AntMaze 0.027 0.003 0.032 | 0.039 0.053 0.075 | 0.030 0.010. Slightly larger with the length loss at the large step.
- arrive (first plans): FourRoom 0.02 0.04 0.00 | 0.42 0.24 0.30 | 0.02 0.02. AntMaze 0.16 0.20 0.20 | 0.40 0.74 0.84 | 0.24 0.18.
- cap_arrive (imagined move capped at one real step): FourRoom 0.00 0.00 0.02 | 0.02 0.10 0.06 | 0.04 0.00. AntMaze 0.10 0.12 0.14 | 0.22 0.24 0.30 | 0.16 0.16. CAUSAL prediction of A holds: capped, the length-loss search arrives about as rarely as plain.
Reading: the distance is not learned (earlier); the slope is not amplified at a small step (drop03 equal); the search STARTS from bigger moves with the length loss
(candidate C: start_step 1.08 vs 0.87 FourRoom, 0.87 vs 0.42 AntMaze) and grows them by a similar or somewhat larger amount; the bigger moves are necessary (cap test).
Not measured: why the average latent action of a length-loss model is a longer move.
