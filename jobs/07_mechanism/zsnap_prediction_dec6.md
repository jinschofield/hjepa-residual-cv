# Carry / erase test at task success: predictions before results (Dec 6, about 21:15)
Account under test (from diag_why, 5 environments): plain's predictor erases any departure of an imagined state from the real states within a step
(share kept after one step 0.1 to 0.3, after 8 steps 0.00); the residual's carries it (0.75 to 0.99, after 8 steps 0.2 to 0.7). The claim is that
this carry is what gives the residual's search a slope on far goals.
Why not the penalty test: MANCOST w=1 also halves plain (66 to about 35, partial), so by the rule I wrote it is a general handicap.
Intervention (planning time only, no retraining, level 2 only, ZSNAP in models/jepa.py rollout). Both are IDENTICAL to the normal model for a step
that leaves from a real state:
- erase: before each imagined step the imagined state is replaced by its nearest real state (pool of 8000 validation states, straight-through gradient).
- carry (plain only): next = z + P(c, a) - c, c = nearest real state.
FourRoom, 50 tasks, planner seed 42, 3 training seeds. Normal success: plain 66 / 72 / 60, residual 98 / 98 / 100.
Predictions:
1. residual + erase falls to below 85 in every seed (toward plain).
2. CONTROL plain + erase stays within 10 points of normal plain in every seed (plain already erases). If it falls more, erase is a general
   handicap and prediction 1 is uninformative.
3. plain + carry rises by at least 10 points in every seed. (Least sure: plain was never trained to be used this way.)
Falsifiers: residual + erase stays at 95 or more; plain + carry does not rise.

## Interim reading, about 23:15 (partial, 14 to 31 of 50 tasks): erase and carry
plain + erase 77 / 70 / 65 (normal 66 / 72 / 60): the control passes, erase does not handicap plain.
residual + erase 95 / 83 / 89 (normal 98 / 98 / 100): prediction 1 (below 85 in every seed) is FAILING. The residual keeps most of its gain
without any carried departure. plain + carry 27 / 10 / 0: prediction 3 FAILED, carry breaks plain.
So the carried imagined values are not what gives the task-success gain in FourRoom (unless the final counts change).

## Next test, written before any result: the identity path as a GRADIENT path (ZSNAP_MODE=idcut / idadd, planning time only, imagined VALUES unchanged)
In erase I kept the gradient through the state (straight-through). So erase removed the carried value but left the residual's identity gradient
path. Hypothesis G: the residual helps the search because the gradient of the score reaches early latent actions through the identity path, while
in plain it must pass through the predictor's state Jacobian at every step, which shrinks it (the same contraction that erases a nudge).
- idcut (residual): z' = stopgrad(z) + eps(z, a). Same imagined states for the same plan; gradient only through the predictor, as in plain.
- idadd (plain): z' = P(z, a) + (z - stopgrad(z)). Same imagined states; an identity gradient path is added.
Predictions under G: residual + idcut falls below 85 in every seed; plain + idadd rises by at least 10 points in every seed.
Falsifier: residual + idcut stays at 95 or more AND plain + idadd does not rise. Then neither the carried value nor the gradient path is the cause,
and what is left is the single step from a real state under the latent actions the search picks.

(Clock note added 19:30: the "about HH:MM" times in the headings of this file were my estimates and run up to four hours ahead of the real clock. The order of the entries is right; each prediction was written before its jobs were submitted. File and job submit times are the record.)

## Gradient-path test in the other environments (written before any of these results; FourRoom idcut had 4 to 8 tasks per seed in, at 50 to 60%)
Normal success, 3 seeds, plain / residual: Push-T 39.3 / 47.5, Cube 43.1 / 56.0, Scene (80 steps, 1 seed) 12 / 16 (12 / 12 on CPU, seed 42).
Under hypothesis G (the identity path helps as a gradient path): residual + idcut falls toward plain where the residual has a gain (Cube, Push-T);
plain + idadd rises toward the residual there; Scene has no gain to remove, so neither changes it by more than a few points.
Falsifier per environment: residual + idcut stays within 3 points of the residual AND plain + idadd stays within 3 points of plain.
CPU and GPU success numbers are not interchangeable: comparisons use CPU baselines only (tags wp / cpu / the eval config name run on CPU).
