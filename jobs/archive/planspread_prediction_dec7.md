# Plan-spread test: prediction (written 00:59 EST, 07 Dec 2026, before any plan-spread job was submitted)

Claim under test (slide 14 title): "The length loss induces bigger moves that make better plans detectable",
read as: the candidate plans of a length-loss model differ more from each other (best against worst) than those of a plain model
or of a model trained on the same lengths without the loss.

Script: h_jepa/diag_planspread.py.  Search of diag_lenmech.py part B (50 tasks, 32 candidates, length input held at 2).
Arms: plain x3, no length loss x3 (AntMaze) / x2 (FourRoom has no seed-42 control), length loss x3.
All numbers are medians over the 50 tasks per seed; the table gives seed means with ranges.

## Numbers seen before this prediction
- grad_rel: plain 0.11 / 0.17, length loss 0.20 / 0.25 (AntMaze / FourRoom).
- drop1: plain 0.02 / 0.00, length loss 0.06 / 0.03.
- start_left (best candidate at the start): plain 0.94 / 0.92, length loss 0.92 / 0.90.
- From my own earlier jobs: imagined move of a start candidate (mean + noise), plain 0.73 / 0.89, length loss 0.94 / 1.09,
  no length loss 0.79 / 0.79; at the queue mean 0.62 / 0.18, 0.92 / 0.72, 0.75 / 0.16.
- No per-candidate score or end-point spread has been seen for any arm.

## Predictions, with pass / fail numbers
Ratio = seed mean of the length-loss arms / seed mean of the comparison arms.
PASS = ratio >= 1.15 and the lowest length-loss seed is above the highest comparison seed.
MARGINAL = ratio >= 1.15 with overlapping seed ranges.  FAIL = ratio < 1.15.

- P1 start (primary: worst minus best of the share left; secondary: standard deviation, (median - best) / median):
  I expect PASS against plain in AntMaze, and at least MARGINAL in FourRoom.  Against the no-length-loss control I expect PASS in both.
- P2 start (mean pairwise distance of the candidates' end states, in real moves): I expect PASS against plain and control in AntMaze
  (start moves 0.94 against 0.73 and 0.79), and ratio >= 1.15 in FourRoom (1.09 against 0.89 and 0.79).
- P1 and P2 at the stop: I have no firm expectation.  Weak guess: the spread is still larger with the length loss in AntMaze (ratio >= 1.15),
  and not clearly in FourRoom.  The claim "holds at the stop" needs PASS on P1 worst minus best against BOTH comparison arms.
- P3: with the length loss, candidates with bigger imagined moves have a smaller share left: median rank correlation <= -0.2 at the start
  in both environments.  FAIL if > -0.1.
- Cap (length-loss arms, moves capped at one real move through the search penalty): the start is identical by construction
  (the cap acts only through the search), so the cap tests the STOP only.  If bigger moves cause the spread, the capped run has
  stop pair distance and stop worst-minus-best <= 0.85 of the uncapped.  FAIL if >= 0.95.

## Verdict rule for the slide sentence
"Better plans are more detectable with the length loss" holds at the start (or at the stop) in an environment only if P1 worst minus best
is PASS against plain AND at least MARGINAL against the no-length-loss control there.  If it passes against plain but not against the
control, the difference comes from training on varied lengths, not from the loss, and the title is not supported as written.

## Results (appended 03:33 EST, 7 Dec 2026; all 17 arms complete; full table in planspread_table_out.txt)
Seed mean (range); order plain | no length loss | length loss.
P1 worst minus best of the share left
- AntMaze start 0.200 (0.160-0.227) | 0.227 (0.220-0.235) | 0.252 (0.231-0.269): ratio 1.26 against plain, PASS (lowest length-loss seed above plain's highest by 0.004);
  ratio 1.11 against the control, FAIL.  Stop 0.131 (0.091-0.185) | 0.102 (0.093-0.115) | 0.634 (0.188-0.857): PASS against both (by 0.003 against plain's top seed).
- FourRoom start 0.196 (0.192-0.199) | 0.201 (0.198-0.204) | 0.239 (0.210-0.271): ratios 1.22, 1.19, PASS both.  Stop 0.171 (0.164-0.180) | 0.178 (0.144-0.211) | 0.282 (0.246-0.333): PASS both.
- The worst candidate is the same across arms; the best candidate is better with the loss.
P2 end-point spread (real moves)
- AntMaze start 1.44 (1.19-1.61) | 1.63 (1.47-1.71) | 2.12 (1.91-2.31): PASS both.  Stop 0.71 | 0.70 | 1.46 (1.36-1.55): PASS both.
- FourRoom start 2.03 | 2.04 | 2.11 (2.02-2.25): ratio 1.04, FAIL (my prediction of >= 1.15 was wrong).  Stop 1.56 | 1.49 | 1.63: FAIL.
P3 rank correlation (move size, share left) at the start: AntMaze -0.11 | -0.07 | -0.23 (-0.33 to -0.12); FourRoom -0.17 | -0.14 | -0.25 (-0.28 to -0.21).
  Passes the -0.2 bar on the seed mean in both; one AntMaze seed (-0.12) does not.
Cap at one real move (length loss, stop): worst minus best AntMaze 0.634 -> 0.278 (0.44, PASS); FourRoom 0.282 -> 0.242 (0.86, between the bars).
  End-point spread unchanged in both (1.00): that part of the prediction FAILED.  Best plan arrives: AntMaze 0.66 -> 0.27, FourRoom 0.32 -> 0.06.
Verdict by the filed rule: AntMaze - holds at the stop, not at the start (fails against the no-length-loss control).  FourRoom - holds at the start and the stop
on the scores; the candidates' end points are not farther apart there.
How it ran: steps inside two running allocations of the same user (srun --overlap, 4 threads, nice 10) plus normal jobs; identical deterministic script either way.
