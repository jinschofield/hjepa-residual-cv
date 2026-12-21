# Prediction for the length-2-codes test (written 2026-12-06, before any result)

Test: the three FourRoom length-loss models plan with a stored action queue of LENGTH-2 codes only (QUEUE_OVERRIDE), so the
planner cannot start from or reach the long-move codes. Same tasks, planner seed 42, CPU evaluation; baseline = the same models'
normal CPU runs (results/<arm>_fd2/wp/p42).

If the length loss's success gain runs through "long codes let plans reach the goal under a flat score":
- the first plan's share of the way left rises from about 0.23 toward plain's 0.54;
- success falls from about 91% toward plain's 66%.
Offline, the same restriction cut landing from 0.82-0.98 to 0.48-0.70, so a partial drop is the most likely outcome.

Against the explanation: success stays near 91% while landing falls (then the gain does not need the long codes).
