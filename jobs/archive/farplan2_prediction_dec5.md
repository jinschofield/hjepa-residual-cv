# Prediction for diag_farplan2 (written 2026-12-05, before any full result was read)

Hypothesis (navigation): the planner's cost, the state-space distance to the goal, is nearly flat except within about one
segment of the goal (along the expert trip, 71% of the distance is still left one segment before the goal in AntMaze, 65% in FourRoom).
So the gradient steps rarely pull a far plan in. A plan lands mainly when one of the starting plans already ends near the goal.
The length loss helps because its starting plans move farther (the queue holds codes of lengths 1 to 3, and the head makes the
length readable from the code), so more starting plans end near the goal.

Predicted, if the hypothesis holds:
1. arrive is close to init_any in every model; gain_only is small (under 0.15).
2. arrive rises with the number of starting plans S in every model.
3. At the same S, the length-loss models have higher init_net / init_step and higher init_any than plain and than the no-head control.
4. box2 (length-2 codes only) lowers init_net and arrive of the length-loss models toward plain.
5. The no-head control behaves like plain.

The hypothesis is wrong if gain_only is large (the gradient steps do the landing), or if init_any is equal across models while
arrive differs.
