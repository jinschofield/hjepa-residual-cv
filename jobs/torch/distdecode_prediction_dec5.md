# Prediction for diag_distdecode (written 2026-12-05, before any result)

Question (user): does the length loss make the model learn the distance that a move travels, so that ground-truth distance
can be decoded better from the length-loss model than from plain or from varied lengths without the loss?

Probes are fitted on training episodes and scored on held-out (validation) episodes; evaluation trips are not used.

Predicted:
1. From the action code alone, the real distance a segment travels (|dxy|) is decoded better with the length loss than without it
   (same varied-length data, no loss), on segments of length 1-3. Plain cannot encode lengths 1 or 3; on length-2 segments only,
   all models are about equal.
2. From a pair of states, the true distance between them (xy, and steps apart) is decoded about equally well in every model:
   the planner's distance curve is identical across models, so the states themselves should not differ.
3. The planner's own squared distance ranks far pairs (beyond about 3 segments) close to chance in every model, while a fitted
   probe on the same two states ranks them well. That would mean the distance information is in the states, but the planner's
   score does not use it.

Wrong if: the length-loss model's states decode far distances clearly better (then the loss also improves the states), or the
code probe shows no difference between length loss and no loss (then the codes do not carry move distance).
