# Does a small start difference carry through REAL segments?  Filed Dec 9 ~21:40 ET before any run.
Script `forward_share_truth_dec10.py` (CPU, nothing trained). Output `forward_share_truth_dec10_<env>.json`.
Data: validation level-2 segments (length 2) from the level-1 cache (Push-T: training split). Every boundary k is a segment start.
For each model (plain `l2o_fixed2`, residual `l2o_fact_fixed2_resid`, seeds 42/43/44), in that model's own latent space:
- Pairs (i, j), different episodes, j = nearest neighbour of i in latent action z, kept if ||z_i - z_j|| < 5th percentile of random-pair
  z distances AND ||s_i - s_j|| < 10th percentile of random-pair state distances.
- Real share: median over pairs of <e_i - e_j, s_i - s_j> / ||s_i - s_j||^2 (e = real end state); pooled slope sum<.,.>/sum||.||^2 also stored.
- The same in true position (xy; Push-T block xy; Cube block position) from the h5 labels.
- The model's share on the SAME pairs: <P(s_i, z_i) - P(s_j, z_j), s_i - s_j> / ||s_i - s_j||^2.
- Control: pairs matched on start only (random z).
Expectation: physics keeps a small start offset when the actions are the same (translation-like dynamics away from walls/contacts).
Real share in xy >= 0.7 in AntMaze and FourRoom; real latent share >= 0.5 in at least 3 of 4 envs, and closer to the residual model's
share on the same pairs than to the plain model's.
Verdict rule (latent, median over seeds): "plain forgets wrongly" SUPPORTED if real share >= 0.5 and |real - resid| < |real - plain| in >= 3 of 4 envs.
The objection ("it was supposed to forget") SUPPORTED if real share <= 0.3 and |real - plain| < |real - resid| in >= 3 of 4 envs. Otherwise MIXED.
