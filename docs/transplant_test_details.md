# The Transplant Test: Definitions and Filed Rule

This file extends Appendix E (The Transplant Test) of the extended report (`report/report_full.pdf`, source `report/appendix_full.tex`).
It holds the definitions of $D$ and of the far pairs and the conditions of the filed rule, which I moved out of that appendix on 22 Dec to shorten the report.

## Definitions and Rule

I take pairs $(A, B)$ of real length-2 segments from different validation episodes.
I apply $A$'s latent action $u_A$ to $B$'s start state, such that $p = \mathrm{step}(s_B, u_A)$.
I compare $p$ with the following two answers, both divided by the median real move $m$.

- The destination answer is $d_{\mathrm{dest}} = \lVert p - s_A^{\mathrm{end}} \rVert / m$.
- The move answer is $d_{\mathrm{move}} = \lVert p - (s_B + s_A^{\mathrm{end}} - s_A) \rVert / m$.

Per pair, I define $D = d_{\mathrm{move}} / (d_{\mathrm{dest}} + d_{\mathrm{move}})$, and I report the median over pairs.
$D$ above 0.5 means that the prediction lies nearer $A$'s destination.
$D$ below 0.5 means that it lies nearer $A$'s move repeated from $B$.
Far pairs are the half of the pairs with the largest $\lVert s_A - s_B \rVert$.
The rule counts FourRoom, AntMaze, Push-T and Cube.

- The hypothesis passes if, in at least 3 of 4 environments, plain's far-pair $D$ is above 0.5 and at least 0.2 above residual's.
- It fails if plain's far-pair $D$ is at or below residual's in 2 or more environments.
- Otherwise, the test is inconclusive.
