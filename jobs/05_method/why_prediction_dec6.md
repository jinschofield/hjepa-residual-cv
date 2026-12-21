# Why the residual differs: predictions before results (Dec 6, about 19:30)
Known: same network, same loss; on the data both predict equally well and small real changes persist equally (persist_k). The residual's imagined
states can leave the real states and add up along a plan; with a penalty that forbids it the residual stalls on far goals like plain (3 seeds, 2 envs).
Hypothesis C (the copy): in plain the network must reproduce the whole state through layers that the action modulates, so (a) an off-data action
distorts the copy, and (b) a state that is not a real state is not copied faithfully; it is pulled back. In the residual the state goes around the
network untouched, so neither can happen.
- C predicts part A: plain's gain_far and gain_near move away from their s=1 value as s grows, copy_err_far grows, and jump_state is large (the
  off-data jump depends on the state); residual's gain stays near its s=1 value and copy_err_far stays small.
- C predicts part B: plain keeps clearly less than 1 of a push along the line to a far state (keep1 < 0.8, keepK well below keep1); residual keeps
  about 1 after one step and after 8.
Falsifier: plain's keep1 and keepK are as high as the residual's (within 0.1), and its gain does not move with s. Then the copy is not the reason.

(Clock note added 19:30: the "about HH:MM" times in the headings of this file were my estimates and run up to four hours ahead of the real clock. The order of the entries is right; each prediction was written before its jobs were submitted. File and job submit times are the record.)
