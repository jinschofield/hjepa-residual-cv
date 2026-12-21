# Is the planner's distance proportional outside navigation? Prediction before results (Dec 6, about 22:20)
Measure: squared level-2 distance between two real states k segments apart on one trajectory, over the same for random pairs (1 = random).
Known (position-based curve): AntMaze and FourRoom are flat at about 1 beyond 2 to 3 segments.
The user's hypothesis: in manipulation (Push-T, Cube, Scene) the distance stays proportional, so the length loss is not needed there.
Prediction if it holds: at k = 3 the value is below 0.7 in Push-T, Cube and Scene and still rising to k = 8, with rank correlation for k >= 3 above 0.3;
AntMaze and FourRoom are above 0.85 at k = 3 with rank correlation below 0.15.
What would contradict it: a manipulation environment as flat as navigation. Known tension: the length loss gives Cube +7.
Caveat: time apart on a trajectory is not the same as real distance; in navigation the two can differ (a wandering route).

(Clock note added 19:30: the "about HH:MM" times in the headings of this file were my estimates and run up to four hours ahead of the real clock. The order of the entries is right; each prediction was written before its jobs were submitted. File and job submit times are the record.)
