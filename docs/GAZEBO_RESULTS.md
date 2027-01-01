# S1 against B2 in Gazebo

> **Not valid: do not use these numbers.** In nearly every one of these trials at least one robot
> lost its position and drew a false map. `controller_node` drove robots into walls, where their
> wheels spun and odometry failed. `safe_drive:=true` fixes it: in three full trials no robot was
> ever more than 0.22 m from its true position. S1 has not been rerun since. The first M1 against B2
> rerun has the same fault (`logs/gazebo_m1_vs_b2_INVALID_lost_robots.csv`).

**S1 does not hold up. B2 found more victims.** Debris arena, 10 victims, 240 s, 5 paired seeds,
repaired robot, both policies with `latch_occupied:=false clear_traversed:=true`.
Data: `logs/gazebo_s1_vs_b2.csv`.

| Mean | B2 | S1 | S1 - B2, 95% bootstrap |
|---|---|---|---|
| Victims found (of 10) | 7.6 | 5.6 | -2.0 [-3.6, -0.8] |
| Floor mapped (%) | 97.8 | 83.3 | -14.5 [-24.3, -4.8] |
| Floor within 2 m and in view of a robot (%) | 97.3 | 83.9 | -13.4 [-23.6, -3.2] |
| First victim confirmed (s) | 41 | 64 | +23 [11, 38] |
| Distance driven (m) | 121 | 120 | -1 [-5, 2] |

Victims, S1 - B2 by seed: -2, -2, -1, -5, 0. Five seeds is few, and intervals from five values
are rough, but no seed favours S1.

Why the fast simulator disagreed: there, B2 finished its map, stopped and left floor unsearched. In
Gazebo no B2 run reported the map complete within 240 s; robots kept driving and covered 97% of the
floor anyway. S1 drove the same distance but covered less. So S1's gain in the fast simulator
probably came from B2 stopping early, not from choosing better places to go. This explanation has
not been tested separately.

The robot fixes also closed most of the gap between simulators: B2 now maps 98% in Gazebo, against
38% in the paper's campaign and over 99% in the fast simulator. The paper's M1 against B2 comparison
has not been rerun on the repaired robot.

Reproduce: `python3 scripts/run_s1_gazebo.py out.csv 1 2 3 4 5 -- latch_occupied:=false clear_traversed:=true`
