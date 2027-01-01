# M1 against B2 in Gazebo, on working robots

**No measurable difference between M1 and B2 in either arena, and no reversal between arenas.**
50 trials, 10 paired seeds per condition, 240 s, 10 victims, hard suppression. The plan was fixed
in `scripts/run_m1_rerun.py` before these trials. Every trial was valid: no robot was ever more than
0.45 m from its true position. Data: `logs/gazebo_m1_vs_b2.csv`, `logs/gazebo_m1_vs_b2_timeline.csv`.

| Mean | Cluttered B2 | Cluttered M1 | Cluttered M1 geodesic | Open B2 | Open M1 |
|---|---|---|---|---|---|
| Coverage averaged over first 120 s (%), primary | 64.2 | 63.6 | 61.2 | 63.9 | 63.4 |
| Victims by 120 s (of 10) | 7.3 | 6.9 | 6.9 | 6.8 | 5.6 |
| Final coverage (%) | 98.4 | 98.5 | 98.5 | 99.2 | 99.2 |
| Final victims (of 10) | 7.4 | 7.1 | 7.0 | 6.8 | 5.6 |

| Paired difference, 95% bootstrap | Coverage over first 120 s | Victims by 120 s |
|---|---|---|
| M1 - B2, cluttered | -0.6 [-2.9, 1.7] | -0.4 [-0.8, 0.0] |
| M1 - B2, open | -0.5 [-2.9, 1.8] | -1.2 [-3.0, 0.5] |
| Reversal: open difference minus cluttered difference | +0.1 [-1.7, 1.9] | -0.8 [-2.8, 1.2] |
| Geodesic - euclidean M1, cluttered | -2.4 [-7.4, 1.1] | 0.0 [-0.4, 0.4] |
| Geodesic M1 - B2, cluttered | -3.0 [-7.8, 0.1] | -0.4 [-1.0, 0.2] |

- The geodesic average is pulled down by one trial (seed 6), where the coordinator found no reachable
  frontier for about 25 s at the start. Without it, geodesic - B2 is -0.7 [-2.0, 0.4] and
  geodesic - euclidean is -0.3 [-2.2, 1.6].
- This does not prove the policies are equal. For coverage, differences above about 3 points between
  M1 and B2 are unlikely in these arenas. Victim counts are noisier, so a loss or a small gain with
  M1 in the open arena is still possible.
- Both arenas are 12 x 12 m and are fully mapped in about two minutes, which leaves little room for
  any allocation policy to help. Larger arenas have not been tested.
- It is not a like-for-like repeat of the earlier campaigns: the robot model, driving, map clearing
  and physics step changed, and the open arena has the same 10 victims as the cluttered one.
- Two attempts were discarded, before comparing policies. In the first, robots pushed into walls and
  lost their position. In the second, one trial in seven never left the start area.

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
38% in the paper's campaign and over 99% in the fast simulator. The M1 against B2
comparison is at the top of this page.

Reproduce: `python3 scripts/run_s1_gazebo.py out.csv 1 2 3 4 5 -- latch_occupied:=false clear_traversed:=true`
