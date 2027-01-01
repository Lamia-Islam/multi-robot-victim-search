# Fast-simulator results

> **S1's advantage below is not confirmed in Gazebo.** The trials there, in which B2 found more
> victims, are not valid.
> See [GAZEBO_RESULTS.md](GAZEBO_RESULTS.md).

560 trials, 20 seeds per condition, 240 s, paired by seed. The `random` arena is a new map every
seed. Primary comparisons were fixed in `fastsim/campaign.py` before the run.
Reproduce with `python -m fastsim.campaign report`.

Victims found (of 10), difference in percentage points, 95% bootstrap interval:

| Comparison | random | debris | open |
|---|---|---|---|
| S1+prior vs B2 (primary) | +10.5 [3.0, 18.0] | +9.0 [3.5, 14.5] | +24.0 [19.5, 28.5] |
| S1+prior vs S1 (is the prior useful?) | -0.5 [-6.0, 4.5] | +1.0 [-3.5, 5.0] | +0.5 [0.0, 1.5] |
| M1 euclidean vs B2 | +1.0 [-3.5, 5.5] | +1.0 [-2.5, 4.0] | -1.0 [-4.5, 2.5] |
| M1 geodesic_los vs B2 | +3.0 [-0.5, 7.0] | +1.5 [-2.0, 5.0] | -1.0 [-4.5, 2.5] |

- **Search-aware allocation (S1) finds more victims in all three arenas.** It costs mapping speed
  (7 to 22 points less coverage at 60 s) and, in cluttered arenas, a later first victim
  (about 40 s against 30 s).
- **The victim prior shows no measurable benefit**, with or without S1.
- **`kernel_mode=geodesic` drove the same total distance as B2 in 58 of 60 paired runs**, so it
  acts as if the prior were off. `geodesic_los` corrects the kernel but shows no clear gain.
- **`latch_occupied:=false`** cuts phantom cells by more than half; effect on victims is unclear.
- With 5 or 10 victims, open or cluttered, M1 and B2 did not differ clearly.

## Limits

Perfect localisation and communication, 2D, simulated sensor.
B2 stops once the map is complete and S1 keeps moving. Part of S1's gain may be simply that, and a
"keep patrolling after mapping" baseline has not been run.
