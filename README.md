# Multi-Robot Victim Search

Three robots explore a collapsed-building scene in simulation and look for earthquake victims. They share one map and split up the unexplored areas between them. A victim prior steers them towards places where victims are likely to be.

This is the code behind the paper **"Victim-Prior Frontier Allocation for Multi-Robot Search: Environment-Dependent Effects and a Geodesic Correction"**, accepted at IEEE ICCIT 2026.

![System architecture](paper/fig1_architecture.png)

## What it does

- **Mapping.** Each robot builds its own map with `slam_toolbox`, and `map_merge_node` combines the three maps into one.
- **Finding unexplored areas.** `frontier.py` and `frontier_detector_node` find frontiers, the edges between known and unknown space.
- **Assigning robots.** `coordinator_node` scores every robot and frontier pair and assigns robots with the Hungarian method. It replans every 2 s of sim time.

  ```
  U(r,f) = a*InfoGain(f) - b*PathCost(r,f) + c*VictimPrior(f) - d*Redundancy(f)
  ```

  Path costs come from a wavefront BFS over the inflated map (`planner.py`).
- **Driving.** `controller_node` follows each path with pure pursuit. `cmd_vel_watchdog` stops a robot whose commands go stale.
- **Finding victims.** `victim_sensor_node` simulates detections with line-of-sight checks against the true map. `victim_prior_node` keeps a Gaussian belief field over where victims are likely to be.

## Main finding

The victim prior helps in open space and hurts in cluttered rubble. With straight-line (Euclidean) distance, the prior spreads belief through walls and pulls robots towards places they cannot reach. Measuring the prior with geodesic distance along walkable paths (`kernel_mode:=geodesic`) recovers part of that loss.

![Results across the three conditions](paper/fig2_three_conditions.png)

## Requirements

- Ubuntu 22.04 (tested on WSL2)
- ROS 2 Humble
- Gazebo Fortress with `ros_gz`
- `slam_toolbox`
- Python packages: `numpy`, `scipy`, `pyyaml`, `matplotlib`

## Build

```bash
mkdir -p ~/usar_ws && cd ~/usar_ws
git clone https://github.com/Lamia-Islam/multi-robot-victim-search.git .
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
```

## Run

The whole stack starts from one launch file: three robots, SLAM, map merging, controllers, coordinator and victim nodes.

```bash
ros2 launch usar_sim exploration.launch.py mode:=M1 kernel_mode:=geodesic seed:=1
```

| `mode` | Strategy |
|---|---|
| `M1` | Full utility, including the victim prior |
| `B1` | Nearest frontier |
| `B2` | Information gain only, no victim prior |
| `B3` | Random frontier |
| `S1` | `M1` plus visits to floor that is mapped but not yet searched for victims |

`safe_drive:=true` keeps robots off walls; use it for any new experiment. `kernel_mode` can be `euclidean` (the default), `geodesic` (as in the paper) or `geodesic_los` (corrected). `latch_occupied:=false` lets phantom obstacles clear. `clear_traversed:=true` frees floor a robot has driven over. `S1` is experimental and found fewer victims than `B2` in [Gazebo](docs/GAZEBO_RESULTS.md).

To run one timed trial and add its metrics to a CSV file:

```bash
./scripts/clean_env.sh
python3 scripts/run_trial.py M1 240 logs/my_runs.csv
```

## Fast simulator (no ROS or Gazebo needed)

Runs the same node code headless, many times faster than real time.

```bash
pip install numpy scipy pyyaml numba pytest
python -m pytest tests -q
python -m fastsim.campaign run --seeds 20
```

See [results](docs/FASTSIM_RESULTS.md) and the [hardware roadmap](docs/ROADMAP.md).

## Repository layout

```
src/usar_nodes/   ROS 2 nodes: mapping, frontiers, coordination, control, victims
src/usar_sim/     Gazebo world, robot model, launch files and configs
fastsim/          Fast simulator and policy comparison
scripts/          Trial runner, experiment campaigns and analysis
logs/             Results of the experiment campaigns (CSV)
paper/            Figure and table scripts, and the figures used in the paper
```

The paper's three conditions map to these result files:

- **Open arena:** `logs/taskE_campaign.csv`
- **Cluttered, Euclidean prior:** `logs/taskH_campaign.csv`
- **Cluttered, geodesic prior:** `logs/taskI_campaign.csv`

## Author

Lamia Islam, Department of ICE, Pabna University of Science and Technology. Supervised by Dr. Md. Anwar Hossain.
