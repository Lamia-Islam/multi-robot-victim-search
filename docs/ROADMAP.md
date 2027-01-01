# From simulation to a robot that helps someone

Each stage ends in something you can show. Do not buy stage 3 parts before stage 1 is done.

## Stage 1: trust the algorithm (no money)

- Use `fastsim/` to compare policies, then confirm the winner in Gazebo with at least 20 seeds.
- Done: Gazebo mapped only about 38% because the robot model tipped over and miscounted its turns.
  Repaired, B2 maps 98%. A real robot needs the same checks: does it stay level, and does its
  odometry agree with a tape measure and a protractor?
- Rerun the paper's M1 against B2 comparison on the repaired robot.
- Done: M1 against B2 on working robots. No measurable difference, and no reversal between arenas.
  A policy needs a larger or harder arena to show a benefit; 12 x 12 m is mapped in two minutes.
- S1 is unproven: its loss to B2 in Gazebo came from trials in which robots got lost. Rerun it with
  `safe_drive:=true` before deciding.
- Add pose error to `fastsim`. Everything so far assumes perfect localisation.

## Stage 2: one real robot

What the code already assumes: differential drive, about 25 cm wide, 0.4 m/s, a 360-degree 2D
lidar with 8 m range, ROS 2 Humble.

| Part | Requirement | Why |
|---|---|---|
| Computer | Runs Ubuntu 22.04 / Humble, 4 GB RAM or more | one `slam_toolbox` instance plus the controller |
| Lidar | 360 degrees, 8 m or more, 5 Hz or more | matches the simulated sensor |
| Motors | with wheel encoders | SLAM needs odometry |
| IMU | any 6-axis | corrects heading when wheels slip |
| Motor controller | microcontroller with its own command timeout | the robot must stop if the computer dies |
| Emergency stop | physical button that cuts motor power | before it ever moves near a person |

Code that must change:

1. `victim_sensor_node` reads the true victim positions. Replace it with a node that publishes
   real detections on the same topic, `/rN/victim_detections` (`PoseArray`, world frame).
   Nothing downstream needs to change.
2. Deploy poses come from a file. On hardware, start on marked floor positions, or use a printed
   AprilTag at the entry point.
3. The motor base must publish `/rN/odom` and accept `/rN/cmd_vel`.

**Victim sensor.** Start with a thermal camera: it is the simplest honest detector. CO2 is slow and
drifts with airflow, so it does not behave like the 2 Hz, 2 m sensor in the paper. Whatever you
choose, measure detection rate against distance first and put that curve back into the simulator.

**Exit test:** the robot maps a furnished room on its own, ten times, without being touched.

## Stage 3: two robots, then three

Run the coordinator on a laptop. Then test what simulation skipped: Wi-Fi dropouts, a robot dying
mid-run, and maps that do not line up. **Exit test:** a warm dummy hidden in a cluttered hall is
found faster by two robots than by one.

## Stage 4: useful to someone

A small wheeled robot cannot cross real rubble, and saying otherwise would lose a rescuer's trust.
Realistic first uses are standing but unsafe buildings: checking rooms after a fire or an
earthquake before people go in. Talk to the Fire Service and Civil Defence **before** stage 3 and
ask what they would use. One letter from them is worth more in a funding application than
another simulation.

## Funding

Checked 31 December 2026. Confirm every figure on the official page before applying.

| Source | Amount | Fit |
|---|---|---|
| [ICT startup grant, idea stage](https://thefinancialexpress.com.bd/youth-and-entrepreneurship/how-to-get-a-government-grant-of-up-to-tk-50-million-for-your-startup) | Tk 1-3 lakh, no company needed | Stage 2. No open call found yet |
| Same policy, [prototype stage](https://www.dhakatribune.com/business/424607/up-to-tk50-lakh-grants-for-startups) | up to Tk 5 lakh for individuals | Stage 3, with a working robot to show |
| [IEEE Tech4Good](https://sight.ieee.org/2026/02/ieee-tech4good-now-accepting-project-proposals/) | US$2,500-10,000 | Good theme fit. The 2026 call went to SIGHT Groups and closed 15 March; 2027 not announced. Past calls required the lead applicant to be an IEEE professional member, so ask your supervisor or the IEEE Bangladesh Section |

What to put in an application: the working simulator, the published paper, an honest statement of
what did not work, a stage 2 budget with real local quotes, and a letter from someone who would use it.
