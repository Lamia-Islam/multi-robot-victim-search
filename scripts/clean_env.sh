#!/usr/bin/env bash
# Run before every experiment trial. Stale FastRTPS shared-memory segments
# from a prior run's killed processes degrade DDS transport session-wide --
# confirmed empirically: RTF for the identical stack dropped from ~0.65 to
# ~0.18 purely from accumulated /dev/shm cruft over a long session, with no
# change to the node graph. A container-per-run isn't viable on this
# machine, so this is the mitigation.
set -euo pipefail

rm -f /dev/shm/fastrtps_* /dev/shm/sem.fastrtps_*
ros2 daemon stop
sleep 1
ros2 daemon start
