#!/usr/bin/env bash
# Build the ROS2 package and run the 3-node pipeline once.
#   ROS_DISTRO=humble ./scripts/run_ros2_demo.sh [label] [rt_priority] [cpu]
set -eo pipefail
cd "$(dirname "$0")/.."
ROS_DISTRO="${ROS_DISTRO:-jazzy}"
LABEL="${1:-ros2_normal}"; RT="${2:-0}"; CPU="${3:--1}"
source "/opt/ros/${ROS_DISTRO}/setup.bash"
python3 -m armsimid.cli export-traj --kind multisine --duration 20 --seed 3 --out data/traj/ros_multisine.npz
( cd ros2_ws && colcon build --packages-select arm_simid_ros --symlink-install )
source ros2_ws/install/setup.bash
export PYTHONPATH=$PWD/src:$VIRTUAL_ENV/lib/python3.12/site-packages:$PYTHONPATH
ros2 launch arm_simid_ros pipeline.launch.py \
  trajectory_npz:="$PWD/data/traj/ros_multisine.npz" label:="$LABEL" rt_priority:="$RT" cpu:="$CPU" \
  jitter_csv:="$PWD/results/jitter/${LABEL}.csv" log_csv:="$PWD/data/raw/ros2/${LABEL}.csv"
# Validate + convert what the logger wrote with the same pipeline used for the main data:
python3 -m armsimid.cli ingest-csv "data/raw/ros2/${LABEL}.csv"
