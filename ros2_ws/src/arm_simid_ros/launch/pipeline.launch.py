"""sim_node + controller_node + logger_node (+ optional rosbag2). Exits when the controller finishes.

Example:
  ros2 launch arm_simid_ros pipeline.launch.py trajectory_npz:=$PWD/data/traj/ros_multisine.npz \
      label:=rt_stress rt_priority:=80 cpu:=2 jitter_csv:=$PWD/results/jitter/ros2_rt_stress.csv
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, ExecuteProcess, RegisterEventHandler
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration as LC
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue as PV


def generate_launch_description():
    args = {
        "trajectory_npz": "", "duration_s": "20.0", "label": "ros2_run",
        "jitter_csv": "results/jitter/ros2_run.csv", "log_csv": "data/raw/ros2/ros2_run.csv",
        "rt_priority": "0", "cpu": "-1", "use_real": "true", "record_bag": "false", "bag_dir": "data/bags/ros2_run",
    }
    decl = [DeclareLaunchArgument(k, default_value=v) for k, v in args.items()]

    sim = Node(package="arm_simid_ros", executable="sim_node", name="sim_node", output="screen",
               parameters=[{"use_real": PV(LC("use_real"), value_type=bool)}])
    ctrl = Node(package="arm_simid_ros", executable="controller_node", name="controller_node", output="screen",
                parameters=[{
                    "trajectory_npz": PV(LC("trajectory_npz"), value_type=str),
                    "duration_s": PV(LC("duration_s"), value_type=float),
                    "jitter_csv": PV(LC("jitter_csv"), value_type=str), "label": PV(LC("label"), value_type=str),
                    "rt_priority": PV(LC("rt_priority"), value_type=int),
                    "cpu": PV(LC("cpu"), value_type=int),
                }])
    logger = Node(package="arm_simid_ros", executable="logger_node", name="logger_node", output="screen",
                  parameters=[{"csv_path": PV(LC("log_csv"), value_type=str)}])
    bag = ExecuteProcess(cmd=["ros2", "bag", "record", "-o", LC("bag_dir"), "/joint_states", "/joint_cmd"],
                         condition=IfCondition(LC("record_bag")), output="screen")
    stop_when_done = RegisterEventHandler(OnProcessExit(target_action=ctrl, on_exit=[EmitEvent(event=Shutdown())]))
    return LaunchDescription(decl + [bag, sim, logger, ctrl, stop_when_done])
