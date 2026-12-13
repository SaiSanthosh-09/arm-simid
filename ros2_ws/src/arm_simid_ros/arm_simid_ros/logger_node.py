"""Logger node: writes /joint_states (+ latest /joint_cmd) to a raw CSV compatible with
`armsimid ingest-csv`. Header stamps (sim time) become the 'timestamp' column."""
import csv
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

from armsimid.data.schema import raw_columns


class LoggerNode(Node):
    def __init__(self):
        super().__init__("logger_node")
        self.declare_parameter("csv_path", "data/raw/ros2/ros2_run.csv")
        path = Path(self.get_parameter("csv_path").value)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(raw_columns(7))
        self.cmd_sp, self.cmd_tau = np.zeros(7), np.zeros(7)
        self.n = 0
        self.create_subscription(JointState, "/joint_cmd", self.on_cmd, 10)
        self.create_subscription(JointState, "/joint_states", self.on_state, 10)
        self.get_logger().info(f"logging to {path}")

    def on_cmd(self, msg: JointState) -> None:
        self.cmd_sp, self.cmd_tau = np.asarray(msg.position), np.asarray(msg.effort)

    def on_state(self, msg: JointState) -> None:
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.w.writerow([f"{t:.6f}", *msg.position, *msg.velocity, *self.cmd_tau, *self.cmd_sp])
        self.n += 1
        if self.n % 500 == 0:
            self.f.flush()

    def close(self) -> None:
        self.f.flush()
        self.f.close()


def main():
    rclpy.init()
    node = LoggerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
