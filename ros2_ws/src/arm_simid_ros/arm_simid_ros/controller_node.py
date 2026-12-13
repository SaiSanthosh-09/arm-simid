"""Fixed-rate joint controller node with period-jitter recording.

Runs the same PD + gravity controller as the library. Every tick it timestamps itself with
time.monotonic_ns(); on exit it writes period/lateness to CSV (same format as `armsimid jitter-run`)
so ROS2 and non-ROS runs can be compared with `armsimid jitter-plot`.
Optional: SCHED_FIFO priority and CPU pinning (parameters rt_priority, cpu).
"""
import gc
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.task import Future
from sensor_msgs.msg import JointState

from armsimid.bench.jitter import StallWatch, setup_rt, save
from armsimid.config import load_robot_cfg
from armsimid.sim import Controller, Sim


class ControllerNode(Node):
    def __init__(self):
        super().__init__("controller_node")
        self.declare_parameter("rate_hz", 500.0)
        self.declare_parameter("trajectory_npz", "")   # npz with array 'setpoints' (T, 7) at rate_hz
        self.declare_parameter("duration_s", 30.0)     # used when no trajectory is given
        self.declare_parameter("jitter_csv", "results/jitter/ros2_run.csv")
        self.declare_parameter("label", "ros2_run")
        self.declare_parameter("rt_priority", 0)
        self.declare_parameter("cpu", -1)

        cfg = load_robot_cfg()
        self.ctrl = Controller(cfg)
        self.rate = float(self.get_parameter("rate_hz").value)
        self.period_ns = int(1e9 / self.rate)
        npz = self.get_parameter("trajectory_npz").value
        home = Sim(cfg).home
        if npz:
            self.setpoints = np.load(npz)["setpoints"]
        else:
            self.setpoints = np.tile(home, (int(float(self.get_parameter("duration_s").value) * self.rate), 1))
        self.n_ticks = len(self.setpoints) + int(0.5 * self.rate)  # half a second of settling
        self.rt_info = setup_rt(int(self.get_parameter("rt_priority").value), None if int(self.get_parameter("cpu").value) < 0 else int(self.get_parameter("cpu").value))

        self.q = self.dq = None
        self.stamp = None
        self.k = 0
        self.t_ns: list[int] = []
        self.done = Future()
        self.watch = StallWatch('controller', log=self.get_logger().warning)
        if os.environ.get('ARMSIMID_DISABLE_GC') == '1':
            gc.disable()
            self.get_logger().info('garbage collector DISABLED for this run')
        self.pub = self.create_publisher(JointState, "/joint_cmd", 10)
        self.create_subscription(JointState, "/joint_states", self.on_state, 10)
        self.create_timer(1.0 / self.rate, self.tick)
        self.get_logger().info(f"controller_node up: {len(self.setpoints)} setpoints @ {self.rate:.0f} Hz, rt={self.rt_info}")

    def on_state(self, msg: JointState) -> None:
        self.q, self.dq, self.stamp = np.asarray(msg.position), np.asarray(msg.velocity), msg.header.stamp

    def tick(self) -> None:
        self.watch.tick()
        now = time.monotonic_ns()
        if self.q is None or self.done.done():
            return
        self.t_ns.append(now)
        sp = self.setpoints[min(self.k, len(self.setpoints) - 1)]
        tau = self.ctrl.compute(self.q, self.dq, sp)
        msg = JointState()
        msg.header.stamp = self.stamp
        msg.position, msg.effort = sp.tolist(), tau.tolist()
        self.pub.publish(msg)
        self.k += 1
        if self.k >= self.n_ticks:
            self.finish()

    def finish(self) -> None:
        t = np.asarray(self.t_ns, dtype=np.int64)
        period = np.diff(t)
        lateness = (t - t[0] - np.arange(len(t)) * self.period_ns)[1:]
        df = pd.DataFrame({"period_ns": period, "lateness_ns": lateness})
        out = Path(self.get_parameter("jitter_csv").value)
        save(df, out, {"label": self.get_parameter("label").value, "rate_hz": self.rate, "source": "ros2",
                       "rt_priority": self.rt_info["sched_fifo"], "cpu": self.rt_info["cpu"]})
        self.get_logger().info(f"wrote jitter log {out} ({len(period)} periods)")
        self.done.set_result(True)


def main():
    rclpy.init()
    node = ControllerNode()
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    try:
        ex.spin_until_future_complete(node.done)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
