"""Plant node: wraps the MuJoCo sim (with latency + noise), publishes /joint_states.

/joint_cmd (sensor_msgs/JointState): effort = commanded torque, position = setpoint
/joint_states (sensor_msgs/JointState): position/velocity = *measured* (noisy), effort = applied torque
Header stamps are SIM time (step * dt) so logs are uniformly sampled regardless of wall-clock jitter.
"""
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

from armsimid.bench.jitter import StallWatch
from armsimid.config import load_robot_cfg
from armsimid.real_robot import load_truth
from armsimid.sim import Sim, nominal_params

JOINT_NAMES = [f"joint{i}" for i in range(1, 8)]


class SimNode(Node):
    def __init__(self):
        super().__init__("sim_node")
        self.declare_parameter("use_real", True)  # True: hidden perturbed plant; False: nominal model
        self.declare_parameter("rate_hz", 500.0)
        self.declare_parameter("seed", 0)
        cfg = load_robot_cfg()
        use_real = self.get_parameter("use_real").value
        rate = float(self.get_parameter("rate_hz").value)
        self.sim = Sim(cfg, load_truth() if use_real else nominal_params(cfg))
        self.sim.reset(int(self.get_parameter("seed").value))
        self.watch = StallWatch('sim', log=self.get_logger().warning)
        self.tau = np.zeros(7)
        self.last_applied = np.zeros(7)
        self.pub = self.create_publisher(JointState, "/joint_states", 10)
        self.create_subscription(JointState, "/joint_cmd", self.on_cmd, 10)
        self.create_timer(1.0 / rate, self.tick)
        self.get_logger().info(f"sim_node up: use_real={use_real}, {rate:.0f} Hz, latency={self.sim.params.latency_steps} steps")

    def on_cmd(self, msg: JointState) -> None:
        if len(msg.effort) == 7:
            self.tau = np.asarray(msg.effort, dtype=float)

    def tick(self) -> None:
        self.watch.tick()
        q, dq = self.sim.sense()
        t = self.sim.time
        msg = JointState()
        msg.header.stamp.sec = int(t)
        msg.header.stamp.nanosec = int(round((t - int(t)) * 1e9))
        msg.name = JOINT_NAMES
        msg.position, msg.velocity, msg.effort = q.tolist(), dq.tolist(), self.last_applied.tolist()
        self.pub.publish(msg)
        self.last_applied = self.sim.plant_step(self.tau)


def main():
    rclpy.init()
    node = SimNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
