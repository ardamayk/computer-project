"""Test a velocity policy from fast/velocity.py in Gazebo.

Run from the project root while the UR5e simulation, MoveIt and add_ground.py are running:
    python evaluate_velocity.py --model fast/runs/v3_fine_s0.pt --targets 100 --out result.csv

The policy sends joint velocities every 0.05 s of simulation time. A target counts as reached
when the flange is within --tolerance and the measured speed of every joint is below 0.1 rad/s.
After each target, MoveIt checks every recorded joint state for collisions.
"""
import argparse
import csv
import sys

import numpy as np
import rclpy
import torch
import torch.nn as nn
from builtin_interfaces.msg import Duration
from controller_manager_msgs.srv import ListControllers, LoadController, ConfigureController, SwitchController
from moveit_msgs.srv import GetStateValidity
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

sys.path.insert(0, "fast")
from evaluate import call, sample_target, show_target  # noqa: E402
from sim import HOME  # noqa: E402
from velocity import DT, MAX_ACC, MAX_STEPS, MAX_VEL, OBS, STOPPED, mlp, observe, tip  # noqa: E402

JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
POSITION, VELOCITY = "joint_trajectory_controller", "forward_velocity_controller"


class Robot(Node):
    def __init__(self):
        super().__init__("velocity_eval")
        self.q = self.stamp = None
        self.create_subscription(JointState, "/joint_states", self.on_state, 10)
        self.velocity = self.create_publisher(Float64MultiArray, f"/{VELOCITY}/commands", 10)
        self.trajectory = self.create_publisher(JointTrajectory, f"/{POSITION}/joint_trajectory", 10)
        self.validity = self.create_client(GetStateValidity, "/check_state_validity")
        manager = "/controller_manager/"
        self.lister = self.create_client(ListControllers, manager + "list_controllers")
        self.loader = self.create_client(LoadController, manager + "load_controller")
        self.configurer = self.create_client(ConfigureController, manager + "configure_controller")
        self.switcher = self.create_client(SwitchController, manager + "switch_controller")
        for client in (self.validity, self.lister, self.loader, self.configurer, self.switcher):
            if not client.wait_for_service(20):
                raise RuntimeError(f"{client.srv_name} is not available")
        while self.q is None:
            rclpy.spin_once(self, timeout_sec=0.1)
        if VELOCITY not in [c.name for c in call(self, self.lister, ListControllers.Request()).controller]:
            assert call(self, self.loader, LoadController.Request(name=VELOCITY)).ok
            assert call(self, self.configurer, ConfigureController.Request(name=VELOCITY)).ok

    def on_state(self, msg):
        self.q = np.array([msg.position[msg.name.index(j)] for j in JOINTS])
        self.stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def use(self, controller):
        other = POSITION if controller == VELOCITY else VELOCITY
        active = [c.name for c in call(self, self.lister, ListControllers.Request()).controller if c.state == "active"]
        if controller in active:
            return
        request = SwitchController.Request(activate_controllers=[controller], strictness=2)
        request.deactivate_controllers = [other] if other in active else []
        if not call(self, self.switcher, request).ok:
            raise RuntimeError(f"could not activate {controller}")

    def wait_until(self, stamp):
        while self.stamp < stamp - 1e-6:
            rclpy.spin_once(self, timeout_sec=0.1)

    def go_home(self):
        self.use(POSITION)
        point = JointTrajectoryPoint(positions=HOME, velocities=[0.0] * 6, time_from_start=Duration(sec=2))
        self.trajectory.publish(JointTrajectory(joint_names=JOINTS, points=[point]))
        end = self.stamp + 10
        # Right after the controller change the arm jumps to its old command for one update,
        # which looks like an arrival. Wait for the whole movement before checking.
        self.wait_until(self.stamp + 2.2)
        while np.abs(self.q - HOME).max() > 0.01:
            rclpy.spin_once(self, timeout_sec=0.1)
            if self.stamp > end:
                raise RuntimeError("the arm did not return home")
        self.wait_until(self.stamp + 0.3)
        self.use(VELOCITY)
        if np.abs(self.q - HOME).max() > 0.02:
            raise RuntimeError("the arm left home before the test started")

    def send(self, velocity):
        self.velocity.publish(Float64MultiArray(data=[float(v) for v in velocity]))

    def collides(self, q):
        request = GetStateValidity.Request(group_name="ur_manipulator")
        request.robot_state.joint_state.name = JOINTS
        request.robot_state.joint_state.position = [float(v) for v in q]
        return not call(self, self.validity, request).valid


def run(robot, actor, target, tolerance, max_acc):
    goal = torch.tensor(target, dtype=torch.float32).view(1, 3)
    command = np.zeros(6)
    start = last_stamp = robot.stamp
    last_q, path = robot.q, [robot.q]
    top_speed = top_change = 0.0
    speed, outcome, closest = np.zeros(6), "max_steps", np.inf
    for i in range(1, MAX_STEPS + 1):
        with torch.no_grad():
            q = torch.tensor(robot.q, dtype=torch.float32).view(1, 6)
            action = actor(observe(q, torch.tensor(command, dtype=torch.float32).view(1, 6), goal))[0].numpy()
        command = np.clip(command + action * max_acc * DT, -MAX_VEL, MAX_VEL)
        robot.send(command)
        robot.wait_until(start + i * DT)
        measured = (robot.q - last_q) / max(robot.stamp - last_stamp, 1e-6)
        top_speed, top_change = max(top_speed, np.abs(measured).max()), max(top_change, np.abs(measured - speed).max())
        speed, last_q, last_stamp = measured, robot.q, robot.stamp
        path.append(robot.q)
        distance = (tip(torch.tensor(robot.q, dtype=torch.float32).view(1, 6)) - goal).norm().item()
        closest = min(closest, distance)
        if distance < tolerance and np.abs(speed).max() < STOPPED:
            outcome = "reached"
            break
    seconds = robot.stamp - start
    robot.send(np.zeros(6))
    robot.wait_until(robot.stamp + 0.5)
    settled = (tip(torch.tensor(robot.q, dtype=torch.float32).view(1, 6)) - goal).norm().item()
    if any(robot.collides(q) for q in path + [robot.q]):
        outcome = "collision"
    return outcome, seconds, closest, settled, top_speed, top_change / DT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--targets", type=int, default=100)
    ap.add_argument("--tolerance", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show-target", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    actor = mlp(OBS, 6, nn.Tanh())
    saved = torch.load(args.model, map_location="cpu")
    actor.load_state_dict(saved["actor"])
    max_acc = saved.get("max_acc", MAX_ACC)
    rclpy.init()
    robot = Robot()
    rng = np.random.default_rng(args.seed)
    results = []
    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["target", "x", "y", "z", "outcome", "seconds", "closest", "settled", "top_speed", "top_acceleration"])
        for i in range(args.targets):
            target = sample_target(rng, 0.1, 0.8)
            rng.normal(0, 1, 3), rng.uniform()  # evaluate.py also draws an orientation; keep the same targets
            robot.go_home()
            if args.show_target:
                show_target(robot, target)
            row = run(robot, actor, target, args.tolerance, max_acc)
            results.append(row)
            writer.writerow([i, *np.round(target, 4), row[0], *(round(float(v), 4) for v in row[1:])])
            f.flush()
            print(f"RESULT {i + 1}/{args.targets} {row[0]}", *(f"{v:.3f}" for v in row[1:]), flush=True)
    outcomes = [r[0] for r in results]
    reached = [r for r in results if r[0] == "reached"]
    print("SUMMARY", {o: outcomes.count(o) for o in sorted(set(outcomes))},
          f"mean seconds={np.mean([r[1] for r in reached]) if reached else float('nan'):.2f}", flush=True)
    robot.go_home()
    robot.use(POSITION)
    robot.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
