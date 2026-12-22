"""Evaluate a saved TD3 checkpoint in simulation, without exploration noise.

Run from the project root while the UR5e simulation and MoveIt are running:
    python evaluate.py --model auto_ep4000_20250620_090946 --targets 100
    python evaluate.py --model fast/runs/4_reward_s0.pt --targets 100

Each target ends with one of these outcomes:
    reached    end effector came within --tolerance metres of the target
    collision  MoveIt reported an invalid state
    timeout    a single motion did not finish within the limit in env.step
    max_steps  the step limit ran out
    invalid    the simulation returned no joint data
The closest distance is saved too, so stricter tolerances can be read from the CSV.
"""
import argparse
import csv
import time

import numpy as np
import rclpy
import torch

from env import RobotEnv
from model_utils import Actor
from sensor_msgs.msg import JointState


def sample_target(rng, z_min, z_max, max_reach=0.8, min_radius=0.2):
    """Same sampling method as sample_target_ur5e in train.py, with a fixed seed."""
    z = rng.uniform(z_min, z_max)
    x_limit = np.sqrt(max_reach**2 - z**2)
    x = rng.uniform(-x_limit, x_limit)
    y_limit = np.sqrt(x_limit**2 - x**2)
    y = rng.uniform(-y_limit, y_limit)
    if np.hypot(x, y) < min_radius:  # inside the robot's own base column
        return sample_target(rng, z_min, z_max, max_reach, min_radius)
    return np.array([x, y, z])


def sample_quaternion(rng):
    """Same method as sample_random_quaternion in train.py."""
    axis = rng.normal(0, 1, 3)
    axis /= np.linalg.norm(axis)
    angle = rng.uniform(0, 2 * np.pi)
    return [*(axis * np.sin(angle / 2)), np.cos(angle / 2)]


def features(state, inputs):
    """Convert the 20 values from env.get_observation to the input of the policy."""
    state = torch.FloatTensor(np.array(state)).reshape(1, -1)
    if inputs == 20:
        return state
    q, tip, target = state[:, :6], state[:, 6:9], state[:, 13:16]
    return torch.cat([torch.sin(q), torch.cos(q), tip, target, 5 * (target - tip)], -1)


def load_actor(model):
    if model == "untrained":
        return Actor(20, 6, 0.2)
    if model.endswith(".pt"):
        weights = {f"layer.{k}": v for k, v in torch.load(model, map_location="cpu").items()}
    else:
        weights = torch.load(f"checkpoints/{model}/model.pth", weights_only=False, map_location="cpu")["actor_state_dict"]
    actor = Actor(weights["layer.0.weight"].shape[1], 6, 0.2)
    actor.load_state_dict(weights)
    return actor


def distance(env):
    position, _ = env.get_end_effector_position()
    return float("inf") if position is None else float(np.linalg.norm(position - env.target_position))


MARKER = """<sdf version="1.6"><model name="target"><static>true</static><link name="link">
<visual name="core"><geometry><sphere><radius>0.02</radius></sphere></geometry>
<material><ambient>1 0 0 1</ambient><diffuse>1 0 0 1</diffuse><emissive>0.8 0 0 1</emissive></material></visual>
<visual name="halo"><transparency>0.7</transparency><geometry><sphere><radius>0.05</radius></sphere></geometry>
<material><ambient>1 0.6 0 1</ambient><diffuse>1 0.6 0 1</diffuse></material></visual>
</link></model></sdf>"""


def call(env, client, request):
    future = client.call_async(request)
    rclpy.spin_until_future_complete(env, future, timeout_sec=5.0)
    return future.result()


def show_target(env, target):
    """Place a visual-only marker in Gazebo: the red core is 2 cm, the halo is 5 cm in radius."""
    from gazebo_msgs.srv import DeleteEntity, SpawnEntity
    if not hasattr(env, "spawner"):
        env.spawner = env.create_client(SpawnEntity, "/spawn_entity")
        env.deleter = env.create_client(DeleteEntity, "/delete_entity")
        env.spawner.wait_for_service(10)
        env.deleter.wait_for_service(10)
    call(env, env.deleter, DeleteEntity.Request(name="target"))
    request = SpawnEntity.Request(name="target", xml=MARKER, reference_frame="world")
    request.initial_pose.position.x, request.initial_pose.position.y, request.initial_pose.position.z = map(float, target)
    result = call(env, env.spawner, request)
    if result is None or not result.success:
        print("Error: could not show the target:", result, flush=True)


def settled_distance(env, seconds=0.5):
    """Distance after the arm has stopped, so passing the target does not count as reaching it."""
    end = time.time() + seconds
    while time.time() < end:
        rclpy.spin_once(env, timeout_sec=0.05)
    return distance(env)


def run_target(env, actor, target, quaternion, max_steps):
    state = env.reset(target, quaternion)
    start = closest = distance(env)
    env.top_speed, env.started = 0.0, time.time()
    for step in range(1, max_steps + 1):
        with torch.no_grad():
            action = actor(features(state, actor.layer[0].in_features)).numpy().flatten()
        try:
            state, reward, done = env.step(action)
        except TimeoutError:
            return "timeout", step, start, closest
        # env.step returns done with reward 0.0 only after a collision.
        if done and reward == 0.0:
            return "collision", step, start, closest
        now = distance(env)
        closest = min(closest, now)
        if done:
            # env.step also returns done when joint data is missing, so check the distance.
            # 5 mm allows for the arm settling between the two readings.
            return ("reached" if now <= env.done_radius + 0.005 else "invalid"), step, start, closest
    return "max_steps", max_steps, start, closest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="checkpoint folder, .pt file from fast/train.py, or 'untrained'")
    parser.add_argument("--targets", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--tolerance", type=float, default=0.2, help="metres; training used 0.2")
    parser.add_argument("--joint-speed", type=float, help="rad/s limit that sets the time of each step; default is 1 s per step")
    parser.add_argument("--show-target", action="store_true", help="show each target in Gazebo and pause after it")
    parser.add_argument("--z-min", type=float, default=0.1)
    parser.add_argument("--z-max", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    actor = load_actor(args.model)
    actor.eval()

    rclpy.init()
    env = RobotEnv(max_joint_speed=args.joint_speed)
    env.top_speed = 0.0

    def track_speed(msg):
        env.top_speed = max(env.top_speed, max(abs(v) for v in msg.velocity[:6]))

    env.create_subscription(JointState, "/joint_states", track_speed, 10)
    env.done_radius = args.tolerance
    while env.current_joint_angles is None or env.get_end_effector_position()[0] is None:
        rclpy.spin_once(env, timeout_sec=0.1)
    rng = np.random.default_rng(args.seed)
    outcomes = []
    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["target", "x", "y", "z", "outcome", "steps", "start_distance", "closest_distance",
                         "settled_distance", "seconds", "top_joint_speed"])
        for i in range(args.targets):
            target = sample_target(rng, args.z_min, args.z_max)
            if args.show_target:
                show_target(env, target)
            outcome, steps, start, closest = run_target(env, actor, target, sample_quaternion(rng), args.max_steps)
            seconds, speed = time.time() - env.started, env.top_speed
            final = settled_distance(env, 1.5 if args.show_target else 0.5)
            outcomes.append(outcome)
            writer.writerow([i, *np.round(target, 4), outcome, steps, round(start, 4), round(closest, 4),
                             round(final, 4), round(seconds, 2), round(speed, 2)])
            f.flush()
            print(f"RESULT {i + 1}/{args.targets} {outcome} steps={steps} start={start:.3f} closest={closest:.3f} settled={final:.3f} time={seconds:.1f}s speed={speed:.2f}", flush=True)

    print("SUMMARY", args.model, {o: outcomes.count(o) for o in sorted(set(outcomes))}, flush=True)
    env.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
