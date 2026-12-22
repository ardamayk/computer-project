"""Train and compare TD3 variants in the kinematic simulator.

Each stage keeps the changes of the previous one, so its effect can be measured:
    1_original  the update, reward and observation from the course project
    2_bugfix    correct tensor shapes in the critic target and smaller target noise
    3_tolerance an episode ends at 5 cm instead of 20 cm
    4_reward    progress reward, step cost, success bonus and collision penalty
    5_state     relative target position and sin/cos joint angles
    6_precise   an episode ends at 2 cm, and exploration is finer near the target
    7_curriculum the tolerance shrinks from 10 cm to 1 cm, the reward grows steeper near
                the target, collisions keep a 2 cm margin and the learning rate decays
"""
import argparse
import copy
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from sim import HOME, JOINT_LIMIT, fk, in_collision, quaternion, sample_targets

MAX_ACTION, MAX_STEPS = 0.2, 50
STAGES = ["1_original", "2_bugfix", "3_tolerance", "4_reward", "5_state", "6_precise", "7_curriculum"]


def mlp(i, o, *end):
    return nn.Sequential(nn.Linear(i, 400), nn.ReLU(), nn.Linear(400, 300), nn.ReLU(), nn.Linear(300, o), *end)


def observe(q, target, quat, level):
    p, r = fk(q)
    tip = p[:, 6]
    if level >= 5:
        return torch.cat([torch.sin(q), torch.cos(q), tip, target, 5 * (target - tip)], -1)
    return torch.cat([q, tip, quaternion(r[:, 6]), target, quat], -1)


def reward_fn(old, new, reached, hit, level):
    if level >= 7:
        near = 2 * (torch.exp(-new / 0.05) - torch.exp(-old / 0.05))
        return 10 * (old - new) + near - 0.05 + 5.0 * reached - 5.0 * hit
    if level >= 4:
        return 10 * (old - new) - 0.05 + 5.0 * reached - 5.0 * hit
    delta = old - new
    r = torch.where(delta > 0, 20 * delta / (new + 0.01), 50 * delta * new)
    return torch.where(reached, torch.full_like(r, 30.0), r)


def step(q, a, margin=0.0):
    q2 = q + a
    hit = in_collision(q2, margin) | in_collision(q + a / 2, margin) | (q2.abs() > JOINT_LIMIT.to(q.device)).any(-1)
    return q2, hit


@torch.no_grad()
def evaluate(actor, level, device, n=2000, seed=12345):
    """Success means reaching the tolerance at some step, before any collision."""
    g = torch.Generator(device).manual_seed(seed)
    target = sample_targets(n, device, g)
    quat = F.normalize(torch.randn(n, 4, device=device, generator=g), dim=-1)
    q = torch.tensor(HOME, device=device).repeat(n, 1)
    closest = (fk(q)[0][:, 6] - target).norm(dim=-1)
    alive = torch.ones(n, dtype=torch.bool, device=device)
    crashed_before = {t: torch.zeros_like(alive) for t in (0.2, 0.05, 0.02)}
    for _ in range(MAX_STEPS):
        q2, hit = step(q, MAX_ACTION * actor(observe(q, target, quat, level)))
        for t in crashed_before:
            crashed_before[t] |= alive & hit & (closest > t)
        alive &= ~hit
        q = torch.where(alive.unsqueeze(-1), q2, q)
        d = (fk(q)[0][:, 6] - target).norm(dim=-1)
        closest = torch.where(alive, torch.minimum(closest, d), closest)
    res = {f"reach_{int(t * 100)}cm": round((closest <= t).float().mean().item() * 100, 1) for t in crashed_before}
    res["collision_before_5cm"] = round(crashed_before[0.05].float().mean().item() * 100, 1)
    res["median_closest_cm"] = round(closest.median().item() * 100, 2)
    return res


def train(stage, seed, iterations, device, envs=256, batch=1024, updates=4):
    level = int(stage[0])
    torch.manual_seed(seed)
    tolerance = 0.2 if level < 3 else 0.05 if level < 6 else 0.02
    obs_dim = 20 if level < 5 else 21
    actor, critic1, critic2 = mlp(obs_dim, 6, nn.Tanh()).to(device), mlp(obs_dim + 6, 1).to(device), mlp(obs_dim + 6, 1).to(device)
    nets = [actor, critic1, critic2]
    targets = [copy.deepcopy(n) for n in nets]
    lr = 1e-3 if level < 5 else 3e-4
    opt_a = torch.optim.Adam(actor.parameters(), lr)
    opt_c = torch.optim.Adam([*critic1.parameters(), *critic2.parameters()], lr)

    size = 1_000_000
    mem = {k: torch.zeros(size, d, device=device) for k, d in (("s", obs_dim), ("a", 6), ("r", 1), ("n", obs_dim), ("d", 1))}
    ptr = count = total = 0
    home = torch.tensor(HOME, device=device)
    q = home.repeat(envs, 1)
    goal = sample_targets(envs, device)
    quat = F.normalize(torch.randn(envs, 4, device=device), dim=-1)
    age = torch.zeros(envs, device=device)

    for it in range(iterations):
        if level >= 7:
            progress = min(1.0, it / (0.6 * iterations))
            tolerance = 0.10 * 0.1**progress
            for opt in (opt_a, opt_c):
                opt.param_groups[0]["lr"] = lr * (1 - 0.9 * it / iterations)
        with torch.no_grad():
            s = observe(q, goal, quat, level)
            old = (fk(q)[0][:, 6] - goal).norm(dim=-1)
            sigma = MAX_ACTION * max(0.01, 0.1 * (1 - it / iterations)) if level < 4 else MAX_ACTION * max(0.05, 0.3 * (1 - it / iterations))
            sigma = torch.full((envs, 1), sigma, device=device)
            if level >= 6:
                sigma = sigma * (old.unsqueeze(-1) / 0.2).clamp(0.1, 1)
            a = MAX_ACTION * actor(s) if it > 40 or level < 4 else (2 * torch.rand(envs, 6, device=device) - 1) * MAX_ACTION
            a = (a + sigma * torch.randn_like(a)).clamp(-MAX_ACTION, MAX_ACTION)
            q2, hit = step(q, a, 0.02 if level >= 7 else 0.0)
            new = (fk(q2)[0][:, 6] - goal).norm(dim=-1)
            reached = (new < tolerance) & ~hit
            r = reward_fn(old, new, reached, hit, level)
            done = reached | hit
            # The original code never stored a transition that ended in a collision.
            keep = ~hit if level < 4 else torch.ones_like(hit)
            rows = (ptr + torch.arange(int(keep.sum()), device=device)) % size
            for k, v in (("s", s), ("a", a), ("r", r.unsqueeze(-1)), ("n", observe(q2, goal, quat, level)), ("d", done.float().unsqueeze(-1))):
                mem[k][rows] = v[keep]
            ptr, count = (ptr + len(rows)) % size, min(size, count + len(rows))
            age += 1
            reset = done | (age >= MAX_STEPS)
            q = torch.where(reset.unsqueeze(-1), home, q2)
            goal = torch.where(reset.unsqueeze(-1), sample_targets(envs, device), goal)
            age = torch.where(reset, 0, age)
        if count < 2000:
            continue
        for _ in range(updates):
            total += 1
            i = torch.randint(count, (batch,), device=device)
            s, a, r, n, d = (mem[k][i] for k in "sarnd")
            with torch.no_grad():
                if level < 2:
                    noise = (torch.randn_like(a) * 0.2).clamp(-0.5, 0.5)
                else:
                    noise = (torch.randn_like(a) * 0.2 * MAX_ACTION).clamp(-0.5 * MAX_ACTION, 0.5 * MAX_ACTION)
                na = (MAX_ACTION * targets[0](n) + noise).clamp(-MAX_ACTION, MAX_ACTION)
                nq = torch.min(targets[1](torch.cat([n, na], -1)), targets[2](torch.cat([n, na], -1)))
                if level < 2:
                    # Original shape bug: (B,1) + (B,1) * (B,) gives (B,B). Regressing on it
                    # is the same as regressing on its mean over the first axis.
                    y = (r.mean() + (1 - d).mean() * 0.99 * nq)
                else:
                    y = r + (1 - d) * 0.99 * nq
            sa = torch.cat([s, a], -1)
            loss = F.mse_loss(critic1(sa), y) + F.mse_loss(critic2(sa), y)
            opt_c.zero_grad(); loss.backward(); opt_c.step()
            if total % (1 if level < 2 else 2) == 0:
                la = -critic1(torch.cat([s, MAX_ACTION * actor(s)], -1)).mean()
                opt_a.zero_grad(); la.backward(); opt_a.step()
                with torch.no_grad():
                    for net, tar in zip(nets, targets):
                        for p, t in zip(net.parameters(), tar.parameters()):
                            t.lerp_(p, 0.005)
        if (it + 1) % max(1, iterations // 5) == 0:
            print(f"  {stage} seed={seed} it={it + 1}", evaluate(actor, level, device), flush=True)
    return actor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", default=STAGES)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--iterations", type=int, default=5000)
    ap.add_argument("--out", default="fast/runs")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for stage in args.stages:
        for seed in args.seeds:
            t = time.time()
            actor = train(stage, seed, args.iterations, device)
            res = evaluate(actor, int(stage[0]), device)
            res.update(stage=stage, seed=seed, iterations=args.iterations, minutes=round((time.time() - t) / 60, 1))
            print("RESULT", json.dumps(res), flush=True)
            torch.save(actor.state_dict(), out / f"{stage}_s{seed}.pt")
            with open(out / "results.jsonl", "a") as f:
                f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
