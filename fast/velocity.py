"""Train a TD3 policy that controls joint velocity under speed and acceleration limits.

Every 0.05 s the policy chooses how much each joint velocity changes. The change is limited
by MAX_ACC, so the arm has to speed up and brake by itself. The time to a target is a
result of the policy, not a setting.

    python fast/velocity.py --name v3_fine --tolerance 0.02 --stop --iterations 20000

v1_reach and v2_stop in the results file came before the fine distance input, the layer
normalisation in the critics and the choice of the best checkpoint.

v4_fast continues from v3_fine with a growing time cost. v5 also raises the acceleration limit:
    python fast/velocity.py --name v4_fast --tolerance 0.02 --stop --init fast/runs/v3_fine_s{seed}.pt \
        --time-cost-end 0.10 --iterations 10000
"""
import argparse
import copy
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from sim import HOME, JOINT_LIMIT, fk, in_collision, sample_targets
from train import mlp

DT = 0.05
MAX_VEL = 3.0  # rad/s, just below the UR5e limit of 3.14
MAX_ACC = 5.0  # rad/s^2, the value in the MoveIt configuration
MAX_STEPS = 100  # 5 seconds
STOPPED = 0.1  # rad/s for the fastest joint
OBS = 30


def tip(q):
    return fk(q)[0][:, 6]


def observe(q, dq, target):
    p = tip(q)
    error = target - p
    # The last three values resolve the final centimetres, which 5 * error hardly shows.
    return torch.cat([torch.sin(q), torch.cos(q), dq / MAX_VEL, p, target, 5 * error, (error / 0.05).clamp(-1, 1)], -1)


def critic():
    return nn.Sequential(nn.Linear(OBS + 6, 400), nn.LayerNorm(400), nn.ReLU(),
                         nn.Linear(400, 300), nn.LayerNorm(300), nn.ReLU(), nn.Linear(300, 1))


def step(q, dq, action, margin=0.0, max_acc=MAX_ACC):
    """The new velocity is held for DT, like a velocity command to the robot."""
    dq2 = (dq + action * max_acc * DT).clamp(-MAX_VEL, MAX_VEL)
    q2 = q + dq2 * DT
    hit = in_collision(q2, margin) | (q2.abs() > JOINT_LIMIT.to(q.device)).any(-1)
    return q2, dq2, hit


def potential(d, dq, stop):
    value = -10 * d + 2 * torch.exp(-d / 0.05)
    if stop:
        value = value - 1.5 * torch.exp(-d / 0.1) * dq.norm(dim=-1)
    return value


@torch.no_grad()
def evaluate(actor, device, n=2000, seed=12345, max_acc=MAX_ACC):
    """Score both goals: touching the tolerance, and being inside it while stopped."""
    target = sample_targets(n, device, torch.Generator(device).manual_seed(seed))
    q = torch.tensor(HOME, device=device).repeat(n, 1)
    dq = torch.zeros_like(q)
    alive = torch.ones(n, dtype=torch.bool, device=device)
    goals = [("touch_5cm", 0.05, 9e9), ("touch_2cm", 0.02, 9e9), ("stop_5cm", 0.05, STOPPED), ("stop_2cm", 0.02, STOPPED)]
    when = {name: torch.full((n,), float("inf"), device=device) for name, _, _ in goals}
    crash = torch.full((n,), float("inf"), device=device)
    for i in range(1, MAX_STEPS + 1):
        q2, dq2, hit = step(q, dq, actor(observe(q, dq, target)), max_acc=max_acc)
        crash = torch.where(alive & hit, i * DT, crash)
        alive &= ~hit
        q, dq = torch.where(alive[:, None], q2, q), torch.where(alive[:, None], dq2, dq)
        d, speed = (tip(q) - target).norm(dim=-1), dq.abs().amax(-1)
        for name, tol, limit in goals:
            ok = alive & (d < tol) & (speed < limit) & when[name].isinf()
            when[name] = torch.where(ok, i * DT, when[name])
    out = {}
    for name, w in when.items():
        ok = w.isfinite()
        out[name] = round(ok.float().mean().item() * 100, 1)
        out[name + "_s"] = round(w[ok].mean().item(), 2) if ok.any() else None
    done = when["stop_2cm"][when["stop_2cm"].isfinite()]
    out["stop_2cm_p95_s"] = round(done.quantile(0.95).item(), 2) if len(done) else None
    out["crash_before_stop_2cm"] = round((crash < when["stop_2cm"]).float().mean().item() * 100, 1)
    return out


def rank(result, stop):
    """Success comes first. From 99.5 % on, the shorter mean time wins."""
    name = "stop_2cm" if stop else "touch_5cm"
    return min(result[name], 99.5), -(result[name + "_s"] or 1e9)


def train(args, seed, device, envs=256, batch=1024, updates=4):
    torch.manual_seed(seed)
    actor = mlp(OBS, 6, nn.Tanh()).to(device)
    critics = nn.ModuleList([critic(), critic()]).to(device)
    if args.init:
        saved = torch.load(args.init.format(seed=seed), map_location=device)
        actor.load_state_dict(saved["actor"])
        critics.load_state_dict(saved["critics"])
    actor_t, critics_t = copy.deepcopy(actor), copy.deepcopy(critics)
    lr = 3e-4
    opt_a, opt_c = torch.optim.Adam(actor.parameters(), lr), torch.optim.Adam(critics.parameters(), lr)
    size = 1_000_000
    mem = [torch.zeros(size, k, device=device) for k in (OBS, 6, 1, OBS, 1)]
    ptr = count = total = 0
    home = torch.tensor(HOME, device=device)
    q, dq = home.repeat(envs, 1), torch.zeros(envs, 6, device=device)
    goal, age = sample_targets(envs, device), torch.zeros(envs, device=device)
    noise = torch.zeros(envs, 6, device=device)
    # A saved policy already knows the task, so it starts at the final tolerance.
    start_tol = args.tolerance if args.init else max(args.tolerance, 0.10)
    start_stop = STOPPED if args.init else 10 * STOPPED
    time_cost_end = args.time_cost if args.time_cost_end is None else args.time_cost_end
    best = copy.deepcopy(actor.state_dict())
    best_score = rank(evaluate(actor, device, seed=999, max_acc=args.max_acc), args.stop)

    for it in range(args.iterations):
        frac = it / args.iterations
        tol = start_tol * (args.tolerance / start_tol) ** min(1.0, frac / 0.5)
        stop_limit = start_stop * (STOPPED / start_stop) ** min(1.0, frac / 0.5)
        time_cost = args.time_cost + (time_cost_end - args.time_cost) * min(1.0, frac / 0.5)
        for o in (opt_a, opt_c):
            o.param_groups[0]["lr"] = lr * (1 - 0.9 * frac)
        with torch.no_grad():
            s = observe(q, dq, goal)
            # Smooth noise explores better than independent noise at a 0.05 s step.
            sigma = (0.15 if args.init else 0.4) * (1 - frac) + 0.03
            noise = 0.8 * noise + 0.6 * sigma * torch.randn_like(noise)
            a = (2 * torch.rand(envs, 6, device=device) - 1) if (it < 40 and not args.init) else (actor(s) + noise).clamp(-1, 1)
            d = (tip(q) - goal).norm(dim=-1)
            q2, dq2, hit = step(q, dq, a, 0.02, args.max_acc)
            d2 = (tip(q2) - goal).norm(dim=-1)
            reached = (d2 < tol) & ~hit
            if args.stop:
                reached &= dq2.abs().amax(-1) < stop_limit
            r = potential(d2, dq2, args.stop) - potential(d, dq, args.stop)
            r = r - time_cost - 0.002 * a.square().sum(-1) + 5.0 * reached - 5.0 * hit
            done = reached | hit
            rows = (ptr + torch.arange(envs, device=device)) % size
            for m, v in zip(mem, (s, a, r[:, None], observe(q2, dq2, goal), done.float()[:, None])):
                m[rows] = v
            ptr, count = (ptr + envs) % size, min(size, count + envs)
            age += 1
            reset = done | (age >= MAX_STEPS)
            q = torch.where(reset[:, None], home, q2)
            dq = torch.where(reset[:, None], 0.0, dq2)
            noise = torch.where(reset[:, None], 0.0, noise)
            goal = torch.where(reset[:, None], sample_targets(envs, device), goal)
            age = torch.where(reset, 0.0, age)
        if count < 5000:
            continue
        for _ in range(updates):
            total += 1
            i = torch.randint(count, (batch,), device=device)
            s, a, r, n, dn = (m[i] for m in mem)
            with torch.no_grad():
                na = (actor_t(n) + (torch.randn_like(a) * 0.2).clamp(-0.5, 0.5)).clamp(-1, 1)
                nsa = torch.cat([n, na], -1)
                y = r + (1 - dn) * 0.99 * torch.min(critics_t[0](nsa), critics_t[1](nsa))
            sa = torch.cat([s, a], -1)
            loss = sum(F.mse_loss(c(sa), y) for c in critics)
            opt_c.zero_grad(); loss.backward(); opt_c.step()
            if total % 2 == 0:
                la = -critics[0](torch.cat([s, actor(s)], -1)).mean()
                opt_a.zero_grad(); la.backward(); opt_a.step()
                with torch.no_grad():
                    for net, tar in ((actor, actor_t), (critics, critics_t)):
                        for p, t in zip(net.parameters(), tar.parameters()):
                            t.lerp_(p, 0.005)
        if (it + 1) % 500 == 0 and frac > 0.4:
            # Choose on validation targets. The reported result uses other targets.
            score = rank(evaluate(actor, device, seed=999, max_acc=args.max_acc), args.stop)
            if score > best_score:
                best, best_score = copy.deepcopy(actor.state_dict()), score
        if (it + 1) % max(1, args.iterations // 8) == 0:
            print(f"  {args.name} seed={seed} it={it + 1} best={best_score}", evaluate(actor, device, seed=999, max_acc=args.max_acc), flush=True)
    actor.load_state_dict(best)
    return actor, critics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--tolerance", type=float, default=0.05)
    ap.add_argument("--stop", action="store_true", help="the arm must also be almost still at the target")
    ap.add_argument("--time-cost", type=float, default=0.03)
    ap.add_argument("--init", help="start from this saved policy; {seed} is replaced by the seed")
    ap.add_argument("--time-cost-end", type=float, help="the time cost grows to this value during the first half")
    ap.add_argument("--max-acc", type=float, default=MAX_ACC)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--iterations", type=int, default=12000)
    ap.add_argument("--out", default="fast/runs")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    Path(args.out).mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        t = time.time()
        actor, critics = train(args, seed, device)
        res = evaluate(actor, device, max_acc=args.max_acc) | {"name": args.name, "max_acc": args.max_acc, "seed": seed, "iterations": args.iterations,
                                         "minutes": round((time.time() - t) / 60, 1)}
        print("RESULT", json.dumps(res), flush=True)
        torch.save({"actor": actor.state_dict(), "critics": critics.state_dict(), "max_acc": args.max_acc}, f"{args.out}/{args.name}_s{seed}.pt")
        with open(f"{args.out}/velocity_results.jsonl", "a") as f:
            f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
