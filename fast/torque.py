"""Estimate the joint torques that a velocity policy needs, and compare them with the UR5e limits.

    python fast/torque.py --models fast/runs/v4_fast_s0.pt --payloads 0 5

Masses, inertias and torque limits come from ur_description. The velocity change of each
0.05 s step is treated as constant acceleration. Friction, motor inertia and gear losses are
not in that data, so the real torques are higher.
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn

from sim import HOME, fk, sample_targets
from train import mlp
from velocity import DT, MAX_ACC, MAX_STEPS, OBS, STOPPED, observe, step, tip

PI = 3.141592653589793
LIMIT = [150.0, 150.0, 150.0, 28.0, 28.0, 28.0]
GRAVITY = 9.81
# Joint origin (xyz, rpy) in the parent link, as in the URDF.
ORIGIN = [((0, 0, 0.1625), (0, 0, 0)), ((0, 0, 0), (PI / 2, 0, 0)), ((-0.425, 0, 0), (0, 0, 0)),
          ((-0.3922, 0, 0.1333), (0, 0, 0)), ((0, -0.0997, 0), (PI / 2, 0, 0)), ((0, 0.0996, 0), (PI / 2, PI, PI))]
# Mass, centre of mass, roll of the inertia frame, and ixx ixy ixz iyy iyz izz.
LINK = [
    (3.761, (0, -0.00193, -0.02561), PI / 2, (0.0070021, 7.3e-07, -1.053e-05, 0.00648091, 0.00049994, 0.00657286)),
    (8.058, (-0.2125, 0, 0.11336), 0, (0.01505885, -5.4e-05, 5.63e-06, 0.33388086, -1.81e-06, 0.33247207)),
    (2.846, (-0.2422, 0, 0.0265), 0, (0.00399632, -1.365e-05, 0.00137272, 0.07879254, -6.6e-06, 0.0784851)),
    (1.37, (0, -0.01634, -0.0018), PI / 2, (0.00165491, -2.82e-06, -4.38e-06, 0.00135962, 0.00010157, 0.00126279)),
    (1.3, (0, 0.01634, -0.0018), -PI / 2, (0.00135617, -2.74e-06, 4.44e-06, 0.00127827, -5.048e-05, 0.00096614)),
    (0.365, (0, 0, -0.001159), 0, (0.00018694, 6e-08, -1.7e-07, 0.00018908, -9.2e-07, 0.00025756)),
]


def rpy(r, p, y):
    r, p, y = (torch.tensor(float(v), dtype=torch.float64) for v in (r, p, y))
    cr, sr, cp, sp, cy, sy = r.cos(), r.sin(), p.cos(), p.sin(), y.cos(), y.sin()
    return torch.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr,
                        sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr, -sp, cp * sr, cp * cr]).view(3, 3)


def frames(q):
    """Positions and rotations of the six moving links in base_link."""
    rot, pos = rpy(0, 0, PI).to(q).expand(len(q), 3, 3), q.new_zeros(len(q), 3)
    out = []
    for i, (xyz, angles) in enumerate(ORIGIN):
        c, s, o = q[:, i].cos(), q[:, i].sin(), torch.zeros_like(q[:, i])
        turn = torch.stack([c, -s, o, s, c, o, o, o, o + 1], -1).view(-1, 3, 3)
        pos = pos + rot @ q.new_tensor(xyz)
        rot = rot @ rpy(*angles).to(q) @ turn
        out.append((pos, rot))
    return out


def bodies(q, payload):
    """Mass, link, centre of mass and inertia of each body. The payload is a point mass at the flange."""
    links = frames(q)
    out = []
    for i, (mass, com, roll, (xx, xy, xz, yy, yz, zz)) in enumerate(LINK):
        pos, rot = links[i]
        turn = rot @ rpy(roll, 0, 0).to(q)
        inertia = turn @ q.new_tensor([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]) @ turn.transpose(1, 2)
        out.append((mass, i, pos + rot @ q.new_tensor(com), inertia))
    if payload:
        out.append((payload, 5, links[5][0], q.new_zeros(len(q), 3, 3)))
    return links, out


def torques(q, dq, ddq, payload=0.0):
    """Newton-Euler inverse dynamics in the base frame."""
    links, masses = bodies(q, payload)
    w = al = q.new_zeros(len(q), 3)
    acc = q.new_tensor([0, 0, GRAVITY]).expand(len(q), 3)  # gravity as an upward acceleration of the base
    prev, motion = q.new_zeros(len(q), 3), []
    for i, (pos, rot) in enumerate(links):
        r, z = pos - prev, rot[:, :, 2]
        acc = acc + torch.cross(al, r, -1) + torch.cross(w, torch.cross(w, r, -1), -1)
        al = al + z * ddq[:, i:i + 1] + torch.cross(w, z * dq[:, i:i + 1], -1)
        w = w + z * dq[:, i:i + 1]
        motion.append((w, al, acc))
        prev = pos
    tau = torch.zeros_like(q)
    for mass, i, com, inertia in masses:
        w, al, acc = motion[i]
        r = com - links[i][0]
        force = mass * (acc + torch.cross(al, r, -1) + torch.cross(w, torch.cross(w, r, -1), -1))
        spin = lambda v: (inertia @ v.unsqueeze(-1)).squeeze(-1)
        moment = spin(al) + torch.cross(w, spin(w), -1)
        for j in range(i + 1):
            pos, rot = links[j]
            tau[:, j] += ((torch.cross(com - pos, force, -1) + moment) * rot[:, :, 2]).sum(-1)
    return tau


@torch.no_grad()
def peaks(actor, max_acc, payloads, device, n=2000, seed=12345):
    """Largest torque / limit of each joint for each target, until the arm stops at the target."""
    target = sample_targets(n, device, torch.Generator(device).manual_seed(seed))
    q = torch.tensor(HOME, device=device).repeat(n, 1)
    dq = torch.zeros_like(q)
    active = torch.ones(n, dtype=torch.bool, device=device)
    limit = torch.tensor(LIMIT, device=device, dtype=torch.float64)
    peak = {p: torch.zeros(n, 6, device=device, dtype=torch.float64) for p in payloads}
    for _ in range(MAX_STEPS):
        q2, dq2, hit = step(q, dq, actor(observe(q, dq, target)), max_acc=max_acc)
        active &= ~hit
        for p in payloads:
            # Both ends of the step, because the velocity terms grow with speed.
            for a, v in ((q, dq), (q2, dq2)):
                use = torques(a.double(), v.double(), ((dq2 - dq) / DT).double(), p).abs() / limit
                peak[p] = torch.where(active[:, None], torch.maximum(peak[p], use), peak[p])
        q, dq = q2, dq2
        active &= ~(((tip(q) - target).norm(dim=-1) < 0.02) & (dq.abs().amax(-1) < STOPPED))
    return peak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--payloads", type=float, nargs="+", default=[0.0, 5.0], help="kg at the flange")
    ap.add_argument("--out")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for path in args.models:
        saved = torch.load(path, map_location=device)
        actor = mlp(OBS, 6, nn.Tanh()).to(device)
        actor.load_state_dict(saved["actor"])
        for payload, peak in peaks(actor, saved.get("max_acc", MAX_ACC), args.payloads, device).items():
            worst = peak.amax(-1)
            line = json.dumps({
                "model": Path(path).stem, "payload_kg": payload,
                "over_limit_pct": round((worst > 1).double().mean().item() * 100, 1),
                "median_peak_pct": round(worst.median().item() * 100, 1),
                "max_peak_pct": round(worst.max().item() * 100, 1),
                "max_peak_pct_by_joint": [round(v * 100, 1) for v in peak.amax(0).tolist()]})
            print(line, flush=True)
            if args.out:
                with open(args.out, "a") as f:
                    f.write(line + "\n")


if __name__ == "__main__":
    main()
