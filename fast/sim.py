"""Batched kinematic UR5e simulator used for training.

The policy only sends joint position steps, so forward kinematics is enough to
train it. The kinematics match the transitions recorded in Gazebo. Collisions use
capsules around the links, so final results must be checked with Gazebo and MoveIt.
"""
import math

import torch

D = [0.1625, 0.0, 0.0, 0.1333, 0.0997, 0.0996]
A = [0.0, -0.425, -0.3922, 0.0, 0.0, 0.0]
ALPHA = [math.pi / 2, 0.0, 0.0, math.pi / 2, -math.pi / 2, 0.0]
HOME = [0.0, -1.5708, 0.0, -1.5708, 0.0, 0.0]
JOINT_LIMIT = torch.tensor([6.28, 6.28, 3.14, 6.28, 6.28, 6.28])


def fk(q):
    """Return positions (B,7,3) and rotations (B,7,3,3) of the base and six joint frames in base_link."""
    b = q.shape[0]
    rot = torch.diag(torch.tensor([-1.0, -1.0, 1.0], device=q.device)).expand(b, 3, 3)
    pos = torch.zeros(b, 3, device=q.device)
    ps, rs = [pos], [rot]
    for i in range(6):
        c, s = torch.cos(q[:, i]), torch.sin(q[:, i])
        ca, sa = math.cos(ALPHA[i]), math.sin(ALPHA[i])
        zero = torch.zeros_like(c)
        local = torch.stack([c, -s * ca, s * sa, s, c * ca, -c * sa,
                             zero, zero + sa, zero + ca], -1).view(b, 3, 3)
        offset = torch.stack([A[i] * c, A[i] * s, zero + D[i]], -1)
        pos = pos + (rot @ offset.unsqueeze(-1)).squeeze(-1)
        rot = rot @ local
        ps.append(pos)
        rs.append(rot)
    return torch.stack(ps, 1), torch.stack(rs, 1)


def quaternion(rot):
    """Rotation matrix to (x,y,z,w), stable for every rotation."""
    m = rot
    t = torch.stack([
        1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2], 1 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2],
        1 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2], 1 + m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]], -1)
    a, b, c = m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]
    d, e, f = m[:, 0, 1] + m[:, 1, 0], m[:, 0, 2] + m[:, 2, 0], m[:, 1, 2] + m[:, 2, 1]
    rows = torch.stack([
        torch.stack([t[:, 0], d, e, a], -1), torch.stack([d, t[:, 1], f, b], -1),
        torch.stack([e, f, t[:, 2], c], -1), torch.stack([a, b, c, t[:, 3]], -1)], 1)
    best = rows[torch.arange(len(m), device=m.device), t.argmax(-1)]
    return best / best.norm(dim=-1, keepdim=True)


def segment_distance(p1, q1, p2, q2):
    """Smallest distance between segments, sampled at 9 points on each."""
    s = torch.linspace(0, 1, 9, device=p1.device).view(1, 9, 1)
    a = p1.unsqueeze(1) + s * (q1 - p1).unsqueeze(1)
    b = p2.unsqueeze(1) + s * (q2 - p2).unsqueeze(1)
    return torch.cdist(a, b).flatten(1).min(-1).values


def in_collision(q, margin=0.0):
    p, r = fk(q)
    side = r[:, 1, :, 2]  # axis of the shoulder lift joint
    links = {
        "base": (p[:, 0], p[:, 1], 0.075),
        "shoulder": (p[:, 1], p[:, 1] + 0.138 * side, 0.06),
        "upper": (p[:, 1] + 0.138 * side, p[:, 2] + 0.138 * side, 0.06),
        "elbow": (p[:, 2] + 0.138 * side, p[:, 2] + 0.007 * side, 0.055),
        "forearm": (p[:, 2] + 0.007 * side, p[:, 3] + 0.007 * side, 0.05),
        "wrist1": (p[:, 3], p[:, 4], 0.045),
        "wrist2": (p[:, 4], p[:, 5], 0.045),
        "wrist3": (p[:, 5], p[:, 6], 0.04),
    }
    hit = torch.zeros(len(q), dtype=torch.bool, device=q.device)
    for name in ("upper", "elbow", "forearm", "wrist1", "wrist2", "wrist3"):
        a, b, radius = links[name]
        hit |= torch.minimum(a[:, 2], b[:, 2]) < radius + margin
    pairs = [("base", "forearm"), ("base", "wrist1"), ("base", "wrist2"), ("base", "wrist3"),
             ("shoulder", "forearm"), ("shoulder", "wrist1"), ("shoulder", "wrist2"), ("shoulder", "wrist3"),
             ("upper", "wrist1"), ("upper", "wrist2"), ("upper", "wrist3"),
             ("elbow", "wrist2"), ("elbow", "wrist3"), ("forearm", "wrist3")]
    for x, y in pairs:
        a, b, ra = links[x]
        c, d, rb = links[y]
        hit |= segment_distance(a, b, c, d) < ra + rb + margin
    return hit


def sample_targets(n, device, generator=None, z_min=0.1, z_max=0.8, max_reach=0.8, min_radius=0.2):
    """Targets above the ground and outside the robot's own base column."""
    out = torch.empty(0, 3, device=device)
    while len(out) < n:
        u = torch.rand(2 * n, 3, device=device, generator=generator)
        z = z_min + u[:, 0] * (z_max - z_min)
        x_limit = torch.sqrt(max_reach**2 - z**2)
        x = (2 * u[:, 1] - 1) * x_limit
        y = (2 * u[:, 2] - 1) * torch.sqrt(x_limit**2 - x**2)
        points = torch.stack([x, y, z], -1)
        out = torch.cat([out, points[points[:, :2].norm(dim=-1) >= min_radius]])
    return out[:n]
