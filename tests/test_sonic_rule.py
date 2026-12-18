"""canonmimic.evaluate's second rule against SONIC's own terms (GR00T-WholeBodyControl: the evaluation terminations
tracking/eval, anchor height 0.25 m, anchor orientation error squared 1.0, ankle and wrist height 0.25 m, merged onto
the training terminations of its released checkpoint, which add the ankle position 0.2 m; the reference moved onto the
robot by TrackingCommand's relative body positions). Those terms are written out
below from SONIC's and Isaac Lab's formulas (quat_mul, quat_inv, quat_apply, quat_error_magnitude, get_heading_q) and
evaluated on random poses: every term passes or fails the same, and the ankle distances agree. CPU only, a second."""
import math

import torch

from canonmimic.evaluate import ERRORS, LIMITS, heading, tracking_errors
from canonmimic.interface.rotations import mm3, mv3, quat_to_mat, yaw_mat


def quat_mul(a, b):
    w1, x1, y1, z1 = a.unbind(-1)
    w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack((w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2), -1)


def quat_inv(q):
    return q * torch.tensor([1.0, -1.0, -1.0, -1.0]) / (q * q).sum(-1, keepdim=True)


def quat_apply(q, v):
    xyz = q[..., 1:]
    t = torch.cross(xyz, v, dim=-1) * 2
    return v + q[..., :1] * t + torch.cross(xyz, t, dim=-1)


def quat_error_magnitude(q1, q2):
    d = quat_mul(q1, quat_inv(q2))
    return 2 * torch.atan2(d[..., 1:].norm(dim=-1), d[..., 0].abs())


def get_heading_q(q):
    q = q.clone()
    q[..., 1] = 0
    q[..., 2] = 0
    return q / q.norm(dim=-1, keepdim=True).clamp(min=1e-9)


def sonic_terms(P, q, refP, refq):
    """SONIC's quantities in the order of ERRORS (no tilt term: NaN), from positions [n, 5, 3] of pelvis, ankles,
    wrists and pelvis quaternions (w, x, y, z)."""
    anchor = P[:, 0].clone()
    anchor[:, 2] = refP[:, 0, 2]
    turn = get_heading_q(quat_mul(q, quat_inv(refq)))[:, None].expand(-1, 4, -1)
    rel = anchor[:, None] + quat_apply(turn, refP[:, 1:] - refP[:, :1])
    height = (rel[..., 2] - P[:, 1:, 2]).abs()
    out = [(refP[:, 0, 2] - P[:, 0, 2]).abs(), torch.full_like(height[:, 0], math.nan),
           quat_error_magnitude(refq, q).square().sqrt(), *height.unbind(-1),
           *(rel[:, :2] - P[:, 1:3]).norm(dim=-1).unbind(-1)]
    return torch.stack(out, -1)


def poses(n, seed):
    """Random references and robots around them; a per-sample scale s in [0, 1] sets how far each robot is off (rotation
    up to 1.6 s rad about a random axis, pelvis offset and point noise in proportion), so every term has samples on both
    sides of its limit."""
    g = torch.Generator().manual_seed(seed)

    def turn(angle):  # rotations by `angle` about random axes, quaternions (w, x, y, z)
        axis = torch.nn.functional.normalize(torch.randn(n, 3, generator=g), dim=-1)
        return torch.cat((torch.cos(angle / 2)[:, None], torch.sin(angle / 2)[:, None] * axis), -1)

    s = torch.rand(n, generator=g)
    yaw = torch.rand(n, generator=g) * 2 * math.pi
    qy = torch.stack((torch.cos(yaw / 2), 0 * yaw, 0 * yaw, torch.sin(yaw / 2)), -1)
    refq = quat_mul(qy, turn(torch.rand(n, generator=g) * 0.6))
    q = quat_mul(turn(1.6 * s), refq)
    body = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.1, -0.7], [0.0, -0.1, -0.7], [0.1, 0.3, -0.1], [0.1, -0.3, -0.1]])
    refP = torch.tensor([0.0, 0.0, 0.8]) + torch.randn(n, 1, 3, generator=g) + mv3(quat_to_mat(refq)[:, None], body)
    P = refP[:, :1] + 0.3 * s[:, None, None] * torch.randn(n, 1, 3, generator=g) + mv3(quat_to_mat(q)[:, None], body)
    P = P + 0.05 * s[:, None, None] * torch.randn(n, 5, 3, generator=g)
    return P, q, refP, refq


def test_every_term_as_sonic():
    P, q, refP, refq = poses(20000, 0)
    ours = tracking_errors(P, quat_to_mat(q), refP, quat_to_mat(refq))
    theirs = sonic_terms(P, q, refP, refq)
    limit = torch.tensor(LIMITS["sonic"])
    for i, name in enumerate(ERRORS):
        if math.isinf(limit[i]):
            continue
        clear = (theirs[:, i] - limit[i]).abs() > 1e-4  # leave out float32 rounding at the limit
        same = ((ours[:, i] > limit[i]) == (theirs[:, i] > limit[i]))[clear]
        assert bool(same.all()), f"{name}: {int((~same).sum())} of {int(clear.sum())} verdicts differ"
        assert 0.05 < float((theirs[clear, i] > limit[i]).float().mean()) < 0.95, f"{name}: samples do not straddle"
    assert torch.allclose(ours[:, 7:], theirs[:, 7:], atol=2e-5), float((ours[:, 7:] - theirs[:, 7:]).abs().max())
    # the samples tilt enough that the earlier formula (heading from the projected x axis) differs
    R, refR = quat_to_mat(q), quat_to_mat(refq)
    old = mv3(yaw_mat(mm3(R, refR.transpose(-1, -2))).unsqueeze(1), refP[:, 1:3] - refP[:, :1])
    new = mv3(heading(mm3(R, refR.transpose(-1, -2))).unsqueeze(1), refP[:, 1:3] - refP[:, :1])
    assert float((old - new).norm(dim=-1).max()) > 0.01


def test_heading_of_a_turn_about_z_is_the_turn():
    a = torch.linspace(-3.1, 3.1, 63)
    Rz = torch.stack((torch.cos(a), -torch.sin(a), 0 * a, torch.sin(a), torch.cos(a), 0 * a, 0 * a, 0 * a, 1 + 0 * a),
                     -1).reshape(-1, 3, 3)
    assert torch.allclose(heading(Rz), Rz, atol=1e-5)
