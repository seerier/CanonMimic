"""Forward kinematics of the tracked bodies for a batch that mixes bodies (every row its own body).

Each body's tracked links are reduced to chains of single-hinge links from the floating root (welded links folded
into the next moving link's rest transform); the chains of all bodies are padded to one depth and stacked, so one
call of PartyMimic's forward recursion serves every row with its own body's chain. A call for some roles runs only as
many levels as the deepest of them needs.

pelvis_frames gives every body's pelvis frame (interface.pelvis) as a rotation C and an offset d from tracked role 0."""

from dataclasses import dataclass

import mujoco
import numpy as np
import torch

from canonmimic.trainer.kinematics import Kinematics
from canonmimic.interface.joints import SLOTS
from canonmimic.interface.rotations import axis_angle_to_mat, mm3, mv3, quat_to_mat

@dataclass
class Path:
    joints: list
    fixed_pos: np.ndarray
    fixed_rot: np.ndarray


def tracked_paths(model, tracked, translator, default_q):
    """One chain per tracked body of ``model``. Each hinge reads its canonical slot (sign, offset); a hinge no slot
    drives stays at ``default_q``."""
    by_robot = dict(zip(translator.robot_idx.tolist(), translator.slot_idx.tolist(), strict=True))
    hinges = [model.joint(j).name for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    sign, offset = translator.sign.tolist(), translator.offset.tolist()
    paths = []
    for name in tracked:
        b = model.body(name).id
        pos, quat = np.zeros(3), np.array([1., 0., 0., 0.])
        while model.body_jntnum[b] == 0 and b != 0:
            new_pos, new_quat = np.empty(3), np.empty(4)
            mujoco.mju_mulPose(new_pos, new_quat, model.body_pos[b], model.body_quat[b], pos, quat)
            b, pos, quat = model.body_parentid[b], new_pos, new_quat
        chain = []
        while b:
            j = model.body_jntadr[b]
            if model.body_jntnum[b] == 0:
                # Fold a welded intermediate link into the next moving child's rest transform.
                slot, sg, zero, p, r, axis = chain[-1]
                new_p, new_r = np.empty(3), np.empty(4)
                mujoco.mju_mulPose(new_p, new_r, model.body_pos[b], model.body_quat[b], p, r)
                chain[-1] = (slot, sg, zero, new_p, new_r, axis)
                b = model.body_parentid[b]
                continue
            if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                break
            if model.body_jntnum[b] != 1 or model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
                raise ValueError(f"forward kinematics needs a single hinge on {model.body(b).name}")
            i = hinges.index(model.joint(j).name)
            slot = by_robot.get(i)
            chain.append((slot or 0, sign[slot] if slot is not None else 0.,
                          offset[slot] if slot is not None else float(default_q[i]),
                          model.body_pos[b].copy(), model.body_quat[b].copy(), model.jnt_axis[j].copy()))
            b = model.body_parentid[b]
        if not b:
            raise ValueError(f"no free root above {name}")
        paths.append(Path(chain[::-1], pos, quat))
    return paths


class BodyFK(Kinematics):
    """The chains of every body as tables with a body axis; ``bind(body)`` selects the rows' bodies."""

    def __init__(self, families, device):
        rows = [g for family in families for g in family.grids]
        self.depth = max(len(path.joints) for row in rows for path in row)
        self.role_depth = tuple(max(len(row[r].joints) for row in rows) for r in range(len(rows[0])))
        identity = np.array([1., 0., 0., 0.])
        noop = (0, 0., 0., np.zeros(3), identity, np.array([1., 0., 0.]))
        chains = [[path.joints + [noop] * (self.depth - len(path.joints)) for path in row] for row in rows]

        def table(k, dtype):
            return torch.tensor(np.array([[[v[k] for v in chain] for chain in row] for row in chains]),
                                device=device, dtype=dtype)

        self.cols = table(0, torch.long)
        self.sign, self.offset, self.pos = (table(i, torch.float32) for i in (1, 2, 3))
        self.rot, self.axis = quat_to_mat(table(4, torch.float32)), table(5, torch.float32)
        self.fixed_pos = torch.tensor(np.array([[p.fixed_pos for p in row] for row in rows]), device=device,
                                      dtype=torch.float32)
        self.fixed_rot = quat_to_mat(torch.tensor(np.array([[p.fixed_rot for p in row] for row in rows]),
                                                 dtype=torch.float32, device=device))
        self.tracked_idx = list(range(len(rows[0])))
        self.body_names = list(families[0].tracked)

    def bind(self, body):
        return BoundFK(self, body)

    def __call__(self, body, state):
        return self.bind(body).forward(*state)


class BoundFK(Kinematics):
    def __init__(self, tables, body):
        self.tables, self.body = tables, body

    def forward(self, p, R, v, w, q, qd, tracked=None, *, need_vel=True):
        """PartyMimic's forward recursion (Kinematics.forward, the same operations in the same order) over the chains
        of the rows' bodies. Only the levels the requested roles need are run (the padding levels of shorter chains
        are identities: the result is bit for bit the same); need_vel=False skips the velocities (returned as None)."""
        t = self.tables
        if tracked is None:
            roles, depth = slice(None), t.depth
        else:
            roles, depth = tracked, max(t.role_depth[r] for r in tracked)
        cols = t.cols[self.body][..., roles, :depth]
        cols = cols.expand(*q.shape[:-1], *cols.shape[-2:])

        def read(x):
            return x.unsqueeze(-2).expand(*cols.shape[:-1], x.shape[-1]).gather(-1, cols)

        sign = t.sign[self.body][..., roles, :depth]
        angles = read(q) * sign + t.offset[self.body][..., roles, :depth]
        off_p = t.pos[self.body][..., roles, :depth, :]
        off_R = t.rot[self.body][..., roles, :depth, :, :]
        axes = t.axis[self.body][..., roles, :depth, :]
        n = cols.shape[-2]

        def vec(x):
            return x.unsqueeze(-2).expand(*x.shape[:-1], n, 3)

        P, Rs = vec(p), R.unsqueeze(-3).expand(*R.shape[:-2], n, 3, 3)
        if need_vel:
            speed = read(qd) * sign
            V, W = vec(v), vec(w)
        for k in range(depth):
            P1 = P + mv3(Rs, off_p[..., k, :])
            R_off = mm3(Rs, off_R[..., k, :, :])
            Rs = mm3(R_off, axis_angle_to_mat(axes[..., k, :], angles[..., k]))
            if need_vel:
                W1 = W + mv3(R_off, axes[..., k, :]) * speed[..., k: k + 1]
                V = V + torch.cross(W, P1 - P, dim=-1)
                W = W1
            P = P1
        delta = mv3(Rs, t.fixed_pos[self.body][..., roles, :])
        Rf = mm3(Rs, t.fixed_rot[self.body][..., roles, :, :])
        if not need_vel:
            return P + delta, Rf, None, None
        return P + delta, Rf, V + torch.cross(W, delta, dim=-1), W

    def pose(self, R, q, tracked):
        zero = torch.zeros_like(R[..., 0])
        return self.forward(zero, R, zero, zero, q, q, tracked, need_vel=False)[:2]


# ---- the pelvis frame (interface.pelvis) of every body ---------------------------------------------------------------

def pelvis_rotation(kin, J: int) -> torch.Tensor:
    """C[body] = R_role0(q = 0)^T for a unit root attitude: (bodies, 3, 3)."""
    n, dev = kin.cols.shape[0], kin.cols.device
    eye = torch.eye(3, device=dev).expand(n, 3, 3).contiguous()
    R0 = kin.bind(torch.arange(n, device=dev)).pose(eye, torch.zeros(n, J, device=dev), [0])[1][:, 0]
    return R0.transpose(-1, -2).contiguous()


def hip_offset(kin, C: torch.Tensor, J: int) -> torch.Tensor:
    """d[body] (bodies, 3): midpoint of the two hip centres minus the role-0 origin, in the pelvis frame, at the
    canonical zero pose. Joint anchors by the recursion of canonmimic.trainer.kinematics.Kinematics.forward along the
    tracked paths to the foot roles (3 = left, 6 = right). Raises when the hip midpoint moves relative to role 0 while
    the other joints move (role 0 would not be the link the legs hang from)."""
    n, dev = kin.cols.shape[0], kin.cols.device
    ids = {side: torch.tensor([i for i, x in enumerate(SLOTS) if x.startswith(side + "_hip_")], device=dev)
           for side in ("left", "right")}
    if any(len(v) != 3 for v in ids.values()):
        raise ValueError(f"canonical hip slots {ids}")
    hip_slots = torch.cat(list(ids.values()))
    z3, eye = torch.zeros(n, 3, device=dev), torch.eye(3, device=dev).expand(n, 3, 3).contiguous()
    all_bodies = torch.arange(n, device=dev)

    def anchors(role, q):
        cols, sign = kin.cols[:, role], kin.sign[:, role]
        ang = q.gather(-1, cols) * sign + kin.offset[:, role]
        p, R, out = z3, eye, []
        for lv in range(cols.shape[-1]):
            p = p + mv3(R, kin.pos[:, role, lv])
            R = mm3(mm3(R, kin.rot[:, role, lv]), axis_angle_to_mat(kin.axis[:, role, lv], ang[:, lv]))
            out.append(p)
        return torch.stack(out, 1)

    def offset(q):
        cen = []
        for role, side in ((3, "left"), (6, "right")):
            hip = (kin.sign[:, role] != 0) & torch.isin(kin.cols[:, role], ids[side])
            if int(hip.sum(-1).min()) < 1:
                raise ValueError(f"a body has no mapped {side} hip joint on the path to its foot role")
            w = hip.float().unsqueeze(-1)
            cen.append((anchors(role, q) * w).sum(1) / w.sum(1))
        P0, R0, _, _ = kin.bind(all_bodies).forward(z3, eye, None, None, q, None, [0], need_vel=False)
        Rp = mm3(R0[:, 0], C)
        return mv3(Rp.transpose(-1, -2), (cen[0] + cen[1]) / 2 - P0[:, 0])

    d0 = offset(torch.zeros(n, J, device=dev))
    # its own generator: the training's random stream is untouched
    g = torch.Generator(device=dev).manual_seed(0)
    worst = 0.0
    for _ in range(4):
        q = 0.6 * torch.randn(n, J, device=dev, generator=g)
        q[:, hip_slots] = 0.0
        worst = max(worst, float((offset(q) - d0).abs().max()))
    if not worst < 1e-4:
        raise ValueError(f"the hip midpoint moves by {worst:.3g} m relative to tracked role 0 when the other joints "
                         "move: role 0 is not the link the legs are attached to on some body")
    return d0.contiguous()


def pelvis_frames(motion, J: int):
    """(C, d) of every body, computed once per motion library with TF32 off and kept on it."""
    if getattr(motion, "pelvis_C", None) is None:
        if not hasattr(motion.kin, "bind"):
            raise ValueError("pelvis frames need the multi-body kinematics (BodyFK)")
        tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        try:
            motion.pelvis_C = pelvis_rotation(motion.kin, J)
            motion.pelvis_d = hip_offset(motion.kin, motion.pelvis_C, J)
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
    return motion.pelvis_C, motion.pelvis_d
