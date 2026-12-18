"""What the policy is told about a body: 27 numbers per canonical slot, and the action scale per joint.

Every number is defined by one physical rule instead of a maker's convention:

  pose       the canonical zero pose (every mapped joint at canonical angle 0, i.e. robot angle = the joint map's
             offset; joints no slot drives at their default position);
  frame      the pelvis frame: the axes of the floating root with the joints between root and pelvis at canonical 0,
             origin at the midpoint of the two hip centres (a hip / ankle centre is the mean anchor of the leg's
             mapped hip / ankle joints);
  length     the leg length L: hip centre to ankle centre at the canonical zero pose, mean of both legs;
  tree       rooted at the pelvis: a joint moves the side away from the pelvis (its "far side"), and its axis is
             written for the rotation of that side under a positive canonical angle;
  motors     ratios with a physical meaning: M = total mass, g = 9.81, t_d = (kd + passive damping) / kp.

Columns:
   0-2  (joint anchor - hip midpoint) / L, pelvis frame
   3-5  joint axis, pelvis frame, far-side convention
   6    number of child joints in the pelvis-rooted tree - 1
   7    0 (the default pose is in no input or output)
   8    log10(torque limit / (M g L) / 0.15)
   9    0 (velocity limit: not applied by the simulator)
  10    0 (passive damping is folded into column 17)
  11    armature / (armature + inertia of the far side about the axis), in [0, 1)
  12-13 0 (spring stiffness, friction loss)
  14-15 canonical joint limits / 4.6, sorted
  16    log10(kp / (M g L) / 0.10)
  17    log10(t_d / 0.0637 s)
  18    action scale / 0.4 - 1
  19    M / 85 kg - 1
  20    L / 0.7 m - 1
  21-22 0
  23    mass of the far side / M
  24    distance of the far side's centre of mass from the axis / L
  25    inertia of the far side about the axis / (M L^2)
  26    reach (farthest geometry point of the far side from the anchor) / L
The constants 0.15, 0.10, 0.0637 s and 0.7 m only centre the columns. The layout keeps the 23 columns of URMA's joint
description (Bohlinger et al., "One Policy to Run Them All", CoRL 2024) plus four columns of our own (moved mass, lever
arm, inertia about the axis, reach); the URMA columns that are not used are 0 for every body.

Action scale: one constant per joint role, the same for every robot and body (left and right share it), from
``ACTION_SCALE``.
"""

from __future__ import annotations

import mujoco
import numpy as np

from .joints import SLOTS

G = 9.81
REF_TORQUE, REF_KP, REF_TD, REF_LEG = 0.15, 0.10, 0.0637, 0.7
ZERO_COLUMNS = (7, 9, 10, 12, 13, 21, 22)
COLUMNS = 27

# Action scale (rad per unit of policy output) of each joint role: the median over the 15 training robots of
# BeyondMimic's 0.25 * torque limit / kp, rounded to 3 decimals.
ACTION_SCALE = {
    "hip_pitch": 0.275, "hip_roll": 0.3, "hip_yaw": 0.333, "knee": 0.289, "ankle_pitch": 0.426, "ankle_roll": 0.334,
    "waist_yaw": 0.292, "waist_roll": 0.24, "waist_pitch": 0.24, "shoulder_pitch": 0.338, "shoulder_roll": 0.336,
    "shoulder_yaw": 0.336, "elbow": 0.231, "wrist_roll": 0.338, "wrist_pitch": 0.312, "wrist_yaw": 0.312,
}


def role(slot: str) -> str:
    """left_hip_pitch_joint -> hip_pitch."""
    for side in ("left_", "right_"):
        if slot.startswith(side):
            slot = slot[len(side):]
    return slot.removesuffix("_joint")


def _through_float32(value: float, scale: float) -> float:
    """``value`` after a round trip through float32(value / scale - 1): a relative change within 2e-5, part of how the
    motor columns are computed."""
    return (float(np.float32(value / scale - 1.0)) + 1.0) * scale


def describe(model: mujoco.MjModel, joints, q0, mask, index, sign, offset, root: str, pelvis: str, motors: dict,
             scale) -> tuple[np.ndarray, dict]:
    """(description [29, 27] float32, info) of one body.

    model: the body's compiled model; joints: its hinge joints in model order; q0: their default position (float32;
    only joints no slot drives use it); mask / index / sign / offset: the joint map (q_canonical = sign (q - offset));
    root / pelvis: the floating root body and the pelvis-role body; motors: {joint: {kp, kd, torque_limit}};
    scale: action scale per joint (float32)."""
    S = len(SLOTS)
    hinge, free = int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_FREE)
    jid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in joints]
    if min(jid) < 0:
        raise ValueError(f"joints not in the body's model: {[n for n, i in zip(joints, jid) if i < 0]}")
    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    for k in range(model.njnt):
        adr, t = int(model.jnt_qposadr[k]), int(model.jnt_type[k])
        if t == free:
            data.qpos[adr:adr + 7] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        elif t != hinge:
            raise ValueError(f"joint {k} of the model is neither free nor hinge")
    for i, j in enumerate(jid):
        data.qpos[int(model.jnt_qposadr[j])] = float(q0[i])
    slots = [s for s in range(S) if bool(mask[s])]
    nat = {s: jid[int(index[s])] for s in slots}
    slot_of = {j: s for s, j in nat.items()}
    if len(slot_of) != len(slots):
        raise ValueError("one joint drives two slots")
    for s in slots:
        data.qpos[int(model.jnt_qposadr[nat[s]])] = float(offset[s])  # canonical zero
    mujoco.mj_forward(model, data)
    root_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, root)
    pel = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, pelvis)
    if root_id < 0 or pel < 0:
        raise ValueError(f"bodies {root!r} / {pelvis!r} not in the model")
    nb = model.nbody
    anc = np.zeros((nb, nb), bool)  # anc[a, b]: a is b or an ancestor of b
    for b in range(nb):
        k = b
        while True:
            anc[k, b] = True
            if k == 0:
                break
            k = int(model.body_parentid[k])
    robot = anc[root_id].copy()
    if not robot[pel]:
        raise ValueError(f"{pelvis} is not below {root}")
    # The root attitude is the identity and the joints between root and pelvis are at canonical 0, so the pelvis
    # frame's axes are the world axes here.

    def centre(side, key):
        ids = [nat[s] for s in slots if SLOTS[s].startswith(f"{side}_{key}")]
        if not ids:
            raise ValueError(f"no mapped {side} {key} joint")
        return np.mean([data.xanchor[j] for j in ids], axis=0)

    hip = {sd: centre(sd, "hip_") for sd in ("left", "right")}
    ank = {sd: centre(sd, "ankle_") for sd in ("left", "right")}
    o = 0.5 * (hip["left"] + hip["right"])
    weld = model.body_weldid  # links without a joint between them are one link
    for s in slots:  # the legs hang from the pelvis link: only hip joints between the two
        if "_hip_" in SLOTS[s]:
            b = int(model.jnt_bodyid[nat[s]])
            while weld[b] not in (0, weld[pel]):
                adr, num = int(model.body_jntadr[b]), int(model.body_jntnum[b])
                if other := [j for j in range(adr, adr + num) if j not in slot_of or "_hip_" not in SLOTS[slot_of[j]]]:
                    raise ValueError(f"{pelvis} is not the link the legs hang from: {model.joint(other[0]).name}, "
                                     "which plays no hip joint, lies between the two")
                b = int(model.body_parentid[b])
            if weld[b] != weld[pel]:
                raise ValueError(f"{pelvis} is not the link the legs hang from")
    L = 0.5 * float(np.linalg.norm(hip["left"] - ank["left"]) + np.linalg.norm(hip["right"] - ank["right"]))
    if not 0.2 < L < 1.5:
        raise ValueError(f"leg length {L} m")
    M = float(model.body_subtreemass[root_id])
    out = np.zeros((S, COLUMNS), np.float32)
    far, inv, size, bad = {}, {}, {}, []
    for s in slots:
        j = nat[s]
        name = joints[int(index[s])]
        bj = int(model.jnt_bodyid[j])
        inv[s] = bool(anc[bj, pel])  # the pelvis hangs below this joint: the far side is the parent's side
        far[s] = robot & (~anc[bj] if inv[s] else anc[bj])
        size[s] = int(far[s].sum())
        p = data.xanchor[j].copy()
        a = float(sign[s]) * data.xaxis[j] * (-1.0 if inv[s] else 1.0)
        bs = np.flatnonzero(far[s])
        mb, cb = model.body_mass[bs], data.xipos[bs]
        msum = float(mb.sum())
        com = (mb[:, None] * cb).sum(0) / max(msum, 1e-9)

        def perp(v):
            return v - (v @ a) * a

        inertia = 0.0
        for b, m_b, c_b in zip(bs, mb, cb):
            R = data.ximat[b].reshape(3, 3)
            inertia += float(a @ (R @ np.diag(model.body_inertia[b]) @ R.T) @ a + m_b * np.linalg.norm(perp(c_b - p)) ** 2)
        gs = np.flatnonzero(np.isin(model.geom_bodyid, bs))
        reach = max((float(np.linalg.norm(data.geom_xpos[g] - p) + model.geom_rbound[g]) for g in gs), default=0.0)
        dof = int(model.jnt_dofadr[j])
        mo = motors[name]
        tau = _through_float32(float(mo["torque_limit"]), 500.0)
        damp = max(_through_float32(float(model.dof_damping[dof]), 5.0), 0.0)
        arm = max(_through_float32(float(model.dof_armature[dof]), 0.1), 0.0)
        kp, kd = _through_float32(float(mo["kp"]), 50.0), _through_float32(float(mo["kd"]), 1.0)
        if not (tau > 0 and kp > 0 and kd + damp > 0):
            bad.append((SLOTS[s], tau, kp, kd, damp))
            continue
        lo, hi = (np.float32(x / 4.6) for x in model.jnt_range[j])
        off = np.float32(offset[s]) / np.float32(4.6)
        sg = np.float32(sign[s])
        out[s, 0:3] = (p - o) / L
        out[s, 3:6] = a
        out[s, 8] = np.log10(tau / (M * G * L) / REF_TORQUE)
        out[s, 11] = arm / (arm + inertia) if arm + inertia > 0 else 0.0
        out[s, 14:16] = np.sort([sg * (lo - off), sg * (hi - off)])
        out[s, 16] = np.log10(kp / (M * G * L) / REF_KP)
        out[s, 17] = np.log10((kd + damp) / kp / REF_TD)
        out[s, 18] = np.float32(float(np.float32(scale[int(index[s])])) / 0.4 - 1.0)
        out[s, 19] = M / 85.0 - 1.0
        out[s, 20] = L / REF_LEG - 1.0
        out[s, 23] = msum / M
        out[s, 24] = np.linalg.norm(perp(com - p)) / L
        out[s, 25] = inertia / (M * L * L)
        out[s, 26] = reach / L
    if bad:
        raise ValueError(f"non-positive torque limit / kp / kd + damping on {bad[:4]}")
    # child joints in the pelvis-rooted tree: the parent of a joint is the nearest joint whose far side contains its own
    kids = {s: 0 for s in slots}
    for s in slots:
        best = None
        for t in slots:
            if t == s or (far[s] & ~far[t]).any():
                continue
            if size[t] == size[s]:  # the same far side: two joints of one body; the one nearer the pelvis is the parent
                if int(model.jnt_bodyid[nat[t]]) != int(model.jnt_bodyid[nat[s]]):
                    continue
                if not ((nat[t] > nat[s]) if inv[s] else (nat[t] < nat[s])):
                    continue
            key = (size[t], nat[t] if inv[t] else -nat[t])
            if best is None or key < best[0]:
                best = (key, t)
        if best is not None:
            kids[best[1]] += 1
    for s in slots:
        out[s, 6] = kids[s] - 1.0
    if not np.isfinite(out).all():
        raise ValueError("non-finite entries in the description")
    norms = np.linalg.norm(out[slots, 3:6], axis=-1)
    if np.abs(norms - 1).max() > 1e-4:
        raise ValueError(f"axis norms {norms.min()} .. {norms.max()}")
    if np.any(out[:, list(ZERO_COLUMNS)] != 0):
        raise ValueError(f"columns {ZERO_COLUMNS} must be 0")
    info = {"leg": L, "mass": M, "pelvis_rotation": data.xmat[pel].reshape(3, 3).T.copy(),
            "pelvis_offset": o - data.xpos[pel]}
    return out, info
