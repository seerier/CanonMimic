"""One SOMA calibration rule for every body, derived from the body's own model (no per-robot preset).

Correspondence: a body's 14 tracked links are in the shared role order (root, left hip / knee / foot, right hip /
knee / foot, torso, left shoulder / elbow / hand, right ...), so each takes the SOMA joint of its role.
derive(): forward kinematics of the body's model.xml at the zero pose only. The rows set RoboKit's offsets per tracked
link (target = R_joint R_off p_off + scaled joint position): legs, trunk and pelvis R_off = R_joint(rest)^T
R_link(zero pose), p_off = 0; arm rows are position-only (a human arm frame turns with pronation that robot links do
not share). The targets themselves carry the robot's proportions (chain_targets): limbs keep the human bone's direction
with the robot's segment length; the rigid parts of pelvis and chest are the robot's own offsets.
config(): RoboKit's G1 preset terms made robot-generic (uniform joint-limit mask and smoothness); with arm_rest also a
rest pose for the arm joints in the solver's nullspace and anatomical arm bounds intersected with the model's limits.
A body's folder holds model.xml (its simulator model), model_ik.xml (the same without the free joint), meta.json
{tracked, hinges, slots} (canonmimic.retarget.models writes them) and soma_calib.json (derive writes it)."""

from __future__ import annotations

import copy
import dataclasses
import json
import os
import re
import warnings
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROLE = ("pelvis", "left_hip", "left_knee", "left_foot", "right_hip", "right_knee", "right_foot", "spine3",
        "left_shoulder", "left_elbow", "left_wrist", "right_shoulder", "right_elbow", "right_wrist")
# position / orientation weight per role: the G1 preset's, arm positions x 10 with smoothness 5 so that the
# smoothness term does not hold the arms back
WEIGHT = {"pelvis": (30.0, 2.0), "spine3": (0.7, 5.0), "hip": (1.5, 0.15), "knee": (1.0, 1.0), "foot": (30.0, 2.0),
          "shoulder": (15.0, 0.15), "elbow": (10.0, 1.0), "wrist": (20.0, 1.2)}
SMOOTH = 5.0
HEIGHT = 1.7  # height of the SOMA calibration body
# rest weights of the arm joints in the nullspace (shoulder yaw and wrist are free there; the elbow is fixed by the
# shoulder-wrist distance and gets none; legs, waist and unmapped joints get none)
REST_WEIGHTS = {"shoulder_yaw": 1.2, "shoulder_roll": 0.6, "shoulder_pitch": 0.7, "wrist": 1.5}
# anatomical arm bounds in canonical slot coordinates, intersected with the model's limits: they keep a wide-limit
# shoulder out of its 180-degree flipped twin (pitch +- pi, pi - roll), the elbow out of hyperextension (> 1.68) and
# the shoulder pitch from behind the back (> 1.15)
ANAT_BOUNDS = {
    "shoulder_pitch": (-2.85, 1.15),
    "left_shoulder_roll": (-0.50, 1.65),
    "right_shoulder_roll": (-1.65, 0.50),
    "shoulder_yaw": (-1.70, 1.70),
    "elbow": (-1.50, 1.68),
    "wrist": (-1.50, 1.50),
}
PARENT = {"left_hip": "pelvis", "left_knee": "left_hip", "left_foot": "left_knee", "spine3": "pelvis",
          "left_shoulder": "spine3", "left_elbow": "left_shoulder", "left_wrist": "left_elbow"}
PARENT.update({k.replace("left", "right"): v.replace("left", "right") for k, v in PARENT.items()})
RIGID = ("left_hip", "right_hip", "spine3", "left_shoulder", "right_shoulder")  # parts of the pelvis / chest
LIMB_LEG = ("left_knee", "left_foot", "right_knee", "right_foot")
# Foot level switch (on by default). SOMA's rest skeleton, which derive() takes as "foot flat" for the foot rows, holds
# the foot about 10 deg toes-down against a standing person (ankle -> toe-base line 21.5 deg below horizontal at the
# rest, 11.3 deg in still standing frames of the training motions), so a standing reference foot inherits about 10 deg
# toes-up. With the switch on, the foot rows take the rest foot pitched toes-up by FOOT_REST_PITCH_DEG, so that a
# standing foot maps to the link's zero-pose (flat) orientation. The value is the median over 1,500 random training
# clips (BONES-SEED, mirrored takes left out) of each clip's median foot pitch against the rest on frames whose ankle is
# within 3 cm of the clip's lowest, both feet (left 9.9, right 10.2; still standing 10.2 / 10.4; walking stance 9.3 /
# 9.6; per actor sd 1.9 over 105 actors). It is one of the recipe's retarget.corrections (on in every recipe but
# configs/paper.json); canonmimic.launch and canonmimic.retarget.references pass it to the calibration and to the
# retargeting processes as --level-feet.
FOOT_REST_PITCH_DEG = 10.0
# derive() warns when a foot's sole is pitched more than this at the zero pose (sole_pitch_deg). The 15 training
# robots and their generated bodies: at most 1.7 deg.
SOLE_TILT_WARN_DEG = 3.0


def foot_pitch_deg(level: bool) -> float:
    """Toes-up pitch added to the rest foot of the foot rows: FOOT_REST_PITCH_DEG with level feet, else 0."""
    return FOOT_REST_PITCH_DEG if level else 0.0


def level_foot(R_rest: Rotation, deg: float) -> Rotation:
    """The rest foot (turned to face +x, left +y) pitched toes-up by `deg`: a turn about -y in the world frame."""
    return Rotation.from_euler("y", -deg, degrees=True) * R_rest


def check_foot_level(calib: dict, where, level: bool) -> None:
    """Refuse a soma_calib.json derived with another foot pitch than the retargeting asks for (it is not derived again
    on its own)."""
    have, want = float(calib.get("foot_rest_pitch_deg", 0.0)), foot_pitch_deg(level)
    if abs(have - want) > 1e-9:
        raise SystemExit(f"{where}: soma_calib.json was derived with foot_rest_pitch_deg {have}, the retargeting asks "
                         f"for {want} (--level-feet, the recipe's retarget.corrections): start a new run folder; its "
                         "retargeted libraries were made with the old calibration too")


def _rest_category(slot: str | None) -> str:
    if not slot:
        return "other"
    name = slot.lower()
    if re.search(r"(?:^|_)wrist(?:_|$)|(?:^|_)hand_roll(?:_|$)", name):
        return "wrist"
    if re.search(r"(?:^|_)elbow(?:_|$)", name):
        return "elbow"
    axis = re.search(r"(?:^|_)shoulder_(pitch|roll|yaw)(?:_|$)", name)
    if axis:
        return "shoulder_" + axis[1]
    return "other"


def _anat_key(slot: str | None) -> str | None:
    if not slot:
        return None
    cat = _rest_category(slot)
    if cat == "shoulder_roll":
        low = slot.lower()
        if low.startswith("left_"):
            return "left_shoulder_roll"
        if low.startswith("right_"):
            return "right_shoulder_roll"
    return cat if cat in ANAT_BOUNDS else None


def slot_transforms(meta: dict) -> dict[str, tuple[str, float, float]]:
    """Joint name -> (canonical slot, sign, offset), canonical = sign * (joint - offset); locked joints (slot None) and
    joints outside the hinges are left out."""
    hinges = set(meta["hinges"])
    return {row["joint"]: (row["slot"], float(row.get("sign", 1.0)), float(row.get("offset", 0.0)))
            for row in meta["slots"] if row.get("slot") is not None and row.get("joint") in hinges}


def anatomical_limits(ik_xml: Path, hinges: list[str], tr: dict, name: str = "") -> np.ndarray:
    """The model's hinge limits intersected with the anatomical arm bounds ([-pi, pi] for an unlimited joint); also
    checks that model_ik.xml's hinge order is meta["hinges"] (RoboKit's per-joint arrays index that order)."""
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(ik_xml))
    xml_hinges = []
    for j in range(m.njnt):
        jtype = int(m.jnt_type[j])
        if jtype == mujoco.mjtJoint.mjJNT_FREE:
            continue
        if jtype != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError(f"{name}: unsupported non-hinge joint {m.joint(j).name!r} in {ik_xml}")
        xml_hinges.append(m.joint(j).name)
    if xml_hinges != list(hinges):
        raise ValueError(f"{name}: model_ik.xml hinge order differs from meta['hinges']")
    lim = np.empty((len(hinges), 2), dtype=np.float32)
    for i, j in enumerate(hinges):
        jid = m.joint(j).id
        nlo, nhi = float(m.jnt_range[jid, 0]), float(m.jnt_range[jid, 1])
        if not m.jnt_limited[jid] or nlo >= nhi:
            nlo, nhi = -np.pi, np.pi
        if j in tr:
            slot, sgn, off = tr[j]
            key = _anat_key(slot)
            if key is not None:
                clo, chi = ANAT_BOUNDS[key]
                a0, a1 = off + sgn * clo, off + sgn * chi
                alo, ahi = min(a0, a1), max(a0, a1)
                lo, hi = max(nlo, alo), min(nhi, ahi)
                if lo < hi - 0.1:
                    nlo, nhi = lo, hi
                else:
                    warnings.warn(f"{name}/{j} ({slot}): anatomical bound [{alo:.2f}, {ahi:.2f}] barely overlaps the "
                                  f"model's [{nlo:.2f}, {nhi:.2f}]; keeping the model's limits", RuntimeWarning,
                                  stacklevel=2)
        lim[i] = (nlo, nhi)
    return lim


def rest_spec(hinges: list[str], tr: dict, lim: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    weights = np.zeros(len(hinges), dtype=np.float32)
    rest_q = np.zeros(len(hinges), dtype=np.float32)
    for i, j in enumerate(hinges):
        if j not in tr:
            continue  # unmapped or locked joint: no rest weight, the model's limits
        slot, _, off = tr[j]
        cat = _rest_category(slot)
        w = 0.0 if cat == "elbow" else REST_WEIGHTS.get(cat, 0.05)
        if w > 0.0:
            weights[i] = w
            rest_q[i] = float(np.clip(off, lim[i, 0], lim[i, 1]))
    return rest_q, weights


def _weight(joint: str) -> tuple[float, float]:
    return WEIGHT.get(joint) or WEIGHT[joint.split("_", 1)[1]]


def _quat(R: Rotation) -> np.ndarray:
    return R.as_quat()[[3, 0, 1, 2]].astype(np.float32)


def _rot(wxyz) -> Rotation:
    w = np.asarray(wxyz, np.float64)
    return Rotation.from_quat(w[[1, 2, 3, 0]])


def rest_human(seed: Path | None = None) -> dict[str, tuple[np.ndarray, Rotation]]:
    """{RoboKit human joint: (position m, rotation)} of SOMA's rest skeleton, Z-up."""
    from canonmimic.retarget.bvh import SOMA_TO_ROBOKIT, rest_pose
    from canonmimic.retarget.soma import seed_root

    skeleton = rest_pose(Path(seed or seed_root()))
    return {role: (skeleton[name][0].astype(np.float64), Rotation.from_matrix(skeleton[name][1].astype(np.float64)))
            for name, role in SOMA_TO_ROBOKIT.items()}


def config(folder: Path, calib: dict | None = None, fps: float = 50.0, arm_rest: bool = False):
    """RoboKit online config of the body in `folder` from its soma_calib.json (or `calib`)."""
    from robokit.helpers.humanoid_retargeting.config import HumanoidContext, LinkMapping
    from robokit.helpers.humanoid_retargeting.presets.g1 import g1
    from robokit.terms.dense.configuration_task import ConfigurationTask
    from robokit.terms.dense.frame_task import FrameTask
    from robokit.terms.dense.position_limit import PositionLimit

    d = Path(folder)
    meta = json.loads((d / "meta.json").read_text())
    calib = calib if calib is not None else json.loads((d / "soma_calib.json").read_text())
    rows = calib["rows"]
    n = len(meta["hinges"])
    mapping = {r["link"]: LinkMapping(r["joint"], np.asarray(r["p_off"], np.float32), np.asarray(r["R_off"], np.float32))
               for r in rows}
    pw = {r["link"]: float(r["w"][0]) for r in rows}
    ow = {r["link"]: float(r["w"][1]) for r in rows}
    if arm_rest:
        tr = slot_transforms(meta)
        arm_limits = anatomical_limits(d / "model_ik.xml", meta["hinges"], tr, name=d.name)
        rest_q, rest_w = rest_spec(meta["hinges"], tr, arm_limits)
    terms = []
    for term in g1.terms:
        if isinstance(term, FrameTask) and term.name == "target":
            term = FrameTask(frame_index=HumanoidContext.TARGET_LINKS, T_world_target=HumanoidContext.TARGETS,
                             position_weight=pw, orientation_weight=ow, name="target")
        elif arm_rest and isinstance(term, ConfigurationTask) and term.name == "rest":
            term = ConfigurationTask(rest_q=rest_q, weight=rest_w, name="rest")
        else:
            term = copy.copy(term)
            if isinstance(term, PositionLimit):
                term.mask = None  # the preset's mask names G1 joints; uniform on any robot
                if arm_rest:
                    term.joint_limits = arm_limits
            if type(term).__name__ == "SmoothnessTask":
                term.weight = [SMOOTH] * n
        terms.append(term)
    return dataclasses.replace(g1, terms=terms, urdf_path=str(d / "model_ik.xml"), collision_spheres_path=None,
                               human_root_name="pelvis", human_height_assumption=HEIGHT, ground_height=0.0,
                               scale_table=dict(calib["scale"]), link_mapping=mapping, velocity_limit_dt=1.0 / fps,
                               velocity_limit_override=[12.0] * n)


def _fk(folder: Path, q: np.ndarray, links: list[str]):
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(Path(folder) / "model.xml"))
    d = mujoco.MjData(m)
    hinges = json.loads((Path(folder) / "meta.json").read_text())["hinges"]
    d.qpos[:3], d.qpos[3:7] = q[:3], q[3:7]
    d.qpos[[m.jnt_qposadr[m.joint(j).id] for j in hinges]] = q[7:]
    mujoco.mj_kinematics(m, d)
    ids = [m.body(b).id for b in links]
    return d.xpos[ids].copy(), [Rotation.from_quat(d.xquat[i][[1, 2, 3, 0]]) for i in ids], m, d


def _shape_points(m, d, g) -> np.ndarray:
    """Points on geom g's surface in the world frame: a mesh's vertices, a box's corners, rings of the round shapes."""
    import mujoco

    t, s, G = m.geom_type[g], m.geom_size[g], mujoco.mjtGeom
    a = np.linspace(0.0, 2 * np.pi, 48, endpoint=False)
    ring = np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], -1)
    if t == G.mjGEOM_MESH:
        i = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
    elif t == G.mjGEOM_BOX:
        v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * s
    elif t in (G.mjGEOM_SPHERE, G.mjGEOM_ELLIPSOID, G.mjGEOM_CAPSULE):
        u = np.concatenate([np.roll(ring, k, 1) for k in range(3)])  # three great circles
        u = np.concatenate([u, np.array([[0, 0, 1], [0, 0, -1], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]])])
        v = u * (s if t == G.mjGEOM_ELLIPSOID else s[0])
        if t == G.mjGEOM_CAPSULE:  # the two caps; the side's lowest line lies between their lowest points
            v = np.concatenate([v + [0, 0, s[1]], v - [0, 0, s[1]]])
    elif t == G.mjGEOM_CYLINDER:
        v = np.concatenate([ring * s[0] + [0, 0, s[1]], ring * s[0] - [0, 0, s[1]]])
    else:  # plane, height field
        return np.zeros((0, 3))
    return v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]


def sole_pitch_deg(m, d, link: str) -> float:
    """Pitch of a foot's sole in the pose of `d` (deg, + = toes up): the line through the lowest point of the rear
    and of the front quarter of the colliding geometry of `link` and of the links below it (its visible geometry when
    nothing collides), along the world x axis (the robot's heading at the zero pose)."""
    b0 = m.body(link).id
    below = {b0} | {b for b in range(m.nbody) if any(p == b0 for p in _ancestors(m, b))}
    geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in below]
    hit = [g for g in geoms if m.geom_contype[g] or m.geom_conaffinity[g]]
    pts = [_shape_points(m, d, g) for g in (hit or geoms)]
    p = np.concatenate(pts) if pts else np.zeros((0, 3))
    if len(p) < 2:
        return 0.0
    lo, hi = p[:, 0].min(), p[:, 0].max()
    q = (hi - lo) / 4 + 1e-9  # a point on a quarter's edge counts on both sides alike
    rear, front = p[p[:, 0] <= lo + q], p[p[:, 0] >= hi - q]
    r, f = rear[rear[:, 2].argmin()], front[front[:, 2].argmin()]
    return float(np.degrees(np.arctan2(f[2] - r[2], f[0] - r[0])))


def _ancestors(m, b: int):
    while b > 0:
        b = m.body_parentid[b]
        yield b


def chain_targets(T: np.ndarray, calib: dict) -> tuple[np.ndarray, float]:
    """Human frames T [..., 14 (ROLE), 7] (position, wxyz) -> target positions in the robot's proportions, and the root
    scale (the robot's thigh + shank over the human's). Limbs keep the human bone's direction with the robot's
    segment length; the rigid parts of pelvis and chest (pelvis -> hips, pelvis -> torso, torso -> shoulders) are the
    robot's own offsets turned with the pelvis / torso target orientation; the pelvis moves by the root scale."""
    at = {j: k for k, j in enumerate(ROLE)}
    P = np.asarray(T[..., :3], np.float64)
    flat = P.reshape(-1, len(ROLE), 3)
    seg, rigid = calib["seg"], calib["rigid"]
    bone = {j: np.median(np.linalg.norm(flat[:, at[j]] - flat[:, at[PARENT[j]]], axis=-1)) for j in PARENT}
    s_root = sum(seg[j] for j in LIMB_LEG) / sum(bone[j] for j in LIMB_LEG)
    out = np.empty_like(P)
    out[..., 0, :] = P[..., 0, :] * s_root
    q = np.asarray(T[..., 3:7], np.float64)
    for j in ROLE[1:]:  # parents precede children in ROLE
        k, pk = at[j], at[PARENT[j]]
        if j in RIGID:
            r = rigid[j]
            R = Rotation.from_quat(q[..., pk, :].reshape(-1, 4)[:, [1, 2, 3, 0]]) * _rot(r["R_off_parent"])
            out[..., k, :] = out[..., pk, :] + R.apply(np.asarray(r["v"])).reshape(out[..., k, :].shape)
        else:
            out[..., k, :] = out[..., pk, :] + (P[..., k, :] - P[..., pk, :]) * (seg[j] / bone[j])
    return out, float(s_root)


def prepare(clip: dict, calib: dict) -> dict:
    """A decoded clip (T in ROLE order) -> the solve's input for this body: chain targets, height = HEIGHT (RoboKit's
    own height factor 1) and the root scale the finisher grounds with."""
    T = clip["T"].copy()
    T[..., :3], s_root = chain_targets(clip["T"], calib)
    return {**clip, "T": T.astype(np.float32), "height": HEIGHT, "root_scale": s_root}


def derive(folder: Path, seed: Path | None = None, level_feet: bool = False) -> dict:
    """Segment lengths, rigid trunk offsets and rows of the body in `folder`; writes soma_calib.json."""
    d = Path(folder)
    meta = json.loads((d / "meta.json").read_text())
    tracked = meta["tracked"]
    at = {j: k for k, j in enumerate(ROLE)}
    # SOMA's rest faces -y, the robot's zero pose +x: the rest is turned onto the robot's heading (a global turn of
    # the calibration pose cancels in the rows: R_off = R_joint^T R_link, p_off in the link frame)
    Rz = Rotation.from_euler("z", 90, degrees=True)
    human = {k: (Rz.apply(p), Rz * R) for k, (p, R) in rest_human(seed).items()}
    qz = np.zeros(7 + len(meta["hinges"]))
    qz[3] = 1.0
    pz, Rz0, m, data = _fk(d, qz, tracked)
    for side in ("left", "right"):  # derive() takes the zero pose as a level foot: say when the model's sole is not
        tilt = sole_pitch_deg(m, data, tracked[at[f"{side}_foot"]])
        if abs(tilt) > SOLE_TILT_WARN_DEG:
            warnings.warn(f"{d.name}: the {side} sole is pitched {tilt:+.1f} deg at the zero pose (+ = toes up). "
                          "The retargeting takes the zero pose as a level foot, so this body's standing feet will be "
                          "pitched by about as much: check the ankle's zero or the foot's collision geometry.",
                          stacklevel=2)
    seg = {j: float(np.linalg.norm(pz[at[j]] - pz[at[PARENT[j]]])) for j in PARENT}  # tracked-link distances
    # rigid trunk parts: the child's offset in the parent link's zero-pose frame and the parent row's rotation offset
    rigid = {j: {"v": Rz0[at[PARENT[j]]].inv().apply(pz[at[j]] - pz[at[PARENT[j]]]).tolist(),
                 "R_off_parent": _quat(human[PARENT[j]][1].inv() * Rz0[at[PARENT[j]]]).tolist()} for j in RIGID}
    Th = np.concatenate([np.stack([human[j][0] for j in ROLE]), np.stack([_quat(human[j][1]) for j in ROLE])], -1)
    hp, s_root = chain_targets(Th, {"seg": seg, "rigid": rigid})
    arm = [j.split("_", 1)[-1] in ("shoulder", "elbow", "wrist") for j in ROLE]
    foot = foot_pitch_deg(level_feet)
    rows = []
    for k, (link, joint) in enumerate(zip(tracked, ROLE)):
        w = list(_weight(joint))
        if arm[k]:
            w = [w[0], 0.0]
        R_h = level_foot(human[joint][1], foot) if foot and joint in ("left_foot", "right_foot") else human[joint][1]
        rows.append({"link": link, "joint": joint, "R_off": _quat(R_h.inv() * Rz0[k]).tolist(),
                     "p_off": [0.0, 0.0, 0.0], "w": w})
    ones = {j: 1.0 for j in ROLE}
    out = {"template": d.name, "rows": rows, "scale": ones, "seg": seg, "rigid": rigid, "rest_root_scale": s_root,
           "q_rest": qz.tolist(), "rest_twist_deg": 0.0, "rest_fit_m": 0.0}
    if foot:
        out["foot_rest_pitch_deg"] = foot  # absent when the switch is off
    part = d / "soma_calib.json.part"  # marks the body calibrated: written atomically
    part.write_text(json.dumps(out, indent=1))
    os.replace(part, d / "soma_calib.json")
    return out


def main(argv=None):
    """python -m canonmimic.retarget.calibration --models DIR BODY ...: soma_calib.json of every body that has none."""
    import argparse
    import time

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--seed-root", default="")
    ap.add_argument("--level-feet", action="store_true", help="the human rest foot pitched toes-up by "
                    "FOOT_REST_PITCH_DEG (the recipe's retarget.corrections)")
    ap.add_argument("bodies", nargs="+")
    a = ap.parse_args(argv)
    for b in a.bodies:
        if (a.models / b / "soma_calib.json").exists():
            continue
        t0 = time.time()
        derive(a.models / b, Path(a.seed_root) if a.seed_root else None, a.level_feet)
        print(f"[calibration] {b} {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
