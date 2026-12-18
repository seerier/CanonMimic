"""What a set of robots says about how humanoids vary: the ranges that new bodies are drawn from (body_generator.draw).

``measure`` reads one robot at the canonical zero pose: limb lengths and thicknesses, segment masses, hip tilts, the
axis order of hips, ankles and waist, and per joint range, default angle, damping, friction, armature, gains and torque
limit. ``fit`` turns the measurements of a set of robots into

  classes        how often each axis order occurs
  laws           what follows size: total mass, torso height, upper arm and foot length follow the leg length, the
                 torques of hip and knee follow mass x gravity x leg length (power laws)
  sizes          one Gaussian over everything else that describes a whole body, the deviations from the laws included
                 (29 coordinates, natural logarithms)
  motors         armature, stiffness and damping ratio of a joint = a pattern over the joints + the robot's level (one
                 of the 29 coordinates) + a deviation, with one Gaussian over the joints' deviations per quantity

and keeps the per-joint numbers and hip tilts of every robot, which are drawn robot by robot. Both Gaussians are drawn
wider than the robots are: their correlations are halved here, body_generator.draw takes 1.5 times the standard
deviation. The file keeps a matrix "root" with root root^T = the halved correlations, because a decomposition computed
again on another processor may be another one, and the same seed would then draw another body.

``ranges.json`` in this folder holds the ranges of the 15 training robots, which the bodies in ``bodies`` were drawn
from.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np

from .build import GROUPS, GT, Base, is_collision, part, robot_body

RANGES = Path(__file__).parent / "ranges.json"
GRAVITY = 9.81
LETTER = {"pitch": "P", "roll": "R", "yaw": "Y"}
FOLLOW_LEG = ("mass", "torso", "upper_arm", "foot")
FOLLOW_LOAD = ("hip", "knee")
WIDTHS = ("hip_w", "shoulder_w", "foot_w", "ankle_h", "forearm")
LIMBS = ("thigh", "shank", "upper_arm", "forearm")
SEGMENTS = ("thigh", "shank", "foot", "upper_arm", "forearm_hand")
MOTOR = ("armature", "kp", "zeta")  # zeta: damping ratio kd / (2 sqrt(kp armature))
QUANTITY = {"armature": "an armature", "kp": "a stiffness", "zeta": "a damping"}
SHRINK = 0.5


def corners(m, d, g):
    """Points that span a collision shape in the world: a mesh's vertices, a box's corners, the corners of the boxes
    around the two ends of a capsule or cylinder."""
    p, R, t, s = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), int(m.geom_type[g]), m.geom_size[g]
    if t == int(GT.mjGEOM_MESH):
        a, n = int(m.mesh_vertadr[m.geom_dataid[g]]), int(m.mesh_vertnum[m.geom_dataid[g]])
        return m.mesh_vert[a : a + n].astype(np.float64) @ R.T + p
    unit = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], np.float64)
    if t == int(GT.mjGEOM_SPHERE):
        return p + unit * s[0]
    if t in (int(GT.mjGEOM_BOX), int(GT.mjGEOM_ELLIPSOID)):
        return (unit * s[:3]) @ R.T + p
    if t in (int(GT.mjGEOM_CAPSULE), int(GT.mjGEOM_CYLINDER)):
        return np.concatenate([np.array([0.0, 0.0, z]) + unit * s[0] for z in (-s[1], s[1])]) @ R.T + p
    return p[None]


def measure(B: Base) -> dict:
    """The measurements of one robot (metres, kilograms, radians, canonical joint signs)."""
    m, d, left = B.m, B.d, B.ref["left_"]

    def points(slot):
        owned = set(B.bodies_owned_by(slot))
        pts = [corners(m, d, g) for g in range(m.ngeom) if int(m.geom_bodyid[g]) in owned and is_collision(m, g)]
        return np.concatenate(pts) if pts else None

    def thickness(slot, a, b):
        """90th percentile of the distance between the limb's axis a-b and its collision shapes; None without shapes."""
        P = points(slot)
        if P is None:
            return None
        u = (b - a) / np.linalg.norm(b - a)
        off = (P - a) - np.outer((P - a) @ u, u)
        return float(np.percentile(np.linalg.norm(off, axis=1), 90))

    hip, ankle, shoulder, elbow, hand = (np.asarray(left[k]) for k in ("hip0", "ankle0", "sh0", "elbow", "hand"))
    knee = B.anchor["left_knee_joint"]
    foot = points(B.chains[("left_", "ankle")][-1])
    foot = ankle[None] if foot is None else foot
    mass = B.ref["group_mass"]
    row = {"leg": B.ref["leg"], "share": left["len"]["thigh"] / B.ref["leg"], "mass": B.ref["total_mass"],
           "torso": B.ref["torso"], "hip_w": B.ref["hip_w"], "shoulder_w": B.ref["shoulder_w"],
           "upper_arm": left["len"]["upper_arm"], "forearm": left["len"]["forearm_hand"],
           "foot": float(np.ptp(foot[:, 0])), "foot_w": float(np.ptp(foot[:, 1])),
           "ankle_h": float(ankle[2] - foot[:, 2].min()),
           "thick": {"thigh": thickness(B.chains[("left_", "hip")][-1], hip, knee),
                     "shank": thickness("left_knee_joint", knee, ankle),
                     "upper_arm": thickness(B.chains[("left_", "shoulder")][-1], shoulder, elbow),
                     "forearm": thickness("left_elbow_joint", elbow, hand)},
           "mass_share": {k: mass["left_" + k] / mass["torso"] for k in SEGMENTS}}

    motors, joints = robot_body(B)["motors"], {}
    for slot, name in B.native.items():
        v, sign, offset = motors[name], B.sign[name], B.offset[name]
        limits = v["range"] if m.jnt_limited[B.jid[name]] else (-math.pi, math.pi)
        kp, kd, armature = float(v["kp"]), float(v["kd"]), v["armature"]
        joints[slot] = {"range": sorted(sign * (x - offset) for x in limits), "nominal": sign * (v["nominal"] - offset),
                        "damping": v["damping"], "frictionloss": v["frictionloss"], "armature": armature, "kp": kp,
                        "torque": float(v["torque_limit"]),
                        "zeta": kd / (2 * math.sqrt(kp * armature)) if min(kp, kd, armature) > 0 else None}
    row["joints"] = joints

    def order(key):
        return "".join(LETTER[s.split("_")[-2]] for s in B.chains[key])

    row["classes"] = {"hip": order(("left_", "hip")), "ankle": order(("left_", "ankle")),
                      "waist": order(("waist", "waist")), "wrist": len(B.chains[("left_", "wrist")])}

    def axis(slot):
        j = B.jid[B.native[slot]]
        return B.sign[B.native[slot]] * d.xaxis[j] / np.linalg.norm(d.xaxis[j])

    roll, pitch = axis("left_hip_roll_joint"), axis("left_hip_pitch_joint")
    # the angles of the left hip's roll axis about the lateral axis and of its pitch axis about the forward axis
    row["tilt"] = [math.atan2(-roll[2], roll[0]), math.atan2(pitch[2], pitch[1])]
    end = B.end_slot("left_", ("shoulder", "elbow", "wrist"))
    row["hand"] = points(end) is not None  # a robot without collision shapes there lends its hands to no body
    return row


def spread(X, names) -> dict:
    """Mean, standard deviation and the root of the halved correlations of the rows of X."""
    sd = X.std(0, ddof=1)
    R = np.corrcoef(np.where(sd > 0, (X - X.mean(0)) / np.where(sd > 0, sd, 1.0), 0.0).T)
    R = np.nan_to_num(R)  # a coordinate that is the same on every robot is correlated with none
    np.fill_diagonal(R, 1.0)
    w, V = np.linalg.eigh(SHRINK * R + (1 - SHRINK) * np.eye(len(R)))
    return {"names": list(names), "mean": X.mean(0).tolist(), "sd": sd.tolist(),
            "root": (V * np.sqrt(np.clip(w, 0, None))).tolist()}


def fit(rows: dict[str, dict]) -> dict:
    """The ranges of the robots {name: measure(Base)}; at least three."""
    robots = list(rows)
    if len(robots) < 3:
        raise ValueError(f"ranges need at least three robots, not {robots}")

    def own(robot, group):  # a group's joints: the left side's, or the waist's
        return [s for s in rows[robot]["joints"] if part(s) == group and (s.startswith("left_") or group == "waist")]

    def law(y, x):
        b, a = np.polyfit(np.log(x), np.log(y), 1)
        return {"a": float(a), "b": float(b)}

    leg = np.array([rows[r]["leg"] for r in robots])
    load = np.array([rows[r]["mass"] for r in robots]) * GRAVITY * leg
    torque = {r: {g: float(np.exp(np.mean([math.log(rows[r]["joints"][s]["torque"]) for s in own(r, g)
                                           if rows[r]["joints"][s]["torque"] > 0]))) for g in GROUPS} for r in robots}
    laws = {k: law([rows[r][k] for r in robots], leg) for k in FOLLOW_LEG}
    laws.update({f"torque_{g}": law([torque[r][g] for r in robots], load) for g in FOLLOW_LOAD})
    ratio = {}
    for r in robots:
        for g in GROUPS:
            for s in own(r, g):
                if rows[r]["joints"][s]["torque"] > 0:
                    ratio.setdefault(s, []).append(math.log(rows[r]["joints"][s]["torque"] / torque[r][g]))

    motors, level = {}, {}
    for q in MOTOR:  # log value = pattern[joint] + level[robot] + deviation
        seen = {(r, s): math.log(rows[r]["joints"][s][q]) for r in robots for g in GROUPS for s in own(r, g)
                if rows[r]["joints"][s][q] and rows[r]["joints"][s][q] > 0}
        if none := [r for r in robots if not any(o == r for o, _ in seen)]:
            raise ValueError(f"{', '.join(none)}: no joint has {QUANTITY[q]} above 0; set it in the robot's card")
        slots = sorted({s for _, s in seen})
        level[q] = dict.fromkeys(robots, 0.0)
        pattern = {s: float(np.mean([v for (_, t), v in seen.items() if t == s])) for s in slots}
        for _ in range(50):
            level[q] = {r: float(np.mean([v - pattern[s] for (o, s), v in seen.items() if o == r])) for r in robots}
            middle = float(np.mean(list(level[q].values())))
            level[q] = {r: v - middle for r, v in level[q].items()}
            pattern = {s: float(np.mean([v - level[q][r] for (r, t), v in seen.items() if t == s])) for s in slots}
        X = np.array([[seen.get((r, s), np.nan) - pattern[s] - level[q][r] for s in slots] for r in robots])
        X = np.where(np.isnan(X), np.nanmean(X, 0), X)  # a joint that a robot lacks: the others' mean
        motors[q] = {"pattern": pattern, **spread(X, slots)}

    def coordinates(i, r):
        o, size = rows[r], math.log(leg[i])
        c = {"log_leg": size, "log_share": math.log(o["share"])}
        c.update({f"res_{k}": math.log(o[k]) - (laws[k]["a"] + laws[k]["b"] * size) for k in FOLLOW_LEG})
        c.update({f"log_{k}": math.log(o[k]) for k in WIDTHS})
        c.update({f"log_thick_{k}": math.log(o["thick"][k]) if o["thick"][k] else np.nan for k in LIMBS})
        c.update({f"log_share_{k}": math.log(o["mass_share"][k]) for k in SEGMENTS})
        for g in FOLLOW_LOAD:
            t = laws[f"torque_{g}"]
            c[f"res_torque_{g}"] = math.log(torque[r][g]) - (t["a"] + t["b"] * math.log(load[i]))
        c.update({f"log_torque_{g}": math.log(torque[r][g]) for g in GROUPS if g not in FOLLOW_LOAD})
        c.update({f"family_{q}": level[q][r] for q in MOTOR})
        return c

    C = [coordinates(i, r) for i, r in enumerate(robots)]
    X = np.array([list(c.values()) for c in C])
    bare = [n for n, column in zip(C[0], X.T) if np.isnan(column).all()]
    if bare:
        raise ValueError(f"none of {robots} has a collision shape to measure {bare} on")
    X = np.where(np.isnan(X), np.nanmean(X, 0), X)
    classes = {}
    for r in robots:
        for k, v in rows[r]["classes"].items():
            classes.setdefault(k, {}).setdefault(str(v), 0)
            classes[k][str(v)] += 1
    return {"robots": robots, "classes": classes, "laws": laws, "sizes": spread(X, C[0]),
            "torque_pattern": {s: float(np.mean(v)) for s, v in ratio.items()}, "motors": motors,
            "hands": [r for r in robots if rows[r]["hand"]], "tilts": {r: rows[r]["tilt"] for r in robots},
            "joints": {r: {s: {k: v for k, v in j.items() if k != "zeta"} for s, j in rows[r]["joints"].items()}
                       for r in robots}}


def write(ranges: dict, path: Path) -> None:
    """One line per robot or quantity."""
    def lines(v, deep):
        if isinstance(v, dict) and deep:
            return "{\n" + ",\n".join(f"{json.dumps(k)}: {lines(x, deep - 1)}" for k, x in v.items()) + "\n}"
        return json.dumps(v)

    path.write_text(lines(ranges, 2) + "\n")
