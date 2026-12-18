"""Bodies: each training robot and the bodies generated from it.

A generated body is its robot's model with numbers edited, built at run time from the robot's model (downloaded from
its maker) and the body's numbers (``bodies/<robot>.json``): limb lengths and thicknesses, segment masses, joint
axes, ranges and motors, and feet and hands taken from other robots ("donors"). No generated model file is shipped:
the models carry the makers' mesh vertices.

Frames: every geometric quantity is computed on the compiled robot at the CANONICAL zero pose (slot joints at their
canonical zero, q_robot = offset; held joints at qpos0). Body orientations are not changed by the edit, so a local
vector v of body b maps to world as R_b v with R_b taken at that pose.

    base = Base(build(get("a3"), robots_dir, models_dir))
    spec = build_spec(base, body, donors)   # body: one record of bodies/a3.json; donors: {robot: Base}
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import mujoco
import numpy as np

from canonmimic.interface.joints import SLOTS
from canonmimic.robots.robot import BuiltRobot

HINGE = int(mujoco.mjtJoint.mjJNT_HINGE)
GT = mujoco.mjtGeom
GROUPS = ("hip", "knee", "ankle", "waist", "shoulder", "elbow", "wrist")
PART_GROUP = {"hip": "thigh", "knee": "shank", "ankle": "foot", "waist": "torso", "shoulder": "upper_arm",
              "elbow": "forearm_hand", "wrist": "forearm_hand"}
LOCK_HALF = 1e-4
ALIGN_COS = math.cos(math.radians(30.0))
TABLE = Path(__file__).parent / "bodies"


def table(robot: str, folder=None) -> Path:
    """The file of a robot's bodies: in folder (a recipe's "bodies", which canonmimic.launch passes to the processes it
    starts), else in canonmimic/body_generator/bodies."""
    return Path(folder or TABLE) / f"{robot}.json"


def has_table(robot: str, folder=None) -> bool:
    return table(robot, folder).is_file()


def load_bodies(robot: str, folder=None) -> list[dict]:
    """The bodies of one robot: index 0 is the robot itself, 1.. are generated."""
    return json.loads(table(robot, folder).read_text())["bodies"]


def part(slot):
    for g in GROUPS:
        if g in slot:
            return g
    raise KeyError(slot)


def side_of(slot):
    return "left_" if slot.startswith("left_") else ("right_" if slot.startswith("right_") else "")


def is_collision(m, g):
    return bool(m.geom_contype[g] or m.geom_conaffinity[g])


def geom_points(m, d, g):
    """World points of a compiled geom."""
    p, R, s, t = d.geom_xpos[g].copy(), d.geom_xmat[g].reshape(3, 3).copy(), m.geom_size[g], int(m.geom_type[g])
    if t == int(GT.mjGEOM_MESH):
        mid = int(m.geom_dataid[g])
        a, n = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
        return m.mesh_vert[a:a + n].astype(np.float64) @ R.T + p
    if t == int(GT.mjGEOM_SPHERE):
        c = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * s[0]
        return p + c
    if t in (int(GT.mjGEOM_BOX), int(GT.mjGEOM_ELLIPSOID)):
        c = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * s[:3]
        return c @ R.T + p
    if t in (int(GT.mjGEOM_CAPSULE), int(GT.mjGEOM_CYLINDER)):
        r, h = s[0], s[1]
        ext = h + (r if t == int(GT.mjGEOM_CAPSULE) else 0.0)
        c = [[sx * r, sy * r, sz * ext] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
        return np.asarray(c, float) @ R.T + p
    return p[None]


def scaled_size(t, size, R, A):
    """Primitive size under the linear map A (world), geom rotation R."""
    s = np.asarray(size, np.float64).copy()
    if t == int(GT.mjGEOM_SPHERE):
        s[0] *= float(np.cbrt(abs(np.linalg.det(A))))
    elif t in (int(GT.mjGEOM_BOX), int(GT.mjGEOM_ELLIPSOID)):
        for i in range(3):
            s[i] *= float(np.linalg.norm(A @ R[:, i]))
    elif t in (int(GT.mjGEOM_CAPSULE), int(GT.mjGEOM_CYLINDER)):
        s[1] *= float(np.linalg.norm(A @ R[:, 2]))
        s[0] *= float(np.sqrt(np.linalg.norm(A @ R[:, 0]) * np.linalg.norm(A @ R[:, 1])))
    return s


def quat_of(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, np.float64).reshape(9))
    return q


class Base:
    """A training robot, its joint map and its reference geometry at the canonical zero pose."""

    def __init__(self, built: BuiltRobot, model=None, slot_map=None):
        """built: a training robot. model / slot_map (joint -> (slot, sign, offset)) measure another model of the same
        tree (a check of a generated body) instead of the robot's own."""
        self.name = built.robot.name
        self.robot = built.robot
        self.built = built
        m = self.fresh().compile() if model is None else model
        self.m = m
        hinges = [m.joint(j).name for j in range(m.njnt) if m.jnt_type[j] == HINGE]
        self.slot_of, self.native, self.sign, self.offset = {}, {}, {}, {}
        if slot_map is None:
            jmap = self.robot.joint_map
            for s in SLOTS:
                t = jmap.joint(s)
                if t is not None and t in hinges:
                    self.slot_of[t], self.native[s] = s, t
                    self.sign[t], self.offset[t] = float(jmap.sign.get(s, 1.0)), float(jmap.offset.get(s, 0.0))
        else:
            for t, (s, sg, off) in slot_map.items():
                self.slot_of[t], self.native[s] = s, t
                self.sign[t], self.offset[t] = float(sg), float(off)
        self.held = [n for n in hinges if n not in self.slot_of]
        d = mujoco.MjData(m)
        d.qpos[:] = m.qpos0
        for t in self.slot_of:
            d.qpos[m.jnt_qposadr[m.joint(t).id]] = self.offset[t]
        mujoco.mj_kinematics(m, d)
        self.d = d
        self.jid = {m.joint(j).name: j for j in range(m.njnt)}
        # owner slot of every body: nearest ancestor (itself included) driven by a slot joint
        self.owner = {}
        for b in range(m.nbody):
            a, own = b, None
            while a > 0:
                js = [j for j in range(m.body_jntadr[a], m.body_jntadr[a] + m.body_jntnum[a]) if m.jnt_type[j] == HINGE
                      and m.joint(j).name in self.slot_of]
                if js:
                    own = self.slot_of[m.joint(js[-1]).name]
                    break
                a = int(m.body_parentid[a])
            self.owner[b] = own
        self.depth = {}
        for b in range(m.nbody):
            k, a = 0, b
            while a > 0:
                a, k = int(m.body_parentid[a]), k + 1
            self.depth[b] = k
        # chains of canonical positions, in tree order
        self.chains = {}
        for pre, grp in (("left_", "hip"), ("right_", "hip"), ("left_", "ankle"), ("right_", "ankle"), ("waist", "waist"),
                         ("left_", "wrist"), ("right_", "wrist"), ("left_", "shoulder"), ("right_", "shoulder")):
            ss = [s for s in self.native if s.startswith(pre) and part(s) == grp]
            ss.sort(key=lambda s: (self.depth[int(m.jnt_bodyid[self.jid[self.native[s]]])], self.jid[self.native[s]]))
            self.chains[(pre, grp)] = ss
        for key in (("left_", "hip"), ("right_", "hip"), ("left_", "ankle"), ("right_", "ankle"), ("waist", "waist")):
            for s in self.chains[key]:
                if abs(self.offset[self.native[s]]) > 0:
                    raise ValueError(f"{self.name}: {s} has a canonical offset; the axis rewrite assumes 0 on hip / ankle / "
                                     "waist chains")
        self.anchor = {s: d.xanchor[self.jid[t]].copy() for s, t in self.native.items()}
        self.tracked = list(self.robot.tracked)
        self.hand_body = m.body(self.tracked[10]).id
        self.hand_body_r = m.body(self.tracked[13]).id
        self.measure_ref()

    def fresh(self):
        """A fresh copy of the robot's spec, as the trainer builds it (built once, copied after)."""
        if getattr(self, "_spec0", None) is None:
            self._spec0 = self.built.entity_cfg(0).build().spec
        return self._spec0.copy()

    def bodies_owned_by(self, slot):
        return [b for b, s in self.owner.items() if s == slot]

    def end_slot(self, side, grps):
        ss = [s for s in self.native if s.startswith(side) and part(s) in grps]
        return max(ss, key=lambda s: (self.depth[int(self.m.jnt_bodyid[self.jid[self.native[s]]])], self.jid[self.native[s]]))

    def coll_points(self, bodies):
        m, d = self.m, self.d
        pts = [geom_points(m, d, g) for g in range(m.ngeom) if int(m.geom_bodyid[g]) in bodies and is_collision(m, g)]
        return np.concatenate(pts) if pts else None

    def group_of_body(self, b):
        s = self.owner[b]
        if s is None:
            return "torso", ""
        return PART_GROUP[part(s)], side_of(s)

    def measure_ref(self):
        """Reference measures of the robot (the definitions the body generator used to draw the targets)."""
        A, m, d = self.anchor, self.m, self.d
        ch = self.chains
        hipL, hipR = A[ch[("left_", "hip")][0]], A[ch[("right_", "hip")][0]]
        shL, shR = A[ch[("left_", "shoulder")][0]], A[ch[("right_", "shoulder")][0]]
        out = {}
        for side, hip0, sh0, hb in (("left_", hipL, shL, self.hand_body), ("right_", hipR, shR, self.hand_body_r)):
            knee, ank0, elb = A[f"{side}knee_joint"], A[ch[(side, "ankle")][0]], A[f"{side}elbow_joint"]
            hand = d.xpos[hb].copy()
            axes = {"thigh": (hip0, knee), "shank": (knee, ank0), "upper_arm": (sh0, elb), "forearm_hand": (elb, hand)}
            out[side] = {"axes": {k: ((b - a) / np.linalg.norm(b - a)).tolist() for k, (a, b) in axes.items()},
                         "len": {k: float(np.linalg.norm(b - a)) for k, (a, b) in axes.items()}, "ankle0": ank0.tolist(),
                         "hip0": hip0.tolist(), "sh0": sh0.tolist(), "elbow": elb.tolist(), "hand": hand.tolist()}
            thick = {}
            for k, own in (("thigh", ch[(side, "hip")][-1]), ("shank", f"{side}knee_joint"),
                           ("upper_arm", ch[(side, "shoulder")][-1]), ("forearm_hand", f"{side}elbow_joint")):
                P = self.coll_points(set(self.bodies_owned_by(own)))
                a, b = axes[k]
                if P is None:
                    thick[k] = None
                    continue
                u = (b - a) / np.linalg.norm(b - a)
                dd = (P - a) - np.outer((P - a) @ u, u)
                thick[k] = float(np.percentile(np.linalg.norm(dd, axis=1), 90))
            out[side]["thick"] = thick
            fe = self.end_slot(side, ("ankle",))
            P = self.coll_points(set(self.bodies_owned_by(fe)))
            P = P if P is not None else ank0[None]
            out[side]["foot"] = {"len": float(P[:, 0].max() - P[:, 0].min()), "width": float(P[:, 1].max() - P[:, 1].min()),
                                 "height": float(ank0[2] - P[:, 2].min())}
        L = out["left_"]["len"]["thigh"] + out["left_"]["len"]["shank"]
        out["leg"] = L
        out["hip_w"] = float(abs(hipL[1] - hipR[1]))
        out["shoulder_w"] = float(abs(shL[1] - shR[1]))
        out["torso"] = float(0.5 * (shL[2] + shR[2]) - 0.5 * (hipL[2] + hipR[2]))
        gm = {"torso": 0.0}
        for side in ("left_", "right_"):
            for k in ("thigh", "shank", "foot", "upper_arm", "forearm_hand"):
                gm[side + k] = 0.0
        for b in range(1, m.nbody):
            g, s = self.group_of_body(b)
            gm["torso" if g == "torso" else s + g] += float(m.body_mass[b])
        out["group_mass"] = gm
        out["total_mass"] = float(m.body_mass[1:].sum())
        self.ref = out


def _S_limb(u, lam, tau):
    u = np.asarray(u, float)
    P = np.outer(u, u)
    return lam * P + tau * (np.eye(3) - P)


def body_transforms(B: Base, t: dict):
    """World 3x3 map per body for the target measures t (geometry scaling): limbs scale along their axis (length)
    and across (thickness); torso scales vertically; feet by the drawn foot sizes relative to the base's own foot."""
    ref = B.ref
    S = {}
    lam_t = t["torso"] / ref["torso"]
    St = np.diag([1.0, 1.0, lam_t])
    for b in range(1, B.m.nbody):
        g, side = B.group_of_body(b)
        if g == "torso":
            S[b] = St
            continue
        r = ref[side]
        if g == "foot":
            f = r["foot"]
            S[b] = np.diag([t["foot"] / f["len"], t["foot_w"] / f["width"], t["ankle_h"] / f["height"]])
            continue
        lam = t["len_" + g] / r["len"][g]
        th0 = r["thick"].get(g)
        tau = t["thick_" + g] / th0 if th0 and t.get("thick_" + g) else 1.0
        S[b] = _S_limb(r["axes"][g], lam, tau)
    return S


def limb_size(t, size, R, S, axis_u, lam, tau):
    """Geometry scaling of a primitive of a limb group: capsule / cylinder within 30 deg of the limb axis:
    half-length x lam, radius x tau; any other shape: every size x tau."""
    s = np.asarray(size, np.float64).copy()
    if t in (int(GT.mjGEOM_CAPSULE), int(GT.mjGEOM_CYLINDER)) and abs(float(R[:, 2] @ np.asarray(axis_u))) >= ALIGN_COS:
        r, h = float(s[0]), float(s[1])
        s[0] = tau * r
        if t == int(GT.mjGEOM_CAPSULE):   # the capsule's whole length (rounded ends included) scales with lam
            s[1] = max(lam * (h + r) - tau * r, 1e-4)
        else:
            s[1] = lam * h
    else:
        s[:3] *= tau
    return s


def robot_body(B: Base) -> dict:
    """The record of a robot itself (index 0 of its table), read from its card and model: what a robot without a table,
    one that is only evaluated, is described by."""
    m, cfg = B.m, B.built.entity_cfg(0)
    start = cfg.init_state.joint_pos
    motors = {}
    for j in range(m.njnt):
        if m.jnt_type[j] != HINGE:
            continue
        name, dof = m.joint(j).name, int(m.jnt_dofadr[j])
        (a,) = [a for a in cfg.articulation.actuators if any(re.fullmatch(p, name) for p in a.target_names_expr)]
        (nominal,) = [float(q) for p, q in start.items() if re.fullmatch(p, name)] or [0.0]
        motors[name] = {"kp": a.stiffness, "kd": a.damping, "torque_limit": a.effort_limit, "action_scale": None,
                        "armature": float(m.dof_armature[dof]), "damping": float(m.dof_damping[dof]),
                        "frictionloss": float(m.dof_frictionloss[dof]), "nominal": nominal,
                        "range": [float(x) for x in m.jnt_range[j]], "locked": False, "held": name in B.held}
    joint_map = [{"joint": t, "position": s, "slot": s, "sign": B.sign[t], "offset": B.offset[t]}
                 for s, t in B.native.items()]
    return {"name": B.name, "robot": B.name, "index": 0, "generated": False, "joint_map": joint_map, "locked": [],
            "held": list(B.held), "motors": motors}


def build_spec(B: Base, params: dict, donors: dict | None = None):
    """The edited spec of one body (a record of ``load_bodies``). donors: {robot: Base} for the donor feet / hands it
    names. The robot itself (``generated`` false) is its own spec, untouched."""
    spec = B.fresh()
    if not params["generated"]:
        return spec
    m, d = B.m, B.d
    spec.compile()                                    # assigns compiled ids to the spec elements (mapping below)
    geom_by_id = {int(g.id): g for g in spec.geoms}
    t = params["targets"]
    S = body_transforms(B, t)
    R = {b: d.xmat[b].reshape(3, 3).copy() for b in range(m.nbody)}
    sb = {b.name: b for b in spec.bodies}
    bid = {m.body(b).name: b for b in range(m.nbody)}
    # ---- explicit inertials from the compiled real robot (so dropping visual geoms changes no mass) ----------------
    for name, body in sb.items():
        b = bid.get(name)
        if b is None or b == 0:
            continue
        body.explicitinertial = True
    # ---- positions: bodies (relative to parent, parent's map; first hip / shoulder bodies: drawn widths) -----------
    ref = B.ref
    first_hip = {m.jnt_bodyid[B.jid[B.native[B.chains[(s, "hip")][0]]]] for s in ("left_", "right_")}
    first_sh = {m.jnt_bodyid[B.jid[B.native[B.chains[(s, "shoulder")][0]]]] for s in ("left_", "right_")}
    f_hw, f_sw = t["hip_w"] / ref["hip_w"], t["shoulder_w"] / ref["shoulder_w"]
    for b in range(1, m.nbody):
        p = int(m.body_parentid[b])
        if p == 0:
            continue
        body = sb[m.body(b).name]
        dw = R[p] @ np.asarray(m.body_pos[b], np.float64)
        if b in first_hip or b in first_sh:
            f = f_hw if b in first_hip else f_sw
            Sp = S[p] @ np.diag([1.0, 1.0, 1.0])
            dn = Sp @ dw
            dn[1] = f * dw[1]
        else:
            dn = S[p] @ dw
        body.pos = np.asarray(R[p].T @ dn, np.float64)
    # ---- inertials: mass by the drawn group mass, distribution deformed with the geometry ---------------------------
    gm_t = params["group_mass"]
    for b in range(1, m.nbody):
        body = sb[m.body(b).name]
        g, side = B.group_of_body(b)
        key = "torso" if g == "torso" else side + g
        fac = gm_t[key] / ref["group_mass"][key] if ref["group_mass"][key] > 0 else 1.0
        mass = float(m.body_mass[b])
        Rb, Sb = R[b], S[b]
        Ri = Rb @ _quat_mat(m.body_iquat[b])
        Iw = Ri @ np.diag(m.body_inertia[b]) @ Ri.T
        if mass > 0:
            Sig = (np.trace(Iw) / 2 * np.eye(3) - Iw) / mass
            Sig2 = Sb @ Sig @ Sb.T
            m2 = mass * fac
            Iw2 = m2 * (np.trace(Sig2) * np.eye(3) - Sig2)
        else:
            m2, Iw2 = 0.0, Iw
        Il = Rb.T @ Iw2 @ Rb
        body.mass = float(m2)
        body.ipos = np.asarray(Rb.T @ (Sb @ (Rb @ np.asarray(m.body_ipos[b], np.float64))), np.float64)
        w, V = np.linalg.eigh(0.5 * (Il + Il.T))     # principal moments and axes (body frame)
        if np.linalg.det(V) < 0:
            V[:, 0] = -V[:, 0]
        body.fullinertia = np.full(6, np.nan)            # some makers' models (elf3) give fullinertia; this replaces it
        body.inertia = np.asarray(np.maximum(w, 0.0), np.float64)
        body.iquat = quat_of(V)
    # ---- geoms: drop visual-only ones; scale collision primitives / meshes; donor feet and hands ---------------------
    gnames = {}
    for body in spec.bodies[1:]:
        for g in list(body.geoms):
            gnames.setdefault(body.name, []).append(g)
    drop_bodies_feet, drop_bodies_hands = set(), set()
    for side in ("left_", "right_"):
        drop_bodies_feet |= set(B.bodies_owned_by(B.end_slot(side, ("ankle",))))
        drop_bodies_hands |= set(B.bodies_owned_by(B.end_slot(side, ("shoulder", "elbow", "wrist"))))
    mesh_count = [0]
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        if b == 0:
            continue
        sg = geom_by_id.get(g)
        if sg is None:
            raise ValueError(f"{B.name}: compiled geom {g} has no spec element")
        if not is_collision(m, g) or b in drop_bodies_feet or b in drop_bodies_hands:
            spec.delete(sg)
            continue
        _scale_geom(spec, sg, m, d, g, b, R[b], S[b], B, t, params["name"], mesh_count)
    for side in ("left_", "right_"):
        _add_donor(spec, sb, B, params, donors[params["donors"]["feet"]], side, "feet", S, R)
        _add_donor(spec, sb, B, params, donors[params["donors"]["hands"]], side, "hands", S, R)
    # ---- drop mesh assets no geom uses any more (visual meshes of dropped geoms) ------------------------------------
    used = {g.meshname for g in spec.geoms if g.meshname}
    for me in list(spec.meshes):
        if me.name not in used:
            spec.delete(me)
    # ---- sites ------------------------------------------------------------------------------------------------------
    for body in spec.bodies[1:]:
        b = bid[body.name]
        for site in body.sites:
            site.pos = np.asarray(R[b].T @ (S[b] @ (R[b] @ np.asarray(site.pos, np.float64))), np.float64)
    # ---- joints, actuators, keyframe -------------------------------------------------------------------------------
    joints = params["joints"]  # native name -> {axis_world | None, sign, offset, range_c, nominal_c, damping, frictionloss, armature, kp, kd, torque, locked}
    sj = {j.name: j for j in spec.joints}
    for name, jp in joints.items():
        j = sj[name]
        b = int(m.jnt_bodyid[B.jid[name]])
        j.pos = np.asarray(R[b].T @ (S[b] @ (R[b] @ np.asarray(m.jnt_pos[B.jid[name]], np.float64))), np.float64)
        if jp.get("axis_world") is not None:
            a = R[b].T @ np.asarray(jp["axis_world"], np.float64)
            j.axis = np.asarray(a / np.linalg.norm(a), np.float64)
        sgn, off = jp["sign"], jp["offset"]
        if jp["locked"]:
            j.range = np.array([off - LOCK_HALF, off + LOCK_HALF], np.float64)
        else:
            lo, hi = sorted((off + sgn * jp["range_c"][0], off + sgn * jp["range_c"][1]))
            j.range = np.array([lo, hi], np.float64)
        dmp = np.array(j.damping, np.float64)   # MuJoCo 3.11: damping is a 3-vector; the first entry is the linear damping
        dmp[0] = jp["damping"]
        j.damping = dmp
        j.frictionloss, j.armature = float(jp["frictionloss"]), float(jp["armature"])
    for a in spec.actuators:
        jp = joints.get(a.target)
        if jp is None:
            continue
        if int(a.gaintype) != int(mujoco.mjtGain.mjGAIN_FIXED) or int(a.biastype) != int(mujoco.mjtBias.mjBIAS_AFFINE):
            raise ValueError(f"{B.name}: actuator {a.name} is not a fixed-gain / affine-bias position actuator")
        kp, kd = (0.0, 0.0) if jp["locked"] else (jp["kp"], jp["kd"])
        gp, bp = np.array(a.gainprm, np.float64), np.array(a.biasprm, np.float64)
        gp[0], bp[1], bp[2] = kp, -kp, -kd
        a.gainprm, a.biasprm = gp, bp
        a.forcerange = np.array([-jp["torque"], jp["torque"]], np.float64)
        if int(a.ctrllimited) == int(mujoco.mjtLimited.mjLIMITED_TRUE):
            a.ctrlrange = np.array(sj[a.target].range, np.float64)
    for k in spec.keys:
        q = np.array(k.qpos, np.float64)
        for name, jp in joints.items():
            q[m.jnt_qposadr[B.jid[name]]] = jp["offset"] + jp["sign"] * (0.0 if jp["locked"] else jp["nominal_c"])
        k.qpos = q
    return spec


def _quat_mat(q):
    M = np.zeros(9)
    mujoco.mju_quat2Mat(M, np.asarray(q, np.float64))
    return M.reshape(3, 3)


def _scale_geom(spec, sg, m, d, g, b, Rb, Sb, B, t, tag, mesh_count):
    t_ = int(m.geom_type[g])
    Rg = d.geom_xmat[g].reshape(3, 3).copy()
    grp, side = B.group_of_body(b)
    pw = Rb @ np.asarray(m.geom_pos[g], np.float64)  # compiled local position (mesh frame already folded in)
    sg.fromto = np.full(6, np.nan)                    # the compiled pos / quat / size replace any fromto
    sg.pos = np.asarray(Rb.T @ (Sb @ pw), np.float64)
    sg.quat = np.asarray(m.geom_quat[g], np.float64)
    if t_ == int(GT.mjGEOM_MESH):
        mid = int(m.geom_dataid[g])
        a, n = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
        V = m.mesh_vert[a:a + n].astype(np.float64)
        V2 = V @ (Rg.T @ Sb @ Rg).T
        mesh_count[0] += 1
        name = f"{tag}_m{mesh_count[0]}"
        spec.add_mesh(name=name, uservert=V2.reshape(-1).astype(np.float32).tolist())
        sg.meshname = name
        return
    if grp in ("thigh", "shank", "upper_arm", "forearm_hand"):
        r = B.ref[side]
        lam = t["len_" + grp] / r["len"][grp]
        th0 = r["thick"].get(grp)
        tau = t["thick_" + grp] / th0 if th0 and t.get("thick_" + grp) else 1.0
        sg.size = np.asarray(limb_size(t_, m.geom_size[g], Rg, Sb, r["axes"][grp], lam, tau), np.float64)
    else:
        sg.size = np.asarray(scaled_size(t_, m.geom_size[g], Rg, Sb), np.float64)


def _add_donor(spec, sb, B, params, D: Base, side, kind, S, R):
    """Donor feet (the donor's ankle-end collision geoms scaled to the drawn foot size, about the first ankle anchor)
    and donor hands (the donor's arm-end collision geoms unscaled, near end aligned along the forearm)."""
    m, d = B.m, B.d
    t = params["targets"]
    if kind == "feet":
        end = B.end_slot(side, ("ankle",))
        dend = D.end_slot(side, ("ankle",))
    else:
        end = B.end_slot(side, ("shoulder", "elbow", "wrist"))
        dend = D.end_slot(side, ("shoulder", "elbow", "wrist"))
    link = int(m.jnt_bodyid[B.jid[B.native[end]]])
    dbodies = set(D.bodies_owned_by(dend))
    dgeoms = [g for g in range(D.m.ngeom) if int(D.m.geom_bodyid[g]) in dbodies and is_collision(D.m, g)]
    if not dgeoms:
        return
    Rl = R[link]
    o_link = d.xpos[link].copy()
    if kind == "feet":
        a_t = np.asarray(B.ref[side]["ankle0"])
        a_d = np.asarray(D.ref[side]["ankle0"])
        f = D.ref[side]["foot"]
        A = np.diag([t["foot"] / f["len"], t["foot_w"] / f["width"], t["ankle_h"] / f["height"]])
        base_vec = S[link] @ (a_t - o_link)          # link origin -> ankle anchor in the edited body
        def place(x):
            return base_vec + A @ (x - a_d)
    else:
        A = np.eye(3)
        u_t = np.asarray(B.ref[side]["axes"]["forearm_hand"])
        o_d = D.d.xpos[int(D.m.jnt_bodyid[D.jid[D.native[dend]]])].copy()
        # near end of the removed piece (target) and of the donor hand, along the target forearm axis
        Sl = S[link]
        P_t = B.coll_points(set(B.bodies_owned_by(end)))
        if P_t is not None:   # near end of the removed piece in the edited body (it would have been deformed by Sl)
            near_t = float(((P_t - o_link) @ Sl.T @ u_t).min())
        else:  # a donor without a hand shape (e1): align at the last wrist / arm joint
            near_t = float((Sl @ (B.anchor[end] - o_link)) @ u_t)
        P_d = D.coll_points(dbodies)
        near_d = float(((P_d - o_d) @ u_t).min())
        shift = (near_t - near_d) * u_t
        def place(x):
            return (x - o_d) + shift
    for k, g in enumerate(dgeoms):
        gt = int(D.m.geom_type[g])
        Rg = D.d.geom_xmat[g].reshape(3, 3).copy()
        pg = D.d.geom_xpos[g].copy()
        pos_rel = place(pg)                           # relative to the target link origin, world axes
        body = sb[m.body(link).name]
        ng = body.add_geom()
        ng.name = f"{side}{kind}_from_{D.name}_{k}"
        ng.type = mujoco.mjtGeom(gt)
        ng.pos = np.asarray(Rl.T @ pos_rel, np.float64)
        ng.quat = quat_of(Rl.T @ Rg)
        for attr, arr in (("contype", D.m.geom_contype), ("conaffinity", D.m.geom_conaffinity), ("condim", D.m.geom_condim),
                          ("priority", D.m.geom_priority), ("group", D.m.geom_group)):
            setattr(ng, attr, int(arr[g]))
        ng.friction = np.asarray(D.m.geom_friction[g], np.float64)
        ng.solref, ng.solimp = np.asarray(D.m.geom_solref[g], np.float64), np.asarray(D.m.geom_solimp[g], np.float64)
        ng.margin, ng.gap = float(D.m.geom_margin[g]), float(D.m.geom_gap[g])
        ng.solmix = float(D.m.geom_solmix[g])
        ng.mass = 0.0
        if gt == int(GT.mjGEOM_MESH):
            mid = int(D.m.geom_dataid[g])
            a0, n = int(D.m.mesh_vertadr[mid]), int(D.m.mesh_vertnum[mid])
            V = D.m.mesh_vert[a0:a0 + n].astype(np.float64)
            if kind == "hands":
                name = f"donor_{D.name}_{side}hand_{k}"
                V2 = V
            else:
                name = f"{params['name']}_{side}foot_{k}"
                V2 = V @ (Rg.T @ A @ Rg).T
            if spec.mesh(name) is None:
                spec.add_mesh(name=name, uservert=V2.reshape(-1).astype(np.float32).tolist())
            ng.meshname = name
        else:
            ng.size = np.asarray(scaled_size(gt, D.m.geom_size[g], Rg, A), np.float64)

