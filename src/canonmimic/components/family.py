"""Bodies as the trainer sees them: one Family per robot (all its bodies in one simulator), one Catalog for the run.

A family holds every body of one robot: the robot itself and the bodies generated from it (body_generator.build). They
share the robot's kinematic tree, so they run in one simulator on the union model (components.union): each world
takes its body's own numbers. Per body the family keeps

  faces         interface.Interface: joint map, default pose (the robot's start pose for the robot itself, the body's
                nominal pose otherwise), action scale and the 27 numbers per slot the policy reads;
  motors        stiffness / damping / effort factors relative to the robot's own motors (the simulator multiplies
                the actuator gains of explicit-PD actuators by them);
  fields        every per-world MuJoCo Warp field of the body, in the union model's indexing;
  grids         chains of the tracked links for forward kinematics (components.fk);
  stances       ankle height above the sole in the start pose (sets the contact height of the reference);
  trees         joint-to-joint distances in the kinematic tree (an attention bias of the actor);
  morphology    154 numbers per body that the world model and the critic read (MorphMimic's vector: log action
                scale, kp, kd and torque limit per slot, nine lengths and masses, then 29 slot-presence bits),
                scaled to [-1, 1] by the bounds of the run's training bodies.

The catalog stacks the families of a run in the order of their bodies."""

from __future__ import annotations

import ctypes
import dataclasses
import gc
import re
import warnings

import mujoco
import numpy as np
import torch

from canonmimic.interface import SLOTS, Interface, JointMap
from canonmimic.body_generator.build import Base, build_spec
from canonmimic.components.fk import tracked_paths
from canonmimic.interface.joints import Translator
from canonmimic.components.union import Union, per_world_fields

GENERATED_FOOT_GEOMS = r"(left|right)_feet_from_.*"
MORPH_KEYS = ("action_scale", "kp", "kd", "effort")
CONTACT_Z = 0.045  # reference contact height of the G1; other bodies shift it by their stance difference


def hinges(m) -> list[str]:
    return [m.joint(j).name for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]


def resolve(patterns: dict, names, default=None) -> np.ndarray:
    """{joint-name pattern: value} -> float32 value per name (the last full match wins)."""
    out = []
    for name in names:
        matches = [v for k, v in patterns.items() if re.fullmatch(k, name)]
        if not matches and default is None:
            raise ValueError(f"no matching setting for {name!r}")
        out.append(matches[-1] if matches else default)
    return np.array(out, np.float32)


def union_cfg(cfg0, union: Union):
    """``cfg0`` (an mjlab EntityCfg) whose build() returns the union robot: the entity is built as usual, then the
    union's extra meshes and geom groups are added to its spec."""
    base_cls = type(cfg0)

    class UnionCfg(base_cls):
        def build(self):
            ent = super().build()
            union.extend(ent.spec)
            return ent

    UnionCfg.__name__ = f"Union{base_cls.__name__}"
    return UnionCfg(**{f.name: getattr(cfg0, f.name) for f in dataclasses.fields(cfg0)})


def stance_height(model, tracked, joint_pos, pos, rot) -> float:
    """Mean height of the ankle links (tracked 3 and 6) above their lowest sole point, with the robot in the given
    pose (joint_pos: one value per hinge, in model order). The sole is the ankle link's colliding geoms or, when it
    has none, those of the links welded to it (a donor foot sits on the ankle-end link)."""
    d = mujoco.MjData(model)
    d.qpos[:3], d.qpos[3:7] = pos, rot
    k = 0
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
            d.qpos[model.jnt_qposadr[j]] = joint_pos[k]
            k += 1
    mujoco.mj_kinematics(model, d)

    def rigid_group(b):
        top = b
        while model.body_jntnum[top] == 0 and model.body_parentid[top] > 0:
            top = int(model.body_parentid[top])
        out, stack = [top], [top]
        while stack:
            x = stack.pop()
            for c in range(model.nbody):
                if model.body_parentid[c] == x and c != x and model.body_jntnum[c] == 0:
                    out.append(c)
                    stack.append(c)
        return out

    ty = mujoco.mjtGeom
    heights = []
    for name in (tracked[3], tracked[6]):
        b = model.body(name).id
        collide = (model.geom_contype | model.geom_conaffinity) != 0
        geoms = np.flatnonzero((model.geom_bodyid == b) & collide)
        if not len(geoms):
            geoms = np.flatnonzero(np.isin(model.geom_bodyid, rigid_group(b)) & collide)
        soles = []
        for i in geoms:
            r = d.geom_xmat[i].reshape(3, 3)[2]
            z, size = d.geom_xpos[i, 2], model.geom_size[i]
            kind = model.geom_type[i]
            if kind == ty.mjGEOM_SPHERE:
                extent = size[0]
            elif kind == ty.mjGEOM_CAPSULE:
                extent = abs(r[2]) * size[1] + size[0]
            elif kind == ty.mjGEOM_CYLINDER:
                extent = abs(r[2]) * size[1] + np.linalg.norm(r[:2]) * size[0]
            elif kind == ty.mjGEOM_BOX:
                extent = np.abs(r) @ size
            elif kind == ty.mjGEOM_MESH:
                mesh = model.mesh(int(model.geom_dataid[i]))
                extent = -(model.mesh_vert[int(mesh.vertadr[0]):int(mesh.vertadr[0] + mesh.vertnum[0])] @ r).min()
            else:
                raise ValueError(f"unhandled sole geometry {kind} on {name}")
            soles.append(z - extent)
        if not soles:
            raise ValueError(f"no colliding foot geometry near {name}")
        heights.append(d.xpos[b, 2] - min(soles))
    return np.mean(heights)


def contact_datum(g1) -> float:
    """stance_height of the G1 (a BuiltRobot) in its start pose: the reference contact height CONTACT_Z belongs to it,
    and every body's contact height is CONTACT_Z plus its stance difference to this value, whether or not the G1 is
    among the run's robots."""
    cfg = g1.entity_cfg(0)
    m = cfg.build().compile()
    q = resolve(cfg.init_state.joint_pos, hinges(m), 0)
    return stance_height(m, g1.robot.tracked, q, cfg.init_state.pos, cfg.init_state.rot)


def tree_distances(model, joints: list[str]) -> np.ndarray:
    """[J, J] number of parent-child edges between the links of two joints."""

    def path(b):
        out = [b]
        while out[-1] > 0:
            out.append(int(model.body_parentid[out[-1]]))
        return out

    bodies = [int(model.jnt_bodyid[model.joint(j).id]) for j in joints]
    paths = [path(b) for b in bodies]
    out = np.zeros((len(joints), len(joints)), np.int64)
    for i, pa in enumerate(paths):
        for k, pb in enumerate(paths):
            sb = {x: n for n, x in enumerate(pb)}
            out[i, k] = next(n + sb[x] for n, x in enumerate(pa) if x in sb)
    return out


def rule_values(body: dict, real: dict, joints, alpha_robot: np.ndarray):
    """(rule action scale [J] float64, factors {joint: {kp, kd, effort, action_scale}}) of a body.

    The rule scale is BeyondMimic's 0.25 * torque limit / kp moved with the body's motors (alpha_robot * torque
    ratio / kp ratio, 0 on a locked joint); the morphology vector reads it. The factors are relative to the robot's
    own motors; the robot itself has 1.0 everywhere."""
    if not body["generated"]:
        return alpha_robot.astype(np.float64).copy(), {j: {"kp": 1.0, "kd": 1.0, "effort": 1.0, "action_scale": 1.0}
                                                       for j in joints}
    alpha = np.zeros(len(joints), np.float64)
    fac = {}
    for i, j in enumerate(joints):
        b, r = body["motors"][j], real["motors"][j]

        def ratio(k):
            return float(b[k]) / float(r[k]) if float(r[k]) != 0 else (1.0 if float(b[k]) == 0 else float("nan"))

        f = {"kp": ratio("kp"), "kd": ratio("kd"), "effort": ratio("torque_limit")}
        if b["locked"]:
            if float(b["kp"]) != 0 or float(b["kd"]) != 0:
                raise ValueError(f"{body['name']}: locked {j} has kp {b['kp']} kd {b['kd']}")
        else:
            alpha[i] = float(alpha_robot[i]) * (float(b["torque_limit"]) / float(r["torque_limit"])) / (
                float(b["kp"]) / float(r["kp"]))
        f["action_scale"] = alpha[i] / float(alpha_robot[i]) if float(alpha_robot[i]) != 0 else 1.0
        if any(not np.isfinite(v) for v in f.values()):
            raise ValueError(f"{body['name']}: non-finite motor factor on {j}: {f}")
        fac[j] = f
    return alpha, fac


class Family:
    """All bodies of one robot (``bodies[0]`` is the robot itself), in one simulator."""

    def __init__(self, base: Base, bodies: list[dict], start: int, device, donors: dict):
        if not bodies or bodies[0]["generated"] or any(b["robot"] != base.name for b in bodies):
            raise ValueError(f"{base.name}: bodies must start with the robot itself and belong to it")
        self.parent = self.name = base.name
        self.robot, self.built = base.robot, base.built
        self.bodies = bodies
        self.names, self.start = tuple(b["name"] for b in bodies), start
        cfg0 = self.built.entity_cfg(0)
        self.union = union = Union([lambda b=b: build_spec(base, b, donors) for b in bodies], scene=None)
        self.cfg, self.cfg0 = union_cfg(cfg0, union), cfg0
        self.model = model = union.model
        self.joints = joints = hinges(model)
        if joints != list(self.built.joints):
            raise ValueError(f"{self.name}: union joints differ from the robot's")
        self.tracked = self.robot.tracked
        self.root = self.robot.root
        own = Translator(self.robot.joint_map, joints, device)
        q_start = resolve(cfg0.init_state.joint_pos, joints, 0)
        alpha_robot = resolve(self.built.action_scale(), joints)
        self.models = list(union.models)
        W = union.world_arrays(per_world_fields())
        self.world_keys = sorted(W)
        self.fields = [{k: W[k][i] for k in W} for i in range(len(bodies))]
        self.parked = union.parked
        self.faces, self.motors, self.alpha64, self.grids, self.stances, self.trees = [], [], [], [], [], []
        for b, m in zip(bodies, self.models):
            alpha_b, fac = rule_values(b, bodies[0], joints, alpha_robot)
            nominal = np.array([float(b["motors"][j]["nominal"]) for j in joints])
            if b["generated"]:
                q0 = nominal.astype(np.float32)
                stance = stance_height(m, self.tracked, nominal, cfg0.init_state.pos, cfg0.init_state.rot)
            else:
                if not np.array_equal(nominal.astype(np.float32), q_start):
                    raise ValueError(f"{b['name']}: nominal pose differs from the robot's start pose")
                q0 = q_start
                stance = stance_height(m, self.tracked, q_start, cfg0.init_state.pos, cfg0.init_state.rot)
            face = Interface(m, JointMap.from_rows(b["joint_map"]), self.tracked[0], b["motors"], q0, self.root, device)
            tr = face.translator
            slots, robot_idx = tr.slot_idx.cpu().numpy(), tr.robot_idx.cpu().numpy()
            tree = np.zeros((len(SLOTS), len(SLOTS)), np.int64)
            tree[np.ix_(slots, slots)] = tree_distances(m, [joints[i] for i in robot_idx])
            self.alpha64.append(alpha_b)
            self.motors.append(fac)
            self.faces.append(face)
            self.stances.append(stance)
            self.grids.append(tracked_paths(m, self.tracked, tr, torch.from_numpy(q0)))
            self.trees.append(tree)
        self.trs = [f.translator for f in self.faces]
        self.tr = self.trs[0]
        if any(not torch.equal(getattr(own, k), getattr(self.tr, k)) for k in ("mask", "sign", "offset", "slot_idx",
                                                                              "robot_idx")):
            raise ValueError(f"{self.name}: the robot's own body record has another joint map than its card")
        self.morph_raw = {b["name"]: morph_raw(m, self, k) for k, (b, m) in enumerate(zip(bodies, self.models))}
        # the per-body compiled models are large (hundreds of MB for 20 bodies): drop them once used
        self.models = None
        self.union.models = None
        gc.collect()
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except OSError:
            pass

    def foot_regex(self, k):
        return GENERATED_FOOT_GEOMS if self.bodies[k]["generated"] else self.robot.foot_geoms


# ---- morphology vector (MorphMimic's 154 numbers) ---------------------------------------------------------------------
# Adapted from MorphMimic's morphology.py (https://github.com/lzyang2000/morphmimic), Copyright 2026 The MorphMimic
# Authors, Apache-2.0. Changed: works for other robots and for generated bodies.

def morph_raw(model, fam: Family, k: int):
    """(raw [125], presence [29]) of body k: log action scale (BeyondMimic's rule, moved with the motors), log kp, log
    kd, log torque limit per slot (NaN on empty slots); thigh, shank, upper-arm and forearm lengths, hip width, pelvis
    height above the shoulders' mean, total mass, thigh subtree mass, upper-arm subtree mass; geometry at qpos0."""
    body, tr, joints = fam.bodies[k], fam.trs[k], fam.joints
    if body["generated"]:
        vals = {j: {"action_scale": float(fam.alpha64[k][i]), "kp": float(body["motors"][j]["kp"]),
                    "kd": float(body["motors"][j]["kd"]), "effort": float(body["motors"][j]["torque_limit"])}
                for i, j in enumerate(joints)}
    else:
        acts = fam.cfg0.articulation.actuators
        scale = fam.built.action_scale()
        vals = {}
        for j in joints:
            a = [x for x in acts if any(re.fullmatch(p, j) for p in x.target_names_expr)]
            keys = [s for s in scale if re.fullmatch(s, j)]
            vals[j] = ({"action_scale": scale[keys[0]], "kp": a[0].stiffness, "kd": a[0].damping,
                        "effort": a[0].effort_limit} if len(a) == 1 and len(keys) == 1 else dict.fromkeys(MORPH_KEYS))
    out = {key: np.full(29, np.nan) for key in MORPH_KEYS}
    mask, index = tr.mask.tolist(), tr.index.tolist()
    for slot in range(29):
        if not mask[slot]:
            continue
        j = joints[index[slot]]
        for key in MORPH_KEYS:
            v = vals[j][key]
            if v is None or not v > 0 or not np.isfinite(v):
                raise ValueError(f"joint {j!r}: {key} = {v}, expected > 0")
            out[key][slot] = float(v)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    tb = fam.tracked

    def pos(b):
        return data.body(b).xpos.copy()

    def dist(a, b):
        return float(np.linalg.norm(pos(b) - pos(a)))

    def below(body_name, top):
        b, top_id = model.body(body_name).id, model.body(top).id
        while b > 0 and model.body_parentid[b] != top_id:
            b = int(model.body_parentid[b])
        if b <= 0:
            raise ValueError(f"{top!r} is not an ancestor of {body_name!r}")
        return b

    hip = model.body(below(tb[2], tb[0])).name
    foot = model.body(tb[3])
    ankle = tb[3] if foot.parentid[0] == model.body(tb[2]).id else model.body(foot.parentid[0]).name
    torso = tb[7]
    if model.body(torso).mass[0] == 0 and model.body(torso).parentid[0] == model.body(tb[0]).id \
            and model.body(torso).jntnum[0] == 0:
        torso = tb[0]
    shoulder = below(tb[8], torso)
    geom = np.array([dist(hip, tb[2]), dist(tb[2], ankle), dist(tb[8], tb[9]), dist(tb[9], tb[10]), dist(tb[1], tb[4]),
                     abs(float(pos(tb[0])[2] - 0.5 * (pos(tb[8])[2] + pos(tb[11])[2]))),
                     float(mujoco.mj_getTotalmass(model)), float(model.body_subtreemass[model.body(hip).id]),
                     float(model.body_subtreemass[shoulder])])
    raw = np.concatenate([*(np.log(out[key]) for key in MORPH_KEYS), geom])
    return raw, np.asarray(mask, dtype=np.float64)


def morph_bounds(families: list[Family]) -> tuple[np.ndarray, np.ndarray]:
    """Per-feature (min, max) of the raw vectors over the bodies of ``families`` (the run's training bodies)."""
    raws = np.stack([r for f in families for r, _ in f.morph_raw.values()])
    with warnings.catch_warnings():  # a joint that none of these bodies has: NaN stays NaN
        warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
        return np.nanmin(raws, 0), np.nanmax(raws, 0)


def morph_scaled(raw, presence, lo, hi) -> np.ndarray:
    span = hi - lo
    const = span <= 1e-12 * np.maximum(1.0, np.abs(hi))
    vec = np.where(const, 0.0, 2 * (raw - lo) / np.where(const, 1.0, span) - 1)
    vec = np.where(np.isnan(raw), 0.0, vec)
    return np.concatenate([vec, presence]).astype(np.float32)


# ---- catalog ------------------------------------------------------------------------------------------------------------

class Catalog:
    """The run's bodies, family after family: per-body tensors in canonical slots (rows = bodies)."""

    def __init__(self, families: list[Family], bounds, device, datum: float):
        """bounds: (lo, hi) of the morphology vector; datum: contact_datum() (the G1's stance)."""
        self.families = families
        self.names = [n for f in families for n in f.names]
        if not self.names or len(set(self.names)) != len(self.names):
            raise ValueError("empty or duplicate bodies in catalog")
        self.tr = [t for f in families for t in f.trs]
        self.joints = [f.joints for f in families for _ in f.names]
        self.mask = torch.stack([t.mask for t in self.tr])
        faces = [x for f in families for x in f.faces]
        self.q0 = torch.stack([x.canonical_rest for x in faces])
        self.alpha = torch.stack([x.scale for x in faces])
        lo, hi = bounds
        self.morph = torch.tensor(np.stack([morph_scaled(*f.morph_raw[n], lo, hi) for f in families for n in f.names]),
                                  dtype=torch.float32, device=device)
        self.desc = torch.stack([x.description for x in faces])
        self.tree = torch.tensor(np.concatenate([f.trees for f in families]), device=device)
        self.contact_z = torch.tensor([CONTACT_Z + (z - datum) for f in families for z in f.stances],
                                      dtype=torch.float32, device=device)
        limits = []
        for f in families:
            jid = [f.model.joint(j).id for j in f.joints]
            for t, fields in zip(f.trs, f.fields):
                robot = torch.tensor(np.array([fields["jnt_range"][i] for i in jid]).T, device=device,
                                     dtype=torch.float32)
                limits.append(t.q_to_canonical(robot).sort(dim=0).values)
        self.lo, self.hi = torch.stack(limits).unbind(1)
        self.maskf = self.mask.float()
        if not torch.equal(self.morph[:, 125:154], self.maskf):
            raise ValueError("morphology presence block (columns 125-153) differs from the slot masks")
        self.families_by_name = {f.name: f for f in families}

    @property
    def single(self):
        return False

    def mirror_rejections(self, perm, sign):
        """Bodies whose left-right mirror is not the canonical one: empty slots not in pairs, a slot's partner not on
        the partner joint, or default pose, action scale or morphology not symmetric."""
        bad = {}
        pc = perm.long()
        for f in self.families:
            for name, tr in zip(f.names, f.trs):
                mask = tr.mask.cpu()
                if not torch.equal(mask[pc], mask):
                    bad[name] = "empty slots not in left / right pairs"
                    continue
                idx = tr.index.cpu().tolist()
                for k in range(len(mask)):
                    if mask[k] and side_key(lr_swap(f.joints[idx[k]])) != side_key(f.joints[idx[pc[k]]]):
                        bad[name] = f"slot {k} partner joint"
                        break
        q0, al, mo = self.q0.cpu(), self.alpha.cpu(), self.morph.cpu()
        for i, name in enumerate(self.names):
            if name in bad:
                continue
            if not torch.allclose(q0[i, pc] * sign, q0[i], atol=1e-6):
                bad[name] = "default pose not symmetric"
            elif not torch.allclose(al[i, pc], al[i], atol=1e-6):
                bad[name] = "action scale not symmetric"
            elif any(not torch.equal(mo[i, k * 29:(k + 1) * 29][pc], mo[i, k * 29:(k + 1) * 29]) for k in range(4)) or \
                    not torch.equal(mo[i, 125:154][pc], mo[i, 125:154]):
                bad[name] = "morphology not symmetric"
        return bad


_SIDE_WORDS = {"left": "right", "right": "left", "Left": "Right", "Right": "Left", "LEFT": "RIGHT", "RIGHT": "LEFT"}
_SIDE_TOKENS = {"l": "r", "r": "l", "L": "R", "R": "L"}


def lr_swap(name: str) -> str:
    """A robot joint name with its side swapped: the words left / right (any case) and the single-letter side tokens
    l / r / L / R between underscores or at an end (hip_rotation_l, l_leg_hpx, ..._PITCH_L)."""
    out = re.sub(r"left|right|Left|Right|LEFT|RIGHT", lambda m: _SIDE_WORDS[m.group(0)], name)
    return "_".join(_SIDE_TOKENS.get(t, t) for t in out.split("_"))


def side_key(name: str) -> str:
    """A name without a leading joint number J<digits>_ (J00_HIP_PITCH_L / J06_HIP_PITCH_R)."""
    return re.sub(r"^J\d+_", "", name)
