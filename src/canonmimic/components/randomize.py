"""Randomized contact, motor and joint parameters of a training on many bodies: the terms that PartyMimic added to its own
simulator after the version this repository starts from (its commits 08979361 and 6dcb539f), here on every body's own
values. They add to what every training draws: sliding friction of the robot, centre of mass of the torso, wrist
payload and encoder offsets (canonmimic.trainer.dr); the command lag is a trainer flag (--act_lag).

The recipe's optional "randomization" group; a missing or null entry is off:

  solref               [low, high]: time constant (s) of the contact springs of the robot, one value per world
  kp, kd               [low, high]: factor on the stiffness and on the damping gain of every motor
  armature, damping    [low, high]: factor on the rotor inertia and on the passive damping of every joint, each a
                       factor on the model's own value: a joint whose model value is 0 keeps 0, so the factor does
                       nothing there (passive damping is 0 on many joints; the motors' damping gain is kd)
  foot_torsion         [low, high]: torsional friction (m) of the feet, one value per world, the floor at the low end.
                       Only for foot_torsion_robots: PartyMimic uses it for the RP1, whose model file has 0.2, enough to
                       keep a foot from turning on the spot. MuJoCo uses torsional friction only at a contact dimension of
                       4 or more and takes a contact's parameters from the geom of higher priority; the robots of this
                       repository have feet of contact dimension 3 and priority 1 (canonmimic.robots.robot), so the drawn
                       value is written but does not act on such feet
  foot_torsion_robots  robot names
  floor_friction       true: the floor has the low end of the robot's sliding friction range, so that the robot's drawn
                       friction decides every contact; false: the floor keeps 1. The feet have priority over the floor, so
                       their drawn friction decides their contacts either way; any other part meets the larger of its own
                       friction and the floor's, so with false a drawn friction below 1 has no effect there

Every world draws once, uniformly, when the simulator is built, and keeps its values (a continued run builds it anew, with
the same --seed). The world model and the critic see them in the simulation context, those of joints without a canonical
slot excepted (a slot without a joint, and a factor on a value of 0, show the middle of the range). The policy does not see
them: its description and its action scale keep the body's nominal values, so it learns to cope with a robot whose
motors are not quite as described."""

from __future__ import annotations

import re
from dataclasses import replace

import mujoco
import numpy as np
import torch
from mjlab.managers.event_manager import RecomputeLevel

RANGES = ("solref", "kp", "kd", "armature", "damping", "foot_torsion")
PER_JOINT = ("kp", "kd", "armature", "damping")  # slices of the simulation context with one entry per canonical slot
FOOT_ROLES = (3, 6)  # left and right ankle roll link among the 14 tracked roles


def randomization_settings(group: dict | None) -> dict:
    """The recipe's "randomization" group with every key present."""
    group = group or {}
    unknown = set(group) - set(RANGES) - {"foot_torsion_robots", "floor_friction"}
    if unknown:
        raise ValueError(f"unknown randomization entries {sorted(unknown)}")
    out = {k: group.get(k) for k in RANGES}
    for k, r in out.items():
        if r is not None and not (len(r) == 2 and 0 < r[0] <= r[1]):
            raise ValueError(f"randomization.{k} {r} is not [low, high] with 0 < low <= high")
    out["foot_torsion_robots"] = list(group.get("foot_torsion_robots") or ())
    out["floor_friction"] = bool(group.get("floor_friction", False))
    if (out["foot_torsion"] is None) != (not out["foot_torsion_robots"]):
        raise ValueError("randomization.foot_torsion and foot_torsion_robots go together")
    return out


def active(group: dict) -> bool:
    return group["floor_friction"] or any(group[k] for k in RANGES)


def with_context(spec, group: dict):
    """The canonical robot whose simulation context has PartyMimic's slices for the drawn values."""
    dr = spec.dr
    if group["solref"]:
        dr = replace(dr, solref_geoms=".*", solref_timeconst=tuple(group["solref"]))
    if group["kp"] or group["kd"]:
        dr = replace(dr, pd_gain_scale=(((), tuple(group["kp"] or (1, 1)), tuple(group["kd"] or (1, 1))),))
    for k in ("armature", "damping"):
        if group[k]:
            dr = replace(dr, **{f"{k}_range": tuple(group[k])})
    return replace(spec, dr=dr)


def without_context(dr):
    """What a robot's own simulator randomizes itself: everything but the terms drawn here."""
    return replace(dr, wrist_payload=0.0, solref_geoms=None, pd_gain_scale=(), armature_range=None, damping_range=None)


def draw(sim, group: dict, index: dict) -> torch.Tensor:
    """Draw the parameters of every world of one robot's simulator (components.sim.RobotSim, its bodies' own values in
    place) and write them into the model. Returns the columns of the simulation context, (worlds, n), in the order of
    with_context's slices and foot_torsion. An evaluation (sim.randomize false) changes nothing and gets the middles."""
    family, dev, on = sim.family, sim.device, sim.randomize
    U, model, body = family.model, sim.sim.model, sim.world_local
    N, joints = sim.N, list(family.joints)
    fields = {"solref": ["geom_solref"], "kp": ["actuator_gainprm", "actuator_biasprm"], "kd": ["actuator_biasprm"],
              "armature": ["dof_armature"], "damping": ["dof_damping"], "foot_torsion": ["geom_friction"]}
    sim.sim.expand_model_fields(tuple(sorted({f for k in RANGES if group[k] for f in fields[k]} | {"geom_friction"})))

    def tensor(x):
        return torch.as_tensor(np.asarray(x), device=dev)

    def sample(r, n):
        return torch.empty(N, n, device=dev).uniform_(*r) if on else torch.full((N, n), sum(r) / 2, device=dev)

    def slots(v, empty):  # per joint of the robot -> canonical slots; a factor has no sign
        return torch.where(sim.wt.mask[body], torch.gather(v, -1, sim.wt.index[body]), empty)

    colliding = [g for g in range(U.ngeom) if (U.geom_contype[g] or U.geom_conaffinity[g]) and U.geom_bodyid[g] > 0]
    S = sim.sim.mj_model
    floor = tensor(np.flatnonzero(S.body_weldid[S.geom_bodyid] == 0))
    columns, done = [], []
    if group["floor_friction"] and on:
        low = sim.randomizer.cfg.friction_range[0]
        model.geom_friction[:, floor, 0] = low
        done.append(f"floor friction {low}")
    if group["solref"]:
        geoms = [g for g in colliding if re.fullmatch(".*_collision", U.geom(g).name or "")] or colliding
        t = sample(group["solref"], 1)
        if on:
            model.geom_solref[:, tensor(index["geom"][geoms]), 0] = t.expand(N, len(geoms))
            model.geom_solref[:, tensor(index["geom"][geoms]), 1] = 1.0
        columns.append(torch.cat((t, torch.ones_like(t)), -1))
        done.append(f"solref {group['solref']} on {len(geoms)} geoms")
    if group["kp"] or group["kd"]:
        for i in range(U.nu):
            if (U.actuator_trntype[i] != mujoco.mjtTrn.mjTRN_JOINT or U.actuator_gaintype[i] != mujoco.mjtGain.mjGAIN_FIXED
                    or U.actuator_biastype[i] != mujoco.mjtBias.mjBIAS_AFFINE):
                raise ValueError(
                    f"{family.name}: actuator {U.actuator(i).name} is not a position actuator of a joint (a robot card "
                    "with a stall torque gets a DC motor model). The randomization of kp and kd needs position "
                    f"actuators: remove the keys kp and kd from the recipe's randomization group, or {family.name} from "
                    "its robots")
        acts = tensor(index["actuator"][: U.nu])
        of = tensor([joints.index(U.joint(int(U.actuator_trnid[i, 0])).name) for i in range(U.nu)])
        kp, kd = (sample(group[k] or (1.0, 1.0), len(joints)) for k in ("kp", "kd"))
        if on:
            model.actuator_gainprm[:, acts, 0] = model.actuator_gainprm[:, acts, 0] * kp[:, of]
            model.actuator_biasprm[:, acts, 1] = model.actuator_biasprm[:, acts, 1] * kp[:, of]
            model.actuator_biasprm[:, acts, 2] = model.actuator_biasprm[:, acts, 2] * kd[:, of]
        columns += [slots(kp, 1.0), slots(kd, 1.0)]
        done.append(f"kp {group['kp']} kd {group['kd']} on {U.nu} motors")
    dofs = tensor(index["dof"][U.jnt_dofadr[[U.joint(j).id for j in joints]]])
    for k in ("armature", "damping"):
        if group[k]:
            field, factor, middle = getattr(model, f"dof_{k}"), sample(group[k], len(joints)), sum(group[k]) / 2
            own = field[:, dofs].clone()
            if on:
                field[:, dofs] = own * factor
            columns.append(slots(torch.where(own == 0, middle, factor), middle))
            done.append(f"{k} {group[k]} on {len(joints)} joints")
    if group["foot_torsion"]:
        r = group["foot_torsion"]
        if family.name in group["foot_torsion_robots"]:
            feet = {U.body(family.tracked[k]).id for k in FOOT_ROLES}
            for b in range(1, U.nbody):  # with the bodies below them; a body is numbered after its parent
                if int(U.body_parentid[b]) in feet:
                    feet.add(b)
            geoms = [g for g in colliding if int(U.geom_bodyid[g]) in feet]
            if not geoms:
                raise ValueError(f"{family.name}: no foot geoms for foot_torsion")
            t = sample(r, 1)
            if on:
                model.geom_friction[:, floor, 1] = r[0]
                model.geom_friction[:, tensor(index["geom"][geoms]), 1] = t.expand(N, len(geoms))
            columns.append(t)
            done.append(f"foot torsion {r} on {len(geoms)} geoms")
        else:
            columns.append(torch.full((N, 1), sum(r) / 2, device=dev))
    if done and on:
        sim.sim.recompute_constants(RecomputeLevel.set_const)
        print(f"[randomize] {family.name}: {N} worlds: " + "; ".join(done), flush=True)
    return torch.cat(columns, -1) if columns else torch.zeros(N, 0, device=dev)
