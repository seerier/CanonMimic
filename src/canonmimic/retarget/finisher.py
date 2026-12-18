"""Finisher (CPU): the solver's joint angles -> library windows on the body's exact model.

Per window: the joint angles are put in the model's hinge order; the root is moved vertically, frame by frame, so
that the lowest colliding point of the body is at the human's clearance times the root scale (contacts stay on the
floor, flight keeps its scaled height, nothing goes through the floor); velocities are finite differences at 50 fps.
Lowest points are analytic per primitive shape; a mesh is bounded by its local bounding box.

--airborne-grounding (on with the recipe's retarget.corrections) keeps that rule on stance frames only. Across a flight
span (a run of frames whose human clearance stays above AIR_LOW_M and peaks above AIR_HIGH_M) the vertical shift is
interpolated between the stance frames around it and kept at or above -lowest point, so a tucked knee or a stretched leg
in the air does not move the root up and down, and nothing goes through the floor.

The model of a body: a generated body is compiled from body_generator.build.build_spec (the trainer's model); the robot
itself from its raw model file (the entity's spec_fn, before mjlab's collision settings).
  python -m canonmimic.retarget.finisher initial --pipes DIR --out DIR BODY ...   batch 0 -> <out>/<body>/*.npy
  python -m canonmimic.retarget.finisher online --pipes DIR BODY ...              A/batch_*.npz -> B/ one file a window
  (either with --airborne-grounding)"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from canonmimic.retarget import DEPTH

FPS = 50.0
FIELDS = ("root_pos_w", "root_quat_w", "root_lin_vel_w", "root_ang_vel_w", "joint_pos", "joint_vel")
SHAPES = (2, 3, 4, 5, 6, 7)  # sphere, capsule, ellipsoid, cylinder, box, mesh


def _subtree(m, b):
    ids, grew = {b}, True
    while grew:
        grew = False
        for i in range(m.nbody):
            if i not in ids and m.body_parentid[i] in ids:
                ids.add(i)
                grew = True
    return ids


def colliding_geoms(m) -> np.ndarray:
    return np.flatnonzero(((m.geom_contype != 0) | (m.geom_conaffinity != 0)) & (m.geom_bodyid != 0))


def foot_bodies(m, tracked) -> list[str]:
    """The foot bodies: tracked 3 / 6 when their subtree holds a colliding geom, else the body holding the borrowed
    foot of that side (geoms named <side>_feet_from_<robot>)."""
    col = colliding_geoms(m)
    out = []
    for side, name in (("left", tracked[3]), ("right", tracked[6])):
        b = m.body(name).id
        if any(int(m.geom_bodyid[g]) in _subtree(m, b) for g in col):
            out.append(name)
            continue
        donor = [g for g in col if (m.geom(g).name or "").startswith(f"{side}_feet_from_")]
        bodies = {int(m.geom_bodyid[g]) for g in donor}
        if len(bodies) != 1:
            raise ValueError(f"{side} foot: no colliding geom under {name} and borrowed feet on {bodies}")
        out.append(m.body(bodies.pop()).name)
    return out


class Robot:
    """A body's model: hinge order, colliding geoms, foot geoms."""

    def __init__(self, model, solver_joints: list[str], feet: tuple[str, str]):
        self.model = m = model
        self.joints = [m.joint(j).name for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        self.qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in self.joints])
        self.order = np.array([solver_joints.index(j) for j in self.joints]) + 7
        self.colliding = colliding_geoms(m)
        self.feet = [self.colliding[np.isin(m.geom_bodyid[self.colliding], list(_subtree(m, m.body(f).id)))]
                     for f in feet]
        if not all(len(f) for f in self.feet):
            raise ValueError(f"no colliding geom on a foot of {feet}")
        if not np.isin(m.geom_type[self.colliding], SHAPES).all():
            raise ValueError("unsupported collision shape")
        self.box = np.flatnonzero(m.geom_type[self.colliding] == mujoco.mjtGeom.mjGEOM_MESH)
        self.data = mujoco.MjData(m)

    def _bottoms(self, X: np.ndarray, M: np.ndarray) -> np.ndarray:
        """Lowest world z of the colliding geoms over frames: X [n, G, 3] centres, M [n, G, 9] rotations."""
        m, g = self.model, self.colliding
        s, t = m.geom_size[g], m.geom_type[g]
        z, r2 = X[..., 2], M[..., 6:9]
        out = z - s[:, 0]
        for code in (3, 4, 5, 6):
            k = np.flatnonzero(t == code)
            if not len(k):
                continue
            zk, rk, sk = z[:, k], r2[:, k], s[k]
            if code == 3:
                out[:, k] = zk - sk[:, 0] - sk[:, 1] * np.abs(rk[..., 2])
            elif code == 4:
                out[:, k] = zk - np.sqrt(((rk * sk) ** 2).sum(-1))
            elif code == 5:
                out[:, k] = zk - sk[:, 1] * np.abs(rk[..., 2]) - sk[:, 0] * np.sqrt(np.maximum(0.0, 1 - rk[..., 2] ** 2))
            else:
                out[:, k] = zk - (np.abs(rk) * sk).sum(-1)
        if len(self.box):
            ids = self.colliding[self.box]
            axis = M[:, self.box, 6:9]
            aabb = m.geom_aabb[ids]
            out[:, self.box] = X[:, self.box, 2] + (axis * aabb[:, :3]).sum(-1) - (np.abs(axis) * aabb[:, 3:]).sum(-1)
        return out

    def lows(self, root_pos, root_quat, joint_pos):
        """Per frame: the lowest colliding point [n] and the foot geoms' (x, y, bottom z) [n, F, 3]."""
        d, n, c = self.data, len(root_pos), self.colliding
        fi = np.concatenate([np.searchsorted(c, f) for f in self.feet])
        X, M = np.empty((n, len(c), 3)), np.empty((n, len(c), 9))
        for t in range(n):
            d.qpos[:3], d.qpos[3:7], d.qpos[self.qadr] = root_pos[t], root_quat[t], joint_pos[t]
            mujoco.mj_kinematics(self.model, d)
            X[t], M[t] = d.geom_xpos[c], d.geom_xmat[c]
        b = self._bottoms(X, M)
        return b.min(1), np.concatenate([X[:, fi, :2], b[:, fi, None]], -1)


AIR_HIGH_M = 0.05  # airborne grounding: a flight span peaks above this human clearance (m) ...
AIR_LOW_M = 0.015  # ... and lasts while the clearance stays above this one


def airborne_mask(clear: np.ndarray, hi_thr: float = AIR_HIGH_M, lo_thr: float = AIR_LOW_M) -> np.ndarray:
    """Frames of flight spans: runs of clear > lo_thr whose peak exceeds hi_thr."""
    n = len(clear)
    air = np.zeros(n, dtype=bool)
    i = 0
    while i < n:
        if clear[i] > lo_thr:
            j = i
            while j < n and clear[j] > lo_thr:
                j += 1
            if float(clear[i:j].max()) > hi_thr:
                air[i:j] = True
            i = j
        else:
            i += 1
    return air


def airborne_shift(clear: np.ndarray, low: np.ndarray, root_scale: float) -> np.ndarray:
    """Per-frame vertical root shift of the airborne rule: the stance rule on stance frames; across flight spans the
    stance shift interpolated linearly, at least -low (the lowest point stays at or above the floor)."""
    clear64 = np.asarray(clear, dtype=np.float64)
    dz_ground = root_scale * clear64 - low
    n = len(clear64)
    air = airborne_mask(clear64)
    finite = np.isfinite(dz_ground)
    stance = np.flatnonzero((~air) & finite)
    if len(stance) > 0 and air.any():
        dz_air = np.interp(np.arange(n, dtype=np.float64), stance.astype(np.float64), dz_ground[stance])
        return np.where(air, np.maximum(dz_air, -low), dz_ground)
    if air.all() and n > 0 and finite.any():
        return np.maximum(np.full(n, float(np.median(dz_ground[finite])), dtype=np.float64), -low)
    return dz_ground


def finish(robot: Robot, q: np.ndarray, clear: np.ndarray, root_scale: float, airborne: bool = False) -> dict:
    root_pos, root_quat, joint_pos = q[:, :3].astype(np.float64), q[:, 3:7].astype(np.float64), q[:, robot.order]
    root_quat /= np.linalg.norm(root_quat, axis=1, keepdims=True)
    low, feet = robot.lows(root_pos, root_quat, joint_pos)
    dz = airborne_shift(clear, low, root_scale) if airborne else root_scale * clear - low
    root_pos[:, 2] += dz  # a vertical translation: the lowest point and the feet move by dz
    R = Rotation.from_quat(root_quat[:, [1, 2, 3, 0]])
    n = len(q)
    if n >= 3:
        ang = np.empty((n, 3))
        ang[1:-1] = (R[2:] * R[:-2].inv()).as_rotvec() * FPS / 2
        ang[0] = (R[1] * R[0].inv()).as_rotvec() * FPS
        ang[-1] = (R[-1] * R[-2].inv()).as_rotvec() * FPS
    else:
        ang = np.zeros((n, 3))
    out = {"root_pos_w": root_pos, "root_quat_w": root_quat, "root_lin_vel_w": np.gradient(root_pos, 1 / FPS, axis=0),
           "root_ang_vel_w": ang, "joint_pos": joint_pos, "joint_vel": np.gradient(joint_pos, 1 / FPS, axis=0)}
    return {k: v.astype(np.float32) for k, v in out.items()}


def split_name(name: str) -> tuple[str, int]:
    """Release body name -> (robot, index): "<robot>" is index 0, "<robot>_<k>" index k (robot names may hold "_")."""
    from canonmimic.robots import cards

    if name in cards():
        return name, 0
    robot, _, k = name.rpartition("_")
    if robot not in cards() or not k.isdigit() or int(k) < 1:
        raise ValueError(f"{name}: not a body name (<robot> or <robot>_<k>, robots {', '.join(cards())})")
    return robot, int(k)


def body_models(names, data=None, folder=None) -> dict:
    """{body name: (exact compiled model, tracked links)} for release body names (<robot> or <robot>_<k>)."""
    from canonmimic.body_generator.build import Base, build_spec, load_bodies
    from canonmimic.robots import get
    from canonmimic.robots.robot import build

    data = Path(data or os.environ.get("CANONMIMIC_DATA", "data"))
    bases, out = {}, {}

    def base(name):
        if name not in bases:
            bases[name] = Base(build(get(name), data / "robots", data / "models"))
        return bases[name]

    for name in names:
        robot, k = split_name(name)
        B = base(robot)
        if k == 0:
            model = B.built.entity_cfg(0).spec_fn().compile()
        else:
            (body,) = [b for b in load_bodies(robot, folder) if b["name"] == name]
            donors = {d: base(d) for d in sorted((body.get("donors") or {}).values())}
            model = build_spec(B, body, donors).compile()
        out[name] = (model, list(B.robot.tracked))
    return out


def robot_of(model, tracked, solver_joints) -> Robot:
    return Robot(model, [str(j) for j in solver_joints], tuple(foot_bodies(model, tracked)))


def write_library(dest: Path, motions: list[dict], joints: list[str], names) -> None:
    """The motions end to end -> <dest>/{FIELDS}.npy, motion_ends.npy, joint_names.json, motion_names.json; written into
    a temporary folder and renamed when complete."""
    stage = dest.parent / f".tmp_{dest.name}_{os.getpid()}"
    stage.mkdir(parents=True)
    for f in FIELDS:
        np.save(stage / f"{f}.npy", np.concatenate([m[f] for m in motions]))
    np.save(stage / "motion_ends.npy", np.cumsum([len(m["joint_pos"]) for m in motions], dtype=np.int64))
    (stage / "joint_names.json").write_text(json.dumps(joints))
    (stage / "motion_names.json").write_text(json.dumps([str(x) for x in names]))
    stage.rename(dest)


def initial(pipes: Path, out: Path, bodies: list[str], data=None, airborne: bool = False, folder=None) -> None:
    """Batch 0 of every body -> the folder <out>/<body> (write_library)."""
    models = body_models(bodies, data, folder)
    for b in bodies:
        dest = out / b
        if (dest / "motion_names.json").exists():
            continue
        with np.load(pipes / b / "A" / "batch_0000000.npz") as z:
            z = dict(z)
        model, tracked = models[b]
        robot = robot_of(model, tracked, z["solver_joints"])
        res = [finish(robot, q, c, float(rs), airborne)
               for k, (q, c, rs) in enumerate(zip(z["q"], z["clear"], z["root_scale"], strict=True))]
        write_library(dest, res, robot.joints, z["names"])
        print(f"[finisher] {b}: {len(res)} first windows", flush=True)


def online(pipes: Path, bodies: list[str], depth: int = DEPTH, data=None, airborne: bool = False,
           folder=None) -> None:
    """For every body of the lane, each A/batch_<n>.npz -> B/batch_<n>_<k>.npz, one window per file ({names [1],
    <body>/<field> [1, L, .]}); at most `depth` finished files wait per body; the A file is removed after its B files
    exist. Batch 0 is the first library (initial) and is not published again."""
    t0 = time.time()
    models = body_models(bodies, data, folder)
    print(f"[finisher] {len(models)} bodies ready in {time.time() - t0:.0f} s", flush=True)
    robots = {}
    while True:
        busy = False
        for b in bodies:
            A, B = pipes / b / "A", pipes / b / "B"
            B.mkdir(parents=True, exist_ok=True)
            files = [f for f in sorted(A.glob("batch_*.npz")) if f.name != "batch_0000000.npz"]
            if not files or len(list(B.glob("batch_*.npz"))) >= depth:
                continue
            with np.load(files[0]) as z:
                z = dict(z)
            if b not in robots:
                robots[b] = robot_of(*models[b], z["solver_joints"])
            robot = robots[b]
            for k, (q, c, rs, name) in enumerate(zip(z["q"], z["clear"], z["root_scale"], z["names"], strict=True)):
                r = finish(robot, q, c, float(rs), airborne)
                pend = B / f"pending_{files[0].stem}_{k:02d}.npz"
                np.savez(pend, names=np.array([str(name)]), **{f"{b}/{f}": r[f][None] for f in FIELDS})
                pend.rename(B / f"{files[0].stem}_{k:02d}.npz")
            files[0].unlink()
            busy = True
        if not busy:
            time.sleep(0.2)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("initial", "online"))
    ap.add_argument("--pipes", type=Path, required=True)
    ap.add_argument("--out", type=Path, help="initial: folder of the first library")
    ap.add_argument("--airborne-grounding", action="store_true", help="the airborne grounding rule (module docstring)")
    ap.add_argument("--bodies-dir", type=Path, help="folder of the generated bodies (a recipe's \"bodies\")")
    ap.add_argument("bodies", nargs="+")
    a = ap.parse_args(argv)
    if a.action == "initial":
        if a.out is None:
            ap.error("initial needs --out")
        initial(a.pipes, a.out, a.bodies, airborne=a.airborne_grounding, folder=a.bodies_dir)
    else:
        online(a.pipes, a.bodies, airborne=a.airborne_grounding, folder=a.bodies_dir)


if __name__ == "__main__":
    main()
