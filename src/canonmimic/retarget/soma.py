"""BONES-SEED SOMA Proportional BVH (each actor's own skeleton, 120 Hz, Y-up, cm) -> the retargeter's input.

The output frame is Z-up in metres; rotations are M R (M the Y-up to Z-up turn). The clip is put on the floor by its
lowest toe joint (RoboKit's rule; a clip whose toes never come below 0.1 m keeps 0.1 m). Per frame, the clearance is
a height above that floor: with body_clearance the lowest joint of the body (the subtree under Hips), so a jump keeps
its height; without it the lowest joint of the file, whose Root joint lies at the floor in every frame, so a jump is put
on the floor (the rule of configs/paper.json). Resampled to 50 Hz (t_k = k / 50; positions linear, rotations
slerp)."""

from __future__ import annotations

import gzip
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from canonmimic.retarget.bvh import (
    LEG, SOMA_TO_ROBOKIT, SOMA_YUP_TO_ROBOT_ZUP, calibration_leg_length_m, compute_bvh_fk, parse_bvh_text,
    soma_yup_points_to_robot_zup,
)

FPS = 50.0
TOES = ("LeftToeBase", "RightToeBase")
CLEARANCE = {False: "file", True: "body"}  # body_clearance -> name of the rule, kept in every cached decode


def seed_root() -> Path:
    """The BONES-SEED folder: $BONES_SEED_DIR, else $CANONMIMIC_DATA/bones-seed ($CANONMIMIC_DATA: ./data)."""
    root = os.environ.get("BONES_SEED_DIR")
    return Path(root) if root else Path(os.environ.get("CANONMIMIC_DATA", "data")) / "bones-seed"


def _body_indices(joints) -> list[int]:
    """Indices of the body subtree rooted at Hips (all joints but Root when there is no Hips)."""
    names = [j.name for j in joints]
    if "Hips" not in names:
        return [i for i, n in enumerate(names) if n != "Root"]
    keep = {names.index("Hips")}
    for i, j in enumerate(joints):
        p = j.parent_idx
        while p is not None and p >= 0:
            if p in keep:
                keep.add(i)
                break
            p = joints[p].parent_idx
    return sorted(keep)


def read_bvh(path: Path):
    path = Path(path)
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as stream:
        return parse_bvh_text(stream.read())


def slerp(q0: np.ndarray, q1: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Elementwise wxyz slerp, q [..., 4], w [..., 1]."""
    d = (q0 * q1).sum(-1, keepdims=True)
    q1 = np.where(d < 0, -q1, q1)
    d = np.abs(d).clip(max=1.0)
    th = np.arccos(d)
    s = np.sin(th)
    small = s < 1e-6
    a = np.where(small, 1 - w, np.sin((1 - w) * th) / np.where(small, 1, s))
    b = np.where(small, w, np.sin(w * th) / np.where(small, 1, s))
    q = a * q0 + b * q1
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def resample_index(n: int, fps_in: float):
    dur = (n - 1) / fps_in
    t = np.minimum(np.arange(int(np.floor(dur * FPS + 1e-9)) + 1) / FPS, dur)
    x = t * fps_in
    i0 = np.minimum(np.floor(x).astype(int), n - 1)
    return i0, np.minimum(i0 + 1, n - 1), (x - i0)


class Soma:
    """Decoder of one BVH into {T [frames, joints, 7] (position, wxyz) in `human_joint_names` order, clear [frames],
    height (the actor's leg length over the rest rig's, times height_assumption), floor}."""

    def __init__(self, human_joint_names, height_assumption: float = 1.7, seed: Path | None = None,
                 body_clearance: bool = False):
        self.names, self.h0 = list(human_joint_names), float(height_assumption)
        self.body_clearance = bool(body_clearance)
        soma_of = {robokit: soma for soma, robokit in SOMA_TO_ROBOKIT.items()}
        self.soma = [soma_of[n] for n in self.names]
        self.leg0 = calibration_leg_length_m(Path(seed or seed_root()))

    def __call__(self, bvh: Path) -> dict | None:
        """None for a clip with non-finite frames."""
        d = read_bvh(bvh)
        pos_cm, _, rot = compute_bvh_fk(d)
        if not (np.isfinite(pos_cm).all() and np.isfinite(rot).all()):
            return None
        pos = soma_yup_points_to_robot_zup(pos_cm / 100.0)
        rot = np.einsum("ij,tkjl->tkil", SOMA_YUP_TO_ROBOT_ZUP, rot)
        names = [j.name for j in d.joints]
        z0 = float(pos[:, [names.index(t) for t in TOES], 2].min())
        if z0 >= 0.1:
            z0 -= 0.1
        pos[..., 2] -= z0
        leg = float(np.linalg.norm(np.diff(pos[0, [names.index(j) for j in LEG]], axis=0), axis=-1).sum())
        idx = [names.index(s) for s in self.soma]
        i0, i1, w = resample_index(len(pos), d.fps)
        p = pos[:, idx]
        q = Rotation.from_matrix(rot[:, idx].reshape(-1, 3, 3)).as_quat().reshape(len(pos), len(idx), 4)[..., [3, 0, 1, 2]]
        P = p[i0] * (1 - w[:, None, None]) + p[i1] * w[:, None, None]
        Q = slerp(q[i0], q[i1], w[:, None, None])
        low = pos[:, _body_indices(d.joints) if self.body_clearance else slice(None), 2].min(axis=1)
        clear = np.maximum(low[i0] * (1 - w) + low[i1] * w, 0.0)
        return {"T": np.concatenate([P, Q], -1).astype(np.float32), "clear": clear.astype(np.float32),
                "height": self.h0 * leg / self.leg0, "floor": z0}
