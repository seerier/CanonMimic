"""BONES-SEED BVH hierarchy and forward kinematics, in the files' own centimetres."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class Joint:
    name: str
    parent_idx: int
    offset: np.ndarray
    channels: tuple[str, ...] = ()


@dataclass
class Motion:
    joints: tuple[Joint, ...]
    motion_data: np.ndarray
    frame_time: float

    @property
    def fps(self):
        return 1 / self.frame_time


def parse_bvh_text(text):
    hierarchy, header, frames = text.partition("MOTION")
    if not header:
        raise ValueError("BVH is missing its MOTION section")
    joints, stack = [], []
    pending = None
    for line in hierarchy.replace("{", "\n{\n").replace("}", "\n}\n").splitlines():
        words = line.split()
        if not words:
            continue
        tag = words[0]
        if tag in ("ROOT", "JOINT"):
            pending = len(joints)
            joints.append(Joint(words[1], stack[-1] if stack else -1, np.zeros(3, np.float32)))
        elif tag == "End":
            pending = None
        elif tag == "{":
            stack.append(pending)
        elif tag == "}":
            stack.pop()
        elif tag == "OFFSET" and stack[-1] is not None:
            joints[stack[-1]].offset = np.asarray(words[1:], np.float32)
        elif tag == "CHANNELS":
            if int(words[1]) != len(words[2:]):
                raise ValueError(f"Invalid BVH channel declaration: {line}")
            joints[stack[-1]].channels = tuple(words[2:])
    count, dt, values = frames.lstrip().split("\n", 2)
    shape = int(count.split(":")[1]), sum(len(j.channels) for j in joints)
    data = np.fromstring(values, sep=" ", dtype=np.float32).reshape(shape)
    return Motion(tuple(joints), data, float(dt.split(":")[1]))


def compute_bvh_fk(motion):
    """Per frame and joint: world position [T, J, 3], local and world rotation matrices [T, J, 3, 3]."""
    shape = (len(motion.motion_data), len(motion.joints))
    pos = np.empty((*shape, 3), np.float32)
    local = np.empty((*shape, 3, 3), np.float32)
    world = np.empty_like(local)
    cursor = 0
    for i, joint in enumerate(motion.joints):
        translations = np.broadcast_to(joint.offset, (shape[0], 3)).copy()
        axes, angles = [], []
        for channel in joint.channels:
            column = motion.motion_data[:, cursor]
            cursor += 1
            axis = channel[0].upper()
            if channel.endswith("position"):
                translations[:, "XYZ".index(axis)] = column
            else:
                axes.append(axis)
                angles.append(column)
        if axes:
            local[:, i] = Rotation.from_euler("".join(axes), np.column_stack(angles), degrees=True).as_matrix()
        else:
            local[:, i] = np.eye(3)
        parent = joint.parent_idx
        if parent < 0:
            pos[:, i], world[:, i] = translations, local[:, i]
        else:
            pos[:, i] = pos[:, parent] + np.einsum("tij,tj->ti", world[:, parent], translations)
            world[:, i] = world[:, parent] @ local[:, i]
    return pos, local, world


SOMA_TO_ROBOKIT = {"Hips": "pelvis", "Chest": "spine3", "Head": "Head"}
for _side in ("Left", "Right"):
    for _bone, _role in (("Leg", "hip"), ("Shin", "knee"), ("Foot", "foot"), ("ToeBase", "toe"),
                         ("Arm", "shoulder"), ("ForeArm", "elbow"), ("Hand", "wrist")):
        SOMA_TO_ROBOKIT[_side + _bone] = f"{_side.lower()}_{_role}"

SOMA_YUP_TO_ROBOT_ZUP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], np.float32)
LEG = ("LeftLeg", "LeftShin", "LeftFoot")


def soma_yup_points_to_robot_zup(points):
    return points @ SOMA_YUP_TO_ROBOT_ZUP.T


@cache
def rest_pose(seed: Path):
    """{SOMA joint: (position m, rotation matrix)} of the SOMA base rig at rest, Z-up."""
    path = Path(seed) / "soma_shapes/soma_base_rig/soma_base_skel_minimal.bvh"
    motion = parse_bvh_text(path.read_text())
    pos, _, rot = compute_bvh_fk(motion)
    points = soma_yup_points_to_robot_zup(pos[0] / 100)
    orientations = SOMA_YUP_TO_ROBOT_ZUP @ rot[0]
    return {j.name: (p, r) for j, p, r in zip(motion.joints, points, orientations, strict=True)}


def calibration_leg_length_m(seed):
    rest = rest_pose(seed)
    return float(np.linalg.norm(np.diff([rest[j][0] for j in LEG], axis=0), axis=-1).sum())
