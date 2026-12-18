"""Booster T1: 27 joints and a two-joint head.

Model: BoosterRobotics/booster_assets, T1_29dof.urdf, without its commented-out <mujoco> block. Motors: the
maker's training configuration (booster_train, booster_t1.py and its actuator classes); the wrist motors are
inferred from the URDF limits. The free joint is on the trunk; the waist joint carries the pelvis below it.
"""

from __future__ import annotations

import re
from pathlib import Path

from math import pi as PI

from canonmimic.interface.joints import JointMap
from canonmimic.robots.robot import Motors, Robot, Source, write_if_changed

def without_mujoco_comment(maker_file: Path, robots_dir: Path, out_dir: Path) -> Path:
    """T1_29dof.urdf without its commented-out <mujoco> block, mesh paths absolute."""
    text, n = re.subn(r"<!--(?:(?!-->).)*<mujoco(?:(?!-->).)*-->", "", maker_file.read_text(), flags=re.S)
    if n != 1 or "<mujoco" in text:
        raise ValueError(f"{maker_file}: expected one commented-out <mujoco> block, removed {n}")
    meshes = (maker_file.parent / "meshes").resolve()

    def absolute(m: re.Match) -> str:
        path = meshes / m.group(1)
        if not path.is_file():
            raise FileNotFoundError(path)
        return f'filename="{path}"'

    text, n = re.subn(r'filename="meshes/([^"/]+)"', absolute, text)
    if n != 31 or re.search(r'filename="(?!/)', text):
        raise ValueError(f"{maker_file}: rewrote {n} mesh paths, expected 31")
    return write_if_changed(out_dir / "T1_29dof_resolved.urdf", text)


ROBOT = Robot(
    name="t1",
    source=Source(repo="https://github.com/BoosterRobotics/booster_assets", commit="12a97516f57469078707afb587a5f84c1cb110d1",
                  path="robots/T1/T1_29dof.urdf",
                  sha256="e2bb70467a5b7685a47fe79d406a396cb06a4551623e5e24f97e031206e938ea", license="BSD-3-Clause",
                  folders=('robots/T1',)),
    model="training",
    motors=(  # stiffness, damping, effort limit (N m), armature (kg m^2), velocity limit (rad/s)
        Motors(r"(left|right)_hip_pitch_joint", 33.09289409453019, 3.950173257383707, 98.8, 0.0523908, 15.29),
        Motors(r"(left|right)_hip_(roll|yaw)_joint", 30.200989465607023, 3.60497756989125, 68.0, 0.0478125, 14.66),
        Motors(r"(left|right)_knee_pitch_joint", 40.17399573751562, 4.79541750417082, 130.5, 0.0636012, 14.76),
        Motors(r"(left|right)_ankle_pitch_joint", 42.89592209161117, 5.120323529669914, 73.1, 0.0679104, 7.29),
        Motors(r"(left|right)_ankle_roll_joint", 12.868776627483351, 1.5360970589009741, 17.2, 0.020373119999999998, 12.15),
        Motors(r"waist_yaw_joint", 30.200989465607023, 3.60497756989125, 68.0, 0.0478125, 14.66),
        Motors(r"(left|right)_(shoulder_pitch|shoulder_roll|elbow_pitch|elbow_yaw)_joint", 17.846013389258083, 2.1302109340993156, 38.3, 0.0282528, 17.59),
        Motors(r"(left|right)_wrist_(pitch|roll)_joint", 1.1369784269404997, 0.1357168026312, 7.0, 0.0018, 41.89),
        Motors(r"(left|right)_wrist_yaw_joint", 17.846013389258083, 2.1302109340993156, 38.3, 0.0282528, 17.59),
        Motors(r"aahead_(yaw|pitch)_joint", 1.1369784269404997, 0.1357168026312, 7.0, 0.0018, 41.89),
    ),
    start_height=0.7,
    start_pose={"left_shoulder_pitch_joint": 0.2, "right_shoulder_pitch_joint": 0.2, "left_shoulder_roll_joint": -1.3, "right_shoulder_roll_joint": 1.3, "left_elbow_yaw_joint": -0.5, "right_elbow_yaw_joint": 0.5, "left_hip_pitch_joint": -0.2, "right_hip_pitch_joint": -0.2, "left_knee_pitch_joint": 0.4, "right_knee_pitch_joint": 0.4, "left_ankle_pitch_joint": -0.2, "right_ankle_pitch_joint": -0.2},
    tracked=("waist_yaw_link", "left_hip_roll_link", "left_knee_pitch_link", "left_ankle_roll_link", "right_hip_roll_link", "right_knee_pitch_link", "right_ankle_roll_link", "trunk", "left_shoulder_roll_link", "left_elbow_yaw_link", "left_wrist_roll_link", "right_shoulder_roll_link", "right_elbow_yaw_link", "right_wrist_roll_link"),
    root="trunk",
    torso="trunk",
    joint_map=JointMap(
        joints={"left_knee_joint": "left_knee_pitch_joint", "left_shoulder_yaw_joint": "left_elbow_pitch_joint", "left_elbow_joint": "left_elbow_yaw_joint", "left_wrist_roll_joint": "left_wrist_pitch_joint", "left_wrist_pitch_joint": "left_wrist_yaw_joint", "left_wrist_yaw_joint": "left_wrist_roll_joint", "right_knee_joint": "right_knee_pitch_joint", "right_shoulder_yaw_joint": "right_elbow_pitch_joint", "right_elbow_joint": "right_elbow_yaw_joint", "right_wrist_roll_joint": "right_wrist_pitch_joint", "right_wrist_pitch_joint": "right_wrist_yaw_joint", "right_wrist_yaw_joint": "right_wrist_roll_joint", "waist_roll_joint": None, "waist_pitch_joint": None},
        sign={"waist_yaw_joint": -1.0, "left_shoulder_yaw_joint": -1.0, "right_elbow_joint": -1.0, "right_wrist_roll_joint": -1.0, "right_wrist_pitch_joint": -1.0},
        offset={"left_shoulder_roll_joint": -PI / 2, "right_shoulder_roll_joint": PI / 2, "left_elbow_joint": -PI / 2, "right_elbow_joint": PI / 2},
    ),
    held=("aahead_yaw_joint", "aahead_pitch_joint",),
    fix_source=without_mujoco_comment,
)
