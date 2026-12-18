"""Fourier N1: 23 joints.

Model: n1_mocap.xml as shipped with GMR (YanjieZe/GMR), without its second <worldbody> (a floor and a light).
GMR is MIT-licensed; the model folder assets/fourier_n1 carries its own license, LGPL-3.0.
Motors: Fourier's Isaac Lab configuration (FFTAI/fourier_lab, fouriern1_humanoid.py).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from canonmimic.interface.joints import JointMap
from canonmimic.robots.robot import Motors, Robot, Source, absolute_assets, write_if_changed

def without_floor(maker_file: Path, robots_dir: Path, out_dir: Path) -> Path:
    """n1_mocap.xml without its second <worldbody> (a floor plane and a light), asset paths absolute."""
    root = ET.parse(maker_file).getroot()
    worlds = root.findall("worldbody")
    if len(worlds) != 2 or worlds[1].findall("body") or worlds[0].findall("geom"):
        raise ValueError(f"{maker_file}: expected the robot's worldbody and a second one with static elements only")
    root.remove(worlds[1])
    absolute_assets(root, maker_file)
    return write_if_changed(out_dir / "nofloor_n1_mocap.xml", ET.tostring(root, encoding="unicode"))


ROBOT = Robot(
    name="n1",
    source=Source(repo="https://github.com/YanjieZe/GMR", commit="25f56db79ac411258b377b6d4ccba0c8ff3372ac",
                  path="assets/fourier_n1/n1_mocap.xml",
                  sha256="d2bbf71eec5921a407db2ae86d9a01d01c7b2bea3846707f56bfd58818a719cc", license="LGPL-3.0-only",
                  folders=('assets/fourier_n1',)),
    model="training",
    motors=(  # stiffness, damping, effort limit (N m), armature (kg m^2), velocity limit (rad/s)
        Motors(r"(left|right)_hip_(yaw|roll)_joint", 150.0, 5.0, 54.0, 0.165, None),
        Motors(r"(left|right)_(hip_pitch|knee_pitch)_joint", 200.0, 5.0, 95.0, 0.121, None),
        Motors(r"waist_yaw_joint", 200.0, 5.0, 54.0, 0.165, None),
        Motors(r"(left|right)_ankle_(pitch|roll)_joint", 20.0, 2.0, 30.0, 0.031, None),
        Motors(r"(left|right)_shoulder_pitch_joint", 100.0, 5.0, 54.0, 0.165, None),
        Motors(r"(left|right)_shoulder_roll_joint", 100.0, 5.0, 54.0, 0.031, None),
        Motors(r"(left|right)_(shoulder_yaw|elbow_pitch)_joint", 50.0, 2.0, 30.0, 0.031, None),
        Motors(r"(left|right)_wrist_yaw_joint", 50.0, 2.0, 30.0, 0.031, None),
    ),
    start_height=0.7,
    start_pose={"left_hip_pitch_joint": -0.2618, "right_hip_pitch_joint": -0.2618, "left_knee_pitch_joint": 0.5236, "right_knee_pitch_joint": 0.5236, "left_ankle_pitch_joint": -0.2618, "right_ankle_pitch_joint": -0.2618},
    tracked=("base_link", "left_thigh_roll_link", "left_shank_pitch_link", "left_foot_pitch_link", "right_thigh_roll_link", "right_shank_pitch_link", "right_foot_pitch_link", "torso_link", "left_upper_arm_roll_link", "left_lower_arm_pitch_link", "left_end_effector_link", "right_upper_arm_roll_link", "right_lower_arm_pitch_link", "right_end_effector_link"),
    root="base_link",
    torso="torso_link",
    joint_map=JointMap(
        joints={"left_knee_joint": "left_knee_pitch_joint", "left_elbow_joint": "left_elbow_pitch_joint", "left_wrist_roll_joint": "left_wrist_yaw_joint", "right_knee_joint": "right_knee_pitch_joint", "right_elbow_joint": "right_elbow_pitch_joint", "right_wrist_roll_joint": "right_wrist_yaw_joint", "left_wrist_pitch_joint": None, "left_wrist_yaw_joint": None, "right_wrist_pitch_joint": None, "right_wrist_yaw_joint": None, "waist_roll_joint": None, "waist_pitch_joint": None},
        sign={"left_wrist_roll_joint": -1.0, "right_wrist_roll_joint": -1.0},
    ),
    fix_source=without_floor,
)
