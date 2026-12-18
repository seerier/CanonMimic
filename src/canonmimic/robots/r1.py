"""Unitree R1: 24 joints.

Model and motor groups: unitreerobotics/unitree_rl_mjlab, r1.xml and the R1 entry of its mjlab configuration. Two
contact excludes of r1.xml name wrist links this robot does not have; they are dropped.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

from canonmimic.interface.joints import JointMap
from canonmimic.robots.robot import Motors, Robot, Source


def without_wrist_excludes(root: ET.Element) -> None:
    """Drop the contact excludes that name the wrist pitch links, which r1.xml does not have."""
    contact = root.find("contact")
    for e in list(contact.findall("exclude")):
        if {e.get("body1"), e.get("body2")} & {"left_wrist_pitch_link", "right_wrist_pitch_link"}:
            contact.remove(e)


ROBOT = Robot(
    name="r1",
    source=Source(repo="https://github.com/unitreerobotics/unitree_rl_mjlab",
                  commit="1425b15f73bd4095f0df53709d7c389c3eb9e790",
                  path="src/assets/robots/unitree_r1/xmls/r1.xml",
                  sha256="19c2291ce675217cc193092e59726bbd8d21c53bd5b2599912b60fe538f2de5f", license="Apache-2.0",
                  folders=("src/assets/robots/unitree_r1/xmls",)),
    model="shipped",
    motors=(  # stiffness, damping, effort limit (N m), armature (kg m^2)
        Motors((r".*_hip_pitch.*", r".*_hip_roll.*", r".*_hip_yaw.*", r".*_knee.*",), 100.0, 2.0, 60.0, 0.01),
        Motors((r".*_ankle_pitch.*", r".*_ankle_roll.*",), 40.0, 2.0, 50.0, 0.01),
        Motors((r"waist_.*",), 100.0, 2.0, 60.0, 0.01),
        Motors((r".*_shoulder_pitch.*", r".*_shoulder_roll.*",), 40.0, 2.0, 60.0, 0.01),
        Motors((r".*_shoulder_yaw.*", r".*_elbow.*", r".*_wrist_roll.*",), 20.0, 1.0, 33.0, 0.01),
    ),
    start_height=0.76,
    start_pose={r".*_hip_pitch_joint": -0.1, r".*_knee_joint": 0.3, r".*_ankle_pitch_joint": -0.2, r".*_shoulder_pitch_joint": 0.35, r".*_elbow_joint": 0.87, r"left_shoulder_roll_joint": 0.18, r"right_shoulder_roll_joint": -0.18},
    tracked=("pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link", "left_shoulder_roll_link", "left_elbow_link", "left_wrist_roll_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_roll_link"),
    root="pelvis",
    torso="torso_link",
    joint_map=JointMap(
        joints={"waist_pitch_joint": None, "left_wrist_pitch_joint": None, "left_wrist_yaw_joint": None, "right_wrist_pitch_joint": None, "right_wrist_yaw_joint": None},
    ),
    imu_site="imu",
    fix_model=without_wrist_excludes,
)
