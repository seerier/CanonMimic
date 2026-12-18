"""Unitree H1-2: 27 joints.

Model and motor groups: unitreerobotics/unitree_rl_mjlab, h1_2.xml and the H1-2 entry of its mjlab
configuration. The file's two IMU sensors sit on the torso; they are renamed, and the IMU is placed on a new
site at the pelvis origin, as on the other robots.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

from canonmimic.interface.joints import JointMap
from canonmimic.robots.robot import Motors, Robot, Source, floating_body

def imu_at_pelvis(root: ET.Element) -> None:
    """Rename the file's torso IMU sensors and add the site root_imu at the pelvis origin."""
    body = floating_body(root)
    for section in root.findall("sensor"):
        for s in section:
            if s.get("name") in ("imu_ang_vel", "imu_lin_vel"):
                if any(site.get("name") == s.get("site") for site in body.findall("site")):
                    raise ValueError(f"{s.get('name')} is on the root body already")
                s.set("name", f"torso_{s.get('name')}")
    ET.SubElement(body, "site", {"name": "root_imu", "pos": "0 0 0", "size": "0.01"})


ROBOT = Robot(
    name="h1_2",
    source=Source(repo="https://github.com/unitreerobotics/unitree_rl_mjlab", commit="1425b15f73bd4095f0df53709d7c389c3eb9e790",
                  path="src/assets/robots/unitree_h1_2/xmls/h1_2.xml",
                  sha256="80325b5d9e69a794899a9c872034f73d9e590e75de4d23f80235945285d6ccc6", license="Apache-2.0",
                  folders=('src/assets/robots/unitree_h1_2/xmls',)),
    model="shipped",
    motors=(  # stiffness, damping, effort limit (N m), armature (kg m^2)
        Motors((r".*_hip_yaw.*", r".*_hip_pitch.*", r".*_hip_roll.*", r"torso_joint",), 98.7, 6.3, 200.0, 0.025),
        Motors((r".*_knee.*",), 157.7, 10.1, 300.0, 0.04),
        Motors((r".*_ankle_pitch.*", r".*_ankle_roll.*", r".*_shoulder_pitch.*", r".*_shoulder_roll.*",), 19.7, 1.3, 40.0, 0.005),
        Motors((r".*_shoulder_yaw.*", r".*_elbow.*", r".*_wrist_pitch.*", r".*_wrist_roll.*", r".*_wrist_yaw.*",), 7.9, 0.5, 18.0, 0.002),
    ),
    start_height=1.02,
    start_pose={r".*_hip_pitch_joint": -0.2, r".*_knee_joint": 0.5, r".*_ankle_pitch_joint": -0.3, r".*_shoulder_pitch_joint": 0.28, r".*_elbow_joint": 0.52},
    tracked=("pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link", "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link"),
    root="pelvis",
    torso="torso_link",
    joint_map=JointMap(
        joints={"waist_yaw_joint": "torso_joint", "waist_roll_joint": None, "waist_pitch_joint": None},
    ),
    imu_site="root_imu",
    fix_model=imu_at_pelvis,
)
