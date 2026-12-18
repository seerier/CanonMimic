"""Unitree H2: 29 joints.

Model and motor groups: unitreerobotics/unitree_rl_mjlab, h2.xml as shipped and the H2 entry of its mjlab
configuration.
"""

from __future__ import annotations

from canonmimic.robots.robot import Motors, Robot, Source

ROBOT = Robot(
    name="h2",
    source=Source(repo="https://github.com/unitreerobotics/unitree_rl_mjlab", commit="1425b15f73bd4095f0df53709d7c389c3eb9e790",
                  path="src/assets/robots/unitree_h2/xmls/h2.xml",
                  sha256="17b4e16ad12cbda1ac97516f7242f2986d0fdd5dbd66bb830da27b7a37602273", license="Apache-2.0",
                  folders=('src/assets/robots/unitree_h2/xmls',)),
    model="shipped",
    motors=(  # stiffness, damping, effort limit (N m), armature (kg m^2)
        Motors((r".*_hip_pitch.*", r".*_hip_roll.*", r".*_hip_yaw.*", r".*_knee.*",), 200.0, 4.0, 360.0, 0.01),
        Motors((r".*_ankle_roll.*",), 40.0, 2.0, 19.0, 0.01),
        Motors((r".*_ankle_pitch.*",), 40.0, 2.0, 66.0, 0.01),
        Motors((r"waist_.*",), 150.0, 3.0, 120.0, 0.01),
        Motors((r".*_shoulder_pitch.*", r".*_shoulder_roll.*", r".*_shoulder_yaw.*", r".*_elbow.*", r".*_wrist_roll.*",), 40.0, 2.0, 54.0, 0.01),
        Motors((r".*_wrist_pitch.*", r".*_wrist_yaw.*",), 20.0, 1.0, 25.0, 0.01),
    ),
    start_height=1.03,
    start_pose={r".*_hip_pitch_joint": -0.25, r".*_knee_joint": 0.5, r".*_ankle_pitch_joint": -0.25, r".*_shoulder_pitch_joint": 0.35, r".*_elbow_joint": 0.87, r"left_shoulder_roll_joint": 0.18, r"right_shoulder_roll_joint": -0.18},
    tracked=("pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_pitch_link", "right_hip_roll_link", "right_knee_link", "right_ankle_pitch_link", "torso_link", "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link"),
    root="pelvis",
    torso="torso_link",
    imu_site="imu",
)
