"""LimX Dynamics Oli: 29 joints and a two-joint head.

Model: limxdynamics/humanoid-description, HU_D04_01_vis.xml. Motors: the maker's Isaac Lab configuration
(limxdynamics humanoid-rl-isaaclab, HU_D04_01.py).
"""

from __future__ import annotations

from math import pi as PI

from canonmimic.interface.joints import JointMap
from canonmimic.robots.robot import Motors, Robot, Source

ROBOT = Robot(
    name="oli",
    source=Source(repo="https://github.com/limxdynamics/humanoid-description", commit="4c0a3c71200b810a52831c7c2b2de0ed6ce819a4",
                  path="HU_D04_description/xml/HU_D04_01_vis.xml",
                  sha256="640e6b8e014425bf1f6fee7b199b306a2489df5be94fe2b658cd8f1a38fae99f", license="Apache-2.0",
                  folders=('HU_D04_description/xml', 'HU_D04_description/meshes/HU_D04_01')),
    model="training",
    motors=(  # stiffness, damping, effort limit (N m), armature (kg m^2), velocity limit (rad/s)
        Motors(r"(left|right)_(hip_(pitch|roll|yaw)|knee)_joint", 139.40816215741802, 17.749998492274997, 140.0, 0.14125, 12.0),
        Motors(r"(left|right)_ankle_(pitch|roll)_joint", 93.65191817096539, 11.924132565898285, 80.0, 0.1845504, 13.6),
        Motors(r"waist_yaw_joint", 93.65191817096539, 11.924132565898285, 42.0, 0.1845504, 13.6),
        Motors(r"waist_(roll|pitch)_joint", 93.65191817096539, 11.924132565898285, 80.0, 0.1845504, 13.6),
        Motors(r"head_(pitch|yaw)_joint", 15.122010470396656, 1.9253941727358521, 19.0, 0.0153218, 13.0),
        Motors(r"(left|right)_(shoulder_(pitch|roll|yaw)|elbow)_joint", 87.51437439572072, 11.142676221657485, 42.0, 0.0886706, 19.6),
        Motors(r"(left|right)_wrist_(yaw|pitch|roll)_joint", 15.122010470396656, 1.9253941727358521, 19.0, 0.0153218, 13.0),
    ),
    start_height=0.92,
    start_pose={"left_hip_pitch_joint": -0.15, "left_hip_yaw_joint": -0.05, "left_knee_joint": 0.3, "left_ankle_pitch_joint": -0.16, "right_hip_pitch_joint": -0.15, "right_hip_yaw_joint": 0.05, "right_knee_joint": 0.3, "right_ankle_pitch_joint": -0.16, "left_shoulder_pitch_joint": 0.1, "left_shoulder_roll_joint": 0.1, "left_shoulder_yaw_joint": -0.2, "left_elbow_joint": -0.2, "right_shoulder_pitch_joint": 0.1, "right_shoulder_roll_joint": -0.1, "right_shoulder_yaw_joint": 0.2, "right_elbow_joint": -0.2},
    tracked=("base_link", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "waist_pitch_link", "left_shoulder_roll_link", "left_elbow_link", "left_wrist_roll_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_roll_link"),
    root="base_link",
    torso="waist_pitch_link",
    joint_map=JointMap(
        joints={"left_wrist_roll_joint": "left_wrist_yaw_joint", "left_wrist_yaw_joint": "left_wrist_roll_joint", "right_wrist_roll_joint": "right_wrist_yaw_joint", "right_wrist_yaw_joint": "right_wrist_roll_joint"},
        sign={"left_wrist_roll_joint": -1.0, "right_wrist_roll_joint": -1.0},
        offset={"left_elbow_joint": -PI / 2, "right_elbow_joint": -PI / 2},
    ),
    held=("head_yaw_joint", "head_pitch_joint",),
    imu_site="imu",
)
