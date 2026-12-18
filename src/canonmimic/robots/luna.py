"""LimX Dynamics Luna: 25 joints and a two-joint head.

Model: limxdynamics/luna-description, HU_L04_01_vis.xml. Motors: the maker's BeyondMimic configuration
(hu_l04_parallel.py); for the four serial joints (ankles, waist roll and pitch) the effort and velocity limits of
HU_L04_01.urdf, the armature of HU_L04_01.srdf, and gains from the configuration's own formula.
"""

from __future__ import annotations

from math import pi as PI

from canonmimic.interface.joints import JointMap
from canonmimic.robots.robot import Motors, Robot, Source

ROBOT = Robot(
    name="luna",
    source=Source(repo="https://github.com/limxdynamics/luna-description", commit="e5132226c9d6fb65343107161dad82351e0db2c7",
                  path="HU_L04_description/xml/HU_L04_01_vis.xml",
                  sha256="537295c4180533fabb1874b5b5d27ef857661c5281415e0127864a6cd6e8b79e", license="Apache-2.0",
                  folders=('HU_L04_description/xml', 'HU_L04_description/meshes/HU_L04_01')),
    model="training",
    motors=(  # stiffness, damping, effort limit (N m), armature (kg m^2), velocity limit (rad/s)
        Motors(r"(left|right)_hip_(pitch|yaw)_joint", 288.7633064138614, 18.38324304025569, 200.0, 0.0731446, 18.3),
        Motors(r"(left|right)_(hip_roll|knee)_joint", 288.7633064138614, 18.38324304025569, 200.0, 0.0731446, 18.3),
        Motors(r"(left|right)_ankle_(pitch|roll)_joint|waist_(roll|pitch)_joint", 70.19262649653503, 4.4686013903384, 70.0, 0.01778, 24.48),
        Motors(r"waist_yaw_joint", 70.19262649653503, 4.4686013903384, 70.0, 0.01778, 24.5),
        Motors(r"head_(yaw|pitch)_joint", 64.57642680846018, 4.111063013628872, 15.8, 0.0163574, 17.5),
        Motors(r"(left|right)_shoulder_(pitch|roll|yaw)_joint", 70.19262649653503, 4.4686013903384, 70.0, 0.01778, 24.5),
        Motors(r"(left|right)_elbow_joint", 50.40051661589786, 3.208596541613848, 30.0, 0.0127666, 26.9),
        Motors(r"(left|right)_wrist_yaw_joint", 64.57642680846018, 4.111063013628872, 15.8, 0.0163574, 17.5),
    ),
    start_height=0.84,
    start_pose={},
    tracked=("base_link", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "waist_pitch_link", "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link"),
    root="base_link",
    torso="waist_pitch_link",
    joint_map=JointMap(
        joints={"left_wrist_roll_joint": "left_wrist_yaw_joint", "right_wrist_roll_joint": "right_wrist_yaw_joint", "left_wrist_pitch_joint": None, "left_wrist_yaw_joint": None, "right_wrist_pitch_joint": None, "right_wrist_yaw_joint": None},
        sign={"left_wrist_roll_joint": -1.0, "right_wrist_roll_joint": -1.0},
        offset={"left_elbow_joint": -PI / 2, "right_elbow_joint": -PI / 2},
    ),
    held=("head_yaw_joint", "head_pitch_joint",),
    imu_site="base_imu",
)
