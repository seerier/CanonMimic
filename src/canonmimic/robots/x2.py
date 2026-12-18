"""AgiBot X2 Ultra: 29 joints and a two-joint head.

Model: AgibotTech/agibot_x2_urdf, X2-Ultra.xml (version 1.4.0); its license is the Mulan Permissive Software
License v2 (GitHub does not recognise it). Motors: stiffness, damping, armature and start pose as in
MorphMimic's X2 configuration; effort and velocity limits from X2-Ultra.urdf.
"""

from __future__ import annotations

from math import pi as PI

from canonmimic.interface.joints import JointMap
from canonmimic.robots.robot import Motors, Robot, Source

ROBOT = Robot(
    name="x2",
    source=Source(repo="https://github.com/AgibotTech/agibot_x2_urdf", commit="575cc6b988f976c23550e0db85aa1e5475d3652d",
                  path="X2_URDF-v1.4.0/X2-Ultra.xml",
                  sha256="20119fc61f43812daf2e72182a5c9e3b255f274e2e8da4c91c429f203093b292", license="MulanPSL-2.0",
                  folders=('X2_URDF-v1.4.0',)),
    model="training",
    motors=(  # stiffness, damping, effort limit (N m), armature (kg m^2), velocity limit (rad/s)
        Motors(r"(left|right)_hip_pitch_joint", 120.0, 5.0, 120.0, 0.03, 11.93808),
        Motors(r"(left|right)_hip_roll_joint", 100.0, 4.0, 120.0, 0.03, 11.93808),
        Motors(r"(left|right)_hip_yaw_joint", 100.0, 4.0, 120.0, 0.03, 11.93808),
        Motors(r"(left|right)_knee_joint", 150.0, 5.0, 120.0, 0.03, 11.93808),
        Motors(r"(left|right)_ankle_pitch_joint", 40.0, 2.0, 60.0, 0.03, 13.6136),
        Motors(r"(left|right)_ankle_roll_joint", 40.0, 2.0, 36.0, 0.03, 14.660799999999998),
        Motors(r"waist_yaw_joint", 40.1792, 2.5579, 120.0, 0.03, 11.93808),
        Motors(r"waist_pitch_joint", 200.0, 2.0, 36.0, 0.03, 14.660799999999998),
        Motors(r"waist_roll_joint", 200.0, 2.0, 36.0, 0.03, 14.661),
        Motors(r"(left|right)_shoulder_pitch_joint", 50.0, 3.0, 60.0, 0.03, 13.6136),
        Motors(r"(left|right)_shoulder_roll_joint", 50.0, 3.0, 60.0, 0.03, 13.6136),
        Motors(r"(left|right)_shoulder_yaw_joint", 50.0, 3.0, 36.0, 0.03, 14.660799999999998),
        Motors(r"(left|right)_elbow_joint", 50.0, 3.0, 36.0, 0.03, 14.660799999999998),
        Motors(r"(left|right)_wrist_yaw_joint", 20.0, 2.0, 36.0, 0.03, 14.660799999999998),
        Motors(r"(left|right)_wrist_pitch_joint", 20.0, 2.0, 6.0, 0.03, 15.707999999999998),
        Motors(r"(left|right)_wrist_roll_joint", 20.0, 2.0, 6.0, 0.03, 15.707999999999998),
        Motors(r"head_yaw_joint", 20.0, 2.0, 3.13125, 0.03, 3.3109),
        Motors(r"head_pitch_joint", 20.0, 2.0, 2.0, 0.03, 10.472),
    ),
    start_height=0.641,
    start_pose={"left_hip_pitch_joint": -0.312, "right_hip_pitch_joint": -0.312, "left_knee_joint": 0.669, "right_knee_joint": 0.669, "left_ankle_pitch_joint": -0.363, "right_ankle_pitch_joint": -0.363, "left_shoulder_pitch_joint": 0.2, "right_shoulder_pitch_joint": 0.2, "left_elbow_joint": -0.6, "right_elbow_joint": -0.6, "left_shoulder_roll_joint": 0.2, "right_shoulder_roll_joint": -0.2},
    tracked=("pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link", "left_shoulder_roll_link", "left_elbow_link", "left_wrist_roll_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_roll_link"),
    root="pelvis",
    torso="torso_link",
    joint_map=JointMap(
        joints={"left_wrist_roll_joint": "left_wrist_yaw_joint", "left_wrist_yaw_joint": "left_wrist_roll_joint", "right_wrist_roll_joint": "right_wrist_yaw_joint", "right_wrist_yaw_joint": "right_wrist_roll_joint"},
        sign={"left_wrist_roll_joint": -1.0, "right_wrist_roll_joint": -1.0},
        offset={"left_elbow_joint": -PI / 2, "right_elbow_joint": -PI / 2},
    ),
    held=("head_yaw_joint", "head_pitch_joint",),
    imu_site="imu_0",
    exclude_contacts=(("head_pitch_link", "torso_link"),),
)
