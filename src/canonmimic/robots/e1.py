"""Noetix E1: 24 joints.

Model and motors: Noetix-Robotics/noetix_e1_lab, e1_24dof.urdf as shipped and E1_24DOF_CFG (e1.py). The E1 has
no hand links: a point 11.5 cm along each forearm stands in for the hand.
"""

from __future__ import annotations

from math import pi as PI

from canonmimic.interface.joints import JointMap
from canonmimic.robots.robot import Motors, Robot, Source

ROBOT = Robot(
    name="e1",
    source=Source(repo="https://github.com/Noetix-Robotics/noetix_e1_lab", commit="5a1d62d57d26499f10fc840df7b9f9d0331f5c72",
                  path="source/NoetixE1/NoetixE1/assets/robots/e1/urdf/e1_24dof.urdf",
                  sha256="c9b04bfc5b1d3820000f22ff53e8e3d68421019a1109a7dbe2c699bf837444a3", license="BSD-3-Clause",
                  folders=('source/NoetixE1/NoetixE1/assets/robots/e1',)),
    model="training",
    motors=(  # stiffness, damping, effort limit (N m), armature (kg m^2), velocity limit (rad/s)
        Motors(r"[lr]_leg_hip_(yaw|roll)_joint", 60.04201156124469, 4.777991466712975, 80.0, 0.04752756, 10.0),
        Motors(r"[lr]_leg_(hip_pitch|knee)_joint", 86.63266246951339, 4.998155968790465, 100.0, 0.068575968, 14.0),
        Motors(r"waist_(yaw|roll)_joint", 41.74984783725515, 3.322347328411776, 60.0, 0.033048, 12.0),
        Motors(r"[lr]_leg_ankle_(pitch|roll)_joint", 21.918670114558957, 1.7442323474161825, 70.0, 0.033048, 10.0),
        Motors(r"[lr]_arm_shoulder_(pitch|roll|yaw)_joint", 40.4258996245511, 3.216990877184, 20.0, 0.032, 10.0),
        Motors(r"[lr]_arm_elbow_(pitch|yaw)_joint", 24.25553977473066, 1.9301945263104, 20.0, 0.032, 10.0),
    ),
    start_height=0.85,
    start_pose={"l_leg_hip_pitch_joint": -0.1495, "l_leg_knee_joint": 0.3215, "l_leg_ankle_pitch_joint": -0.172, "r_leg_hip_pitch_joint": -0.1495, "r_leg_knee_joint": 0.3215, "r_leg_ankle_pitch_joint": -0.172, "l_arm_shoulder_roll_joint": 0.2618, "r_arm_shoulder_roll_joint": -0.2618},
    tracked=("base_link", "l_leg_hip_roll_link", "l_leg_knee_link", "l_leg_ankle_roll_link", "r_leg_hip_roll_link", "r_leg_knee_link", "r_leg_ankle_roll_link", "waist_roll_link", "l_arm_shoulder_roll_link", "l_arm_elbow_pitch_link", "left_hand_point", "r_arm_shoulder_roll_link", "r_arm_elbow_pitch_link", "right_hand_point"),
    root="base_link",
    torso="waist_roll_link",
    joint_map=JointMap(
        joints={"waist_pitch_joint": None, "left_hip_pitch_joint": "l_leg_hip_pitch_joint", "left_hip_roll_joint": "l_leg_hip_roll_joint", "left_hip_yaw_joint": "l_leg_hip_yaw_joint", "left_knee_joint": "l_leg_knee_joint", "left_ankle_pitch_joint": "l_leg_ankle_pitch_joint", "left_ankle_roll_joint": "l_leg_ankle_roll_joint", "left_shoulder_pitch_joint": "l_arm_shoulder_pitch_joint", "left_shoulder_roll_joint": "l_arm_shoulder_roll_joint", "left_shoulder_yaw_joint": "l_arm_shoulder_yaw_joint", "left_elbow_joint": "l_arm_elbow_pitch_joint", "left_wrist_roll_joint": "l_arm_elbow_yaw_joint", "left_wrist_pitch_joint": None, "left_wrist_yaw_joint": None, "right_hip_pitch_joint": "r_leg_hip_pitch_joint", "right_hip_roll_joint": "r_leg_hip_roll_joint", "right_hip_yaw_joint": "r_leg_hip_yaw_joint", "right_knee_joint": "r_leg_knee_joint", "right_ankle_pitch_joint": "r_leg_ankle_pitch_joint", "right_ankle_roll_joint": "r_leg_ankle_roll_joint", "right_shoulder_pitch_joint": "r_arm_shoulder_pitch_joint", "right_shoulder_roll_joint": "r_arm_shoulder_roll_joint", "right_shoulder_yaw_joint": "r_arm_shoulder_yaw_joint", "right_elbow_joint": "r_arm_elbow_pitch_joint", "right_wrist_roll_joint": "r_arm_elbow_yaw_joint", "right_wrist_pitch_joint": None, "right_wrist_yaw_joint": None},
        sign={"left_wrist_roll_joint": -1.0, "right_wrist_roll_joint": -1.0},
        offset={"left_elbow_joint": -PI / 2, "right_elbow_joint": -PI / 2},
    ),
    hand_points={"left": (0.0, 0.0, -0.115), "right": (0.0, 0.0, -0.115)},
    forearms=("l_arm_elbow_yaw_link", "r_arm_elbow_yaw_link"),
)
