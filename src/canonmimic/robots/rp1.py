"""Roboparty RP1: 24 joints.

Model: Roboparty/rp1_description, robot_24dof.xml. The repository has no license file: the model is downloaded
from it, never redistributed. Motors: stiffness, damping, peak effort, armature and speed of RP1_24DOF_CFG in
Roboparty's robolab (roboparty.py); the torque-speed curve is not modelled.
"""

from __future__ import annotations

from canonmimic.interface.joints import JointMap
from canonmimic.robots.robot import Motors, Robot, Source

ROBOT = Robot(
    name="rp1",
    source=Source(repo="https://github.com/Roboparty/rp1_description", commit="8c12d13ae05143bc1f67f51f1046ddb14cc9d112",
                  path="mjcf/robot_24dof.xml",
                  sha256="8b195d771ae8e65723c295acbb3e7a4eb798ba97698f88ca454dabb0bd17c508", license="NOASSERTION",
                  folders=('mjcf', 'meshes')),
    model="training",
    motors=(  # stiffness, damping, effort limit (N m), armature (kg m^2), velocity limit (rad/s)
        Motors(r".*(waist|hip_(pitch|roll)|knee).*", 120.0, 7.5, 140.0, 0.0290856, 13.61357),
        Motors(r".*(hip_yaw|shoulder_pitch).*", 35.0, 2.5, 55.0, 0.00884, 16.23156),
        Motors(r".*_ankle_(pitch|roll).*", 25.0, 1.5, 64.0, 0.006266268, 15.70796),
        Motors(r".*(shoulder_(roll|yaw)|elbow|wrist).*", 12.5, 0.75, 32.0, 0.00313313, 15.70796),
    ),
    start_height=0.78,
    start_pose={"left_hip_pitch_joint": -0.1, "left_knee_joint": -0.3, "left_ankle_pitch_joint": -0.2, "left_shoulder_pitch_joint": 0.2, "left_shoulder_roll_joint": 0.2, "left_elbow_joint": -1.2, "right_hip_pitch_joint": 0.1, "right_knee_joint": 0.3, "right_ankle_pitch_joint": -0.2, "right_shoulder_pitch_joint": -0.2, "right_shoulder_roll_joint": -0.2, "right_elbow_joint": 1.2},
    tracked=("base_link", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "waist_yaw_link", "left_shoulder_roll_link", "left_elbow_link", "left_wrist_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_link"),
    root="base_link",
    torso="waist_yaw_link",
    joint_map=JointMap(
        joints={"left_wrist_roll_joint": "left_wrist_joint", "right_wrist_roll_joint": "right_wrist_joint", "left_wrist_pitch_joint": None, "left_wrist_yaw_joint": None, "right_wrist_pitch_joint": None, "right_wrist_yaw_joint": None, "waist_pitch_joint": None},
        sign={"right_hip_pitch_joint": -1.0, "left_hip_yaw_joint": -1.0, "right_hip_yaw_joint": -1.0, "left_knee_joint": -1.0, "waist_yaw_joint": -1.0, "right_shoulder_pitch_joint": -1.0, "left_shoulder_yaw_joint": -1.0, "right_shoulder_yaw_joint": -1.0, "left_elbow_joint": -1.0},
    ),
    imu_site="imu",
)
