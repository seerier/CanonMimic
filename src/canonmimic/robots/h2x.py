"""Unitree H2X: 29 joints.

Model and motors: unitreerobotics/unitree_rl_mjlab, h2x.xml as shipped and the motor groups of h2x_constants.py.
Velocity limits: the H2X URDF in unitreerobotics/unitree_ros.
"""

from __future__ import annotations

from canonmimic.robots.robot import Motors, Robot, Source

ROBOT = Robot(
    name="h2x",
    source=Source(repo="https://github.com/unitreerobotics/unitree_rl_mjlab", commit="f954f6e28d214153a340e43e475853cbcc16df88",
                  path="src/assets/robots/unitree_h2x/xmls/h2x.xml",
                  sha256="00b450994b534391f8ed246807d5442148dcf950cecadcf7f19ac16ae4f4025c", license="Apache-2.0",
                  folders=('src/assets/robots/unitree_h2x/xmls',)),
    model="training",
    motors=(  # stiffness, damping, effort limit (N m), armature (kg m^2), velocity limit (rad/s)
        Motors(r".*_hip_pitch_joint", 200.0, 4.0, 220.0, 0.01, 27.4),
        Motors(r".*_(hip_roll|hip_yaw|knee)_joint", 200.0, 4.0, 248.0, 0.01, 23.36872586872587),
        Motors(r".*_ankle_(pitch|roll)_joint", 40.0, 2.0, 100.0, 0.01, 18.7),
        Motors(r"waist_yaw_joint", 150.0, 3.0, 111.0, 0.01, 22.7),
        Motors(r"waist_(roll|pitch)_joint", 150.0, 3.0, 180.0, 0.01, 28.375),
        Motors(r".*_shoulder_pitch_joint", 40.0, 2.0, 111.0, 0.01, 22.7),
        Motors(r".*_(shoulder_roll|shoulder_yaw|elbow|wrist_roll)_joint", 40.0, 2.0, 53.7, 0.01, 29.6333),
        Motors(r".*_wrist_(pitch|yaw)_joint", 20.0, 1.0, 24.8, 0.01, 40.13),
    ),
    start_height=1.01,
    start_pose={"left_hip_pitch_joint": -0.25, "right_hip_pitch_joint": -0.25, "left_knee_joint": 0.5, "right_knee_joint": 0.5, "left_ankle_pitch_joint": -0.25, "right_ankle_pitch_joint": -0.25, "left_shoulder_pitch_joint": 0.35, "right_shoulder_pitch_joint": 0.35, "left_elbow_joint": 0.87, "right_elbow_joint": 0.87, "left_shoulder_roll_joint": 0.18, "right_shoulder_roll_joint": -0.18},
    tracked=("pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link", "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link"),
    root="pelvis",
    torso="torso_link",
    imu_site="imu",
)
