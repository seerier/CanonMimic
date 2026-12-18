"""DEEP Robotics DR02 Pro: 29 joints.

Model and motors: DeepRoboticsLab/deep-robotics-mimic, DR02_pro.urdf without its <mujoco> block and the robot
configuration DR02_pro.py of the maker's motion-tracking training.
"""

from __future__ import annotations

from canonmimic.interface.joints import JointMap
from canonmimic.robots.robot import Motors, Robot, Source, without_mujoco_block

ROBOT = Robot(
    name="dr02_pro",
    source=Source(repo="https://github.com/DeepRoboticsLab/deep-robotics-mimic",
                  commit="e8e164e4a72e6a69c1dc8324b32d471ffbbb0842",
                  path="source/whole_body_tracking/whole_body_tracking/assets/DR02/DR02_pro.urdf",
                  sha256="53609a5f41347846e3d04f172c1976d6f1e5cc910cab88860c87373604784d34", license="BSD-3-Clause",
                  folders=("source/whole_body_tracking/whole_body_tracking/assets/DR02",)),
    model="training",
    motors=(  # stiffness, damping, effort limit (N m), armature (kg m^2), velocity limit (rad/s)
        Motors(r"[lr].*_hip_[yx]_joint|left_knee_joint|right_knee_joint", 300.0, 10.0, 300.0, 0.0, 19.6),
        Motors(r"(left|right)_hip_z_joint", 300.0, 10.0, 135.0, 0.0, 20.4),
        Motors(r"(left|right)_ankle_y_joint", 80.0, 3.0, 135.0, 0.01, 20.4),
        Motors(r"(left|right)_ankle_x_joint", 30.0, 1.0, 48.0, 0.01, 25.7),
        Motors(r"waist_x_joint", 200.0, 3.0, 135.0, 0.0, 20.4),
        Motors(r"waist_y_joint", 200.0, 6.0, 300.0, 0.0, 19.6),
        Motors(r"waist_z_joint", 200.0, 10.0, 135.0, 0.0, 20.4),
        Motors(r"(left|right)_shoulder_[yxz]_joint|(left|right)_elbow_joint", 100.0, 5.0, 135.0, 0.0, 20.4),
        Motors(r"(left|right)_wrist_[zyx]_joint", 80.0, 3.0, 48.0, 0.01, 20.4),
    ),
    start_height=0.9104,
    start_pose={},
    tracked=("base_link", "left_hip_x_link", "left_knee_link", "left_ankle_x_link", "right_hip_x_link", "right_knee_link", "right_ankle_x_link", "body", "left_shoulder_x_link", "left_elbow_link", "left_wrist_x_link", "right_shoulder_x_link", "right_elbow_link", "right_wrist_x_link"),
    root="base_link",
    torso="body",
    joint_map=JointMap(
        joints={"waist_yaw_joint": "waist_z_joint", "waist_roll_joint": "waist_x_joint", "waist_pitch_joint": "waist_y_joint", "left_hip_pitch_joint": "left_hip_y_joint", "left_hip_roll_joint": "left_hip_x_joint", "left_hip_yaw_joint": "left_hip_z_joint", "left_ankle_pitch_joint": "left_ankle_y_joint", "left_ankle_roll_joint": "left_ankle_x_joint", "left_shoulder_pitch_joint": "left_shoulder_y_joint", "left_shoulder_roll_joint": "left_shoulder_x_joint", "left_shoulder_yaw_joint": "left_shoulder_z_joint", "left_wrist_roll_joint": "left_wrist_z_joint", "left_wrist_pitch_joint": "left_wrist_y_joint", "left_wrist_yaw_joint": "left_wrist_x_joint", "right_hip_pitch_joint": "right_hip_y_joint", "right_hip_roll_joint": "right_hip_x_joint", "right_hip_yaw_joint": "right_hip_z_joint", "right_ankle_pitch_joint": "right_ankle_y_joint", "right_ankle_roll_joint": "right_ankle_x_joint", "right_shoulder_pitch_joint": "right_shoulder_y_joint", "right_shoulder_roll_joint": "right_shoulder_x_joint", "right_shoulder_yaw_joint": "right_shoulder_z_joint", "right_wrist_roll_joint": "right_wrist_z_joint", "right_wrist_pitch_joint": "right_wrist_y_joint", "right_wrist_yaw_joint": "right_wrist_x_joint"},
        sign={"left_wrist_roll_joint": -1.0, "right_wrist_roll_joint": -1.0},
    ),
    fix_source=without_mujoco_block,
)
