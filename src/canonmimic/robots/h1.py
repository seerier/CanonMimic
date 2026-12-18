"""Unitree H1: 19 joints, one ankle joint per leg and no wrists.

Model: h1.xml of nico-bohlinger/one_policy_to_run_them_all. Motors: stiffness and damping of unitreerobotics/
unitree_rl_gym (h1_config.py), effort limits and armature of h1.xml, velocity limits of Unitree's URDF
(unitree_ros). The hands are a point in each forearm frame.

Known limitation: the hips are tracked at hip_roll_link; on this model the retargeted references then hold both legs
drawn inward, so the feet meet the floor on their outer edges.
"""

from __future__ import annotations

from canonmimic.interface.joints import JointMap
from canonmimic.robots.robot import Motors, Robot, Source

ROBOT = Robot(
    name="h1",
    source=Source(repo="https://github.com/nico-bohlinger/one_policy_to_run_them_all",
                  commit="7c1819444028c529b0a964fe3f32878333b1310a",
                  path="one_policy_to_run_them_all/environments/unitree_h1/data/h1.xml",
                  sha256="bcbb3a28c5af6831a6c41b446bb91dddb5526819523cea4aa43b943cd767c27a", license="MIT",
                  folders=("one_policy_to_run_them_all/environments/unitree_h1/data",)),
    model="training",
    motors=(  # stiffness, damping, effort limit (N m), armature (kg m^2), velocity limit (rad/s)
        Motors(r"hip_rotation_[lr]", 150.0, 2.0, 200.0, 0.1, 23.0),
        Motors(r"hip_adduction_[lr]", 150.0, 2.0, 200.0, 0.1, 23.0),
        Motors(r"hip_flexion_[lr]", 150.0, 2.0, 200.0, 0.1, 23.0),
        Motors(r"knee_angle_[lr]", 200.0, 4.0, 300.0, 0.1, 14.0),
        Motors(r"ankle_angle_[lr]", 40.0, 2.0, 40.0, 0.1, 9.0),
        Motors(r"back_bkz", 300.0, 6.0, 200.0, 0.1, 23.0),
        Motors(r"[lr]_arm_sh[yx]", 150.0, 2.0, 40.0, 0.1, 9.0),
        Motors(r"[lr]_arm_shz", 150.0, 2.0, 18.0, 0.1, 20.0),
        Motors(r"(left|right)_elbow", 100.0, 2.0, 18.0, 0.1, 20.0),
    ),
    start_height=0.985,
    start_pose={"hip_flexion_l": -0.4, "knee_angle_l": 0.8, "ankle_angle_l": -0.4, "hip_flexion_r": 0.4, "knee_angle_r": -0.8, "ankle_angle_r": 0.4},
    tracked=("trunk", "left_hip_roll_link", "left_knee_link", "left_ankle_link", "right_hip_roll_link", "right_knee_link", "right_ankle_link", "torso_link", "left_shoulder_roll_link", "left_elbow_link", "left_hand_point", "right_shoulder_roll_link", "right_elbow_link", "right_hand_point"),
    root="trunk",
    torso="torso_link",
    joint_map=JointMap(
        joints={"left_hip_yaw_joint": "hip_rotation_l", "right_hip_yaw_joint": "hip_rotation_r", "left_hip_roll_joint": "hip_adduction_l", "right_hip_roll_joint": "hip_adduction_r", "left_hip_pitch_joint": "hip_flexion_l", "right_hip_pitch_joint": "hip_flexion_r", "left_knee_joint": "knee_angle_l", "right_knee_joint": "knee_angle_r", "left_ankle_pitch_joint": "ankle_angle_l", "right_ankle_pitch_joint": "ankle_angle_r", "waist_yaw_joint": "back_bkz", "left_shoulder_pitch_joint": "l_arm_shy", "right_shoulder_pitch_joint": "r_arm_shy", "left_shoulder_roll_joint": "l_arm_shx", "right_shoulder_roll_joint": "r_arm_shx", "left_shoulder_yaw_joint": "l_arm_shz", "right_shoulder_yaw_joint": "r_arm_shz", "left_elbow_joint": "left_elbow", "right_elbow_joint": "right_elbow"},
        sign={"left_hip_roll_joint": -1.0, "left_hip_yaw_joint": -1.0, "right_hip_pitch_joint": -1.0, "right_hip_roll_joint": -1.0, "right_hip_yaw_joint": -1.0, "right_knee_joint": -1.0, "right_ankle_pitch_joint": -1.0, "left_shoulder_roll_joint": -1.0, "right_shoulder_pitch_joint": -1.0, "right_shoulder_roll_joint": -1.0, "right_elbow_joint": -1.0},
    ),
    hand_points={"left": (0.313, -0.033, -0.048), "right": (0.313, -0.033, -0.048)},
    forearms=("left_elbow_link", "right_elbow_link"),
)
