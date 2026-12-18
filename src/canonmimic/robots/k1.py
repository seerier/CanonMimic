"""Booster K1: 20 joints and a two-joint head, no waist and no wrists.

Model: BoosterRobotics/booster_assets, K1_22dof.xml. Motors: BoosterRobotics/booster_train (armature, effort limit;
stiffness and damping from its natural frequencies and damping ratios). The hands are a point in each forearm frame,
the torso role a point at the trunk's origin.
"""

from __future__ import annotations

from math import pi as PI

from canonmimic.interface.joints import JointMap
from canonmimic.robots.robot import Motors, Robot, Source

ROBOT = Robot(
    name="k1",
    source=Source(repo="https://github.com/BoosterRobotics/booster_assets",
                  commit="12a97516f57469078707afb587a5f84c1cb110d1",
                  path="robots/K1/K1_22dof.xml",
                  sha256="1f1a1cdd451f777600c66fc30ad8d7537198ee7bc51f8ed20d67a51b5001a651", license="BSD-3-Clause",
                  folders=("robots/K1",)),
    model="training",
    motors=(  # stiffness, damping, effort limit (N m), armature (kg m^2)
        Motors((r"aahead_yaw_joint", r"aahead_pitch_joint",), 3.9478417604357436, 0.25132741228718347, 6.0, 0.001),
        Motors((r"aa(left|right)_shoulder_pitch_joint", r"(left|right)_shoulder_roll_joint", r"(left|right)_elbow_pitch_joint", r"(left|right)_elbow_yaw_joint",), 3.9478417604357436, 0.25132741228718347, 14.0, 0.001),
        Motors((r"(left|right)_hip_pitch_joint",), 30.200989467333436, 3.6049775699942876, 68.0, 0.0478125),
        Motors((r"(left|right)_hip_roll_joint",), 21.447961047031637, 2.5601617649081314, 43.0, 0.0339552),
        Motors((r"(left|right)_hip_yaw_joint",), 17.846013390278234, 2.130210934160201, 38.3, 0.0282528),
        Motors((r"(left|right)_knee_pitch_joint",), 60.40197893466687, 4.806636759992384, 112.0, 0.095625),
        Motors((r"(left|right)_ankle_pitch_joint",), 24.984418746389526, 2.9822953078242813, 38.3, 0.03955392),
        Motors((r"(left|right)_ankle_roll_joint",), 7.138405356111295, 0.8520843736640805, 38.3, 0.011301120000000001),
    ),
    start_height=0.57,
    start_pose={"left_shoulder_roll_joint": -1.3, "right_shoulder_roll_joint": 1.3},
    tracked=("trunk", "left_hip_roll_link", "left_knee_pitch_link", "left_ankle_roll_link", "right_hip_roll_link", "right_knee_pitch_link", "right_ankle_roll_link", "torso_point", "left_shoulder_roll_link", "left_elbow_yaw_link", "left_hand_point", "right_shoulder_roll_link", "right_elbow_yaw_link", "right_hand_point"),
    root="trunk",
    torso="trunk",
    joint_map=JointMap(
        joints={"left_knee_joint": "left_knee_pitch_joint", "left_shoulder_pitch_joint": "aaleft_shoulder_pitch_joint", "left_shoulder_yaw_joint": "left_elbow_pitch_joint", "left_elbow_joint": "left_elbow_yaw_joint", "right_knee_joint": "right_knee_pitch_joint", "right_shoulder_pitch_joint": "aaright_shoulder_pitch_joint", "right_shoulder_yaw_joint": "right_elbow_pitch_joint", "right_elbow_joint": "right_elbow_yaw_joint", "left_wrist_roll_joint": None, "left_wrist_pitch_joint": None, "left_wrist_yaw_joint": None, "right_wrist_roll_joint": None, "right_wrist_pitch_joint": None, "right_wrist_yaw_joint": None, "waist_yaw_joint": None, "waist_roll_joint": None, "waist_pitch_joint": None},
        sign={"left_shoulder_yaw_joint": -1.0, "right_elbow_joint": -1.0},
        offset={"left_shoulder_roll_joint": -PI / 2, "right_shoulder_roll_joint": PI / 2, "left_elbow_joint": -PI / 2, "right_elbow_joint": PI / 2},
    ),
    held=("aahead_yaw_joint", "aahead_pitch_joint",),
    imu_site="imu",
    hand_points={"left": (0.0, 0.228, 0.0), "right": (0.0003, -0.228, 0.0)},
    forearms=("left_elbow_yaw_link", "right_elbow_yaw_link"),
)
