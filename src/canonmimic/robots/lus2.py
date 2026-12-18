"""Lumos LUS2: 27 joints and a one-joint head.

Model: LumosRobot/lumos_assets, lus2.urdf without its <mujoco> block. The repository has no license file: the model
is downloaded from it, never redistributed. Motors: the maker's training configuration (LumosRobot/st_gym_public,
lumos.py); it gives no gains for the head, which takes those of the smallest motor class.
"""

from __future__ import annotations

from canonmimic.interface.joints import JointMap
from canonmimic.robots.robot import Motors, Robot, Source, without_mujoco_block

ROBOT = Robot(
    name="lus2",
    source=Source(repo="https://github.com/LumosRobot/lumos_assets",
                  commit="5357642552fa0a22fcb4a51c821fbfeb9939b6ea",
                  path="lus2/urdf/lus2.urdf",
                  sha256="fc88ae127803b24ddeaadd7d9149b4d4c3b1436db8e53f54c056d6cb323f5e59", license="NOASSERTION",
                  folders=("lus2/urdf", "lus2/meshes",)),
    model="training",
    motors=(  # stiffness, damping, effort limit (N m), armature (kg m^2), velocity limit (rad/s)
        Motors(r"(left|right)_(hip_(yaw|roll|pitch)|knee)_joint|torso_joint", 300.33571392000005, 11.46866688, 380.0, 0.076032, 15.0),
        Motors(r"(left|right)_ankle_(pitch|roll)_joint", 49.77154350000001, 1.900584, 80.0, 0.0126, 15.0),
        Motors(r"(left|right)_(shoulder_(pitch|roll|yaw)|elbow)_joint", 49.77154350000001, 1.900584, 100.0, 0.0126, 20.0),
        Motors(r"(left|right)_wrist_(yaw|pitch|roll)_joint", 3.11072146875, 0.07259175000000001, 100.0, 0.00035, 20.0),
        Motors(r"head_joint", 3.11072146875, 0.07259175000000001, 17.0, 0.00035, None),
    ),
    start_height=1.05,
    start_pose={},
    tracked=("pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link", "left_shoulder_roll_link", "left_elbow_link", "left_wrist_roll_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_roll_link"),
    root="pelvis",
    torso="torso_link",
    joint_map=JointMap(
        joints={"waist_yaw_joint": "torso_joint", "waist_roll_joint": None, "waist_pitch_joint": None, "left_wrist_roll_joint": "left_wrist_yaw_joint", "left_wrist_yaw_joint": "left_wrist_roll_joint", "right_wrist_roll_joint": "right_wrist_yaw_joint", "right_wrist_yaw_joint": "right_wrist_roll_joint"},
        sign={"left_wrist_roll_joint": -1.0, "right_wrist_roll_joint": -1.0},
    ),
    held=("head_joint",),
    fix_source=without_mujoco_block,
)
