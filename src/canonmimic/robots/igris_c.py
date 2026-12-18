"""ROBROS IGRIS-C: 23 joints (neck and wrists are fixed in the maker's training model).

Model and motors: robrosinc/robros_lab_public, igris_c_v2.urdf and robros.py. The maker's motor model has two torque
numbers per group, actuator_effort_limit and torque_limit; the card's effort limit is torque_limit, the larger one.
The free joint is on the torso; the waist joints carry the pelvis below it.
"""

from __future__ import annotations

from math import pi as PI

from canonmimic.interface.joints import JointMap
from canonmimic.robots.robot import Motors, Robot, Source

ROBOT = Robot(
    name="igris_c",
    source=Source(repo="https://github.com/robrosinc/robros_lab_public",
                  commit="e067329309a4d9056e889fc8c4865be7687a9e9e",
                  path="source/robros_lab_public/robros_lab_public/assets/robots/robros/igris_c/from_urdf/urdf/igris_c_v2.urdf",
                  sha256="8a760fecc834c1132183f7292a3770824c1f1a55bdfdd78c37a08369b4b3527a", license="Apache-2.0",
                  folders=("source/robros_lab_public/robros_lab_public/assets/robots/robros/igris_c/from_urdf/urdf", "source/robros_lab_public/robros_lab_public/assets/robots/robros/igris_c/from_urdf/meshes",)),
    model="training",
    motors=(  # stiffness, damping, effort limit (N m), armature (kg m^2), velocity limit (rad/s)
        Motors(r"Joint_Hip_Pitch_(Left|Right)", 75.79856180036627, 12.063715789784805, 150.0, 0.3, 10.472),
        Motors(r"Joint_Knee_Pitch_(Left|Right)", 75.79856180036627, 12.063715789784805, 150.0, 0.18, 10.472),
        Motors(r"Joint_Hip_Roll_(Left|Right)", 78.16726685662772, 8.293804605477053, 120.0, 0.06, 13.2994),
        Motors(r"Joint_(Hip_Yaw_(Left|Right)|Waist_Yaw|Shoulder_(Pitch|Roll|Yaw)_(Left|Right)|Elbow_Pitch_(Left|Right))", 48.005755806898634, 3.8201766667651884, 60.0, 0.02, 16.0221),
        Motors(r"Joint_Waist_Roll", 314.1976717561516, 25.003056283978157, 217.0253, 0.114, 8.6608),
        Motors(r"Joint_Waist_Pitch", 109.65954798969855, 8.72642955989172, 120.0, 0.047, 15.6655),
        Motors(r"Joint_Ankle_Pitch_(Left|Right)", 52.529469244929146, 11.147099584432219, 163.1163, 0.14, 18.1383),
        Motors(r"Joint_Ankle_Roll_(Left|Right)", 43.66849893521351, 9.266743283923198, 148.7251, 0.12, 19.8934),
    ),
    start_height=0.98,
    start_pose={"Joint_Hip_Pitch_Left": -0.2, "Joint_Hip_Pitch_Right": -0.2, "Joint_Knee_Pitch_Left": 0.3, "Joint_Knee_Pitch_Right": 0.3, "Joint_Ankle_Pitch_Left": -0.1, "Joint_Ankle_Pitch_Right": -0.1, "Joint_Shoulder_Pitch_Left": 0.13, "Joint_Shoulder_Roll_Left": 0.13, "Joint_Elbow_Pitch_Left": -0.3, "Joint_Shoulder_Pitch_Right": 0.13, "Joint_Shoulder_Roll_Right": -0.13, "Joint_Elbow_Pitch_Right": -0.3},
    tracked=("Link_Waist_Pitch", "Link_Hip_Roll_Left", "Link_Knee_Pitch_Left", "Link_Ankle_Roll_Left", "Link_Hip_Roll_Right", "Link_Knee_Pitch_Right", "Link_Ankle_Roll_Right", "base_link", "Link_Shoulder_Roll_Left", "Link_Elbow_Pitch_Left", "Left_Hand", "Link_Shoulder_Roll_Right", "Link_Elbow_Pitch_Right", "Right_Hand"),
    root="base_link",
    torso="base_link",
    joint_map=JointMap(
        joints={"waist_yaw_joint": "Joint_Waist_Yaw", "waist_roll_joint": "Joint_Waist_Roll", "waist_pitch_joint": "Joint_Waist_Pitch", "left_hip_pitch_joint": "Joint_Hip_Pitch_Left", "left_hip_roll_joint": "Joint_Hip_Roll_Left", "left_hip_yaw_joint": "Joint_Hip_Yaw_Left", "left_knee_joint": "Joint_Knee_Pitch_Left", "left_ankle_pitch_joint": "Joint_Ankle_Pitch_Left", "left_ankle_roll_joint": "Joint_Ankle_Roll_Left", "left_shoulder_pitch_joint": "Joint_Shoulder_Pitch_Left", "left_shoulder_roll_joint": "Joint_Shoulder_Roll_Left", "left_shoulder_yaw_joint": "Joint_Shoulder_Yaw_Left", "left_elbow_joint": "Joint_Elbow_Pitch_Left", "left_wrist_roll_joint": None, "left_wrist_pitch_joint": None, "left_wrist_yaw_joint": None, "right_hip_pitch_joint": "Joint_Hip_Pitch_Right", "right_hip_roll_joint": "Joint_Hip_Roll_Right", "right_hip_yaw_joint": "Joint_Hip_Yaw_Right", "right_knee_joint": "Joint_Knee_Pitch_Right", "right_ankle_pitch_joint": "Joint_Ankle_Pitch_Right", "right_ankle_roll_joint": "Joint_Ankle_Roll_Right", "right_shoulder_pitch_joint": "Joint_Shoulder_Pitch_Right", "right_shoulder_roll_joint": "Joint_Shoulder_Roll_Right", "right_shoulder_yaw_joint": "Joint_Shoulder_Yaw_Right", "right_elbow_joint": "Joint_Elbow_Pitch_Right", "right_wrist_roll_joint": None, "right_wrist_pitch_joint": None, "right_wrist_yaw_joint": None},
        sign={"waist_yaw_joint": -1.0, "waist_roll_joint": -1.0, "waist_pitch_joint": -1.0},
        offset={"left_elbow_joint": -PI / 2, "right_elbow_joint": -PI / 2},
    ),
)
