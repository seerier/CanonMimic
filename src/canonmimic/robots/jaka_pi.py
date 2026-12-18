"""JAKA Pi: 25 joints and a two-joint neck; the model's zero pose is a T-pose.

Model and motors: JAKARobotics/JAKA_RL_Lab, deploy/Jaka_Pi_simplified.xml without its second <worldbody> (a floor and
a light), and the robot configuration jaka.py. The repository has no license file: the model is downloaded from it,
never redistributed.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from canonmimic.interface.joints import JointMap
from canonmimic.robots.robot import Motors, Robot, Source, absolute_assets, write_if_changed


def without_floor(maker_file: Path, robots_dir: Path, out_dir: Path) -> Path:
    """Jaka_Pi_simplified.xml without its second <worldbody> (a floor plane and a light), asset paths absolute."""
    root = ET.parse(maker_file).getroot()
    worlds = root.findall("worldbody")
    if len(worlds) != 2 or worlds[1].findall("body") or worlds[0].findall("geom"):
        raise ValueError(f"{maker_file}: expected the robot's worldbody and a second one with static elements only")
    root.remove(worlds[1])
    absolute_assets(root, maker_file)
    return write_if_changed(out_dir / "nofloor_Jaka_Pi_simplified.xml", ET.tostring(root, encoding="unicode"))


ROBOT = Robot(
    name="jaka_pi",
    source=Source(repo="https://github.com/JAKARobotics/JAKA_RL_Lab",
                  commit="46e906e0682175f2ffa69c64f574f43db66e75ba",
                  path="deploy/Jaka_Pi_simplified.xml",
                  sha256="dbcace90eec5ab35e29de057aaa15b3ff2dc639b286efb97add89590c82b1e36", license="NOASSERTION",
                  folders=("deploy",)),
    model="training",
    motors=(  # stiffness, damping, effort limit (N m), armature (kg m^2), velocity limit (rad/s)
        Motors(r"(Left|Right)_(hip_(pitch|roll|yaw)|knee)_joint", 187.0, 18.7, 120.0, 0.03, 11.52),
        Motors(r"(Left|Right)_ankle_pitch_joint", 80.0, 2.0, 96.0, 0.02, 14.6),
        Motors(r"(Left|Right)_ankle_roll_joint", 20.0, 1.0, 96.0, 0.01, 14.6),
        Motors(r"(Left|Right)_shoulder_(pitch|roll)_joint", 102.0, 10.2, 96.0, 0.016, 11.5),
        Motors(r"(Left|Right)_(shoulder_yaw|elbow)_joint", 20.4, 2.0, 36.0, 0.01, 15.7),
        Motors(r"(Left|Right)_wrist_(roll|yaw)_joint", 3.4, 0.34, 8.0, 0.01, 12.5),
        Motors(r"waist_yaw_joint", 187.0, 18.7, 120.0, 0.03, 11.52),
        Motors(r"Neck_(yaw|pitch)_joint", 3.4, 0.34, 8.0, 0.01, 12.5),
    ),
    start_height=0.6734,
    start_pose={"Left_shoulder_roll_joint": -1.57, "Right_shoulder_roll_joint": -1.57, "Left_elbow_joint": 1.57, "Right_elbow_joint": 1.57, "Left_wrist_yaw_joint": 0.3, "Right_wrist_yaw_joint": 0.3},
    tracked=("base_link", "Left_hip_roll_Link", "Left_knee_Link", "Left_ankle_roll_Link", "Right_hip_roll_Link", "Right_knee_Link", "Right_ankle_roll_Link", "waist_yaw_Link", "Left_shoulder_roll_Link", "Left_elbow_Link", "Left_wrist_yaw_Link", "Right_shoulder_roll_Link", "Right_elbow_Link", "Right_wrist_yaw__Link"),
    root="base_link",
    torso="waist_yaw_Link",
    joint_map=JointMap(
        joints={"left_hip_pitch_joint": "Left_hip_pitch_joint", "left_hip_roll_joint": "Left_hip_roll_joint", "left_hip_yaw_joint": "Left_hip_yaw_joint", "left_knee_joint": "Left_knee_joint", "left_ankle_pitch_joint": "Left_ankle_pitch_joint", "left_ankle_roll_joint": "Left_ankle_roll_joint", "left_shoulder_pitch_joint": "Left_shoulder_pitch_joint", "left_shoulder_roll_joint": "Left_shoulder_roll_joint", "left_shoulder_yaw_joint": "Left_shoulder_yaw_joint", "left_elbow_joint": "Left_elbow_joint", "left_wrist_roll_joint": "Left_wrist_roll_joint", "left_wrist_pitch_joint": "Left_wrist_yaw_joint", "left_wrist_yaw_joint": None, "right_hip_pitch_joint": "Right_hip_pitch_joint", "right_hip_roll_joint": "Right_hip_roll_joint", "right_hip_yaw_joint": "Right_hip_yaw_joint", "right_knee_joint": "Right_knee_joint", "right_ankle_pitch_joint": "Right_ankle_pitch_joint", "right_ankle_roll_joint": "Right_ankle_roll_joint", "right_shoulder_pitch_joint": "Right_shoulder_pitch_joint", "right_shoulder_roll_joint": "Right_shoulder_roll_joint", "right_shoulder_yaw_joint": "Right_shoulder_yaw_joint", "right_elbow_joint": "Right_elbow_joint", "right_wrist_roll_joint": "Right_wrist_roll_joint", "right_wrist_pitch_joint": "Right_wrist_yaw_joint", "right_wrist_yaw_joint": None, "waist_roll_joint": None, "waist_pitch_joint": None},
        sign={"left_ankle_pitch_joint": -1.0, "right_ankle_pitch_joint": -1.0, "right_hip_roll_joint": -1.0, "right_hip_yaw_joint": -1.0, "right_ankle_roll_joint": -1.0, "right_shoulder_roll_joint": -1.0, "left_shoulder_yaw_joint": -1.0, "left_elbow_joint": -1.0, "right_elbow_joint": -1.0, "right_wrist_roll_joint": -1.0, "left_wrist_pitch_joint": -1.0, "right_wrist_pitch_joint": -1.0},
        offset={"left_shoulder_roll_joint": -1.57, "right_shoulder_roll_joint": -1.57, "left_elbow_joint": 1.57, "right_elbow_joint": 1.57},
    ),
    held=("Neck_yaw_joint", "Neck_pitch_joint",),
    fix_source=without_floor,
)
