"""Booster T2: 29 joints and a two-joint head.

Model and motor values: lzyang2000/morphmimic, t2.xml and its T2 configuration (Booster's stiffness, damping, effort
limits and torque-speed curves; armature and joint friction). The motors are DC motors: the torque that accelerates a
joint falls from the stall torque at rest to zero at the no-load speed, and never exceeds the effort limit.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from math import pi as PI

from canonmimic.interface.joints import JointMap
from canonmimic.robots.robot import Motors, Robot, Source


def without_keyframe(root: ET.Element) -> None:
    for keyframe in root.findall("keyframe"):
        root.remove(keyframe)


ROBOT = Robot(
    name="t2",
    source=Source(repo="https://github.com/lzyang2000/morphmimic",
                  commit="41c8382f127a6f5109bfe047445a9180f71f1fc0",
                  path="src/morphmimic/robots/booster_t2/xmls/t2.xml",
                  sha256="ffcee601d5f9ab921e28d00e1cfb53d46ccdde91eb874f40f94a0dd90c01f3d0", license="Apache-2.0",
                  folders=("src/morphmimic/robots/booster_t2/xmls",)),
    model="shipped",
    motors=(  # stiffness, damping, effort limit (N m), armature (kg m^2), no-load speed (rad/s), stall torque (N m), joint friction (N m)
        Motors((r"aa_head_yaw_joint",), 18.214394, 1.449455, 22.0, 0.007209, 18.535396656179778, 70.80000000000001, 0.0),
        Motors((r"head_pitch_joint",), 18.214394, 1.449455, 22.0, 0.007209, 18.535396656179778, 70.80000000000001, 0.0),
        Motors((r".*_shoulder_pitch_joint",), 42.952518, 3.418053, 74.0, 0.017, 23.457225146803786, 145.40350877192984, 0.0),
        Motors((r".*_shoulder_roll_joint",), 34.614676, 2.754549, 60.0, 0.0137, 23.771384412162767, 130.96153846153845, 0.0),
        Motors((r".*_elbow_pitch_joint",), 34.614676, 2.754549, 60.0, 0.0137, 23.771384412162767, 130.96153846153845, 0.0),
        Motors((r".*_elbow_yaw_joint",), 34.614676, 2.754549, 60.0, 0.0137, 23.771384412162767, 130.96153846153845, 0.0),
        Motors((r".*_wrist_pitch_joint",), 18.214394, 1.449455, 22.0, 0.007209, 18.535396656179778, 70.80000000000001, 0.0),
        Motors((r".*_wrist_yaw_joint",), 18.214394, 1.449455, 22.0, 0.007209, 18.535396656179778, 70.80000000000001, 0.0),
        Motors((r".*_wrist_roll_joint",), 18.214394, 1.449455, 22.0, 0.007209, 18.535396656179778, 70.80000000000001, 0.0),
        Motors((r"waist_pitch_joint",), 99.837519, 2.754549, 138.0, 0.039514279799999996, 11.885692206081384, 301.21153846153845, 0.0),
        Motors((r"waist_roll_joint",), 132.424295, 2.754549, 144.0, 0.0524116653, 9.508553764865107, 314.3076923076923, 0.0),
        Motors((r"waist_yaw_joint",), 70.997986, 5.64984, 135.0, 0.0281, 20.94395102393195, 191.48936170212764, 0.0),
        Motors((r".*_hip_pitch_joint",), 70.997986, 5.64984, 135.0, 0.0281, 20.94395102393195, 191.48936170212764, 0.3),
        Motors((r".*_hip_roll_joint",), 70.997986, 5.64984, 135.0, 0.0281, 20.94395102393195, 191.48936170212764, 0.3),
        Motors((r".*_hip_yaw_joint",), 70.997986, 5.64984, 135.0, 0.0281, 20.94395102393195, 191.48936170212764, 0.3),
        Motors((r".*_knee_pitch_joint",), 70.997986, 5.64984, 135.0, 0.0281, 20.94395102393195, 191.48936170212764, 0.3),
        Motors((r".*_ankle_pitch_joint",), 90.69073, 2.754549, 132.0, 0.0358941096, 16.639969088513933, 288.11538461538464, 0.3),
        Motors((r".*_ankle_roll_joint",), 33.693992, 2.754549, 72.0, 0.01333560603, 23.771384412162767, 157.15384615384616, 0.3),
    ),
    start_height=0.958416,
    start_pose={r".*_hip_pitch_joint": -0.312, r".*_knee_pitch_joint": 0.669, r".*_ankle_pitch_joint": -0.363, r".*_shoulder_pitch_joint": 0.2, r".*_elbow_pitch_joint": -0.6, r"left_shoulder_roll_joint": -1.3, r"right_shoulder_roll_joint": 1.3},
    tracked=("waist_yaw_link", "left_hip_roll_link", "left_knee_pitch_link", "left_ankle_roll_link", "right_hip_roll_link", "right_knee_pitch_link", "right_ankle_roll_link", "trunk", "left_shoulder_roll_link", "left_elbow_yaw_link", "left_wrist_roll_link", "right_shoulder_roll_link", "right_elbow_yaw_link", "right_wrist_roll_link"),
    root="trunk",
    torso="trunk",
    joint_map=JointMap(
        joints={"left_knee_joint": "left_knee_pitch_joint", "left_shoulder_yaw_joint": "left_elbow_pitch_joint", "left_elbow_joint": "left_elbow_yaw_joint", "left_wrist_roll_joint": "left_wrist_pitch_joint", "left_wrist_pitch_joint": "left_wrist_yaw_joint", "left_wrist_yaw_joint": "left_wrist_roll_joint", "right_knee_joint": "right_knee_pitch_joint", "right_shoulder_yaw_joint": "right_elbow_pitch_joint", "right_elbow_joint": "right_elbow_yaw_joint", "right_wrist_roll_joint": "right_wrist_pitch_joint", "right_wrist_pitch_joint": "right_wrist_yaw_joint", "right_wrist_yaw_joint": "right_wrist_roll_joint"},
        sign={"waist_yaw_joint": -1.0, "waist_roll_joint": -1.0, "waist_pitch_joint": -1.0, "left_shoulder_yaw_joint": -1.0, "right_elbow_joint": -1.0, "right_wrist_roll_joint": -1.0, "right_wrist_pitch_joint": -1.0},
        offset={"left_shoulder_roll_joint": -PI / 2, "right_shoulder_roll_joint": PI / 2, "left_elbow_joint": -PI / 2, "right_elbow_joint": PI / 2},
    ),
    held=("aa_head_yaw_joint", "head_pitch_joint",),
    imu_site="imu",
    feet=r"^(left|right)_ankle_collision$",
    fix_model=without_keyframe,
)
