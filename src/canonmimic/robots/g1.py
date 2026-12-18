"""Unitree G1: 29 joints.

The G1 is mjlab's own: its model file, actuators (one per motor type, armature-based gains at a 10 Hz natural
frequency) and action scale come with the mjlab package, so nothing is downloaded. Its joint names are the
canonical slot names.
"""

from __future__ import annotations

from canonmimic.robots.robot import Robot

ROBOT = Robot(
    name="g1",
    source=None,
    model="mjlab",
    motors=(),  # motors, start height and start pose: mjlab's G1 configuration (canonmimic.robots.robot.build);
    start_height=0.0,  # these three fields are not read for the G1
    start_pose={},
    tracked=("pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link",
             "right_knee_link", "right_ankle_roll_link", "torso_link", "left_shoulder_roll_link", "left_elbow_link",
             "left_wrist_yaw_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link"),
    root="pelvis",
    torso="torso_link",
)
