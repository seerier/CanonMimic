"""BXI Elf3: 29 joints and a two-joint head.

Model: the maker's MuJoCo simulation model elf3.xml in bxirobotics/bxi_controller_ros2, without its seven
<include> lines (camera and lidar sites, extra sensors, a test terrain). The repository has no license file:
the model is downloaded from it, never redistributed. Motors: stiffness and damping of the maker's Isaac
policies (joints.py, ELF3_ISAAC_PARAMETERS), effort limits and armature of elf3.xml, velocity limits of the
maker's URDF. The free joint is on the torso; the waist joints carry the pelvis below it.
"""

from __future__ import annotations

import re
from pathlib import Path

from canonmimic.interface.joints import JointMap
from canonmimic.robots.robot import Motors, Robot, Source, write_if_changed

def without_includes(maker_file: Path, robots_dir: Path, out_dir: Path) -> Path:
    """elf3.xml without its seven <include> lines, written beside it (its mesh folder is relative)."""
    text, n = re.subn(r"^[ \t]*<include [^>]*/>[ \t]*\n", "", maker_file.read_text(), flags=re.M)
    if n != 7:
        raise ValueError(f"{maker_file}: expected 7 <include> lines, found {n}")
    return write_if_changed(maker_file.with_name("elf3_noinclude.xml"), text)


ROBOT = Robot(
    name="elf3",
    source=Source(repo="https://github.com/bxirobotics/bxi_controller_ros2", commit="bc597efc822bd7ba0c24ebcb6e3dcf6c17fb3977",
                  path="src/bxi_example_py_elf3/data/mujoco_simulation/elf3.xml",
                  sha256="eda267d24465a847e3fff8b2a8e379324845e563643ec610b38d701fed64d28e", license="NOASSERTION",
                  folders=('src/bxi_example_py_elf3/data/mujoco_simulation',)),
    model="training",
    motors=(  # stiffness, damping, effort limit (N m), armature (kg m^2), velocity limit (rad/s)
        Motors(r"waist_y_joint", 108.448, 6.904, 100.0, 0.0274702, 20.0),
        Motors(r"waist_x_joint", 162.672, 10.356, 100.0, 0.0412054, 20.0),
        Motors(r"waist_z_joint|[lr]_hip_[yx]_joint|[lr]_knee_y_joint", 176.421, 11.231, 150.0, 0.044688, 20.0),
        Motors(r"[lr]_hip_z_joint|[lr]_shoulder_[yx]_joint|[lr]_elbow_y_joint", 54.224, 3.452, 50.0, 0.0137351, 20.0),
        Motors(r"[lr]_ankle_y_joint", 33.493, 2.132, 50.0, 0.00848397, 20.0),
        Motors(r"[lr]_ankle_x_joint", 21.771, 1.386, 20.0, 0.00551458, 20.0),
        Motors(r"[lr]_shoulder_z_joint|[lr]_wrist_[xyz]_joint", 16.747, 1.066, 25.0, 0.00424198, 20.0),
        Motors(r"head_[zy]_joint", 16.7467, 1.06613, 21.0, 0.00424198, 20.0),
    ),
    start_height=1.04,
    start_pose={"l_shoulder_y_joint": 0.2, "r_shoulder_y_joint": 0.2, "l_shoulder_x_joint": 0.2, "r_shoulder_x_joint": -0.2, "l_elbow_y_joint": 0.6, "r_elbow_y_joint": 0.6, "l_hip_y_joint": -0.3, "r_hip_y_joint": -0.3, "l_knee_y_joint": 0.6, "r_knee_y_joint": 0.6, "l_ankle_y_joint": -0.3, "r_ankle_y_joint": -0.3},
    tracked=("waist_z_link", "l_hip_x_link", "l_knee_y_link", "l_ankle_x_link", "r_hip_x_link", "r_knee_y_link", "r_ankle_x_link", "torso_link", "l_shoulder_x_link", "l_elbow_y_link", "l_wrist_z_link", "r_shoulder_x_link", "r_elbow_y_link", "r_wrist_z_link"),
    root="torso_link",
    torso="torso_link",
    joint_map=JointMap(
        joints={"waist_yaw_joint": "waist_z_joint", "waist_roll_joint": "waist_x_joint", "waist_pitch_joint": "waist_y_joint", "left_hip_pitch_joint": "l_hip_y_joint", "left_hip_roll_joint": "l_hip_x_joint", "left_hip_yaw_joint": "l_hip_z_joint", "left_knee_joint": "l_knee_y_joint", "left_ankle_pitch_joint": "l_ankle_y_joint", "left_ankle_roll_joint": "l_ankle_x_joint", "left_shoulder_pitch_joint": "l_shoulder_y_joint", "left_shoulder_roll_joint": "l_shoulder_x_joint", "left_shoulder_yaw_joint": "l_shoulder_z_joint", "left_elbow_joint": "l_elbow_y_joint", "left_wrist_roll_joint": "l_wrist_x_joint", "left_wrist_pitch_joint": "l_wrist_y_joint", "left_wrist_yaw_joint": "l_wrist_z_joint", "right_hip_pitch_joint": "r_hip_y_joint", "right_hip_roll_joint": "r_hip_x_joint", "right_hip_yaw_joint": "r_hip_z_joint", "right_knee_joint": "r_knee_y_joint", "right_ankle_pitch_joint": "r_ankle_y_joint", "right_ankle_roll_joint": "r_ankle_x_joint", "right_shoulder_pitch_joint": "r_shoulder_y_joint", "right_shoulder_roll_joint": "r_shoulder_x_joint", "right_shoulder_yaw_joint": "r_shoulder_z_joint", "right_elbow_joint": "r_elbow_y_joint", "right_wrist_roll_joint": "r_wrist_x_joint", "right_wrist_pitch_joint": "r_wrist_y_joint", "right_wrist_yaw_joint": "r_wrist_z_joint"},
        sign={"waist_yaw_joint": -1.0, "waist_roll_joint": -1.0, "waist_pitch_joint": -1.0},
    ),
    held=("head_z_joint", "head_y_joint",),
    imu_site="imu_in_torso",
    fix_source=without_includes,
)
