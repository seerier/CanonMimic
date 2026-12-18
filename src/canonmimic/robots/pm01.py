"""EngineAI PM01: 23 joints.

Model: engineai-robotics/engineai_amp, serial_pm01.urdf. Its mesh paths point to .dae files that its repository
does not contain; the same meshes as .obj are in engineai-robotics/engineai_robotics_description (which has no
license file: downloaded, never redistributed), and the paths are pointed there. In every link the <collision>
elements are moved before the <visual> ones, nothing else changes. Motors: the maker's tracking configuration
(engineai_rl_lab, pm01.py).
"""

from __future__ import annotations

import re
from pathlib import Path

from math import pi as PI

from canonmimic.interface.joints import JointMap
from canonmimic.robots.robot import Motors, Robot, Source, collisions_first, write_if_changed

MESHES = Source(repo="https://github.com/engineai-robotics/engineai_robotics_description",
                commit="1d2d7601f520f716863c32a83abe9c77b26ee06c", path="pm01_edu/meshes", sha256="",
                license="NOASSERTION", folders=("pm01_edu/meshes",))

def obj_meshes(maker_file: Path, robots_dir: Path, out_dir: Path) -> Path:
    """serial_pm01.urdf with its 29 mesh paths pointed to the .obj meshes, collisions before visuals."""
    meshes = (robots_dir / MESHES.folder / MESHES.path).resolve()

    def obj(m: re.Match) -> str:
        path = meshes / f"{m.group(1)}.obj"
        if not path.is_file():
            raise FileNotFoundError(path)
        return f'filename="{path}"'

    text, n = re.subn(r'filename="\.\./meshes/([A-Z0-9_]+)\.dae"', obj, maker_file.read_text())
    if n != 29 or ".dae" in text:
        raise ValueError(f"{maker_file}: rewrote {n} mesh paths, expected 29")
    return write_if_changed(out_dir / "serial_pm01_resolved.urdf", collisions_first(text))


ROBOT = Robot(
    name="pm01",
    source=Source(repo="https://github.com/engineai-robotics/engineai_amp", commit="83ba64bbb58a02e14483e52adce5f893f3f31cdf",
                  path="source/engineai_lab/assets/pm01/urdf/serial_pm01.urdf",
                  sha256="8ab89c076719c1bdff264fd6272d557e9cf677c6bf04cc02ed80c21fb4089366", license="BSD-3-Clause",
                  folders=('source/engineai_lab/assets/pm01/urdf',)),
    model="training",
    motors=(  # stiffness, damping, effort limit (N m), armature (kg m^2), velocity limit (rad/s)
        Motors(r"J\d\d_(HIP_(PITCH|ROLL)|KNEE_PITCH)_[LR]", 178.8372317375161, 11.385131776284, 164.0, 0.0453, 26.3),
        Motors(r"J\d\d_HIP_YAW_[LR]", 26.45053979340746, 1.6838936622760001, 52.0, 0.0067, 35.2),
        Motors(r"J\d\d_ANKLE_(PITCH|ROLL)_[LR]", 26.45053979340746, 0.5, 52.0, 0.0067, 35.2),
        Motors(r"J12_WAIST_YAW", 26.45053979340746, 1.6838936622760001, 52.0, 0.0067, 35.2),
        Motors(r"J\d\d_(SHOULDER_(PITCH|ROLL|YAW)|ELBOW_(PITCH|YAW))_[LR]", 26.45053979340746, 1.6838936622760001, 52.0, 0.0067, 35.2),
    ),
    start_height=0.9,
    start_pose={"J00_HIP_PITCH_L": -0.06, "J06_HIP_PITCH_R": -0.06, "J03_KNEE_PITCH_L": 0.12, "J09_KNEE_PITCH_R": 0.12, "J04_ANKLE_PITCH_L": -0.06, "J10_ANKLE_PITCH_R": -0.06, "J16_ELBOW_PITCH_L": -0.25, "J21_ELBOW_PITCH_R": -0.25, "J14_SHOULDER_ROLL_L": 0.15, "J19_SHOULDER_ROLL_R": -0.15},
    tracked=("LINK_BASE", "LINK_HIP_ROLL_L", "LINK_KNEE_PITCH_L", "LINK_ANKLE_ROLL_L", "LINK_HIP_ROLL_R", "LINK_KNEE_PITCH_R", "LINK_ANKLE_ROLL_R", "LINK_TORSO_YAW", "LINK_SHOULDER_ROLL_L", "LINK_ELBOW_PITCH_L", "LINK_ELBOW_END_L", "LINK_SHOULDER_ROLL_R", "LINK_ELBOW_PITCH_R", "LINK_ELBOW_END_R"),
    root="LINK_BASE",
    torso="LINK_TORSO_YAW",
    joint_map=JointMap(
        joints={"left_hip_pitch_joint": "J00_HIP_PITCH_L", "left_hip_roll_joint": "J01_HIP_ROLL_L", "left_hip_yaw_joint": "J02_HIP_YAW_L", "left_knee_joint": "J03_KNEE_PITCH_L", "left_ankle_pitch_joint": "J04_ANKLE_PITCH_L", "left_ankle_roll_joint": "J05_ANKLE_ROLL_L", "left_shoulder_pitch_joint": "J13_SHOULDER_PITCH_L", "left_shoulder_roll_joint": "J14_SHOULDER_ROLL_L", "left_shoulder_yaw_joint": "J15_SHOULDER_YAW_L", "left_elbow_joint": "J16_ELBOW_PITCH_L", "left_wrist_roll_joint": "J17_ELBOW_YAW_L", "right_hip_pitch_joint": "J06_HIP_PITCH_R", "right_hip_roll_joint": "J07_HIP_ROLL_R", "right_hip_yaw_joint": "J08_HIP_YAW_R", "right_knee_joint": "J09_KNEE_PITCH_R", "right_ankle_pitch_joint": "J10_ANKLE_PITCH_R", "right_ankle_roll_joint": "J11_ANKLE_ROLL_R", "right_shoulder_pitch_joint": "J18_SHOULDER_PITCH_R", "right_shoulder_roll_joint": "J19_SHOULDER_ROLL_R", "right_shoulder_yaw_joint": "J20_SHOULDER_YAW_R", "right_elbow_joint": "J21_ELBOW_PITCH_R", "right_wrist_roll_joint": "J22_ELBOW_YAW_R", "left_wrist_pitch_joint": None, "left_wrist_yaw_joint": None, "right_wrist_pitch_joint": None, "right_wrist_yaw_joint": None, "waist_yaw_joint": "J12_WAIST_YAW", "waist_roll_joint": None, "waist_pitch_joint": None},
        sign={"left_wrist_roll_joint": -1.0, "right_wrist_roll_joint": -1.0},
        offset={"left_elbow_joint": -PI / 2, "right_elbow_joint": -PI / 2},
    ),
    more_sources=(MESHES,),
    fix_source=obj_meshes,
)
