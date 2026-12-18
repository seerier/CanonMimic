"""MagicLab Z1: 23 joints.

Model: MagiclabRobotics/magicbot-z1_description, MagicBotZ1.urdf, without its <mujoco> block and with its
package:// mesh paths resolved; in every link the <visual> elements are moved after the <collision> ones.
Motors: the maker's mimic configuration (magicbot-mimic, z1.py, Z1_CYLINDER_CFG).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from canonmimic.interface.joints import JointMap
from canonmimic.robots.robot import Motors, Robot, Source, write_if_changed

def resolve_urdf(maker_file: Path, robots_dir: Path, out_dir: Path) -> Path:
    """MagicBotZ1.urdf without its <mujoco> block, package:// mesh paths absolute, visuals after collisions."""
    package = "package://magicbot-z1_description/meshes/"
    root = ET.fromstring(maker_file.read_text())
    blocks = root.findall("mujoco")
    if len(blocks) != 1:
        raise ValueError(f"{maker_file}: expected one <mujoco> block, found {len(blocks)}")
    root.remove(blocks[0])
    meshes = (maker_file.parent.parent / "meshes").resolve()
    for mesh in root.iter("mesh"):
        name = mesh.get("filename")
        if not name.startswith(package):
            raise ValueError(f"{maker_file}: mesh path {name} is not under {package}")
        mesh.set("filename", str(meshes / name[len(package):]))
    for link in root.iter("link"):
        if link.findall("collision"):
            for visual in link.findall("visual"):
                link.remove(visual)
                link.append(visual)
    return write_if_changed(out_dir / "MagicBotZ1_resolved.urdf", ET.tostring(root, encoding="unicode"))


ROBOT = Robot(
    name="z1",
    source=Source(repo="https://github.com/MagiclabRobotics/magicbot-z1_description", commit="f58c620ac323fe8c1ffda410d9fdb9074fe8adfc",
                  path="urdf/MagicBotZ1.urdf",
                  sha256="ff5ee1899b65ea1f8dec1350bb5991fd44d1fe26e6262d81d296a75e5237c467", license="BSD-3-Clause",
                  folders=('urdf', 'meshes')),
    model="training",
    motors=(  # stiffness, damping, effort limit (N m), armature (kg m^2), velocity limit (rad/s)
        Motors(r"(left|right)_(hip_(pitch|roll|yaw)|knee)_joint", 113.05668950514129, 7.197412393945254, 120.0, 0.057275188, 35.0),
        Motors(r"(left|right)_ankle_pitch_joint", 118.67212331191466, 7.5549020131368, 80.0, 0.03006, 18.0),
        Motors(r"(left|right)_ankle_roll_joint", 118.67212331191466, 7.5549020131368, 20.0, 0.03006, 18.0),
        Motors(r"waist_yaw_joint", 113.05668950514129, 7.197412393945254, 120.0, 0.057275188, 35.0),
        Motors(r"(left|right)_(shoulder_(pitch|roll|yaw)|elbow|wrist_roll)_joint", 59.33606165595733, 3.7774510065684, 50.0, 0.022545, 18.0),
    ),
    start_height=0.75,
    start_pose={"left_hip_pitch_joint": -0.3, "left_knee_joint": 0.65, "left_ankle_pitch_joint": -0.3, "right_hip_pitch_joint": -0.3, "right_knee_joint": 0.65, "right_ankle_pitch_joint": -0.3, "left_shoulder_pitch_joint": 0.2, "left_shoulder_roll_joint": 0.15, "left_elbow_joint": 1.0, "right_shoulder_pitch_joint": 0.2, "right_shoulder_roll_joint": -0.15, "right_elbow_joint": 1.0},
    tracked=("pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link", "left_shoulder_roll_link", "left_elbow_link", "left_wrist_roll_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_roll_link"),
    root="pelvis",
    torso="torso_link",
    joint_map=JointMap(
        joints={"left_wrist_pitch_joint": None, "left_wrist_yaw_joint": None, "right_wrist_pitch_joint": None, "right_wrist_yaw_joint": None, "waist_roll_joint": None, "waist_pitch_joint": None},
    ),
    fix_source=resolve_urdf,
)
