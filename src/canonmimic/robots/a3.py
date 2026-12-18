"""AgiBot A3: 29 joints.

Model: AgibotTech/sonic_for_a3, a3_089_rigid_foot.urdf. Motors: a3.py and a3_motor_params.py of the same
repository.

One change to the maker's model: two pairs of collision shapes do not collide with each other, the pelvis with the torso
and the right wrist's roll link with its yaw link. They overlap in every posture, by 1 cm at the zero pose and by up to
4 cm in motion. MuJoCo's soft contacts bear that; the hard contacts of Isaac Sim push the shapes apart and the robot
falls. Training, evaluation and the generated variations all use the changed model.
"""

from __future__ import annotations

from canonmimic.robots.robot import Motors, Robot, Source

ROBOT = Robot(
    name="a3",
    source=Source(repo="https://github.com/AgibotTech/sonic_for_a3", commit="0311d712e3d6febbafd58dcb8b09417e4b2a3bb1",
                  path="gear_sonic/data/assets/robot_description/urdf/a3/a3_089_rigid_foot.urdf",
                  sha256="a85eef849d65105f5c222961589445f94b7d26e1726eba24b4781212423e441a", license="Apache-2.0",
                  folders=('gear_sonic/data/assets/robot_description/urdf/a3',)),
    model="training",
    motors=(  # stiffness, damping, effort limit (N m), armature (kg m^2), velocity limit (rad/s)
        Motors(r"(left|right)_hip_roll_joint", 120.0, 4.0, 220.0, 0.06646569890856839, 12.042771838760874),
        Motors(r"(left|right)_hip_(yaw|pitch)_joint", 80.0, 3.0, 220.0, 0.06646569890856839, 12.042771838760874),
        Motors(r"(left|right)_knee_joint", 250.0, 8.0, 320.0, 0.12034039999999999, 14.660765716752367),
        Motors(r"(left|right)_ankle_pitch_joint", 50.0, 2.0, 118.2, 0.06444060531016461, 10.8),
        Motors(r"(left|right)_ankle_roll_joint", 50.0, 2.0, 54.75, 0.02012630058442085, 19.37),
        Motors(r"waist_yaw_joint", 85.0, 3.0, 220.0, 0.06646569890856839, 12.042771838760874),
        Motors(r"waist_roll_joint", 50.0, 2.0, 46.0, 0.014620876134502001, 22.7),
        Motors(r"waist_pitch_joint", 50.0, 2.0, 115.0, 0.08820859155526001, 9.24785),
        Motors(r"(left|right)_shoulder_(pitch|roll)_joint", 40.0, 3.0, 60.0, 0.012083368706200002, 13.613568165555769),
        Motors(r"(left|right)_(shoulder_yaw|elbow|wrist_roll)_joint", 30.0, 2.0, 24.0, 0.0049673513029504, 15.707963267948966),
        Motors(r"(left|right)_wrist_(pitch|yaw)_joint", 20.0, 2.0, 6.0, 0.0008100893337749999, 12.775810124598491),
    ),
    start_height=1.09,
    start_pose={"left_hip_pitch_joint": -0.1311, "right_hip_pitch_joint": -0.1311, "left_hip_roll_joint": 0.0056, "right_hip_roll_joint": -0.0056, "left_hip_yaw_joint": -0.0348, "right_hip_yaw_joint": 0.0348, "left_knee_joint": 0.2468, "right_knee_joint": 0.2468, "left_ankle_pitch_joint": -0.1204, "right_ankle_pitch_joint": -0.1204, "left_ankle_roll_joint": -0.0078, "right_ankle_roll_joint": 0.0078, "left_shoulder_pitch_joint": 0.3, "right_shoulder_pitch_joint": 0.3, "left_shoulder_roll_joint": 0.12, "right_shoulder_roll_joint": -0.12, "left_elbow_joint": 0.8, "right_elbow_joint": 0.8},
    tracked=("pelvis_link", "left_hip_roll_Link", "left_knee_Link", "left_ankle_roll_Link", "right_hip_roll_Link", "right_knee_Link", "right_ankle_roll_Link", "torso_Link", "left_shoulder_roll_Link", "left_elbow_Link", "left_wrist_yaw_Link", "right_shoulder_roll_Link", "right_elbow_Link", "right_wrist_yaw_Link"),
    root="pelvis_link",
    torso="torso_Link",
    exclude_contacts=(("pelvis_link", "torso_Link"), ("right_wrist_roll_Link", "right_wrist_yaw_Link")),
)
