"""Run by test_interface.py where canonmimic holds nothing but a copy of the folder interface."""

import sys

import mujoco
import torch

from canonmimic.interface import SLOTS, Interface, JointMap

assert all(m.startswith("canonmimic.interface") for m in sys.modules if m.startswith("canonmimic."))

model = mujoco.MjModel.from_xml_path(sys.argv[1])
names = [model.joint(j).name for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
face = Interface(model, JointMap(), "pelvis", {j: {"kp": 40.0, "kd": 2.5, "torque_limit": 88.0} for j in names}, {})
assert sorted(names) == sorted(SLOTS)
q = torch.randn(4, len(names))
assert torch.allclose(face.to_robot(face.to_canonical(q)), q, atol=1e-6)
assert torch.equal(face.joint_targets(torch.zeros(4, 29)), torch.zeros(4, len(names)))
