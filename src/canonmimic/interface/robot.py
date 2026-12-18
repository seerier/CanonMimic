"""One robot behind the canonical interface.

    face = Interface(model, JointMap(), pelvis="pelvis", motors=motors, rest=rest)

  face.to_canonical(q), face.to_robot(q)  joint angles between the robot's and the canonical convention; velocities
                                          with velocity_to_canonical and velocity_to_robot
  face.joint_targets(action)              the policy's 29 outputs as set points of the robot's joints
  face.scale                              radians per unit of output, per slot: the same for every robot
  face.pelvis(p, R)                       the pelvis frame from the pose of the pelvis link
  face.observation(...), face.goal(...)   what the policy reads of the robot and of the reference
  face.description                        29 x 27 numbers that tell the policy which body this is

It computes no forward kinematics: the link poses come from the caller, so it works with any simulator. Copy this folder
into another project to use it there; it needs torch, numpy and mujoco."""

from __future__ import annotations

import warnings

import mujoco
import numpy as np
import torch

from .description import ACTION_SCALE, describe, role
from .joints import SLOTS, JointMap, Translator
from .pelvis import goal_parts, observation_parts, pelvis_motion, pelvis_pose
from .rotations import yaw_mat

AXES = (("_roll_joint",), ("_pitch_joint", "_knee_joint", "_elbow_joint"), ("_yaw_joint",))  # about x, y, z


class Interface(torch.nn.Module):
    """model      the robot's compiled MuJoCo model with a floating base and hinge joints. Masses, joint limits,
               armature and joint damping are read from it, so it must hold the values your simulator uses
    joint_map  which joint plays which slot, with its sign and zero (JointMap() for a robot whose joints have the names,
               directions and zero pose of the G1's)
    pelvis     the link the legs hang from
    motors     {joint: {"kp", "kd", "torque_limit"}} of every joint that plays a slot, in SI units
    rest       the pose of action 0: {joint: rad} (a joint it leaves out rests at 0) or one value per hinge joint. A
               joint without a slot always stays there
    root       the body with the free joint (default: the model's only one)

    joints is the order of everything per joint of the robot: the hinge joints as the model lists them. Other simulators
    list them in another order."""

    def __init__(self, model: mujoco.MjModel, joint_map: JointMap, pelvis: str, motors: dict, rest,
                 root: str | None = None, device="cpu"):
        super().__init__()
        kind = model.jnt_type
        self.joints = [model.joint(j).name for j in np.flatnonzero(kind == mujoco.mjtJoint.mjJNT_HINGE)]
        if root is None:
            free = np.flatnonzero(kind == mujoco.mjtJoint.mjJNT_FREE)
            if len(free) != 1:
                raise ValueError(f"the model has {len(free)} free joints: name the robot's root body")
            root = model.body(int(model.jnt_bodyid[free[0]])).name
        if isinstance(rest, dict):
            if unknown := sorted(set(rest) - set(self.joints)):
                raise ValueError(f"rest pose of joints the model does not have: {unknown}")
            rest = [rest.get(j, 0.0) for j in self.joints]
        rest = np.asarray(rest, np.float32)
        if rest.shape != (len(self.joints),):
            raise ValueError(f"rest pose of {rest.shape} values for {len(self.joints)} hinge joints")
        self.translator = tr = Translator(joint_map, self.joints, device)
        index, mask = tr.index.cpu().numpy(), tr.mask.cpu().numpy()
        driven = [self.joints[index[s]] for s in np.flatnonzero(mask)]
        if without := [j for j in driven if j not in motors]:
            raise ValueError(f"motors: no entry for {without}")
        if unlimited := [j for j in driven if not model.joint(j).limited[0]]:
            raise ValueError(f"the model has no limits for {unlimited}")
        self.joint_scale = np.zeros(len(self.joints), np.float32)
        """Radians per unit of output for every hinge joint, 0 for one without a slot."""
        for s in np.flatnonzero(mask):
            self.joint_scale[index[s]] = ACTION_SCALE[role(SLOTS[s])]
        description, info = describe(model, self.joints, rest, mask, index, tr.sign.cpu().numpy(),
                                     tr.offset.cpu().numpy(), root, pelvis, motors, self.joint_scale)
        self.mass, self.leg_length = info["mass"], info["leg"]
        # columns 3 to 5: the joint's axis in the pelvis frame (x forward, y left, z up)
        along = [next(k for k, names in enumerate(AXES) if slot.endswith(names)) for slot in SLOTS]
        if turned := [SLOTS[s] for s in np.flatnonzero(mask) if description[s, 3 + along[s]] < 0]:
            warnings.warn(f"{turned} turn against the canonical direction: check their signs in the joint map")
        rest = torch.from_numpy(rest).to(device)
        self.register_buffer("rest", rest)
        self.register_buffer("canonical_rest", tr.q_to_canonical(rest))
        self.register_buffer("scale", tr.v_to_canonical(torch.from_numpy(self.joint_scale).to(device)).abs())
        self.register_buffer("description", torch.from_numpy(description).to(device))
        self.register_buffer("C", torch.tensor(info["pelvis_rotation"], dtype=torch.float32, device=device))
        self.register_buffer("d", torch.tensor(info["pelvis_offset"], dtype=torch.float32, device=device))

    def scale_by_joint(self) -> dict[str, float]:
        return {j: float(x) for j, x in zip(self.joints, self.joint_scale) if x}

    def _joint_values(self, x):
        if x.shape[-1] != len(self.joints):
            raise ValueError(f"{x.shape[-1]} values per row for the robot's {len(self.joints)} hinge joints")
        return x

    # (..., n) in the order of joints on the robot's side, (..., 29) on the canonical one
    def to_canonical(self, q):
        return self.translator.q_to_canonical(self._joint_values(q))

    def to_robot(self, q):
        return self.translator.q_to_robot(q, self.rest)

    def velocity_to_canonical(self, qd):
        return self.translator.v_to_canonical(self._joint_values(qd))

    def velocity_to_robot(self, qd):
        return self.translator.v_to_robot(qd)

    def canonical_targets(self, action):
        """The canonical joint angles an action asks for; 0 on slots without a joint."""
        return self.canonical_rest + self.scale * action

    def joint_targets(self, action):
        return self.to_robot(self.canonical_targets(action))

    # links: positions (..., 3) and rotation matrices (..., 3, 3) in the world
    def pelvis(self, p, R):
        """(origin, rotation) of the pelvis frame from the pose of the pelvis link."""
        return pelvis_pose(p, R, self.C, self.d)

    def observation(self, q, qd, w, action, links, rotations, ref_links, ref_rotations):
        """The 126 numbers of one time step (a policy of the shipped recipes reads the last 10 steps, the newest last).

        q, qd      the robot's joint positions and velocities (..., n), in the order of joints
        w          angular velocity of the pelvis link in the world (..., 3)
        action     the policy's last output (..., 29), 0 at the start
        links, rotations (..., 6, 3), (..., 6, 3, 3)
                   pose of the pelvis link, the link that carries the head, the left and right wrist and ankle links:
                   their frames' origins, not their centres of mass
        ref_...    the same of the reference now. Its heading must agree with the robot's; where the two stand does not
                   matter"""
        if not links.shape[-2] == rotations.shape[-3] == ref_links.shape[-2] == ref_rotations.shape[-3] == 6:
            raise ValueError("six links: pelvis, head, left and right wrist, left and right ankle")
        origin, Rp = self.pelvis(links[..., 0, :], rotations[..., 0, :, :])
        ref_origin, ref_Rp = self.pelvis(ref_links[..., 0, :], ref_rotations[..., 0, :, :])
        return torch.cat(observation_parts(
            self.to_canonical(q), self.velocity_to_canonical(qd), w, self.canonical_targets(action),
            origin, Rp, links[..., 1:, :], rotations[..., 1:, :, :],
            ref_origin, ref_Rp, ref_links[..., 1:, :], ref_rotations[..., 1:, :, :]), -1)

    def goal(self, p, R, v, w, q, qd):
        """73 numbers for each coming frame of the reference, one frame after the other: (..., 73 K). All inputs hold
        the frame of now and the next K (..., 1 + K, .): position, rotation, velocity (of the frame's origin) and
        angular velocity of the reference's pelvis link in the world, positions and velocities of its joints in the
        robot's convention. A policy of the shipped recipes reads K = 10 frames at 50 Hz."""
        origin, Rp, v, w = pelvis_motion(p, R, v, w, self.C, self.d)
        heading = yaw_mat(Rp[..., :1, :, :]).transpose(-1, -2)
        parts = goal_parts(origin[..., :1, :], heading, origin[..., 1:, :], Rp[..., 1:, :, :], v[..., 1:, :],
                           w[..., 1:, :], self.to_canonical(q[..., 1:, :]), self.velocity_to_canonical(qd[..., 1:, :]))
        return torch.cat(parts, -1).flatten(-2)
