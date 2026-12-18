"""The pelvis frame, and the numbers the policy reads that are written in it.

The frame belongs to the link the legs hang from. Its axes equal the floating base's at the canonical zero pose (every
joint of a slot at canonical angle 0), its origin is the midpoint of the two hip centres. So it depends neither on where
the maker put that link's frame nor on which link is the floating base. ``C`` and ``d`` (Interface computes them for a
robot, components.fk for a batch of bodies) lead to it from the link's own pose: rotation R C, origin p + R C d.

The functions take poses of links; where those come from, forward kinematics or a simulator, is the caller's matter.
Leading dimensions are free; rotation matrices act on column vectors."""

import torch

from .rotations import mat_to_6d, mm3, mv3, so3_log, yaw_mat


def pelvis_pose(p, R, C, d):
    """(origin, rotation) of the pelvis frame from the pelvis link's position p (..., 3) and rotation R (..., 3, 3)."""
    Rp = mm3(R, C)
    return p + mv3(Rp, d), Rp


def pelvis_motion(p, R, v, w, C, d):
    """(origin, rotation, velocity of the origin, angular velocity) from the link's pose and its velocities in the
    world."""
    Rp = mm3(R, C)
    arm = mv3(Rp, d)
    return p + arm, Rp, v + torch.cross(w, arm, dim=-1), w


def observation_parts(q, qd, w, target, origin, Rp, links, link_rotations, ref_origin, ref_Rp, ref_links,
                      ref_link_rotations):
    """The seven parts of the observation of one time step, 3 J + 39 numbers together.

    q, qd     canonical joint positions and velocities (..., J)
    w         angular velocity of the pelvis link in the world
    target    the last action as a joint target: canonical radians, 0 on slots without a joint
    origin, Rp, links (..., 5, 3), link_rotations (..., 5, 3, 3)
              the robot's pelvis frame; its head, left and right wrist, left and right ankle
    ref_...   the same of the reference at this time step. The absolute positions of both are not read: only
              differences of links to their own pelvis origin are"""
    Rpt = Rp.transpose(-1, -2)
    rel = mat_to_6d(mm3(Rpt, ref_Rp))
    Ht = yaw_mat(Rp).transpose(-1, -2).unsqueeze(-3)
    bp = mv3(Ht, links - origin.unsqueeze(-2))
    bR = mm3(Ht, link_rotations)
    Hm = yaw_mat(ref_Rp).transpose(-1, -2).unsqueeze(-3)
    rp = mv3(Hm, ref_links - ref_origin.unsqueeze(-2))
    rR = mm3(Hm, ref_link_rotations)
    e_R = so3_log(mm3(bR, rR.transpose(-1, -2)))
    errors = torch.cat(((bp - rp)[..., 1:, :].flatten(-2), e_R[..., 1:, :].flatten(-2), e_R[..., 0, :]), -1)
    return q, qd, mv3(Rpt, w), -Rp[..., 2, :], target, rel, errors


def goal_parts(origin, heading, ref_origin, ref_Rp, ref_v, ref_w, ref_q, ref_qd):
    """The goal, 2 J + 15 numbers for each future time step of the reference: how far its pelvis origin moves from
    ``origin`` and how it turns, seen from ``heading`` (the transposed yaw rotation of the reference now), its
    velocities in its own pelvis frame, its canonical joint positions and 0.1 x velocities."""
    dp = mv3(heading, ref_origin - origin)
    rot = mat_to_6d(mm3(heading, ref_Rp))
    Rt = ref_Rp.transpose(-1, -2)
    return dp, rot, mv3(Rt, ref_v), mv3(Rt, ref_w), ref_q, ref_qd * 0.1
