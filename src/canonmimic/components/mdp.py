"""PartyMimic's MDP on a batch of many bodies: every row reads its own body (motion.frame_body[f]).

Reward, critic features and the self-imitation error are PartyMimic's (canonmimic/trainer/mdp.py) with the body-aware forward
kinematics (components.fk) and the body's default pose, soft joint limits, action scale and contact height.

What the policy reads and what ends an episode refer to the PELVIS, not to the maker's floating root or default pose:

  pelvis frame   tracked role 0 (the pelvis link), rotated by the constant C = R_role0(q = 0)^T so that its axes equal
                 the root's at the canonical zero pose; its origin is the midpoint of the two hip centres. On robots whose
                 floating root is the trunk (elf3, t1) it follows from the root attitude and the waist joints, as a real
                 robot with the IMU in the trunk can compute it.
  observation    joint angle minus encoder bias (not minus the maker's default pose); joint velocity; angular velocity,
                 gravity direction and rotation to the reference in the pelvis frame; the last action as the previous
                 PD target in canonical radians (q0 + alpha * a_prev); wrists / ankles relative to the pelvis origin in
                 the pelvis heading frame and the rotation errors log(R_robot R_ref^T) of wrists, ankles and head in that
                 frame; the body index as the last column (the actor reads it, the noise leaves it).
  goal           the future-reference block (components.library) describes the reference pelvis frame.
  termination    pelvis height and pelvis tilt against the reference pelvis (thresholds term_height / term_tilt), for
                 the episode end and the world model's soft termination.

The reward and the critic still use the floating root as PartyMimic does."""

import torch

from canonmimic.trainer.mdp import MDP, invariant_features
from canonmimic.trainer.motion import CONTROL_DT
from canonmimic.interface.rotations import mat_to_6d, mm3, mv3, rot_angle_sq, yaw_mat

from canonmimic.components.fk import pelvis_frames
from canonmimic.interface.pelvis import observation_parts, pelvis_pose

WRISTS = [10, 13]  # tracked roles of the left / right wrist (the feet are set by the trainer: mdp.feet)


class TrackingMDP(MDP):
    def __init__(self, kin, motion, default_q, xi_dim, sensing, cfg, *, catalog, action_rate_radians=False):
        c = self.catalog = catalog
        self.action_rate_radians = bool(action_rate_radians)
        kin.q_lo, kin.q_hi = c.lo[0], c.hi[0]  # read by MDP.__init__ only; per-body limits below
        norm_dim = xi_dim - 1 + c.morph.shape[-1]
        super().__init__(kin, motion, default_q, norm_dim, sensing, cfg)
        mid, half = (c.lo + c.hi) / 2, (c.hi - c.lo) / 2
        self.lo_b, self.hi_b = mid - half * cfg.soft_limit_factor, mid + half * cfg.soft_limit_factor
        self.wrists = WRISTS
        self.obs_dim += 1  # the body index (last column)
        if self.obs_err != "kp" or self.motion.kp is None or list(self.motion.kp)[0] != 0:
            raise ValueError(f"needs --obs_err kp with tracked role 0 first in the key points (kp {self.motion.kp})")
        self.motion.kp = list(self.motion.kp)
        self.pelvis_C, self.pelvis_d = pelvis_frames(self.motion, c.q0.shape[-1])

    def _body(self, f):
        return self.motion.frame_body[f]

    # ---------------- pelvis frames
    def robot_pelvis(self, body, p, R, v, w, q, qd, roles, need_vel=True):
        """Tracked roles (roles[0] == 0) of the robot: positions, rotations, role-0 angular velocity (None without
        need_vel), R_pel, pelvis origin."""
        P, Rs, _, Ws = self.kin.bind(body).forward(p, R, v, w, q, qd, roles, need_vel=need_vel)
        Pp, Rp = pelvis_pose(P[..., 0, :], Rs[..., 0, :, :], self.pelvis_C[body], self.pelvis_d[body])
        return P, Rs, None if Ws is None else Ws[..., 0, :], Rp, Pp

    def ref_pelvis(self, body, f, roles):
        m = self.motion
        P, Rs, _, _ = self.kin.bind(body).forward(m.root_p[f], m.root_R[f], None, None, m.q[f], None, roles,
                                                  need_vel=False)
        Pp, Rp = pelvis_pose(P[..., 0, :], Rs[..., 0, :, :], self.pelvis_C[body], self.pelvis_d[body])
        return P, Rs, Rp, Pp

    # ---------------- observation
    def obs(self, S, a_prev, xi, f):
        p, R, v, w, q, qd = S
        c, body = self.catalog, self._body(f)
        dq0 = xi[..., 1: 1 + q.shape[-1]]
        qm = q - dq0
        roles = self.motion.kp  # pelvis, head, wrists, ankles (tracked roles)
        zero = torch.zeros_like(p)
        P, Rs, w_pel, Rp, Pp = self.robot_pelvis(body, zero, R, zero, w, qm, qd, roles)
        mP, mRs, mRp, mPp = self.ref_pelvis(body, f, roles)
        target = torch.where(c.mask[body], c.q0[body] + c.alpha[body] * a_prev, torch.zeros_like(a_prev))
        o = observation_parts(qm, qd, w_pel, target, Pp, Rp, P[..., 1:, :], Rs[..., 1:, :, :],
                              mPp, mRp, mP[..., 1:, :], mRs[..., 1:, :, :])
        return torch.cat(o + (body.unsqueeze(-1).to(q.dtype),), -1)

    def kp_err(self, R, q, f):
        raise NotImplementedError("the key-point block is part of TrackingMDP.obs (pelvis frame)")

    def add_noise(self, o):
        return torch.cat((super().add_noise(o[..., :-1]), o[..., -1:]), -1)

    # ---------------- reward (PartyMimic's, per body)
    def reward(self, S, f, a, a_prev, terms=False, w_contact=0.0):
        c, m = self.cfg, self.motion
        p, R, v, w, q, qd = S
        body = self._body(f)
        bp, bR, bv, bw = self.kin.bind(body).forward(p, R, v, w, q, qd)
        rp, rR = m.root_p[f], m.root_R[f]
        dR = yaw_mat(mm3(R, rR.transpose(-1, -2)))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        mbp, mbR, mbv, mbw = m.bodies(f)
        ref_bp = anchor.unsqueeze(-2) + mv3(dR.unsqueeze(-3), mbp - rp.unsqueeze(-2))
        ref_bR = mm3(dR.unsqueeze(-3), mbR)
        e_pos = ((ref_bp - bp) ** 2).sum(-1).mean(-1)
        e_ori = rot_angle_sq(ref_bR, bR).mean(-1)
        e_lv = ((mbv - bv) ** 2).sum(-1).mean(-1)
        e_av = ((mbw - bw) ** 2).sum(-1).mean(-1)
        e_rp = ((rp - p) ** 2).sum(-1)
        e_ro = rot_angle_sq(rR, R)
        r_track = (torch.exp(-e_pos / c.body_pos_std**2) + torch.exp(-e_ori / c.body_ori_std**2)
                   + torch.exp(-e_lv / c.body_linvel_std**2) + torch.exp(-e_av / c.body_angvel_std**2)
                   + 0.5 * torch.exp(-e_rp / c.root_pos_std**2) + 0.5 * torch.exp(-e_ro / c.root_ori_std**2))
        if c.w_wrist > 0:
            e_wr = ((ref_bp - bp)[..., self.wrists, :] ** 2).sum(-1).mean(-1)
            r_track = r_track + c.w_wrist * torch.exp(-e_wr / c.wrist_std**2)
        if self.action_rate_radians:  # change of the joint targets in radians over ~0.45 rad, the body's joints only
            r_rate = (((a - a_prev) * (self.catalog.alpha[body] / 0.45)) ** 2 * self.catalog.maskf[body]).sum(-1)
        else:
            r_rate = ((a - a_prev) ** 2).sum(-1)
        lo, hi = self.lo_b[body], self.hi_b[body]
        r_lim = ((torch.relu(q - hi) + torch.relu(lo - q)) * self.catalog.maskf[body]).sum(-1)
        r = (r_track + c.w_action_rate * r_rate + c.w_joint_limit * r_lim) * CONTROL_DT
        if w_contact > 0:
            fz = bp[..., self.feet, 2]
            c_sim = torch.sigmoid((self.catalog.contact_z[body].unsqueeze(-1) - fz) / 0.005)
            c_ref = m.ref_contact[f]
            slip = (bv[..., self.feet, :2] ** 2).sum(-1)
            r_contact = (1 - (c_sim - c_ref) ** 2) + c_ref * torch.exp(-slip / 0.3**2)
            r = r + w_contact * r_contact.mean(-1) * CONTROL_DT
        if terms:
            return r, {"track": r_track * CONTROL_DT, "e_body_pos": e_pos, "e_body_ori": e_ori, "e_root_pos": e_rp,
                       "action_rate": r_rate, "joint_limit": r_lim}
        return r

    # ---------------- critic (PartyMimic's, per body)
    def critic_features(self, S, f, xi):
        m = self.motion
        p, R, v, w, q, qd = S
        Ht = yaw_mat(R).transpose(-1, -2)
        rp, rR = m.root_p[f], m.root_R[f]
        bp = self.kin.bind(self._body(f)).forward(p, R, v, w, q, qd, need_vel=False)[0]
        dR = yaw_mat(mm3(R, rR.transpose(-1, -2)))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        ref_bp = anchor.unsqueeze(-2) + mv3(dR.unsqueeze(-3), m.body_p[f] - rp.unsqueeze(-2))
        e_body = mv3(Ht.unsqueeze(-3), ref_bp - bp).flatten(-2)
        e_root = mv3(Ht, rp - p)
        rel = mat_to_6d(mm3(R.transpose(-1, -2), rR))
        return torch.cat((invariant_features(S), m.q[f] - q, e_body, e_root, rel, xi), -1)

    # ---------------- termination (pelvis)
    def term_errors(self, S, f):
        p, R, v, w, q, qd = S
        body = self._body(f)
        _, _, _, Rp, Pp = self.robot_pelvis(body, p, R, None, None, q, None, [0], need_vel=False)
        _, _, mRp, mPp = self.ref_pelvis(body, f, [0])
        return (mPp[..., 2] - Pp[..., 2]).abs(), (mRp[..., 2, 2] - Rp[..., 2, 2]).abs()

    def termination(self, S, f):
        e_z, e_tilt = self.term_errors(S, f)
        return (e_z > self.cfg.term_height) | (e_tilt > self.cfg.term_tilt)

    def soft_termination(self, S, f, tz: float = 0.02, tt: float = 0.04):
        e_z, e_tilt = self.term_errors(S, f)
        alive = ((1 - torch.sigmoid((e_z - self.cfg.term_height) / tz))
                 * (1 - torch.sigmoid((e_tilt - self.cfg.term_tilt) / tt)))
        return 1 - alive

    # ---------------- self-imitation error: each row's own action scale, mean over the body's mapped slots
    def sil_err(self, a, a_rec, f):
        body = self._body(f)
        w = self.catalog.maskf[body]
        return (((a - a_rec) * self.catalog.alpha[body]) ** 2 * w).sum(-1) / w.sum(-1)
