"""Online motion library on PartyMimic's MotionLib interface: every body holds K slots of exactly L frames.

Each slot is one PartyMimic clip (its own clip_start / clip_end / 1-s bins), so PartyMimic's goal clamping, start rule
(f + H <= clip_end), episode time-out at the clip's last frame and replay reads work unchanged. Frames, clips and bins
are body-major: body b owns frames [b K L, (b + 1) K L) and bins [b K n, (b + 1) K n), n = ceil(L / 50).

Reference fields are derived by PartyMimic's own MotionLib from the retargeter's root pose and joint positions (50 Hz,
so no resampling), translated to the canonical slots: velocities by its central differences, tracked bodies by the
body's forward kinematics, the reference contact by its per-clip quantile rule (each window is a clip).

Each body refreshes on the collection clock: every `period` steps the next `per_refresh` slots of the body are retired
(sampling weight 0) while at most ceil(0.3 K) are retired; a slot retired at least `wait` = replay steps + max(50, L)
steps ago is overwritten from the body's next retargeted batch (<pipe of the body>/B/batch_*.npz), its sampler
statistics reset (bin_G 0, bin_fail 0, bin_w_avg 1 / bins of the body), the body's diversity floor recomputed when 1000
steps have passed since the last recompute, then the slot is live again.

The goal's future-reference block describes the reference PELVIS frame (interface.pelvis), not the maker's root.

Pooled reset statistics (pool=True): PartyMimic's reset sampler keeps bin_G (EMA 0.8 of the start bin's bootstrapped
return) and bin_fail (EMA 0.9 of the fall indicator) per library bin, i.e. per (body, slot, 1-s bin of the slot's
window), and a refresh resets them to 0, so a bin is not a motion. Pooled, they are kept per motion key instead: a
window's label is "<clip>@<start frame>" and bin k of it has the key (clip, second (start + 50 k + 25) // 50), or
(clip, -1) for a clip listed in clip_level (pooled over the whole clip). Each collection step the observations of every
body are summed per key, the EMA runs once per key and every bin reads its key back (components.sim.MixedSim); an
overwritten slot's bins take their keys' current values, so the statistic follows the motion to every body and later
window that holds it. bin_w_avg, the floor, the live mask and the draw are unchanged.

sampling (the recipe's "sampling" group; by_difficulty false and the shares 0 = the computation above, the paper's):
  by_difficulty      the windows follow how hard their motions are:
                     - each refresh first overwrites the ready retired slots of every due body, recomputes the floors
                       that are due once for all of them, then retires the next slots (instead of body by body);
                     - retired bins carry no weight: the diversity floor clusters a body's live bins only (fewer live
                       bins than clusters: uniform over them; all bodies due in one batched k-means), an overwritten
                       slot takes its body's mean live floor until the next recompute, and the reset distribution is
                       normalized over live bins (non-finite statistics count as absent);
                     - the slot that retires next is one live for 3 x the FIFO residence first, else among slots live
                       for evict_min_age steps one that looks unsolvable (fail > 0.8, or mean return < 2 once the
                       body's median is >= 3.5), else the one with the highest mean return (mastered), else the oldest
                       (false: in turn);
                     - the trailing bins of a window that do not move at all (a short clip padded by its last frame)
                       never start an episode;
                     - a motion key never observed takes its body's mean live return instead of 0 (on an overwritten
                       slot, and as the prior of its first update); non-finite returns are left out of the counts and
                       of the logged mean return;
                     - a fall is charged to the bin of the frame after the episode's last (within its window);
                     - a key's return EMA weighs a step's c new episodes max(0.2, c / all of the key's episodes), so it
                       starts as a running mean;
                     - a resumed run reloads the pooled key tables saved in last.pt (instead of rebuilding them from the
                       per-bin tables)
  evict_min_age      see by_difficulty
  clip_scores_every  every this many collection steps (0: never) the pooled statistics are written per clip to the
                     file `clip_scores` (written off the training thread), for the retargeting's feedback
  freeze_share       share of the windows written (first library and refreshes) whose reference stops after a
                     movement and holds for at least FREEZE_FRAMES, so that the policy learns to stand still when a
                     motion ends and the reference stays put for long (short clips padded with their last frame already
                     hold it, for up to the padding's length). A window may hold from a frame where the reference is
                     nearly still with both feet down (joint speeds below STILL_JOINT, pelvis speed below STILL_ROOT
                     and turn rate below STILL_TURN, the reference contact of every foot, which is relative to the
                     window's own floor, so a still kneeling pose can pass), that has movement in the second before it
                     (a joint at MOVING_JOINT or the pelvis at MOVING_ROOT), that is not in a tail already repeating
                     one frame, and that has at least FREEZE_FRAMES frames after it; the frame is drawn uniformly among
                     them. A window with such a frame holds with probability min(1, share / the fraction of the windows
                     seen so far that had one), so the share holds also when refreshes bring one window at a time.
                     Every frame after the held one repeats its root pose and joints and is derived like any window
                     (speeds below 1e-5, rounding of the derivation; the held frame's velocity is half its backward
                     difference); the reference contact of the held frame continues. A frozen window pools its
                     statistics under "<clip>#freeze<held frame in clip time>", apart from the moving motion's keys
                     (the retargeting's feedback does not know that name). Needs by_difficulty, so that the held bins
                     never start an episode. The draws follow the trainer's seed and start again on a resume. 0: never
"""
import json
import math
import os
import threading
from pathlib import Path

import numpy as np
import torch
from canonmimic.trainer.motion import BIN_FRAMES, CONTROL_DT, LAZY_FK_FRAMES, MotionLib, _LazyBodies
from canonmimic.interface.rotations import yaw_mat

from canonmimic.components.fk import pelvis_frames
from canonmimic.interface.pelvis import goal_parts, pelvis_motion

BIN = BIN_FRAMES
SOURCE_FIELDS = ("root_pos_w", "root_quat_w", "joint_pos")
TABLE_FIELDS = ("root_p", "root_R", "root_v", "root_w", "q", "qd", "root_v_local", "root_w_local", "ref_contact")
FLOOR_EVERY = 1000
FREEZE_FRAMES = 100  # frames a frozen window holds at least (2 s)
STATIC_SPEED = 1e-4  # joint (rad/s) and root (m/s, rad/s) speed below which a frame is padding
STILL_JOINT, STILL_ROOT, STILL_TURN = 0.5, 0.1, 0.3  # rad/s, m/s, rad/s: a frame a window may freeze at (freeze_share)
MOVING_JOINT, MOVING_ROOT = 1.0, 0.3  # rad/s, m/s: movement in the second before it
FREEZE_TAG = "#freeze"  # a frozen window's label is "<clip>#freeze@<start frame>"


def freeze_frames(still, min_frames: int, share: float, rng, fraction=None):
    """(frame each window holds from, -1 for none; windows that had a frame to freeze at). still: (windows, L) bool,
    the frames a window may hold from; a window holds from one of those with at least min_frames frames after it,
    drawn uniformly, with probability min(1, share / fraction), fraction = that of the windows that have one (by
    default those of this call)."""
    still = np.array(still, dtype=bool)
    W, L = still.shape
    still[:, max(0, L - min_frames):] = False
    has = still.any(1)
    out = np.full(W, -1, dtype=np.int64)
    if share <= 0 or not has.any():
        return out, int(has.sum())
    frac = has.sum() / W if fraction is None else float(fraction)
    pick = has & (rng.random(W) < min(1.0, share / max(frac, 1e-9)))
    for i in np.flatnonzero(pick):
        out[i] = rng.choice(np.flatnonzero(still[i]))
    return out, int(has.sum())


class _BodyView(MotionLib):
    """One body's frames as a MotionLib whose bin features (hence clusters) cover its live bins only."""

    def bin_features(self):
        return super().bin_features()[self.live]


FIXED = {"by_difficulty": False, "evict_min_age": 1000, "clip_scores_every": 0, "freeze_share": 0.0}  # sampling=None


class Library(MotionLib):
    def __init__(self, names, translators, slots, length, replay_steps, device, kin, *, pipes=None, feet=(3, 6),
                 div_k=24, div_tau=0.0, lazy=None, pool=False, clip_level=(), key_capacity=1 << 21, sampling=None,
                 clip_scores=None, freeze_seed=0):
        """pipes: {body name: folder of its retargeted batches} (online refresh); None for a fixed library.
        pool / clip_level / key_capacity: pooled reset statistics; sampling: the switches of the module docstring;
        clip_scores: the file sampling.clip_scores_every writes; freeze_seed: the trainer's seed, for freeze_share."""
        if not names or len(set(names)) != len(names) or slots < 2 or length < 2 or replay_steps < 1:
            raise ValueError("invalid online library dimensions or duplicate body name")
        self.body_names = tuple(names)
        self.n_bodies = len(names)
        self.translators = translators
        self.K, self.L, self.replay_steps = slots, length, replay_steps
        self.wait = replay_steps + max(50, length)
        self.device, self.kin, self.feet = device, kin, list(feet)
        self.div_k, self.div_tau = div_k, div_tau
        self.names = [f"{name}/{i}" for name in names for i in range(slots)]
        self.num_frames = self.n_bodies * slots * length
        dev = device
        self.clip_len = torch.full((self.n_bodies * slots,), length, device=dev)
        self.clip_start = torch.arange(0, self.num_frames, length, device=dev)
        self.clip_end = self.clip_start + length - 1
        self.clip_id = torch.arange(self.num_frames, device=dev) // length
        self.frame_body = self.clip_id // slots
        self.bins_per_slot = math.ceil(length / BIN_FRAMES)
        self.bins_per_body = slots * self.bins_per_slot
        self.num_bins = self.n_bodies * self.bins_per_body
        nb = torch.arange(self.num_bins, device=dev)
        self.bin_clip = nb // self.bins_per_slot
        self.bin_start = self.clip_start[self.bin_clip] + (nb % self.bins_per_slot) * BIN_FRAMES
        fr = torch.arange(self.num_frames, device=dev)
        self.frame_bin = torch.searchsorted(self.bin_start, fr, right=True) - 1
        self.bin_body = self.bin_clip // slots
        for key, shape in (("root_p", (3,)), ("root_R", (3, 3)), ("root_v", (3,)), ("root_w", (3,)), ("q", (29,)),
                           ("qd", (29,)), ("root_v_local", (3,)), ("root_w_local", (3,)),
                           ("ref_contact", (len(self.feet),))):
            setattr(self, key, torch.zeros((self.num_frames, *shape), device=dev))
        self.root_gz = self.root_R[:, 2, 2]  # a view: follows every write
        lazy_env = None if lazy is None else ("1" if lazy else "0")
        lazy_env = os.environ.get("PM_LAZY_FK", lazy_env)
        self.lazy_fk = self.num_frames > LAZY_FK_FRAMES if lazy_env is None else lazy_env == "1"
        if self.lazy_fk:
            self.body_p, self.body_R, self.body_v, self.body_w = (_LazyBodies(self, k) for k in range(4))
        else:
            nt = 14  # tracked roles
            self.body_p, self.body_v, self.body_w = (torch.zeros(self.num_frames, nt, 3, device=dev) for _ in range(3))
            self.body_R = torch.zeros(self.num_frames, nt, 3, 3, device=dev)
        # reset-sampler tables (one PartyMimic sampler per body; the simulators read views of these)
        self.bin_G = torch.zeros(self.num_bins, device=dev)
        self.bin_fail = torch.zeros(self.num_bins, device=dev)
        self.bin_w_avg = torch.full((self.num_bins,), 1.0 / self.bins_per_body, device=dev)
        self.floor = torch.full((self.num_bins,), 1.0 / self.bins_per_body, device=dev)
        self.live = torch.ones(self.num_bins, dtype=torch.bool, device=dev)
        self.sampling = dict(FIXED if sampling is None else sampling)
        hard = bool(self.sampling["by_difficulty"])
        self._defer_floor = None  # during a refresh of sampling.by_difficulty: the bodies whose floor is due
        self.pad = torch.zeros(self.num_bins, dtype=torch.bool, device=dev) if hard else None  # static-padded bins
        # refresh state per body: {(body,): dict(retired=[(slot, clock)], next=0, div_at=0, born={slot: clock})}
        self.groups, self.clock = {}, 0
        self.stats = {"retired": 0, "overwritten": 0, "starved": 0}
        if hard:
            self.stats.update(evict_overdue=0, evict_unsolvable=0)
        self.labels = [[None] * slots for _ in names]
        if float(self.sampling["freeze_share"]) > 0:
            if FREEZE_FRAMES >= length:
                raise ValueError(f"sampling.freeze_share: windows of {length} frames cannot hold {FREEZE_FRAMES}")
            self.freeze_rng = np.random.default_rng([int(freeze_seed), 1])  # the run's seed, a stream of its own
            self.slot_frozen = np.zeros((self.n_bodies, slots), dtype=bool)
            self.stats.update(frozen=0, freeze_candidates=0, freeze_seen=0)
        self.pipes = None if pipes is None else {(b,): pipes[n] for b, n in enumerate(self.body_names)}
        self.pooled = bool(pool)
        if self.pooled:
            self.clip_level = set(map(str, clip_level))
            self.key_capacity = int(key_capacity)
            self.key_ids: dict[tuple, int] = {}
            self.bin_key = torch.full((self.num_bins,), -1, dtype=torch.long, device=dev)
            self.KG = torch.zeros(self.key_capacity, device=dev, dtype=self.bin_G.dtype)
            self.KF = torch.zeros(self.key_capacity, device=dev, dtype=self.bin_fail.dtype)
            self.keys_built = False
            self.key_stats = {"keys": 0, "carried": 0, "fresh": 0}
            s = self.sampling
            self.scores_out = clip_scores if int(s["clip_scores_every"]) > 0 else None
            if int(s["clip_scores_every"]) > 0 and not clip_scores:
                raise ValueError("sampling.clip_scores_every needs the clip_scores file")
            # per-key counters: episodes, clock of the last update, observed at all (by_difficulty, scores)
            self.track_keys = bool(hard or self.scores_out)
            if self.track_keys:
                self.Kseen = torch.zeros(self.key_capacity, dtype=torch.bool, device=dev)
                self.Kcount = torch.zeros(self.key_capacity, dtype=torch.int32, device=dev)
                self.Kclock = torch.zeros(self.key_capacity, dtype=torch.int32, device=dev)
                self.clock_t = torch.zeros((), dtype=torch.int32, device=dev)  # read inside the captured graph
                self.bin_seen = torch.zeros(self.num_bins, dtype=torch.bool, device=dev)
                self.bin_overwritten = torch.zeros(self.num_bins, dtype=torch.bool, device=dev)
            self.key_clip: list[int] = []  # key id -> clip index
            self.clip_index: dict[str, int] = {}
            self.scores_thread = None

    # ------------------------------------------------------------------ PartyMimic interface
    def kin_of(self, b):
        return self.kin.bind(b) if hasattr(self.kin, "bind") else self.kin

    def bodies(self, f):
        if self.lazy_fk:
            fk = self.kin.bind(self.frame_body[f]) if hasattr(self.kin, "bind") else self.kin
            return fk.forward(self.root_p[f], self.root_R[f], self.root_v[f], self.root_w[f], self.q[f], self.qd[f])
        return self.body_p[f], self.body_R[f], self.body_v[f], self.body_w[f]

    def set_interface(self, interface, tracked, obs_err="none"):
        super().set_interface(interface, tracked, obs_err)
        if not self.lazy_fk and self.kp is not None:
            self.kp_p, self.kp_R = self.body_p[:, self.kp], self.body_R[:, self.kp]  # rewritten with each slot

    def set_ref_contact(self, feet, **kw):
        if list(feet) != self.feet or kw:
            raise ValueError(f"foot roles {feet} differ from the library's {self.feet}")

    def body_of_frames(self, f):
        return self.frame_body[f]

    # ------------------------------------------------------------------ goal: future reference of the pelvis frame
    def goal(self, f, K):
        """PartyMimic's goal (displacement, attitude, linear and angular velocity of the reference, then the future
        joint positions and 0.1 x velocities), with the first four describing the reference pelvis frame."""
        if self.interface == "sparse5":
            raise ValueError("the pelvis-frame goal needs the joint interface")
        J = self.q.shape[-1]
        fut = self.future_frames(f, K)
        fr = torch.cat((f.unsqueeze(-1), fut), -1)  # (B, 1 + K)
        body = self.frame_body[fr]
        C, d = pelvis_frames(self, J)
        P, Rs, V, W = self.kin.bind(body).forward(self.root_p[fr], self.root_R[fr], self.root_v[fr], self.root_w[fr],
                                                  self.q[fr], self.qd[fr], [0])
        Pp, Rp, Vp, Wp = pelvis_motion(P[..., 0, :], Rs[..., 0, :, :], V[..., 0, :], W[..., 0, :], C[body], d[body])
        Ht = yaw_mat(Rp[:, 0]).transpose(-1, -2).unsqueeze(1)
        feats = goal_parts(Pp[:, :1], Ht, Pp[:, 1:], Rp[:, 1:], Vp[:, 1:], Wp[:, 1:], self.q[fut], self.qd[fut])
        return torch.cat(feats, -1).reshape(f.shape[0], -1)

    horizon_goals = False
    """True: the trainer takes the goals of an imagined horizon from goal_horizon (canonmimic.components.recipe sets
    it)."""

    def goal_horizon(self, f, H, K):
        """goal(f + t, K) for t = 0 .. H - 1 as (H, B, goal), with the pelvis frames of the H + K distinct frames
        computed once instead of H (1 + K) times. Equal to stacking goal(f + t, K) up to rounding (the batch shapes of
        the kinematics differ) when the frames f .. f + H - 1 lie in one clip, which the trainer's imagined starts
        guarantee (f + horizon <= the clip's last frame)."""
        if self.interface == "sparse5":
            raise ValueError("the pelvis-frame goal needs the joint interface")
        J = self.q.shape[-1]
        end = self.clip_end[self.clip_id[f]]
        fr = torch.minimum(f.unsqueeze(-1) + torch.arange(H + K, device=f.device), end.unsqueeze(-1))  # (B, H + K)
        body = self.frame_body[fr]
        C, d = pelvis_frames(self, J)
        P, Rs, V, W = self.kin.bind(body).forward(self.root_p[fr], self.root_R[fr], self.root_v[fr], self.root_w[fr],
                                                  self.q[fr], self.qd[fr], [0])
        Pp, Rp, Vp, Wp = pelvis_motion(P[..., 0, :], Rs[..., 0, :, :], V[..., 0, :], W[..., 0, :], C[body], d[body])
        Ht = yaw_mat(Rp[:, :H]).transpose(-1, -2).unsqueeze(2)  # (B, H, 1, 3, 3): the frame of each anchor t

        def ahead(x):  # (B, H + K, ...) -> (B, H, K, ...): frames t + 1 .. t + K of each anchor t
            return x[:, 1:].unfold(1, K, 1).movedim(-1, 2)

        fut = ahead(fr)
        feats = goal_parts(Pp[:, :H].unsqueeze(2), Ht, ahead(Pp), ahead(Rp), ahead(Vp), ahead(Wp), self.q[fut],
                           self.qd[fut])
        feats = torch.cat(feats, -1)
        return feats.reshape(f.shape[0], H, -1).transpose(0, 1).contiguous()

    # ------------------------------------------------------------------ writing windows
    def derive(self, b, arrays, count):
        """count windows of body b (arrays in the robot's own joints, [count, L, .]) through PartyMimic's MotionLib."""
        tr = self.translators[b]
        values = []
        for key, width in (("root_pos_w", 3), ("root_quat_w", 4), ("joint_pos", tr.num_robot_joints)):
            x = torch.as_tensor(np.array(arrays[key], dtype=np.float32, copy=True))
            if x.shape != (count, self.L, width) or not bool(x.isfinite().all()):
                raise ValueError(f"{self.body_names[b]}/{key}: shape {tuple(x.shape)}, expected {(count, self.L, width)}")
            values.append(x)
        pos, quat, joints = values
        q = tr.q_to_canonical(joints.to(self.device)).cpu()

        def load(i):
            i = int(i)
            return pos[i].numpy(), quat[i].numpy(), q[i].numpy(), 1 / CONTROL_DT

        import os
        old = os.environ.get("PM_LAZY_FK")
        os.environ["PM_LAZY_FK"] = "0"  # body tables of the few new windows (contact rule, eager tables)
        try:
            clips = MotionLib([str(i) for i in range(count)], self.kin_of(b), self.device, load)
        finally:
            if old is None:
                os.environ.pop("PM_LAZY_FK")
            else:
                os.environ["PM_LAZY_FK"] = old
        if clips.clip_len.tolist() != [self.L] * count:
            raise ValueError("retarget rate or window length differs from the library's (50 Hz, L frames)")
        clips.set_ref_contact(self.feet)
        return clips

    def still_frames(self, clips, count):
        """(count, L) bool: frames of derived windows a window may hold from (freeze_share in the module docstring)."""
        L = self.L
        js, rs = clips.qd.abs().amax(-1), clips.root_v.norm(dim=-1)
        still = ((js < STILL_JOINT) & (rs < STILL_ROOT) & (clips.root_w.norm(dim=-1) < STILL_TURN)
                 & clips.ref_contact.bool().all(-1)).view(count, L)
        moving = ((js >= MOVING_JOINT) | (rs >= MOVING_ROOT)).view(count, L).int()
        before = torch.cat([moving.new_zeros(count, 1), moving.cumsum(1)], 1)  # moving frames before each frame
        i = torch.arange(L, device=moving.device)
        recent = (before[:, i] - before[:, (i - BIN).clamp(min=0)]) > 0  # movement in the BIN frames before
        q, p = clips.q.view(count, L, -1), clips.root_p.view(count, L, -1)
        same = ((q == q[:, -1:]).all(-1) & (p == p[:, -1:]).all(-1)).int()
        tail = same.flip(1).cumprod(1).flip(1).bool()  # from here on one repeated frame: holding changes nothing
        return (still & recent & ~tail).cpu().numpy()

    def freeze(self, b, arrays, clips, labels):
        """sampling.freeze_share: (clips, labels) of body b's derived windows with some of them frozen (module
        docstring); arrays are derive()'s inputs. Unchanged, and no draw made, when the share is 0."""
        labels = [str(x) for x in labels]
        share = float(self.sampling["freeze_share"])
        if share <= 0:
            return clips, labels
        count, L, m = len(labels), self.L, FREEZE_FRAMES
        still = self.still_frames(clips, count)
        self.stats["freeze_seen"] += count
        self.stats["freeze_candidates"] += int(still[:, : max(0, L - m)].any(1).sum())
        fraction = self.stats["freeze_candidates"] / self.stats["freeze_seen"]  # of every window seen so far
        at, _ = freeze_frames(still, m, share, self.freeze_rng, fraction=fraction)
        idx = np.flatnonzero(at >= 0)
        if not len(idx):
            return clips, labels
        part = {}
        for key in SOURCE_FIELDS:
            x = np.array(np.asarray(arrays[key])[idx], dtype=np.float32, copy=True)
            for j, f in enumerate(at[idx]):
                x[j, f + 1:] = x[j, f]
            part[key] = x
        held = self.derive(b, part, len(idx))
        rows = torch.as_tensor(idx, device=self.device)
        for name in TABLE_FIELDS + ("body_p", "body_R", "body_v", "body_w"):
            if name != "ref_contact":
                t = getattr(clips, name)
                t.view(count, L, *t.shape[1:])[rows] = getattr(held, name).view(len(idx), L, *t.shape[1:]).to(t)
        contact = clips.ref_contact.view(count, L, -1)
        for j, f in zip(idx.tolist(), at[idx].tolist()):
            contact[j, f + 1:] = contact[j, f]
            clip, sep, start = labels[j].rpartition("@")
            ok = sep and start.lstrip("-").isdigit()
            labels[j] = f"{clip}{FREEZE_TAG}{int(start) + f}@{start}" if ok else f"{labels[j]}{FREEZE_TAG}{f}"
        self.stats["frozen"] += len(idx)
        return clips, labels

    def write(self, b, slots, clips, labels):
        slots = list(slots)
        rows = ((b * self.K + torch.as_tensor(slots, device=self.device))[:, None] * self.L
                + torch.arange(self.L, device=self.device)).flatten()
        for name in TABLE_FIELDS:
            getattr(self, name)[rows] = getattr(clips, name).to(self.device)
        if not self.lazy_fk:
            for name in ("body_p", "body_R", "body_v", "body_w"):
                getattr(self, name)[rows] = getattr(clips, name)
            if self.kp is not None:
                self.kp_p[rows], self.kp_R[rows] = clips.body_p[:, self.kp], clips.body_R[:, self.kp]
        if self.pad is not None:
            bins, pad = self.slot_bins([b], slots), self.static_tail(clips).flatten()
            self.pad[bins] = pad
            self.live[bins[pad]] = False
        for slot, label in zip(slots, labels, strict=True):
            if hasattr(self, "slot_frozen"):
                self.slot_frozen[b, slot] = FREEZE_TAG in str(label)
            self.labels[b][slot] = str(label)
            self.names[b * self.K + slot] = str(label)
        if self.pooled:
            ids = [i for lab in labels for i in self.motion_keys(lab)]
            self.bin_key[self.slot_bins([b], slots)] = torch.tensor(ids, dtype=torch.long, device=self.device)
            self.key_stats["keys"] = len(self.key_ids)

    def static_tail(self, clips):
        """(windows, bins per slot) mask of each window's trailing bins that do not move at all; never bin 0."""
        speed = torch.maximum(torch.maximum(clips.qd.abs().amax(-1), clips.root_v.abs().amax(-1)),
                              clips.root_w.abs().amax(-1)).to(self.device).view(-1, self.L)
        k = (torch.arange(self.L, device=self.device) // BIN_FRAMES).expand_as(speed)
        peak = speed.new_zeros(len(speed), self.bins_per_slot).scatter_reduce(1, k, speed, "amax")
        tail = (peak < STATIC_SPEED).flip(1).cumprod(1).flip(1).bool()
        tail[:, 0] = False
        return tail

    # ------------------------------------------------------------------ pooled reset statistics
    def motion_keys(self, label: str) -> list[int]:
        """Key id of every bin of a window labelled "<clip>@<start frame>"."""
        clip, sep, start = str(label).rpartition("@")
        if not sep or not clip or not start.lstrip("-").isdigit():
            raise ValueError(f"window label {label!r} is not '<clip>@<start frame>'")
        start = int(start)
        if clip.split(FREEZE_TAG)[0] in self.clip_level:  # a frozen window of such a clip: over the whole window
            seconds = [-1] * self.bins_per_slot
        else:
            seconds = [(start + BIN * k + BIN // 2) // BIN for k in range(self.bins_per_slot)]
        out = []
        for sec in seconds:
            k = (-1, clip, sec)
            i = self.key_ids.get(k)
            if i is None:
                i = len(self.key_ids)
                if i >= self.key_capacity:
                    raise RuntimeError(f"more than key_capacity={self.key_capacity} motion keys")
                self.key_ids[k] = i
                self.key_clip.append(self.clip_index.setdefault(clip, len(self.clip_index)))
            out.append(i)
        return out

    @torch.no_grad()
    def rebuild_keys(self):
        """Key tables from the per-bin tables (at the start, and after a resume loaded bin_G / bin_fail): the maximum
        over the bins of a key; keys not in the library start at 0."""
        if bool((self.bin_key < 0).any()):
            raise RuntimeError("library bins without a motion key")
        for src, dst in ((self.bin_G, self.KG), (self.bin_fail, self.KF)):
            m = torch.full_like(dst, -float("inf")).scatter_reduce(0, self.bin_key, src, reduce="amax")
            dst.copy_(torch.where(torch.isfinite(m), m, torch.zeros_like(m)))
            src.copy_(dst[self.bin_key])
        if self.track_keys:
            self.Kseen.copy_(torch.isfinite(self.KG) & (self.KG != 0))
            self.bin_overwritten.zero_()
            self.bin_seen.copy_(self.Kseen[self.bin_key])
        self.keys_built = True

    @torch.no_grad()
    def live_prior(self, vals=None, seen=None):
        """(bodies,) mean of each body's live, observed, finite bin returns; a body without any takes the mean over
        all bodies' such bins, else 0 (tensor work only: it runs inside the captured collection step)."""
        g = self.bin_G if vals is None else vals
        seen = self.bin_seen if seen is None else seen
        nb = self.bins_per_body
        vis = (self.live & seen & torch.isfinite(g)).view(self.n_bodies, nb)
        cnt = vis.float().sum(-1)
        tot = torch.where(vis, g.view(self.n_bodies, nb), 0.0).sum(-1)
        mean_all = torch.where(cnt.sum() > 0, tot.sum() / cnt.sum().clamp(min=1.0), 0.0)
        return torch.where(cnt > 0, tot / cnt.clamp(min=1.0), mean_all)

    def pool_state(self, iteration=None) -> dict:
        """The pooled key tables, for last.pt (sampling.pool_resume reloads them)."""
        n = len(self.key_ids)
        out = {"version": 1, "iteration": iteration, "key_ids": dict(self.key_ids),
               "KG": self.KG[:n].detach().cpu(), "KF": self.KF[:n].detach().cpu()}
        if self.track_keys:
            out.update(Kseen=self.Kseen[:n].detach().cpu(), Kcount=self.Kcount[:n].detach().cpu(),
                       Kclock=self.Kclock[:n].detach().cpu())
        return out

    @torch.no_grad()
    def load_pool_state(self, sd: dict):
        """Key tables of pool_state() mapped onto this run's key ids (keys not yet in the library are added); every bin
        reads its key back."""
        if bool((self.bin_key < 0).any()):
            raise RuntimeError("library bins without a motion key")
        keys = list(sd["key_ids"])
        src = torch.tensor([sd["key_ids"][k] for k in keys], dtype=torch.long)
        dst = []
        for k in keys:
            i = self.key_ids.get(k)
            if i is None:
                i = len(self.key_ids)
                if i >= self.key_capacity:
                    raise RuntimeError(f"more than key_capacity={self.key_capacity} motion keys")
                self.key_ids[k] = i
                self.key_clip.append(self.clip_index.setdefault(k[1], len(self.clip_index)))
            dst.append(i)
        dst = torch.tensor(dst, dtype=torch.long, device=self.device)
        tables = [(self.KG, sd["KG"]), (self.KF, sd["KF"])]
        if self.track_keys:
            seen = sd["Kseen"].bool() if "Kseen" in sd else sd["KG"] != 0
            tables += [(self.Kseen, seen), (self.Kcount, sd.get("Kcount", seen.to(torch.int32) * 5)),
                       (self.Kclock, sd.get("Kclock", torch.zeros(len(keys), dtype=torch.int32)))]
        for table, saved in tables:
            table[dst] = saved[src].to(table)
        if self.track_keys:
            self.bin_overwritten.zero_()
            self.bin_seen.copy_(self.Kseen[self.bin_key])
        self.bin_G.copy_(self.KG[self.bin_key])
        self.bin_fail.copy_(self.KF[self.bin_key])
        self.keys_built = True

    def export_clip_scores(self):
        """Snapshot the key tables, then aggregate and write them off the training thread (a slow disk skips one)."""
        if self.scores_thread is not None and self.scores_thread.is_alive():
            return
        n = len(self.key_ids)
        tables = [t[:n].to("cpu", copy=True).numpy() for t in (self.KG, self.KF, self.Kcount, self.Kclock)]
        self.scores_thread = threading.Thread(daemon=True, target=write_clip_scores, args=(
            self.scores_out, list(self.clip_index), self.key_clip[:n], *tables[:3], self.clock, tables[3]))
        self.scores_thread.start()

    def load_initial(self, root, joint_names, chunk=32):
        """Every body's K initial windows from <root>/<body>/{field}.npy (the robot's own joints)."""
        for b, name in enumerate(self.body_names):
            folder = Path(root) / name
            labels = json.loads((folder / "motion_names.json").read_text())
            if json.loads((folder / "joint_names.json").read_text()) != list(joint_names[b]):
                raise ValueError(f"{name}: joint order of the initial windows differs from the model's")
            ends = np.load(folder / "motion_ends.npy")
            if len(labels) < self.K or not np.array_equal(ends[: self.K], np.arange(1, self.K + 1) * self.L):
                raise ValueError(f"{name}: {len(labels)} windows / ends differ from K={self.K} windows of L={self.L}")
            arrays = {k: np.load(folder / f"{k}.npy", mmap_mode="r") for k in SOURCE_FIELDS}
            for s in range(0, self.K, chunk):
                e = min(s + chunk, self.K)
                part = {k: np.asarray(x[s * self.L: e * self.L]).reshape(e - s, self.L, -1) for k, x in arrays.items()}
                self.write(b, range(s, e), *self.freeze(b, part, self.derive(b, part, e - s), labels[s:e]))
        self.recompute_floor(range(self.n_bodies))

    # ------------------------------------------------------------------ diversity floor (PartyMimic env.py, per body)
    def body_view(self, b):
        live_only = self.sampling["by_difficulty"]
        view = (_BodyView if live_only else MotionLib).__new__(_BodyView if live_only else MotionLib)
        fs, n, lo = b * self.K * self.L, self.K * self.L, b * self.bins_per_body
        view.device, view.num_bins = self.device, self.bins_per_body
        for name in ("root_p", "root_v", "root_w", "qd"):
            setattr(view, name, getattr(self, name)[fs: fs + n])
        view.frame_bin = self.frame_bin[fs: fs + n] - lo
        if live_only:
            view.live = self.live[lo: lo + self.bins_per_body]
        return view

    def recompute_floor(self, bodies):
        if self.div_k <= 0:
            return
        if self.sampling["by_difficulty"]:  # clusters of the live bins; retired bins get no floor
            self._live_floor(list(bodies))
            return
        for b in bodies:
            lab = (self if self.n_bodies == 1 else self.body_view(b)).bin_clusters(self.div_k)
            n_c = torch.bincount(lab, minlength=self.div_k).float()
            mass = torch.where(n_c > 0, n_c.clamp(min=1) ** self.div_tau, torch.zeros_like(n_c))
            lo = b * self.bins_per_body
            self.floor[lo: lo + self.bins_per_body] = (mass / mass.sum())[lab] / n_c[lab]

    @torch.no_grad()
    def _bin_features_batch(self, b_t):
        """MotionLib.bin_features of the bodies b_t (M,), batched: (M, bins per body, 5)."""
        M, B, F = b_t.shape[0], self.bins_per_body, self.K * self.L
        dev = self.device
        fb = self.frame_bin[:F]  # every body's frames have the same local bins
        cnt = torch.zeros(B, device=dev, dtype=torch.float32).index_add_(0, fb, torch.ones(F, device=dev))
        inv_cnt = (1.0 / cnt.clamp(min=1.0)).view(1, B)
        rp = self.root_p.view(self.n_bodies, F, 3)[b_t]
        rv = self.root_v.view(self.n_bodies, F, 3)[b_t]
        rw = self.root_w.view(self.n_bodies, F, 3)[b_t]
        qd = self.qd.view(self.n_bodies, F, -1)[b_t]
        fb_idx = fb.view(1, F).expand(M, F)

        def bmean(x):
            out = torch.zeros((M, B), device=dev, dtype=torch.float32)
            out.scatter_add_(1, fb_idx, x)
            return out * inv_cnt

        z = rp[..., 2]
        mz = bmean(z)
        sz = (bmean(z * z) - mz * mz).clamp(min=0.0).sqrt()
        sp = torch.log1p(bmean(rv[..., :2].norm(dim=-1)))
        yw = bmean(rw[..., 2].abs())
        jq = torch.log1p(bmean(qd.norm(dim=-1)))
        return torch.stack((mz, sz, sp, yw, jq), dim=-1)

    @torch.no_grad()
    def _live_floor(self, bodies, iters: int = 50, seed: int = 0):
        """sampling.by_difficulty: MotionLib.bin_clusters over each body's live bins (standardized over them, the same
        seeded start), for all `bodies` in one batched k-means; fewer live bins than clusters: uniform over them."""
        if not bodies:
            return
        dev = self.device
        M, B, k = len(bodies), self.bins_per_body, self.div_k
        b_t = torch.as_tensor(bodies, dtype=torch.long, device=dev)
        X = self._bin_features_batch(b_t)
        live = self.live.view(self.n_bodies, B)[b_t]
        lf = live.float()
        n_live = lf.sum(dim=1)
        lf3 = lf.unsqueeze(-1)
        mu = (X * lf3).sum(dim=1, keepdim=True) / n_live.clamp(min=1.0).view(M, 1, 1)
        denom = (n_live - 1.0).clamp(min=1.0).view(M, 1, 1)
        std = (((X - mu) ** 2) * lf3).sum(dim=1, keepdim=True).div(denom).sqrt().clamp(min=1e-6)
        Xn = torch.where(live.unsqueeze(-1), (X - mu) / std, 0.0)
        uniform = lf / n_live.clamp(min=1.0).unsqueeze(-1)
        if k > B:
            self.floor.view(self.n_bodies, B)[b_t] = uniform
            return
        live_cpu = live.cpu()
        init_rows = []
        for m in range(M):
            lv_idx = live_cpu[m].nonzero(as_tuple=False).squeeze(-1)
            if len(lv_idx) >= k:
                g = torch.Generator(device="cpu").manual_seed(seed)
                init_rows.append(lv_idx[torch.randperm(len(lv_idx), generator=g)[:k]])
            else:
                init_rows.append(torch.arange(k, dtype=torch.long))
        init_idx = torch.stack(init_rows, dim=0).to(dev)
        C = torch.gather(Xn, 1, init_idx.unsqueeze(-1).expand(M, k, Xn.shape[-1]))
        oh = torch.zeros((M, B, k), device=dev, dtype=Xn.dtype)
        for _ in range(iters):
            lab = torch.cdist(Xn, C).argmin(dim=-1)
            oh.zero_()
            oh.scatter_(2, lab.unsqueeze(-1), lf3)
            counts = oh.sum(dim=1)
            sums = torch.bmm(oh.transpose(1, 2), Xn)
            C = torch.where((counts > 0).unsqueeze(-1), sums / counts.clamp(min=1.0).unsqueeze(-1), C)
        lab = torch.cdist(Xn, C).argmin(dim=-1)
        oh.zero_()
        oh.scatter_(2, lab.unsqueeze(-1), lf3)
        n_c = oh.sum(dim=1)
        mass = torch.where(n_c > 0, n_c.clamp(min=1.0) ** self.div_tau, torch.zeros_like(n_c))
        mass_norm = mass / mass.sum(dim=1, keepdim=True).clamp(min=1e-12)
        per_bin_w = torch.gather(mass_norm / n_c.clamp(min=1.0), 1, lab)
        out = torch.where((n_live >= k).unsqueeze(-1), torch.where(live, per_bin_w, 0.0), uniform)
        self.floor.view(self.n_bodies, B)[b_t] = out

    # ------------------------------------------------------------------ refresh (collect-step clock)
    def slot_bins(self, bodies, slots):
        b = torch.as_tensor(list(bodies), device=self.device)[:, None, None]
        s = torch.as_tensor(list(slots), device=self.device)[None, :, None]
        k = torch.arange(self.bins_per_slot, device=self.device)[None, None, :]
        return ((b * self.K + s) * self.bins_per_slot + k).flatten()

    def step(self, period, per_refresh):
        """One collection step; every body is its own refresh group."""
        self.clock += 1
        if self.pooled and self.track_keys:
            self.clock_t.fill_(self.clock)
        self._refresh(period, per_refresh)
        if (self.pooled and self.scores_out and self.keys_built
                and self.clock % int(self.sampling["clip_scores_every"]) == 0):
            self.export_clip_scores()

    def _refresh(self, period, per_refresh):
        pipes = self.pipes
        if pipes is None:
            return
        if self.clock % period:
            return
        due = list(pipes.items())
        limit = min(self.K - 1, math.ceil(0.3 * self.K))
        if per_refresh > limit:
            raise ValueError(f"per-refresh {per_refresh} exceeds the retirement capacity {limit} of {self.K} slots")
        for group, _ in due:
            self.groups.setdefault(group, {"retired": [], "next": 0, "div_at": 0,
                                           "born": dict.fromkeys(range(self.K), 0)})
        if self.sampling["by_difficulty"]:
            self._defer_floor = due_floor = []  # floors due are recomputed once, after every reclaim
            try:
                for group, pipe in due:
                    self._reclaim(group, pipe, per_refresh)
            finally:
                self._defer_floor = None
            if due_floor:
                self.recompute_floor(due_floor)
            stats = self.due_stats(due)
            for group, _ in due:
                self._retire(group, per_refresh, limit, period, stats)
            return
        stats = self.due_stats(due)
        for group, pipe in due:
            self._retire(group, per_refresh, limit, period, stats)
            self._reclaim(group, pipe, per_refresh)

    def _retire(self, group, per_refresh, limit, period, stats):
        """Retire up to per_refresh slots of the group (sampling weight 0) while fewer than `limit` are retired."""
        st = self.groups[group]
        for _ in range(per_refresh):
            if len(st["retired"]) >= limit:
                break
            if stats is None:
                s = st["next"]
                st["next"] = (s + 1) % self.K
            else:
                idx = [stats[2][b] for b in group]
                s = self.evict(st, stats[0][idx].mean(0), stats[1][idx].max(0), (self.K - limit) * period)
            self.live[self.slot_bins(group, [s])] = False
            st["retired"].append((s, self.clock))
            self.stats["retired"] += 1

    def _reclaim(self, group, pipe, per_refresh):
        """Overwrite the group's retired slots that waited long enough from its next retargeted batches."""
        st = self.groups[group]
        ready = [s for s, t in st["retired"] if self.clock - t >= self.wait]
        while len(ready) >= per_refresh:
            files = sorted((Path(pipe) / "B").glob("batch_*.npz"))
            if not files:
                self.stats["starved"] += 1
                break
            slots, ready = ready[:per_refresh], ready[per_refresh:]
            with np.load(files[0], allow_pickle=False) as z:
                batch = {k: z[k] for k in z.files}
            self.overwrite(group, slots, batch, st)
            files[0].unlink()
            st["retired"] = [(s, t) for s, t in st["retired"] if s not in slots]

    def due_stats(self, due):
        """slot_stats of the bodies of the groups due, and {body: row}; None unless sampling.by_difficulty."""
        if not self.sampling["by_difficulty"]:
            return None
        bodies = sorted({b for group, _ in due for b in group})
        return (*self.slot_stats(bodies), {b: i for i, b in enumerate(bodies)})

    @torch.no_grad()
    def slot_stats(self, bodies=None):
        """(mean live finite bin_G, max live finite bin_fail) per (body, slot) of the bodies given (default: all), as
        numpy arrays."""
        shape = (self.n_bodies, self.K, self.bins_per_slot)
        live, G, fail = self.live.view(shape), self.bin_G.view(shape), self.bin_fail.view(shape)
        if bodies is not None:
            rows = torch.as_tensor(list(bodies), dtype=torch.long, device=live.device)
            live, G, fail = live[rows], G[rows], fail[rows]
        live_g = live & torch.isfinite(G)
        g_mean = torch.where(live_g, G, 0.0).sum(-1) / live_g.sum(-1).clamp(min=1)
        live_f = live & torch.isfinite(fail)
        f_max = torch.where(live_f, fail, 0.0).amax(-1)
        return g_mean.cpu().numpy(), f_max.cpu().numpy()

    def evict(self, st, slot_G, slot_fail, residence):
        """The slot to retire next (sampling.by_difficulty): overdue, else confirmed unsolvable past the minimum
        age, else the best mastered past it, else the oldest. "Unsolvable" by return (< 2.0) counts only once the
        body's median live return is >= 3.5, so slots are not taken for unsolvable while every return is still low."""
        min_age = int(self.sampling["evict_min_age"])
        max_age = 3 * residence
        retired = {s for s, _ in st["retired"]}
        age = {s: self.clock - st["born"].get(s, 0) for s in range(self.K) if s not in retired}
        ripe = [s for s in age if age[s] >= min_age]
        overdue = [s for s in ripe if age[s] >= max_age]
        if overdue:
            self.stats["evict_overdue"] += 1
            return max(overdue, key=age.get)  # ties: the lowest slot
        if not ripe:
            return max(age, key=age.get)
        med_G = float(np.median([slot_G[s] for s in age])) if age else 0.0
        unsolvable = [s for s in ripe if slot_fail[s] > 0.80 or (med_G >= 3.5 and slot_G[s] < 2.0)]
        if unsolvable:
            self.stats["evict_unsolvable"] += 1
            return max(unsolvable, key=lambda s: (float(slot_fail[s]), -float(slot_G[s])))
        return max(ripe, key=lambda s: slot_G[s])

    @torch.no_grad()
    def overwrite(self, group, slots, batch, st):
        labels = [str(x) for x in batch["names"][: len(slots)]]
        if len(batch["names"]) != len(slots):
            raise ValueError(f"retargeted batch of {len(batch['names'])} windows, {len(slots)} slots ready")
        # validate and derive every body's windows before touching live storage
        arrays = [{k: batch[f"{self.body_names[b]}/{k}"] for k in SOURCE_FIELDS} for b in group]
        data = [self.freeze(b, a, self.derive(b, a, len(slots)), labels) for b, a in zip(group, arrays, strict=True)]
        prior = (self.live_prior() if self.pooled and self.keys_built and self.sampling["by_difficulty"] else None)
        for b, (clips, body_labels) in zip(group, data, strict=True):
            self.write(b, slots, clips, body_labels)
        bins = self.slot_bins(group, slots)
        self.bin_G[bins] = 0.0
        self.bin_fail[bins] = 0.0
        self.bin_w_avg[bins] = 1.0 / self.bins_per_body
        st.setdefault("born", {}).update(dict.fromkeys(slots, self.clock))
        if self.sampling["by_difficulty"]:
            self.revive(group, bins, st)
        else:
            if self.clock - st["div_at"] >= FLOOR_EVERY:
                if getattr(self, "_defer_floor", None) is not None:
                    self._defer_floor.extend(group)
                else:
                    self.recompute_floor(group)
                st["div_at"] = self.clock
            self.live[bins] = True if self.pad is None else ~self.pad[bins]
        self.stats["overwritten"] += len(slots)
        if self.pooled and self.keys_built:  # the motion's pooled value survives the refresh
            k = self.bin_key[bins]
            if prior is None:
                self.bin_G[bins] = self.KG[k]
                self.key_stats["carried"] += int((self.KG[k] != 0).sum())
                self.key_stats["fresh"] += int((self.KG[k] == 0).sum())
            else:  # a motion never observed starts at its body's mean live return
                seen = self.Kseen[k]
                self.bin_overwritten[bins] = True
                self.bin_seen[bins] = seen
                self.bin_G[bins] = torch.where(seen, self.KG[k], prior[bins // self.bins_per_body])
                self.key_stats["carried"] += int(seen.sum())
                self.key_stats["fresh"] += int((~seen).sum())
            self.bin_fail[bins] = self.KF[k]

    def revive(self, group, bins, st):
        """sampling.by_difficulty: overwritten bins are live again (static padding excepted); the floor of the group's
        bodies is recomputed when due, until then the new bins take their body's mean live floor."""
        self.live[bins] = True if self.pad is None else ~self.pad[bins]
        if self.clock - st["div_at"] >= FLOOR_EVERY:
            if getattr(self, "_defer_floor", None) is not None:
                self._defer_floor.extend(group)
            else:
                self.recompute_floor(group)
            st["div_at"] = self.clock
        elif self.div_k > 0:
            n_live = self.live.view(self.n_bodies, self.bins_per_body).sum(-1)
            self.floor[bins] = self.live[bins] / n_live[bins // self.bins_per_body]

    # ------------------------------------------------------------------ PartyMimic's reset distribution per body
    def distribution(self, lo, hi, gate):
        """PartyMimic's reset distribution (env.py) for the bodies [lo, hi) of one simulator: softmax, floor,
        normalizations and the 'step with an ending' gate per body; the retired bins get probability 0 last.
        gate: (bodies,) bool or None (advance everywhere). Returns (bodies, bins per body) unnormalized weights."""
        nb = self.bins_per_body
        sl = slice(lo * nb, hi * nb)
        G, fail_raw = self.bin_G[sl].view(-1, nb), self.bin_fail[sl].view(-1, nb)
        avg, floor = self.bin_w_avg[sl].view(-1, nb), self.floor[sl].view(-1, nb)
        if self.sampling["by_difficulty"]:
            return self._distribution_live(lo, hi, gate, G, fail_raw, avg, floor)
        soft = torch.softmax(-25.0 * G / self.G_max, -1)
        new = avg * 0.999 + 0.001 * soft
        avg.copy_(new if gate is None else torch.where(gate.unsqueeze(-1), new, avg))
        probs = 0.5 * floor + 0.4 * soft + 0.1 * avg / avg.sum(-1, keepdim=True)
        if self.fail_reset > 0:
            prev = self.bin_prev[sl].view(-1, nb) - lo * nb - torch.arange(hi - lo, device=self.device)[:, None] * nb
            fail = torch.zeros_like(fail_raw).scatter_add_(-1, prev, fail_raw)
            fs = fail.sum(-1, keepdim=True)
            fail = fail / fs.clamp(min=1e-6)
            probs = (1 - self.fail_reset) * probs + self.fail_reset * torch.where(fs > 0, fail, probs)
        return torch.where(self.live[sl].view(-1, nb), probs, 0.0)

    def _distribution_live(self, lo, hi, gate, G, fail_raw, avg, floor):
        """sampling.by_difficulty: the same mixture with every part normalized over the live bins (non-finite statistics
        count as absent); a body without a usable part falls back to uniform over its live bins."""
        nb = self.bins_per_body
        live = self.live[lo * nb: hi * nb].view(-1, nb)
        live_u = live.float() / live.float().sum(-1, keepdim=True).clamp(min=1.0)
        valid = live & torch.isfinite(G)
        has_valid = valid.any(-1, keepdim=True)
        logits = torch.where(valid, -25.0 * torch.where(torch.isfinite(G), G, 0.0) / self.G_max, float("-inf"))
        logits = torch.where(has_valid, logits, 0.0)
        soft = torch.where(has_valid, torch.where(valid, torch.softmax(logits, -1), 0.0), live_u)
        new = avg * 0.999 + 0.001 * soft
        avg.copy_(new if gate is None else torch.where(gate.unsqueeze(-1), new, avg))
        fl = torch.where(live, floor, 0.0)
        fl_s = fl.sum(-1, keepdim=True)
        fl = torch.where(fl_s > 0, fl / fl_s.clamp(min=1e-12), live_u)
        av = torch.where(live, avg, 0.0)
        av_s = av.sum(-1, keepdim=True)
        av = torch.where(av_s > 0, av / av_s.clamp(min=1e-12), fl)
        probs = 0.5 * fl + 0.4 * soft + 0.1 * av
        if self.fail_reset > 0:
            prev = self.bin_prev[lo * nb: hi * nb].view(-1, nb) - lo * nb \
                - torch.arange(hi - lo, device=self.device)[:, None] * nb
            fail_src = torch.where(live & torch.isfinite(fail_raw), fail_raw.clamp(min=0.0), 0.0)
            fail = torch.zeros_like(fail_src).scatter_add_(-1, prev, fail_src)
            fail = torch.where(live, fail, 0.0)
            fs = fail.sum(-1, keepdim=True)
            fail = torch.where(fs > 0, fail / fs.clamp(min=1e-6), probs)
            probs = (1 - self.fail_reset) * probs + self.fail_reset * fail
        probs = torch.where(live & torch.isfinite(probs), probs.clamp(min=0.0), 0.0)
        ps = probs.sum(-1, keepdim=True)
        return torch.where((ps > 0) & torch.isfinite(ps), probs, live_u)

    def configure_sampler(self, g_max, fail_reset):
        self.G_max, self.fail_reset = g_max, fail_reset
        prev = torch.arange(self.num_bins, device=self.device) - 1
        self.bin_prev = torch.where((prev >= 0) & (self.bin_clip[prev.clamp(min=0)] == self.bin_clip), prev, prev + 1)

    def draw(self, local_body, probs, lo):
        """A bin of each env's own body ~ probs[local_body] (inverse CDF), as global bin ids."""
        cdf = probs.cumsum(-1)
        u = torch.rand(local_body.shape, device=self.device) * cdf[local_body, -1]
        left = torch.zeros_like(local_body)
        right = torch.full_like(local_body, cdf.shape[-1] - 1)
        for _ in range(max(1, (cdf.shape[-1] - 1).bit_length())):
            mid = (left + right) // 2
            go = cdf[local_body, mid] <= u
            left, right = torch.where(go, mid + 1, left), torch.where(go, right, mid)
        return (local_body + lo) * self.bins_per_body + left

    # ------------------------------------------------------------------ state
    def state(self):
        out = {"clock": self.clock, **self.stats,
               "retired_now": {str(g[0]): len(s["retired"]) for g, s in self.groups.items()}}
        if hasattr(self, "slot_frozen"):
            live = self.live.view(self.n_bodies, self.K, -1).any(-1).cpu().numpy()
            out.update(frozen_slots=int(self.slot_frozen.sum()), frozen_live=int((self.slot_frozen & live).sum()))
        if self.pooled:
            out["pool"] = dict(self.key_stats)
            if self.track_keys:
                out["pool"]["unseen_live"] = int((self.live & ~self.bin_seen).sum())
        return out


def clip_scores(key_clip, g, fail, count, n_clips, key_clock=None, min_clock: int = 0):
    """(g, fail, n, hard_n) per clip from its observed keys (count > 0; with min_clock > 0 only keys updated at or
    after that clock): n = episodes started in the clip; g = the return of its hardest second with >= 2 episodes
    (else the mean over its observed seconds); hard_n = that second's episodes (or n); fail = its worst failure rate."""
    key_clip = np.asarray(key_clip, dtype=np.int64)
    n, clip_fail = np.zeros(n_clips, np.int64), np.zeros(n_clips, np.float32)
    fresh = (np.ones(len(count), dtype=bool) if key_clock is None or min_clock <= 0
             else np.asarray(key_clock) >= min_clock)
    once, twice = (count > 0) & fresh, (count >= 2) & fresh
    np.add.at(n, key_clip[once], count[once])
    np.maximum.at(clip_fail, key_clip[once], fail[once])
    visited = np.bincount(key_clip[once], minlength=n_clips)
    mean = np.bincount(key_clip[once], g[once], n_clips) / np.maximum(visited, 1)
    low = np.full(n_clips, np.inf)
    np.minimum.at(low, key_clip[twice], g[twice])
    hard_n = np.zeros(n_clips, np.int64)
    if np.any(twice):
        kc2, g2, c2 = key_clip[twice], g[twice], count[twice]
        is_min = g2 <= low[kc2] + 1e-6
        np.maximum.at(hard_n, kc2[is_min], c2[is_min])
    has_low = np.isfinite(low)
    hard_n = np.where(has_low, hard_n, n)
    return np.where(has_low, low, mean).astype(np.float32), clip_fail, n, hard_n


def write_clip_scores(path, clips, key_clip, g, fail, count, clock, key_clock=None, min_clock: int = 0):
    """clip_scores() of every clip with an episode -> path (npz: names, g, fail, n, hard_n, clock), replaced
    atomically."""
    g, fail, n, hard_n = clip_scores(key_clip, g, fail, count, len(clips), key_clock=key_clock, min_clock=min_clock)
    seen = n > 0
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp.npz")  # np.savez appends .npz to any other suffix
    np.savez(tmp, names=np.array(clips, dtype=str)[seen], g=g[seen], fail=fail[seen], n=n[seen],
             hard_n=hard_n[seen], clock=clock, version=2)
    os.replace(tmp, path)
