"""Simulators of a batch of many bodies: PartyMimic's TrackingSim per robot, merged in canonical slots.

LibrarySim  PartyMimic's TrackingSim whose reset sampler reads the motion library's tables (components.library): one
            PartyMimic sampler per body (softmax, floor, normalizations and the "step with an ending" gates per body);
            with a single body PartyMimic's statements unchanged, the retired bins zeroed last.
RobotSim    a LibrarySim in one robot's own joints for the worlds of that robot. Every per-robot quantity is per world:
              joint map     interface.joints.Translators: every conversion between the robot's joints and the
                            canonical slots takes the body of each row (simulator rows: the world's body; library
                            frames: the frame's body);
              default pose  TrackingSim.default_q [N, J] (the world's body's pose);
              action scale  alpha per world; joint limits of the reset clamp per world;
              model         every MuJoCo Warp per-world field that differs between the robot's bodies, written per world
                            from the body's own compiled model, except the sliding friction of the geoms the
                            randomizer owns; then the explicit-PD actuator gains x the body's motor factors, the
                            randomizer's CoM offset and the wrist payload, then set_const.
            Rewards and terminations are the canonical MDP's on the translated state.
MixedSim    the batch of all robots in canonical slots: one RobotSim per robot, every one stepping on the current
            (capture) stream, outputs merged in world order. With a pooled library (components.library) the reset
            statistics of every motion are pooled over all bodies.

A world keeps the body it is given for the whole run (world_bodies)."""

from __future__ import annotations

from dataclasses import replace

import mujoco
import numpy as np
import torch
from mjlab.managers.event_manager import RecomputeLevel, _DERIVED_FIELDS
from mjlab.sim.randomization import expand_model_fields

from canonmimic.interface.joints import Translators
from canonmimic.trainer.env import TrackingSim, XiLayout as PartyMimicLayout, _bin_ema_w, make_sim
from canonmimic.trainer.mdp import MAX_STEP_REWARD, flatten_state, unflatten_state
from canonmimic.trainer.robot import RobotSpec

from .randomize import active, draw, without_context

SKIP_PREFIX = ("mat_", "light_", "cam_", "tex", "skybox", "mesh_", "flex_", "hfield_", "ray", "rgb_", "depth_", "seg_",
               "enabled_geom", "lower", "upper", "group", "stat_")
NOT_WRITTEN = set(_DERIVED_FIELDS[RecomputeLevel.set_const])  # recomputed by set_const per world
CHECK_SKIP = {"geom_matid"}  # display only; robot-local material ids are renumbered in the scene
KIND = (("body_", "body"), ("geom_", "geom"), ("jnt_", "jnt"), ("dof_", "dof"), ("actuator_", "actuator"),
        ("site_", "site"), ("qpos0", "qpos"), ("qpos_spring", "qpos"))


def assign_bodies(num_envs: int, num_bodies: int) -> list[int]:
    """Body of each world of one robot: contiguous blocks, the first `num_envs % num_bodies` bodies one world more."""
    base, extra = divmod(num_envs, num_bodies)
    out: list[int] = []
    for b in range(num_bodies):
        out += [b] * (base + (1 if b < extra else 0))
    return out


def world_bodies(catalog, env_counts: dict, n: int, device) -> torch.Tensor:
    """Catalog body of every world: robots in catalog order, inside a robot assign_bodies."""
    rows = []
    for f in catalog.families:
        rows += [f.start + i for i in assign_bodies(env_counts[f.name], len(f.names))]
    if len(rows) != n:
        raise ValueError(f"{len(rows)} worlds assigned, --num_envs {n}")
    return torch.tensor(rows, device=device)


def robot_spec(family, canonical: RobotSpec, capacity) -> RobotSpec:
    """The robot's RobotSpec (its own joints) with the run's randomization and sensing; the centre-of-mass offset is
    drawn on the robot's torso body; the wrist payload is applied by RobotSim on the bodies' masses (PartyMimic's
    randomizer finds wrists by name)."""
    nconmax, njmax = capacity
    return RobotSpec(
        name=family.name, mjcf_path=str(family.built.model_path), joint_names=tuple(family.joints),
        tracked_bodies=tuple(family.tracked), default_joint_pos=dict(family.cfg.init_state.joint_pos),
        action_scale=dict(zip(family.joints, family.faces[0].joint_scale.tolist(), strict=True)),
        com_body=family.robot.torso,
        com_range=canonical.com_range, robot_cfg=lambda: family.cfg, motion_dir="", motion_glob="", load_motion=None,
        dr=without_context(canonical.dr), sensing=canonical.sensing, njmax=njmax, nconmax=nconmax)


class RobotMotion:
    """One robot's frames of the library, in the robot's joints, with frame / clip / bin ids local to the robot."""

    def __init__(self, family, lib, device, wt):
        self.family, self.lib, self.wt = family, lib, wt
        n = len(family.names)
        self.offset = family.start * lib.K * lib.L
        self.num_frames = n * lib.K * lib.L
        self.bin_offset = family.start * lib.bins_per_body
        self.num_bins = n * lib.bins_per_body
        clips = slice(family.start * lib.K, (family.start + n) * lib.K)
        frames = slice(self.offset, self.offset + self.num_frames)
        bins = slice(self.bin_offset, self.bin_offset + self.num_bins)
        self.clip_end = lib.clip_end[clips] - self.offset
        self.clip_id = lib.clip_id[frames] - clips.start
        self.bin_clip = lib.bin_clip[bins] - clips.start
        self.bin_start = lib.bin_start[bins] - self.offset
        self.frame_bin = lib.frame_bin[frames] - bins.start
        self.default = family.faces[0].rest.to(device)
        self.defaults = torch.stack([x.rest for x in family.faces]).to(device)  # [B, J]
        self.interface, self.obs_err = "joint", "kp"

    def body_of(self, f):
        return self.lib.frame_body[f + self.offset] - self.family.start

    def ref_state(self, f):
        *root, q, qd = self.lib.ref_state(f + self.offset)
        b = self.body_of(f)
        return (*root, self.wt.q_to_robot(q, self.defaults[b], b), self.wt.v_to_robot(qd, b))


class RobotHeads:
    """The canonical MDP seen from one robot's simulator (rows = the simulator's worlds)."""

    def __init__(self, motion, heads, lo, hi, xi_dim, wt, world_local):
        self.motion, self.heads = motion, heads
        self.xi_dim = xi_dim
        self.obs_dim = heads.obs_dim
        self.kin = type("Limits", (), {})()
        self.kin.q_lo, self.kin.q_hi = lo, hi
        self.wt, self.world_local = wt, world_local

    def _body(self, x):
        n = x.shape[0]
        if n != len(self.world_local):
            raise RuntimeError(f"{n} rows; the simulator has {len(self.world_local)} worlds")
        return self.world_local

    def canon(self, S):
        *root, q, v = S
        b = self._body(q)
        return (*root, self.wt.q_to_canonical(q, b), self.wt.v_to_canonical(v, b))

    def reward(self, S, f, a, a_prev, terms=False):
        b = self._body(a)
        return self.heads.reward(self.canon(S), f + self.motion.offset, self.wt.v_to_canonical(a, b),
                                 self.wt.v_to_canonical(a_prev, b), terms)

    def termination(self, S, f):
        """The pelvis-frame termination (components.mdp) on the canonical state."""
        return self.heads.termination(self.canon(S), f + self.motion.offset)


# ---- scene indexing ---------------------------------------------------------------------------------------------------

def scene_index(family, sim):
    """Robot-local -> scene index arrays per element kind of the robot's union model."""
    U, S = family.model, sim.mj_model
    pre = "robot/"

    def by_name(kind, n, obj, first=0):
        out = [-1] * first
        for i in range(first, n):
            nm = getattr(U, kind)(i).name
            j = mujoco.mj_name2id(S, obj, pre + nm) if nm else -1
            if j < 0:
                raise KeyError(f"{family.name}: {kind} {i} {nm!r} not in the scene")
            out.append(j)
        return np.array(out)

    body = by_name("body", U.nbody, mujoco.mjtObj.mjOBJ_BODY, first=1)  # body 0 = world (the scene's own)
    geom = np.full(U.ngeom, -1)
    for b in range(1, U.nbody):
        n = int(U.body_geomnum[b])
        if n != int(S.body_geomnum[body[b]]):
            raise ValueError(f"{family.name}: body {U.body(b).name} has {n} geoms, {S.body_geomnum[body[b]]} in the scene")
        geom[U.body_geomadr[b]:U.body_geomadr[b] + n] = np.arange(S.body_geomadr[body[b]], S.body_geomadr[body[b]] + n)
    for g in range(U.ngeom):  # named geoms must agree
        if U.body_geomnum[U.geom_bodyid[g]] and U.geom_bodyid[g] > 0 and U.geom(g).name:
            if S.geom(int(geom[g])).name != pre + U.geom(g).name:
                raise ValueError(f"{family.name}: geom {U.geom(g).name} maps to {S.geom(int(geom[g])).name}")
    jnt = by_name("joint", U.njnt, mujoco.mjtObj.mjOBJ_JOINT)
    dof = np.full(U.nv, -1)
    qpos = np.full(U.nq, -1)
    nd = {0: 6, 1: 3, 2: 1, 3: 1}
    nqk = {0: 7, 1: 4, 2: 1, 3: 1}
    for j in range(U.njnt):
        t = int(U.jnt_type[j])
        dof[U.jnt_dofadr[j]:U.jnt_dofadr[j] + nd[t]] = np.arange(S.jnt_dofadr[jnt[j]], S.jnt_dofadr[jnt[j]] + nd[t])
        qpos[U.jnt_qposadr[j]:U.jnt_qposadr[j] + nqk[t]] = np.arange(S.jnt_qposadr[jnt[j]], S.jnt_qposadr[jnt[j]] + nqk[t])
    act = by_name("actuator", U.nu, mujoco.mjtObj.mjOBJ_ACTUATOR)
    site = by_name("site", U.nsite, mujoco.mjtObj.mjOBJ_SITE) if U.nsite else np.zeros(0, int)
    mesh = by_name("mesh", U.nmesh, mujoco.mjtObj.mjOBJ_MESH) if U.nmesh else np.zeros(0, int)
    return {"body": body, "geom": geom, "jnt": jnt, "dof": dof, "qpos": qpos, "actuator": act, "site": site,
            "mesh": mesh}


def kind_of(field):
    for p, k in KIND:
        if field.startswith(p):
            return k
    return None


def differing_fields(family):
    """Per-world fields whose values differ between the robot's bodies (robot-local arrays)."""
    out = []
    for f in family.world_keys:
        if f.startswith(SKIP_PREFIX) or f == "stat_meaninertia":
            continue
        vals = [np.asarray(x[f]) for x in family.fields]
        if any(v.shape != vals[0].shape or not np.array_equal(v, vals[0], equal_nan=True) for v in vals[1:]):
            out.append(f)
    return out


def _install_put_data_fit():
    """mjlab's Simulation builds the Warp data with mujoco_warp.put_data(mj_model, mj_data, nconmax, njmax) from a CPU
    forward of the scene's default model, where the union's extra geoms are not parked yet (parking is per world, in
    the Warp model) and can touch each other (a3's union: 260 contacts, above its buffer of 256). Contacts are stored in
    one array for all worlds (naconmax = nconmax x nworld), so a larger buffer changes no dynamics: this wrapper raises
    nconmax / njmax to the CPU state's counts (rounded up to a multiple of 32) when they do not fit, and logs it."""
    import mujoco_warp

    if getattr(mujoco_warp.put_data, "_canonmimic_fit", False):
        return
    orig = mujoco_warp.put_data

    def put_data(mjm, mjd, *a, **kw):
        up = lambda n: int(-(-n // 32) * 32)  # noqa: E731
        for key, need in (("nconmax", int(mjd.ncon)), ("njmax", int(mjd.nefc))):
            have = kw.get(key)
            if have is not None and need > have:
                kw[key] = up(need)
                print(f"[sim] put_data: CPU start state has {need} "
                      f"{'contacts' if key == 'nconmax' else 'constraint rows'} (unparked union geoms) > {key} {have}: "
                      f"{key} raised to {kw[key]}", flush=True)
        return orig(mjm, mjd, *a, **kw)

    put_data._canonmimic_fit = True
    mujoco_warp.put_data = put_data


_install_put_data_fit()


# ---- simulators ---------------------------------------------------------------------------------------------------------

class LibrarySim(TrackingSim):
    lib = None  # set before TrackingSim.__init__
    body_lo = 0  # the simulator's bodies [body_lo, body_hi) of the library
    body_hi = 1
    world_body = None  # (N,) library body of each world

    def _bind_tables(self):
        lib, nb = self.lib, self.lib.bins_per_body
        sl = slice(self.body_lo * nb, self.body_hi * nb)
        for name in ("bin_G", "bin_fail", "bin_w_avg"):
            mine = getattr(self, name)
            getattr(lib, name)[sl].copy_(mine)
            setattr(self, name, getattr(lib, name)[sl])
        if self.div_p is not None:
            lib.floor[sl].copy_(self.div_p)
            self.div_p = lib.floor[sl]
        lib.configure_sampler(self.G_max, self.fail_reset)
        self.live = lib.live[sl]

    @property
    def single(self):
        return self.lib.n_bodies == 1

    def sample_frames(self, n, gate=None):
        if self.single:
            return self._sample_pm(n, gate)
        lib = self.lib
        body_gate = None if gate is None else self._ending_bodies
        probs = lib.distribution(self.body_lo, self.body_hi, body_gate)
        local = self.world_body - self.body_lo
        if n != self.N:
            raise ValueError("a per-body draw needs one row per world")
        bins = lib.draw(local, probs, self.body_lo) - self.body_lo * lib.bins_per_body
        m = self.motion
        start = m.bin_start[bins]
        clip_end = m.clip_end[m.bin_clip[bins]]
        end = torch.minimum(start + 50, clip_end)
        f = start + (torch.rand(n, device=self.device) * (end - start).float()).long()
        return torch.minimum(f, clip_end - 1), bins

    def _sample_pm(self, n, gate=None):
        """PartyMimic's draw (env.py, no allocator), the retired bins zeroed before the draw."""
        m = self.motion
        soft = torch.softmax(-25.0 * self.bin_G / self.G_max, 0)
        if gate is None:
            self.bin_w_avg.mul_(0.999).add_(0.001 * soft)
        else:
            self.bin_w_avg.copy_(torch.where(gate, self.bin_w_avg * 0.999 + 0.001 * soft, self.bin_w_avg))
        floor = 1.0 / m.num_bins if self.div_p is None else self.div_p
        probs = 0.5 * floor + 0.4 * soft + 0.1 * self.bin_w_avg / self.bin_w_avg.sum()
        if self.fail_reset > 0:
            fail = torch.zeros_like(self.bin_fail).index_add_(0, self.bin_prev, self.bin_fail)
            fail = fail / fail.sum().clamp(min=1e-6)
            probs = (1 - self.fail_reset) * probs + self.fail_reset * torch.where(fail.sum() > 0, fail, probs)
        live = getattr(self, "live", None)
        if live is not None:
            probs = torch.where(live, probs, 0.0)
        bins = torch.multinomial(probs, n, replacement=True)
        start = m.bin_start[bins]
        clip_end = m.clip_end[m.bin_clip[bins]]
        end = torch.minimum(start + 50, clip_end)
        f = start + (torch.rand(n, device=self.device) * (end - start).float()).long()
        return torch.minimum(f, clip_end - 1), bins

    def set_ending(self, ending):
        """The bodies with an episode ending this step (sample_frames' gate), written into one tensor (a CUDA graph
        captured later reads it)."""
        if getattr(self, "_ending_bodies", None) is None or self._ending_bodies.shape != ending.shape:
            self._ending_bodies = ending.clone()
        else:
            self._ending_bodies.copy_(ending)

    def step_tail_masked(self, out):
        if self.single:
            return super().step_tail_masked(out)
        out = self.tail_stats(out)
        self.reset_masked(out["done"])
        return out

    def tail_stats(self, out):
        """step_tail_masked without the reset: PartyMimic's env.py statements with the bin_fail decay and the
        bin_w_avg gate per body."""
        if self.single:
            raise ValueError("tail_stats needs a library of several bodies")
        done, term, f = out["done"], out["term"], out["f"]
        dw = done.float()
        T = self.ep_step.float()
        boot = torch.where(term, 0.0, (self.gamma ** T) * (self.ep_ret / T) / (1 - self.gamma))
        G = self.ep_disc_ret + boot
        self.bin_G.copy_(_bin_ema_w(self.bin_G, self.start_bin, G, dw, 0.8))
        local = self.world_body - self.body_lo
        nb = self.body_hi - self.body_lo
        ending = torch.zeros(nb, device=self.device).index_add_(0, local, dw) > 0
        self.set_ending(ending)
        if self.fail_reset > 0:
            fb = self.motion.frame_bin[f.clamp(max=self.motion.num_frames - 1)]
            bin_body = torch.arange(nb, device=self.device).repeat_interleave(self.lib.bins_per_body)
            bf = torch.where(ending[bin_body], self.bin_fail * 0.999, self.bin_fail)
            self.bin_fail.copy_(_bin_ema_w(bf, fb, term.float(), dw, 0.9))
        out["n_done"] = dw.sum()
        out["ep_len_sum"] = (T * dw).sum()
        out["ep_ret_norm_sum"] = (self.ep_ret / (T * MAX_STEP_REWARD) * dw).sum()
        return out


class RobotSim(LibrarySim):
    def __init__(self, family, lib, heads, world_body, device, canonical, capacity, *, gamma, fail_reset, payload,
                 payload_p0, randomize=True, eval_mode=False, randomization=None):
        self.family, self.lib = family, lib
        self.body_lo, self.body_hi = family.start, family.start + len(family.names)
        ntrain = len(world_body)
        self.world_body = world_body
        local = world_body - family.start
        self.world_local = local.to(device)
        self.wt = Translators(family.trs, device)
        self.wt.check(family.trs, device)
        motion = RobotMotion(family, lib, device, self.wt)
        ids = [family.model.joint(j).id for j in family.joints]
        rng = torch.tensor(np.stack([f["jnt_range"][ids] for f in family.fields]), dtype=torch.float32)[local.cpu()]
        lo, hi = rng[..., 0].to(device), rng[..., 1].to(device)
        spec = robot_spec(family, canonical, capacity)
        h = RobotHeads(motion, heads, lo, hi, PartyMimicLayout(spec, device).dim, self.wt, self.world_local)
        self._deferred = True
        super().__init__(make_sim(spec), ntrain, spec, motion, h, device, gamma=gamma, fail_reset=fail_reset,
                         eval_mode=eval_mode, randomize=randomize, reset_noise=randomize, div_k=0)
        self._deferred = False
        self.div_p = None
        self._bind_tables()
        self.div_p = lib.floor[self.body_lo * lib.bins_per_body: self.body_hi * lib.bins_per_body]
        lt = local.to(device)
        self.alpha = torch.from_numpy(np.stack([x.joint_scale for x in family.faces])).to(device)[lt]
        self.default_q = torch.stack([x.rest for x in family.faces]).to(device)[lt]
        self.payload_kg, self.payload_p0 = payload, payload_p0
        self.apply_physics(self.world_local)
        self.drawn = torch.zeros(self.N, 0, device=device)  # the recipe's randomization: its columns of the context
        if randomization is not None and active(randomization):
            self.drawn = draw(self, randomization, scene_index(family, self.sim))
        self.reset(torch.arange(self.N, device=device))

    def reset(self, env_ids, frames=None):
        if getattr(self, "_deferred", False):
            return  # TrackingSim.__init__'s reset runs once the tables are bound and the physics installed
        limits = self.mdp.kin  # one row per world; TrackingSim.reset clamps the rows it resets
        lo, hi = limits.q_lo, limits.q_hi
        limits.q_lo, limits.q_hi = lo[env_ids], hi[env_ids]
        try:
            super().reset(env_ids, frames)
        finally:
            limits.q_lo, limits.q_hi = lo, hi

    def apply_physics(self, local):
        family, sim, robot = self.family, self.sim, self.robot
        idx = scene_index(family, sim)
        fields = differing_fields(family)
        unknown = [f for f in fields if kind_of(f) is None]
        if unknown:
            raise ValueError(f"{family.name}: per-world fields differ between bodies but have no index rule: {unknown}")
        warp_fields = [f for f in fields if hasattr(sim.wp_model, f)]
        self.written_fields = warp_fields
        expand_model_fields(sim.wp_model.stat, len(local), ["meaninertia"])
        derived = [f for f in NOT_WRITTEN if hasattr(sim.wp_model, f)]
        sim.expand_model_fields(tuple(sorted(set(warp_fields) | set(derived) | {"body_ipos", "body_mass"})))
        friction_geoms = set(int(g) for g in getattr(self.randomizer, "friction_geoms", torch.zeros(0)).tolist())
        loc = local.cpu().numpy()
        w = torch.arange(len(loc), device=self.device)[:, None]
        for key in warp_fields:
            if key in NOT_WRITTEN:
                continue
            kind = kind_of(key)
            src = np.arange(len(idx[kind]))
            if kind == "body":
                src = src[1:]
            dst = idx[kind][src]
            vals = np.stack([np.asarray(x[key])[src] for x in family.fields])  # [B, n, ...]
            if key == "geom_dataid" and (vals >= 0).any():  # a robot of primitive shapes has no mesh
                vals = np.where(vals >= 0, idx["mesh"][np.clip(vals, 0, None)], vals)
            field = getattr(sim.model, key)
            saved = None
            if key == "geom_friction" and friction_geoms:
                # the randomizer owns the SLIDING friction (column 0) of its geoms; torsional and rolling (columns 1, 2)
                # are the body's own
                fg = torch.as_tensor(sorted(friction_geoms), device=self.device)
                saved = field[:, fg, 0].clone()
            value = torch.as_tensor(vals, device=self.device, dtype=field.dtype)[torch.as_tensor(loc, device=self.device)]
            dst_t = torch.as_tensor(dst, device=self.device)
            field[w, dst_t] = value.reshape(len(loc), len(dst), *field.shape[2:])
            if saved is not None:
                field[:, fg, 0] = saved
        for act in robot.actuators:  # explicit PD actuators keep their gains outside MuJoCo's parameters
            if not isinstance(getattr(act, "stiffness", None), torch.Tensor):
                continue
            for target, scale in (("stiffness", "kp"), ("damping", "kd"), ("force_limit", "effort"),
                                  ("saturation_effort", "effort")):
                value = getattr(act, target, None)
                if isinstance(value, torch.Tensor):
                    mult = torch.tensor([[m[j][scale] for j in act.target_names] for m in family.motors],
                                        device=self.device)
                    value.mul_(mult[local])
        com = self.randomizer.com_body_id
        if "com" in self.layout.slices and self.randomize:
            # set, not add: the randomizer's start-up has already written the model's own position + the offset, which
            # the loop above rewrites only where the bodies differ (not for a robot with one body)
            own = torch.as_tensor(self.own_com(idx, loc), device=self.device, dtype=sim.model.body_ipos.dtype)
            sim.model.body_ipos[:, com] = own + self.xi[:, self.layout.slices["com"]]
        self.payload = torch.zeros(self.N, 2, device=self.device)
        if self.payload_kg > 0 and self.randomize:
            self.payload = (torch.rand(self.N, 2, device=self.device) * self.payload_kg
                            * (torch.rand(self.N, 1, device=self.device) >= self.payload_p0))
            wrists = torch.as_tensor(idx["body"][[family.model.body(family.tracked[j]).id for j in (10, 13)]],
                                     device=self.device)
            sim.model.body_mass[:, wrists] += self.payload
        sim.recompute_constants(RecomputeLevel.set_const)
        self.check_physics(idx, loc, friction_geoms)

    def own_com(self, idx, loc):
        """Each world's own centre-of-mass position of the randomizer's CoM body, [W, 3]."""
        j = int(np.flatnonzero(np.asarray(idx["body"]) == int(self.randomizer.com_body_id))[0])
        return np.stack([np.asarray(x["body_ipos"])[j] for x in self.family.fields])[loc]

    def check_physics(self, idx, loc, friction_geoms):
        """Start-up check: every world's robot-local model arrays equal its body's own arrays (family.fields), for every
        robot-local field the Warp model has (written or not), except the entries the randomizer owns (sliding friction
        of its geoms, the wrist masses with the payload) and, when it
        randomizes, the fields set_const derives; the CoM body's ipos equals its own plus the offset the world model is
        told; the explicit PD actuators' gains equal the body's motors. Raises on any difference."""
        fam, model = self.family, self.sim.model
        W = len(loc)
        com = int(self.randomizer.com_body_id)
        wrists = set()
        if self.payload_kg > 0 and self.randomize:
            wrists = set(int(x) for x in idx["body"][[fam.model.body(fam.tracked[j]).id for j in (10, 13)]])
        bad, n_checked, worst = [], 0, 0.0
        for key in fam.world_keys:
            kind = kind_of(key)
            if (kind is None or not hasattr(model, key) or key.startswith(SKIP_PREFIX) or key == "stat_meaninertia"
                    or key in CHECK_SKIP):
                continue
            derived = key in NOT_WRITTEN
            if derived and self.randomize:
                continue
            src = np.arange(len(idx[kind]))
            if kind == "body":
                src = src[1:]
            dst = idx[kind][src]
            want = np.stack([np.asarray(x[key])[src] for x in fam.fields])[loc]
            if key == "geom_dataid" and (want >= 0).any():  # a robot of primitive shapes has no mesh
                want = np.where(want >= 0, idx["mesh"][np.clip(want, 0, None)], want)
            field = getattr(model, key)
            got = field[:, torch.as_tensor(dst, device=self.device)].detach().cpu().numpy()
            if got.shape[0] == 1 and W > 1:
                got = np.broadcast_to(got, (W, *got.shape[1:]))
            if got.shape != want.shape and got.size == want.size:
                got = got.reshape(want.shape)  # Warp's layout of the same numbers (geom_aabb [., 2, 3] vs [., 6])
            if got.shape != want.shape:
                bad.append(f"{key}: shape {got.shape} vs {want.shape}")
                continue
            mask = np.ones(got.shape, bool)
            if key == "geom_friction":
                cols = np.array([int(d) in friction_geoms for d in dst])
                mask[:, cols, 0] = False
            if key == "body_ipos" and self.randomize and "com" in self.layout.slices:
                want = want.copy()  # the offset the world model and the critic are told
                want[:, dst == com] += self.xi[:, self.layout.slices["com"]].detach().cpu().numpy()[:, None, :]
            if key == "body_mass" and wrists:
                mask[:, np.isin(dst, list(wrists))] = False
            g, w_ = got[mask].astype(np.float64), want.astype(got.dtype)[mask].astype(np.float64)
            tol = (1e-4 if derived else 1e-6) * np.maximum(1.0, np.abs(w_))
            err = np.abs(g - w_)
            n_checked += 1
            if err.size and not (err <= tol).all():
                i = int(np.argmax(err - tol))
                bad.append(f"{key}: max |diff| {err.max():.3g} (got {g[i]:.6g}, body {w_[i]:.6g})")
            elif err.size:
                worst = max(worst, float((err / np.maximum(1.0, np.abs(w_))).max()))
        acts = 0
        for act in self.robot.actuators:
            for target, key in (("stiffness", "kp"), ("damping", "kd"), ("force_limit", "torque_limit")):
                value = getattr(act, target, None)
                if not isinstance(value, torch.Tensor):
                    continue
                want = np.array([[float(fam.bodies[b]["motors"][j][key]) for j in act.target_names] for b in loc])
                got = value.detach().cpu().numpy().astype(np.float64).reshape(want.shape)
                ok = np.abs(got - want) <= 1e-5 * np.maximum(1.0, np.abs(want))
                acts += 1
                if not ok.all():
                    bad.append(f"actuator {target}: max |diff| {np.abs(got - want).max():.3g}")
        if bad:
            raise RuntimeError(f"{fam.name}: per-world physics differs from the bodies' own values: {bad[:8]}")
        print(f"[sim] {fam.name}: {W} worlds x {len(fam.names)} bodies, {n_checked} model fields and {acts} actuator "
              f"gain tables equal the bodies' own values (max rel diff {worst:.2g}; derived fields "
              f"{'skipped (randomized)' if self.randomize else 'checked'})", flush=True)

    def canonical_xi(self, xi, f):
        """[friction, canonical joint offsets, CoM, payload, the recipe's randomization] + the body index."""
        J = self.J
        if xi.shape[0] != self.N:
            raise RuntimeError(f"xi of {xi.shape[0]} rows, {self.N} worlds")
        return torch.cat((xi[..., :1], self.wt.v_to_canonical(xi[..., 1:1 + J], self.world_local), xi[..., 1 + J:1 + J + 3],
                          self.payload, self.drawn, self.lib.frame_body[f + self.motion.offset, None].to(xi.dtype)), -1)


class GraphSwitch:
    """env.sim.use_cuda_graph of the trainer's collection capture, for every robot's simulator."""

    def __init__(self, parts):
        self.parts = parts

    @property
    def use_cuda_graph(self):
        return all(s.sim.use_cuda_graph for _, s in self.parts)

    @use_cuda_graph.setter
    def use_cuda_graph(self, value):
        for _, s in self.parts:
            s.sim.use_cuda_graph = value


class MixedSim:
    """The canonical batch over the robots' simulators (TrackingSim's interface as the trainer uses it)."""

    push_enabled = False

    def __init__(self, catalog, lib, mdp, world_body, device, canonical, capacities, *, gamma=0.99, fail_reset=0.3,
                 payload=2.0, payload_p0=0.25, randomize=True, eval_mode=False, streams=0, randomization=None):
        """streams: 0, the trainer captures one collection graph that steps the robots in turn; n > 0, it captures one
        step graph and one reset graph per robot and replays them on n CUDA streams side by side (parallel_*)."""
        self.lib, self.mdp, self.randomize, self.streams = lib, mdp, randomize, int(streams)
        self.N, self.device, self.world_body = len(world_body), device, world_body
        self.parts = []
        for fam in catalog.families:
            ix = torch.where((world_body >= fam.start) & (world_body < fam.start + len(fam.names)))[0]
            if not len(ix):
                raise ValueError(f"no world assigned to robot {fam.name}")
            self.parts.append((ix, RobotSim(fam, lib, mdp, world_body[ix], device, canonical, capacities[fam.name],
                                            gamma=gamma, fail_reset=fail_reset, payload=payload, payload_p0=payload_p0,
                                            randomize=randomize, eval_mode=eval_mode, randomization=randomization)))
        if len({s.fail_reset for _, s in self.parts}) != 1:
            raise ValueError("robots differ in fail_reset")
        self.order = torch.cat([ix for ix, _ in self.parts])
        self.inverse = self.order.argsort()
        self.sim = GraphSwitch(self.parts)
        self.bin_G, self.bin_fail, self.bin_w_avg = lib.bin_G, lib.bin_fail, lib.bin_w_avg
        self.f = self.merge([s.f + s.motion.offset for _, s in self.parts])
        self.ep_step = self.merge([s.ep_step for _, s in self.parts])
        self.a_prev = self.merge([s.wt.v_to_canonical(s.a_prev, s.world_local) for _, s in self.parts])

    @property
    def num_envs(self):
        return self.N

    def merge(self, parts):
        return torch.cat(parts)[self.inverse]

    def set_act_lag(self, lo, hi, per_episode=False, always=False):
        for _, s in self.parts:
            s.set_act_lag(lo, hi, per_episode, always)

    def state(self):
        states = [s.mdp.canon(s.state()) for _, s in self.parts]
        return tuple(self.merge(x) for x in zip(*states, strict=True))

    @property
    def xi(self):
        return self.merge([s.canonical_xi(s.xi, s.f) for _, s in self.parts])

    def observe(self):
        o = self.mdp.obs(self.state(), self.a_prev, self.xi, self.f)
        return self.mdp.add_noise(o) if self.randomize else o

    def sync_rows(self):
        self.f.copy_(self.merge([s.f + s.motion.offset for _, s in self.parts]))
        self.ep_step.copy_(self.merge([s.ep_step for _, s in self.parts]))
        self.a_prev.copy_(self.merge([s.wt.v_to_canonical(s.a_prev, s.world_local) for _, s in self.parts]))

    @staticmethod
    def _part_step(s, actions):
        """One robot's step_core on its rows' canonical actions; its record in canonical units."""
        keep = s.f, s.ep_step, s.a_prev  # TrackingSim.step_core rebinds these; keep the parts' static tensors
        out = s.step_core(s.wt.v_to_robot(actions, s.world_local))
        for old, new in zip(keep, (s.f, s.ep_step, s.a_prev), strict=True):
            old.copy_(new)
        s.f, s.ep_step, s.a_prev = keep
        rec = {k: out[k] for k in ("done", "term", "r", "cut", "ep_step")}
        rec["f"], rec["xi"] = out["f"] + s.motion.offset, s.canonical_xi(out["xi"], out["f"])
        for k in ("s", "s1"):
            rec[k] = flatten_state(s.mdp.canon(unflatten_state(out[k])))
        rec["a"] = s.wt.v_to_canonical(out["a"], s.world_local)
        rec["a_prev"] = s.wt.v_to_canonical(out["a_prev"], s.world_local)
        return rec

    def step_core(self, actions):
        results = [self._part_step(s, actions[ix]) for ix, s in self.parts]
        self.sync_rows()
        return {k: self.merge([r[k] for r in results]) for k in results[0]}

    def step_tail_masked(self, out):
        if getattr(self.lib, "pooled", False):
            out = self._tail_pooled(out)
            for ix, s in self.parts:
                s.reset_masked(out["done"][ix])
            self.sync_rows()
            return out
        sums = []
        for ix, s in self.parts:
            sums.append(s.step_tail_masked({"done": out["done"][ix], "term": out["term"][ix],
                                            "f": out["f"][ix] - s.motion.offset}))
        self.sync_rows()
        out.update({k: sum(x[k] for x in sums) for k in ("n_done", "ep_len_sum", "ep_ret_norm_sum")})
        return out

    def tail_stats(self, out):
        """step_tail_masked without the resets and the row sync (the parallel collection resets each robot in its own
        graph)."""
        if getattr(self.lib, "pooled", False):
            return self._tail_pooled(out)
        sums = []
        for ix, s in self.parts:
            sums.append(s.tail_stats({"done": out["done"][ix], "term": out["term"][ix],
                                      "f": out["f"][ix] - s.motion.offset}))
        out.update({k: sum(x[k] for x in sums) for k in ("n_done", "ep_len_sum", "ep_ret_norm_sum")})
        return out

    def _tail_pooled(self, out):
        """LibrarySim.step_tail_masked's statistics split in two: every robot's bin observations are added into the
        library's motion-key tables first, the EMA runs once per key, every bin reads its key back, then each robot's
        sums as before (components.library: pooled reset statistics). The resets follow (step_tail_masked)."""
        lib = self.lib
        if not lib.keys_built:  # first call: an uncaptured warm-up step of the trainer
            lib.rebuild_keys()
        nb = lib.bins_per_body
        cap, dev = lib.key_capacity, self.device
        fail_on = self.parts[0][1].fail_reset > 0
        samp = lib.sampling
        hard = prior_on = samp["by_difficulty"]
        track = lib.track_keys
        sG = torch.zeros(cap, device=dev, dtype=lib.KG.dtype)
        cG = torch.zeros(cap, device=dev, dtype=lib.KG.dtype)
        if prior_on:  # each episode's prior: its body's mean live return when it started on an overwritten slot
            sP = torch.zeros(cap, device=dev, dtype=lib.KG.dtype)
            prior_per_bin = lib.live_prior().repeat_interleave(nb)
        if fail_on:
            sF, cF, gK = (torch.zeros(cap, device=dev, dtype=lib.KF.dtype) for _ in range(3))
        keep = []
        for ix, s in self.parts:
            done, term = out["done"][ix], out["term"][ix]
            f = out["f"][ix] - s.motion.offset
            dw = done.float()
            T = s.ep_step.float()
            boot = torch.where(term, 0.0, (s.gamma ** T) * (s.ep_ret / T) / (1 - s.gamma))
            G = s.ep_disc_ret + boot
            off = s.body_lo * nb
            ks = lib.bin_key[off + s.start_bin]
            if prior_on:
                sb = off + s.start_bin
                valid = (dw > 0) & torch.isfinite(G)
                sG.index_add_(0, ks, torch.where(valid, G, 0.0))
                cG.index_add_(0, ks, valid.float())
                sP.index_add_(0, ks, torch.where(valid & lib.bin_overwritten[sb], prior_per_bin[sb], 0.0))
            else:
                sG.index_add_(0, ks, torch.where(dw > 0, G, 0.0))  # NaN * 0 would still be NaN
                cG.index_add_(0, ks, dw)
            local = s.world_body - s.body_lo
            nbod = s.body_hi - s.body_lo
            ending = torch.zeros(nbod, device=dev).index_add_(0, local, dw) > 0
            s.set_ending(ending)
            if fail_on:
                if hard:  # the bin of the frame after the episode's last, within its window
                    fc = f.clamp(min=0, max=s.motion.num_frames - 1)
                    fc = torch.minimum(fc + 1, s.motion.clip_end[s.motion.bin_clip[s.motion.frame_bin[fc]]])
                    fb = s.motion.frame_bin[fc]
                else:
                    fb = s.motion.frame_bin[f.clamp(max=s.motion.num_frames - 1)]
                kf = lib.bin_key[off + fb]
                sF.index_add_(0, kf, torch.where(dw > 0, term.float(), 0.0))
                cF.index_add_(0, kf, dw)
                bin_body = torch.arange(nbod, device=dev).repeat_interleave(nb)
                gK.index_add_(0, lib.bin_key[off: off + nbod * nb], ending[bin_body].float())
            keep.append((s, dw, T))
        if not hard:
            lib.KG.copy_(torch.where(cG > 0, 0.8 * lib.KG + (1 - 0.8) * sG / cG.clamp(min=1), lib.KG))
        if track:
            upd = cG > 0
            lib.Kcount.add_(cG.to(torch.int32))
            lib.Kclock.copy_(torch.where(upd, lib.clock_t, lib.Kclock))
        if hard:
            # a key never observed updates from its episodes' prior (sampling.by_difficulty), else from its value
            # (0 at the start)
            base = torch.where(lib.Kseen, lib.KG, sP / cG.clamp(min=1.0)) if prior_on else lib.KG
            old_w = (1 - cG / lib.Kcount.clamp(min=1)).clamp(max=0.8)
            lib.KG.copy_(torch.where(upd, old_w * base + (1 - old_w) * sG / cG.clamp(min=1.0), lib.KG))
        if track:
            lib.Kseen.copy_(lib.Kseen | upd)
        if prior_on:  # an overwritten bin whose motion was never observed reads its body's mean live return
            k_seen = lib.Kseen[lib.bin_key]
            lib.bin_seen.copy_(k_seen)
            k_G = lib.KG[lib.bin_key]
            prior_out = lib.live_prior(vals=k_G, seen=k_seen).repeat_interleave(nb)
            lib.bin_G.copy_(torch.where(k_seen | ~lib.bin_overwritten, k_G, prior_out))
        else:
            lib.bin_G.copy_(lib.KG[lib.bin_key])
        if fail_on:
            bf = torch.where(gK > 0, lib.KF * 0.999, lib.KF)
            lib.KF.copy_(torch.where(cF > 0, 0.9 * bf + (1 - 0.9) * sF / cF.clamp(min=1), bf))
            lib.bin_fail.copy_(lib.KF[lib.bin_key])
        if prior_on:  # the logged mean return over finite returns only (n_ret: their count)
            sums = []
            for s, dw, T in keep:
                rn = s.ep_ret / (T * MAX_STEP_REWARD)
                ok = (dw > 0) & torch.isfinite(rn)
                sums.append({"n_done": dw.sum(), "n_ret": ok.float().sum(), "ep_len_sum": (T * dw).sum(),
                             "ep_ret_norm_sum": torch.where(ok, rn, 0.0).sum()})
            out.update({k: sum(x[k] for x in sums) for k in ("n_done", "n_ret", "ep_len_sum", "ep_ret_norm_sum")})
            return out
        sums = [{"n_done": dw.sum(), "ep_len_sum": (T * dw).sum(),
                 "ep_ret_norm_sum": (s.ep_ret / (T * MAX_STEP_REWARD) * dw).sum()} for s, dw, T in keep]
        out.update({k: sum(x[k] for x in sums) for k in ("n_done", "ep_len_sum", "ep_ret_norm_sum")})
        return out

    # ------------------------------------------------------------------ parallel collection (streams > 0)
    # The trainer (canonmimic/trainer/train.py, collect_graphed_step) captures: its policy step; one step graph per robot; the
    # merge, replay-buffer write and tail statistics; one reset graph per robot; the row sync. The robots' graphs are
    # replayed on `streams` CUDA streams side by side; each Warp capture uses the same stream as its torch capture.
    def parallel_setup(self, actions):
        import warp as wp

        n = max(1, min(len(self.parts), self.streams))
        self._torch_streams = [torch.cuda.Stream(device=self.device) for _ in range(n)]
        self._warp_streams = [wp.Stream(self.device, cuda_stream=t.cuda_stream) for t in self._torch_streams]
        self._fork = torch.cuda.Event()
        self._joins = [torch.cuda.Event() for _ in range(n)]
        self._part_actions = [actions[ix].detach().clone() for ix, _ in self.parts]
        self._part_done = [torch.zeros(len(ix), dtype=torch.bool, device=self.device) for ix, _ in self.parts]
        for ix, s in self.parts:  # sample_frames' gate tensor exists before any capture reads it
            if getattr(s, "_ending_bodies", None) is None:
                s.set_ending(torch.zeros(s.body_hi - s.body_lo, dtype=torch.bool, device=self.device))

    def parallel_set_actions(self, actions):
        for i, (ix, _) in enumerate(self.parts):
            self._part_actions[i].copy_(actions[ix])

    def parallel_set_done(self, done):
        for i, (ix, _) in enumerate(self.parts):
            self._part_done[i].copy_(done[ix])

    def _capture_parts(self, body):
        """One CUDA graph per robot running body(i, s) on its lane's stream (Warp kernels captured into it)."""
        import warp as wp

        graphs, keep, outs = [], [], []
        n = len(self._torch_streams)
        for i, (_, s) in enumerate(self.parts):
            ts, ws = self._torch_streams[i % n], self._warp_streams[i % n]
            with torch.cuda.stream(ts):  # let the stream's first use happen outside the capture
                self._part_actions[i].sum()
            ts.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=ts, capture_error_mode="thread_local"):
                with wp.ScopedStream(ws, sync_enter=False, sync_exit=False):
                    wp.capture_begin(stream=ws, external=True)
                    try:
                        outs.append(body(i, s))
                    finally:
                        keep.append(wp.capture_end(stream=ws))  # holds the captured kernels' modules
            graphs.append(g)
        torch.cuda.synchronize()
        return graphs, keep, outs

    def _replay_parts(self, graphs):
        main = torch.cuda.current_stream()
        self._fork.record(main)
        for t in self._torch_streams:
            t.wait_event(self._fork)
        n = len(self._torch_streams)
        for i, g in enumerate(graphs):
            with torch.cuda.stream(self._torch_streams[i % n]):
                g.replay()
        for t, e in zip(self._torch_streams, self._joins, strict=True):
            e.record(t)
            main.wait_event(e)

    def parallel_capture_step(self):
        self._step_graphs, self._step_keep, self._step_recs = self._capture_parts(
            lambda i, s: self._part_step(s, self._part_actions[i]))

    def parallel_step(self):
        self._replay_parts(self._step_graphs)

    def parallel_step_out(self):
        """step_core's return value from the robots' step graphs (captured into the trainer's merge graph)."""
        self.sync_rows()
        return {k: self.merge([r[k] for r in self._step_recs]) for k in self._step_recs[0]}

    def parallel_capture_reset(self):
        self._reset_graphs, self._reset_keep, _ = self._capture_parts(lambda i, s: s.reset_masked(self._part_done[i]))

    def parallel_reset(self):
        self._replay_parts(self._reset_graphs)
