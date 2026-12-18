"""Score a checkpoint: play whole motions on any robots in simulation and count the motions that are tracked.

  python -m canonmimic.evaluate CHECKPOINT --robots t2 k1 --out OUT [--clips clips.json] [--worlds 1600]
      [--references REFS]

CHECKPOINT is a ckpt_*.pt or last.pt of canonmimic.trainer.train; the network's sizes, its observations and its recipe
come from the settings stored in it. Robots are names of cards (canonmimic/robots); models that are not in
$CANONMIMIC_DATA/robots are downloaded. The clips of --clips (default configs/heldout_clips.json) are retargeted to
each robot as for the checkpoint's training, by canonmimic.retarget.references, unless that was done before. REFS
instead names motions made otherwise: REFS/<robot>/ with root_pos_w.npy, root_quat_w.npy (wxyz), joint_pos.npy (frames
of all clips one after the other, 50 Hz), motion_ends.npy, motion_names.json, joint_names.json; without --clips, every
clip that all the robots have there is played.

Every clip is played on every robot from its first frame to its last, without domain randomization, noise or pushes,
starting exactly on the reference; nothing ends a clip early. A world plays one clip after another, the longest first.

A clip passes when none of these errors, taken at every frame after the first, exceeds its limit (robot against
reference; the pelvis is the first tracked body of the robot's card):
  supermimic  pelvis height 0.25 m; tilt 0.8 (difference of the z components of gravity in the pelvis frame)
  sonic       pelvis height 0.25 m; pelvis rotation 1 rad; height of each ankle and wrist 0.25 m; distance of each ankle
              0.2 m after the reference is turned by the heading of the rotation from its pelvis to the robot's (as
              SONIC's code: that rotation's quaternion with its x and y parts set to 0, normalized) and moved
              horizontally so that the two pelvises are above each other (its height is kept)
The limits and the formulas of the errors are those of SONIC's code (GR00T-WholeBodyControl: its evaluation
terminations, and for the ankle distance the training terminations of its released checkpoint, onto which they are
merged); robot and reference are compared at the same moment, the state after a step against the reference frame of that
moment (SONIC's code compares it with the frame of one step earlier, and places that frame's ankles with the robot's
pelvis from before the step). A clip with a non-finite state fails both. The program prints the first rule, the one of
the published numbers; both are in its files. return is the reward up to the first frame that breaks the supermimic
rule, divided by the largest reward the whole clip could give: the trainer's tracking terms with the action-rate penalty
on the network's outputs and without the foot-contact term (the paper's reward), with the widths of the checkpoint's
training (std_scale, wrist_kernel, wrist_std_mult). The shipped recipes share them, so their returns compare.

OUT/clips.csv: one row per robot and clip with the largest errors, written as the clips end. OUT/summary.json, written
last: clips and passes per robot. The simulation on a GPU does not repeat exactly: a second run changes the verdict of a
clip that is close to a limit (about 1 clip in 100; more on a robot that stands on mesh feet)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from canonmimic.launch import check_driver
from canonmimic.recipe_file import bodies_dir, recorded
from canonmimic.robots.download import download, downloaded
from canonmimic.interface.rotations import mat_to_quat, mm3, mv3

ROOT = Path(__file__).resolve().parents[2]
POINTS = [0, 3, 6, 10, 13]  # tracked roles: pelvis, left ankle, right ankle, left wrist, right wrist
ERRORS = ("pelvis_height", "tilt", "pelvis_rotation", "left_ankle_height", "right_ankle_height", "left_wrist_height",
          "right_wrist_height", "left_ankle_distance", "right_ankle_distance")
INF = math.inf
LIMITS = {"supermimic": (0.25, 0.8, INF, INF, INF, INF, INF, INF, INF),
          "sonic": (0.25, INF, 1.0, 0.25, 0.25, 0.25, 0.25, 0.2, 0.2)}
RULE = "supermimic"
FIELDS = ("root_pos_w", "root_quat_w", "joint_pos")
COLUMNS = ("robot", "clip", "frames", *(c for rule in LIMITS for c in (rule, f"{rule}_fail_frame")), "return", "finite",
           *ERRORS)
DELAYS = range(0, 25, 5)  # milliseconds, whole physics steps
DELAY_HELP = ("every joint command but a clip's first reaches the motors this many ms late, as on a real robot "
              "(0, 5, 10, 15 or 20; default: 0)")
PORTION = 64  # clips written into the library at once; more need more GPU memory for a moment
FRICTION = 1.0  # sliding friction of every part of the robot in a test: trainer.dr.EVAL_FRICTION; canonmimic.play too


class References:
    """The retargeted clips of one robot."""

    def __init__(self, folder: Path):
        self.names = json.loads((folder / "motion_names.json").read_text())
        self.joints = json.loads((folder / "joint_names.json").read_text())
        ends = np.load(folder / "motion_ends.npy")
        self.span = dict(zip(self.names, zip(np.r_[0, ends[:-1]].tolist(), ends.tolist())))
        self.arrays = {k: np.load(folder / f"{k}.npy", mmap_mode="r") for k in FIELDS}

    def length(self, clip: str) -> int:
        a, b = self.span[clip]
        return b - a

    def windows(self, clips: list[str], length: int) -> dict[str, np.ndarray]:
        """The clips as windows of `length` frames, padded with their last frame."""
        out = {}
        for k, x in self.arrays.items():
            w = np.empty((len(clips), length, x.shape[1]), np.float32)
            for i, clip in enumerate(clips):
                a, b = self.span[clip]
                w[i, : b - a], w[i, b - a:] = x[a:b], x[b - 1]
            out[k] = w
        return out


def heading(R) -> torch.Tensor:
    """The heading of rotations [..., 3, 3] as SONIC computes it (gear_sonic.trl.utils.torch_transform.get_heading_q, then
    a quaternion rotation of a vector): the quaternion with its x and y parts set to 0 and divided by its norm (at least
    1e-9), applied as a rotation about z."""
    q = mat_to_quat(R)
    n = torch.sqrt(q[..., 0] ** 2 + q[..., 3] ** 2).clamp(min=1e-9)
    w, z = q[..., 0] / n, q[..., 3] / n
    c, s = 1 - 2 * z * z, 2 * w * z
    o, one = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack((c, -s, o, s, c, o, o, o, one), -1).reshape(R.shape[:-2] + (3, 3))


def tracking_errors(P, R, refP, refR) -> torch.Tensor:
    """[worlds, len(ERRORS)] from the POINTS' positions [worlds, 5, 3] and the pelvis rotations [worlds, 3, 3]."""
    height = (P[..., 2] - refP[..., 2]).abs()
    tilt = (R[:, 2, 2] - refR[:, 2, 2]).abs()
    dot = (mat_to_quat(R) * mat_to_quat(refR)).sum(-1).abs()
    rotation = 2 * torch.arccos(dot.clamp(max=1.0))
    turn = heading(mm3(R, refR.transpose(-1, -2)))
    ankles = mv3(turn.unsqueeze(1), refP[:, 1:3] - refP[:, :1])
    at = torch.cat((P[:, :1, :2], refP[:, :1, 2:]), -1)  # the robot's pelvis at the reference's height
    distance = (at + ankles - P[:, 1:3]).norm(dim=-1)
    return torch.cat((height[:, :1], tilt[:, None], rotation[:, None], height[:, 1:], distance), -1)


def window_length(longest: int) -> int:
    """The shortest window that holds the longest clip and one held frame behind it, and that MotionLib reads back
    with the same number of frames. Every clip so ends as in canonmimic.play: its last frame held, the speed going to
    zero."""
    from canonmimic.trainer.mdp import CONTROL_DT

    n = longest + 1
    while int(np.floor((n - 1) / (1 / CONTROL_DT) / CONTROL_DT)) + 1 != n:
        n += 1
    return n


def delay_steps(milliseconds: int) -> int:
    from canonmimic.trainer.env import PHYSICS_DT

    return round(milliseconds / (1000 * PHYSICS_DT))


class Player:
    """The robots' simulators, a motion library with one slot per clip being played, and the policy."""

    def __init__(self, checkpoint: Path, args: argparse.Namespace, robots: list[str], slots: int, length: int,
                 device: str, data=None):
        import canonmimic.trainer.networks as networks
        import canonmimic.interface.rotations as rotations
        from canonmimic.trainer.mdp import CONTROL_DT, MAX_STEP_REWARD, RewardCfg

        from canonmimic.components.actor import Actor
        from canonmimic.components import build_catalog, canonical_spec
        from canonmimic.components.context import XiLayout
        from canonmimic.components.fk import BodyFK
        from canonmimic.components.library import Library
        from canonmimic.components.mdp import TrackingMDP
        from canonmimic.components.sim import MixedSim

        networks.AMP_DTYPE = None  # float32, also for a policy trained with --amp bf16
        networks.RunningNorm.no_sync = True
        rotations.ELEMENTWISE = True
        from canonmimic.components.recipe import CONTACT_CAPACITY as capacity
        self.catalog, g1 = build_catalog({"robots": robots, "bodies_per_robot": 1}, device, data)
        spec = canonical_spec(g1, tuple(capacity))
        self.kin = BodyFK(self.catalog.families, device)
        self.kin.body_names = list(spec.tracked_bodies)
        self.slots, self.length, self.device = slots, length, device
        self.lib = Library(self.catalog.names, self.catalog.tr, slots, length, args.buffer_steps, device, self.kin,
                           div_k=0, lazy=True)
        self.lib.set_interface(args.interface, spec.tracked_bodies, args.obs_err)
        layout = XiLayout(spec, device, catalog=self.catalog)
        rc, s = RewardCfg(), args.std_scale
        reward = RewardCfg(body_pos_std=rc.body_pos_std * s, body_ori_std=rc.body_ori_std * s,
                           root_pos_std=rc.root_pos_std * s, root_ori_std=rc.root_ori_std * s,
                           w_wrist=args.wrist_kernel, wrist_std=rc.body_pos_std * s * args.wrist_std_mult)
        self.mdp = TrackingMDP(self.kin, self.lib, torch.tensor(spec.default_joint_pos_list(), device=device),
                               layout.dim, spec.sensing, reward, catalog=self.catalog)
        self.mdp.feet = [3, 6]
        self.max_reward = MAX_STEP_REWARD + args.wrist_kernel * CONTROL_DT
        self.frames, self.hist = args.goal_frames, args.hist
        self.policy = Actor(self.mdp.obs_dim, self.lib.goal_dim(self.frames), spec.num_joints, hist=self.hist,
                            catalog=self.catalog, body_capacity=len(robots),
                            **networks.policy_kwargs(vars(args), spec)).to(device)
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.policy.load_state_dict(ck["pi"], strict=True)
        self.policy.eval()
        self.iteration = ck.get("iteration")
        self.mdp.reward, self.mdp.termination, self.mdp.obs = (torch.compile(f) for f in (
            self.mdp.reward, self.mdp.termination, self.mdp.obs))
        self.lib.goal = torch.compile(self.lib.goal)
        n = len(robots)
        self.body = torch.arange(n, device=device).repeat_interleave(slots)
        self.slot = torch.arange(slots, device=device).repeat(n)
        self.first_frame = (self.body * slots + self.slot) * length
        self.kinematics = self.kin.bind(self.body)
        self.sim_args = (self.catalog, self.lib, self.mdp, self.body, device, spec,
                         {r: tuple(capacity) for r in robots})
        self.sim_kw = dict(gamma=args.gamma, fail_reset=0.0, payload=args.wrist_payload, payload_p0=args.payload_p0,
                           randomize=False, eval_mode=True)
        self.env = None
        self.command_lag = 0  # physics steps
        self.history = torch.zeros(len(self.body), self.hist, self.mdp.obs_dim, device=device)
        self.mixed_sim = MixedSim

    def load(self, slots: list[int], clips: list[str], references: dict[str, References]):
        """Write the clips into the slots, for every robot."""
        for b, name in enumerate(self.catalog.names):
            ref = references[name]
            if ref.joints != list(self.catalog.joints[b]):
                raise ValueError(f"{name}: the references' joints {ref.joints} are not the model's")
            for i in range(0, len(clips), PORTION):
                part, at = clips[i:i + PORTION], slots[i:i + PORTION]
                self.lib.write(b, at, self.lib.derive(b, ref.windows(part, self.length), len(part)), part)

    def start(self, slots: list[int]):
        """Put the worlds of these slots on the first frame of their clips."""
        if self.env is None:
            self.env = self.mixed_sim(*self.sim_args, **self.sim_kw)
            self.env.set_act_lag(self.command_lag, self.command_lag, always=True)
        pick = torch.isin(self.slot, torch.as_tensor(slots, device=self.device))
        for ix, sim in self.env.parts:
            worlds = torch.where(pick[ix])[0]
            sim.reset(worlds, self.first_frame[ix][worlds] - sim.motion.offset)
        self.env.sync_rows()

    def errors(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Tracking errors of every world's current state, and whether the state is finite."""
        state, f, lib = self.env.state(), self.env.f, self.lib
        P, R = self.kinematics.forward(*state, POINTS, need_vel=False)[:2]
        refP, refR = self.kinematics.forward(lib.root_p[f], lib.root_R[f], None, None, lib.q[f], None, POINTS,
                                             need_vel=False)[:2]
        finite = torch.stack([x.flatten(1).isfinite().all(-1) for x in state]).all(0)
        return tracking_errors(P, R[:, 0], refP, refR[:, 0]), finite

    def step(self) -> torch.Tensor:
        """One policy step of every world; the reward of each."""
        o = self.env.observe()
        fresh = (self.env.ep_step == 0)[:, None, None]
        newest = o.unsqueeze(1)
        self.history = torch.where(fresh, newest.expand_as(self.history), torch.cat((self.history[:, 1:], newest), 1))
        action = self.policy(self.history, self.lib.goal(self.env.f, self.frames)).clamp(-20, 20)
        return self.env.step_core(action)["r"]


@torch.no_grad()
def evaluate(player: Player, clips: list[str], references: dict[str, References],
             write=lambda rows: None) -> list[dict]:
    """One row per robot and clip; ``write`` gets the rows of the clips that end at the same step."""
    robots, K, device = player.catalog.names, player.slots, player.device
    length = {c: references[robots[0]].length(c) for c in clips}
    waiting = deque(sorted(clips, key=lambda c: -length[c]))
    playing = {}  # slot -> [clip, step it started at, counted]
    limits = {k: torch.tensor(v, device=device) for k, v in LIMITS.items()}
    n = len(robots) * K
    worst = torch.zeros(n, len(ERRORS), device=device)
    fail = {k: torch.full((n,), -1, device=device) for k in LIMITS}
    total, frame = torch.zeros(n, device=device), torch.zeros(n, dtype=torch.long, device=device)
    bad = torch.zeros(n, dtype=torch.bool, device=device)
    rows, todo, k, t0 = [], len(clips), 0, time.time()
    free = list(range(K))
    while todo:
        if free:
            fresh = []
            for s in free:
                if waiting:
                    playing[s] = [waiting.popleft(), k, True]
                    fresh.append(s)
                elif s in playing:  # nothing left for this slot: play its clip again, not counted
                    playing[s] = [playing[s][0], k, False]
                else:  # fewer clips than slots
                    playing[s] = [clips[0], k, False]
                    fresh.append(s)
            if fresh:
                player.load(fresh, [playing[s][0] for s in fresh], references)
            player.start(free)
            at = torch.isin(player.slot, torch.as_tensor(free, device=device))
            worst[at], total[at], frame[at], bad[at] = 0.0, 0.0, 0, False
            for v in fail.values():
                v[at] = -1
        err, finite = player.errors()
        bad |= ~finite
        later = frame > 0
        worst = torch.where(later[:, None], torch.fmax(worst, err), worst)
        for rule, v in fail.items():
            broken = later & ((err > limits[rule]).any(-1) | ~finite)
            fail[rule] = torch.where((v < 0) & broken, frame, v)
        free = [s for s, (clip, start, _) in playing.items() if k - start == length[clip] - 1]
        done = [s for s in free if playing[s][2]]
        if done:
            at = torch.cat([b * K + torch.as_tensor(done, device=device) for b in range(len(robots))])
            table = torch.cat((worst[at], total[at, None], bad[at, None].float()), -1).cpu().numpy()
            first = {rule: v[at].tolist() for rule, v in fail.items()}
            ended = []
            for i in range(len(at)):
                clip = playing[done[i % len(done)]][0]
                row = {"robot": robots[i // len(done)], "clip": clip, "frames": length[clip]}
                for rule in LIMITS:
                    row[rule], row[f"{rule}_fail_frame"] = int(first[rule][i] < 0), first[rule][i]
                row["return"] = round(float(table[i, -2]) / (player.max_reward * max(length[clip] - 1, 1)), 6)
                row["finite"] = int(table[i, -1] == 0)
                row.update({e: round(float(x), 6) for e, x in zip(ERRORS, table[i])})
                ended.append(row)
            write(ended)
            rows += ended
            todo -= len(done)
        if not todo:
            break
        reward = player.step()
        total += torch.where(fail["supermimic"] < 0, reward, 0.0)
        frame += 1
        k += 1
        if k % 500 == 0:
            print(f"[evaluate] step {k}: {len(clips) - todo} of {len(clips)} clips ({time.time() - t0:.0f} s)",
                  flush=True)
    return rows


def summarize(rows: list[dict]) -> dict:
    out = {}
    for robot in [*dict.fromkeys(r["robot"] for r in rows), "all"]:
        mine = [r for r in rows if robot in ("all", r["robot"])]
        out[robot] = {"clips": len(mine), **{rule: sum(r[rule] for r in mine) for rule in LIMITS},
                      "mean_return": round(float(np.mean([r["return"] for r in mine])), 4),
                      "not_finite": sum(not r["finite"] for r in mine)}
    return out


def summary_of(checkpoint: Path, iteration: int, folders: dict, data: Path, clips: Path | None, command_delay: int,
               seconds: float, rows: list[dict]) -> dict:
    """OUT/summary.json: the reference folders named relative to the data folder, else to the checkout, else by name,
    and what made them (each folder's made_from.json: corrections, clip list, robot and retargeter hashes, GPU; None
    for a folder made otherwise); the clip list (None: every clip the references share); the checkpoint relative to
    the checkout, else by name (its sha256 beside it)."""
    made = {r: json.loads((f / "made_from.json").read_text()) if (f / "made_from.json").is_file() else None
            for r, f in folders.items()}
    return {"checkpoint": recorded(checkpoint), "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "iteration": iteration, "references": {r: recorded(f, data, ROOT) for r, f in folders.items()},
            "made_from": made, "clips": recorded(clips) if clips else None, "command_delay_ms": command_delay,
            "seconds": round(seconds), "robots": summarize(rows)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--robots", nargs="+", required=True, help="robot cards (canonmimic/robots)")
    ap.add_argument("--clips", type=Path, help="JSON list of clip names (default: configs/heldout_clips.json, or with "
                    "--references every clip there)")
    ap.add_argument("--references", type=Path, help="a folder with one folder of motions per robot, made otherwise "
                    "(default: the references of canonmimic.retarget.references for the checkpoint, made if missing)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--worlds", type=int, default=1600, help="worlds over all robots; fewer need less GPU memory")
    ap.add_argument("--data", type=Path, help="the robots' models (default: $CANONMIMIC_DATA, else data)")
    ap.add_argument("--command-delay", type=int, choices=DELAYS, default=0, metavar="MS", help=DELAY_HELP)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists: name a new folder with --out")
    if a.device.startswith("cuda"):
        check_driver()
    data = a.data or Path(os.environ.get("CANONMIMIC_DATA", "data"))
    train_args = torch.load(a.checkpoint, map_location="cpu", weights_only=False)["args"]
    if a.references is None:
        from canonmimic.retarget.references import make

        recipe = train_args.get("recipe")
        if recipe is None:
            raise SystemExit(f"{a.checkpoint} holds no recipe: name the motions to play with --references")
        a.clips = a.clips or ROOT / "configs" / "heldout_clips.json"
        folders = make(a.robots, a.clips, recipe["retarget"]["corrections"], data, bodies_dir(recipe))
    else:
        folders = {r: a.references / r for r in a.robots}
    references = {r: References(folders[r]) for r in a.robots}
    common = set.intersection(*(set(v.span) for v in references.values()))
    clips = json.loads(a.clips.read_text()) if a.clips else [c for c in references[a.robots[0]].names if c in common]
    if not a.clips:
        every = set().union(*(v.span for v in references.values()))
        print(f"[evaluate] {len(clips)} clips; {len(every) - len(clips)} more are not there for every robot",
              flush=True)
    if len(set(clips)) != len(clips):
        raise SystemExit(f"{a.clips} names a clip twice")
    missing = [c for c in clips if c not in common]
    if missing or not clips:
        raise SystemExit(f"{len(missing)} of {len(clips)} clips are not in every robot's references: {missing[:3]}")
    uneven = [c for c in clips if len({v.length(c) for v in references.values()}) != 1]
    if uneven:
        raise SystemExit(f"{len(uneven)} clips differ in length between the robots: {uneven[:3]}")
    a.out.mkdir(parents=True)
    slots = max(2, min(a.worlds // len(a.robots), len(clips)))
    longest = max(references[a.robots[0]].length(c) for c in clips)
    torch.manual_seed(0)
    t0 = time.time()
    absent = [r for r in a.robots if not downloaded(r, data / "robots")]
    if absent:
        download(absent, data / "robots", donors=False)
    player = Player(a.checkpoint, argparse.Namespace(**train_args), a.robots, slots, window_length(longest), a.device,
                    data)
    player.command_lag = delay_steps(a.command_delay)
    print(f"[evaluate] iteration {player.iteration}: {len(a.robots)} robots x {len(clips)} clips on {slots} worlds each "
          f"({time.time() - t0:.0f} s to build)", flush=True)
    with open(a.out / "clips.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()

        def write(rows):
            w.writerows(rows)
            f.flush()

        rows = evaluate(player, clips, references, write)
    summary = summary_of(a.checkpoint, player.iteration, folders, data, a.clips, a.command_delay, time.time() - t0,
                         rows)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    for robot, s in summary["robots"].items():
        print(f"{robot:16s} passed {s[RULE]} of {s['clips']} clips ({100 * s[RULE] / s['clips']:.1f} %), "
              f"return {s['mean_return']:.3f}", flush=True)


if __name__ == "__main__":
    main()
