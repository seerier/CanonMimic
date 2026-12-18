"""Play reference motions with an exported policy in MuJoCo (the C library, on the CPU).

  python -m canonmimic.play t2.onnx [--clips clips.json] [--out clips.csv] [--video FOLDER] [--references REFS]
  python -m canonmimic.play g1.onnx --references assets/motions/everyday/g1 [--clips "walk*"]

t2.onnx is a file of canonmimic.export. Without --references it plays the clips of --clips clips.json (default
configs/heldout_clips.json) as canonmimic.evaluate retargeted that list for the policy's training
($CANONMIMIC_DATA/references, canonmimic.retarget.references); REFS names another folder of that program or of
PartyMimic's motion files (.npz) of the robot. It stops when the robot's card values or model file changed since the
export.
The program does what a robot's controller does: every 0.02 s it hands the file the joint positions and velocities, the
attitude and the gyroscope, and the next reference frames, and gives the answer to the joints' PD controllers. A clip
starts exactly on the reference and is played to its end. It passes when the pelvis kept to the reference's height and
tilt all the way (the "supermimic" rule of canonmimic.evaluate); the file of --out also has the stricter "sonic" rule
and the largest errors. Robot, floor and physics settings are those of canonmimic.evaluate (every part of the robot
slides with friction 1, inside the training's range); it uses MuJoCo Warp on the GPU, so the two programs agree on
nearly all clips, not on all.

--still-wrists plays the references with straight, still wrists. The recipes train on motions of this package's
retargeter, which hardly turns the wrists; such a policy may fall on motions of other retargeters that do.

--stop S plays S more seconds after each clip: the reference turns in 1 s from the clip's last frame to the same frame
with level soles (each ankle turned as in the robot's standing pose, the card's start pose) and stays there. The errors
and the verdict then cover the stop too. A robot's controller can end a motion the same way (with_stop). It is meant
for motions that end standing still on both feet: the robot then holds that stand. A clip whose last frame is not such a
stand (still moving, one foot up, sitting or lying) gets a warning, and its stop holds that frame anyway; a robot may
fall there. The test is the one the training uses for frames a reference may hold at, plus an upright pelvis
(stand_check).

--video writes <robot>_<clip>.mp4 per clip, the reference drawn transparent at the robot's horizontal position;
--global-reference draws it where it is in the room. On a machine without a display (a server, a job) it draws off screen
with EGL, which needs the system library libEGL; MUJOCO_GL chooses another way."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from fnmatch import fnmatchcase
from pathlib import Path
from types import SimpleNamespace

if "--video" in sys.argv and not any(os.environ.get(v) for v in ("MUJOCO_GL", "DISPLAY", "WAYLAND_DISPLAY")):
    os.environ["MUJOCO_GL"] = "egl"  # no display: draw off screen. MuJoCo reads this when it is imported
try:
    import mujoco
except (AttributeError, ImportError) as error:  # what PyOpenGL raises without the library that MUJOCO_GL asks for
    raise SystemExit(f"MuJoCo does not start with MUJOCO_GL={os.environ.get('MUJOCO_GL', '')}: {error}\n"
                     "On Ubuntu, egl needs: sudo apt install libegl1 libegl-mesa0") from error
import numpy as np
import torch

from canonmimic.evaluate import (DELAY_HELP, DELAYS, ERRORS, FRICTION, LIMITS, POINTS, RULE, References, delay_steps,
                                 tracking_errors)
from canonmimic.components.library import STILL_JOINT, STILL_ROOT, STILL_TURN
from canonmimic.retarget import references as made
from canonmimic.interface.joints import SLOTS
from canonmimic.trainer.env import DECIMATION, PHYSICS_DT, make_scene_cfg, make_sim
from canonmimic.trainer.motion import CONTROL_DT

COLUMNS = ("robot", "clip", "frames", *LIMITS, *ERRORS, "drift")
SIZE, FPS, GHOST = (1280, 720), 25, (0.12, 0.47, 0.98, 0.3)
BROKEN = (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL, mujoco.mjtWarning.mjWARN_BADQACC)


def paint(spec: mujoco.MjSpec):
    """The look of the videos: a light sky and floor, one sun. Changes no physics."""
    for t in list(spec.textures):
        if t.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:  # some robots' models bring their own
            spec.delete(t)
        elif t.name == "groundplane":
            t.rgb1, t.rgb2, t.markrgb = [0.80, 0.82, 0.845], [0.70, 0.725, 0.755], [0.64, 0.67, 0.70]
    for m in spec.materials:
        if m.name == "groundplane":
            m.reflectance = 0.06
    for light in spec.lights:
        if light.name == "sun":
            light.mode, light.pos = mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM, [0.0, 0.0, 3.0]  # goes with the robot
            light.dir, light.diffuse, light.specular = [0.0, 0.0, -1.0], [0.55] * 3, [0.1] * 3
        else:
            light.active = False
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.97, 0.975, 0.985], rgb2=[0.80, 0.85, 0.92], width=256, height=1536)
    look = spec.visual
    look.global_.offwidth, look.global_.offheight = SIZE
    look.quality.shadowsize, look.quality.offsamples = 4096, 8
    look.headlight.ambient, look.headlight.diffuse, look.headlight.specular = [0.35] * 3, [0.3] * 3, [0.1] * 3
    look.rgba.haze = [0.93, 0.95, 0.97, 1.0]


class Robot:
    """The robot on a floor in MuJoCo, its joints in the order of the reference files."""

    def __init__(self, name: str, joints: list[str], data: Path):
        from canonmimic.robots import get
        from canonmimic.robots.robot import build
        from mjlab.scene import Scene

        card = self.card = get(name)
        cfg = build(card, data / "robots", data / "models").entity_cfg(0)
        scene = Scene(make_scene_cfg(SimpleNamespace(robot_cfg=lambda: cfg), 1), device="cpu")
        paint(scene.spec)
        m = self.model = scene.compile()
        make_sim(SimpleNamespace(njmax=None, nconmax=None)).mujoco.apply(m)
        own = [b for b in range(m.nbody) if m.body(b).name.startswith("robot/")]
        m.geom_friction[np.isin(m.geom_bodyid, own), 0] = FRICTION  # as canonmimic.evaluate
        self.data, self.ghost = mujoco.MjData(m), mujoco.MjData(m)
        ids = [m.joint(f"robot/{j}").id for j in joints]
        self.qpos, self.qvel = m.jnt_qposadr[ids], m.jnt_dofadr[ids]
        self.limits = m.jnt_range[ids]
        self.points = [m.body(f"robot/{card.tracked[i]}").id for i in POINTS]
        motor = {int(m.actuator_trnid[a, 0]): a for a in range(m.nu)}
        self.motor = np.array([motor[j] for j in ids])
        self.position_motor = m.actuator_biastype[self.motor] == mujoco.mjtBias.mjBIAS_AFFINE
        acts = cfg.articulation.actuators
        act = [next(a for a in acts if any(re.fullmatch(p, j) for p in a.target_names_expr)) for j in joints]
        self.kp, self.kd, self.limit = (np.array([getattr(a, k) for a in act]) for k in
                                        ("stiffness", "damping", "effort_limit"))
        self.stall = np.array([getattr(a, "saturation_effort", np.inf) for a in act])
        self.free_speed = np.array([getattr(a, "velocity_limit", np.inf) for a in act])
        self.command_lag, self.sent = 0, None  # physics steps by which a command is late; the command before
        self.start_q = np.array([next((float(v) for k, v in (cfg.init_state.joint_pos or {}).items()
                                       if re.fullmatch(k, j)), 0.0) for j in joints])  # the card's start pose
        self.joints, self.feet = joints, None

    def _feet(self):
        """Per foot: its tracked body, its ankle pitch and roll joints (indices into the joints, None where the robot
        has none), and the world's up and forward axes in the foot's frame in the start pose, pelvis upright."""
        if self.feet is None:
            d = self.ghost
            self.place(d, np.zeros(3), np.array([1.0, 0, 0, 0]), self.start_q)
            mujoco.mj_kinematics(self.model, d)
            self.feet = []
            for side, b in zip(("left", "right"), self.points[1:3]):
                ankle = [self.card.joint_map.joint(f"{side}_ankle_{k}_joint") for k in ("pitch", "roll")]
                R = d.xmat[b].reshape(3, 3).T
                self.feet.append((b, [self.joints.index(j) if j in self.joints else None for j in ankle],
                                  R @ np.array([0, 0, 1.0]), R @ np.array([1.0, 0, 0])))
        return self.feet

    def level_feet(self, pos, quat, q) -> np.ndarray:
        """q with each foot's ankle pitch and roll changed (within their ranges) so that the foot is turned as in the
        start pose: its sole level. With one ankle joint, the foot's forward axis (pitch) or sideways axis (roll) is
        made horizontal. Newton steps on the angles."""
        q, d = np.array(q, np.float64), self.ghost
        for b, (pitch, roll), up, fwd in self._feet():
            idx = [i for i in (pitch, roll) if i is not None]
            if not idx:
                continue

            def tilt(x):
                q[idx] = x
                self.place(d, pos, quat, q)
                mujoco.mj_kinematics(self.model, d)
                M = d.xmat[b].reshape(3, 3)
                if len(idx) == 2:
                    return (M @ up)[:2]  # the standing pose's up points up
                return np.array([(M @ (fwd if pitch is not None else np.cross(up, fwd)))[2]])

            x = q[idx].copy()
            for _ in range(30):
                r = tilt(x)
                if np.abs(r).max() < 1e-6:
                    break
                J = np.stack([(tilt(x + e) - r) / 1e-5 for e in np.eye(len(idx)) * 1e-5], 1)
                x = np.clip(x - np.linalg.lstsq(J, r, rcond=None)[0], *self.limits[idx].T)
            q[idx] = x
        return q

    def place(self, data, pos, quat, q):
        data.qpos[:3], data.qpos[3:7], data.qpos[self.qpos] = pos, quat, q

    def reset(self, pos, quat, q, lin_vel, ang_vel, qd):
        """lin_vel in the world, ang_vel in the root frame."""
        mujoco.mj_resetData(self.model, self.data)
        self.place(self.data, pos, quat, np.clip(q, *self.limits.T))
        self.data.qvel[:3], self.data.qvel[3:6], self.data.qvel[self.qvel] = lin_vel, ang_vel, qd
        self.sent = None

    def measure(self) -> dict[str, np.ndarray]:
        d = self.data
        return {"joint_pos": d.qpos[self.qpos], "joint_vel": d.qvel[self.qvel], "root_quat": d.qpos[3:7],
                "root_ang_vel": d.qvel[3:6]}

    def curve(self, torque, v):
        """The torque a motor with a torque-speed curve gives at speed v (mjlab's dc_motor_clip). Above the no-load
        speed it brakes."""
        fastest = self.free_speed * (1 + self.limit / self.stall)
        v = np.clip(v, -fastest, fastest) / self.free_speed
        low, top = np.maximum(self.stall * (-1 - v), -self.limit), np.minimum(self.stall * (1 - v), self.limit)
        return np.clip(torque, low, top)

    def step(self, target):
        """One control step. The first command_lag of its physics steps still follow the command before."""
        late = 0 if self.sent is None else self.command_lag
        for command, steps in ((self.sent, late), (target, DECIMATION - late)):
            if steps:
                self.move(command, steps)
        self.sent = target

    def move(self, target, steps):
        """Physics steps with the motors' own PD controller, or, for a motor with a torque-speed curve, its torque."""
        d = self.data
        for _ in range(steps):
            v = d.qvel[self.qvel]
            torque = self.curve(self.kp * (target - d.qpos[self.qpos]) - self.kd * v, v)
            d.ctrl[self.motor] = np.where(self.position_motor, target, torque)
            mujoco.mj_step(self.model, d)

    def frames(self, data) -> tuple[torch.Tensor, torch.Tensor]:
        """Positions of the scored bodies and the pelvis rotation, each with a leading dimension of one."""
        mujoco.mj_kinematics(self.model, data)
        return (torch.tensor(data.xpos[self.points])[None], torch.tensor(data.xmat[self.points[0]]).view(1, 3, 3))


class Video:
    """The robot and its reference, seen from a camera that follows the pelvis. The reference is drawn at the robot's
    horizontal position, or where it really is with `global_reference`."""

    def __init__(self, robot: Robot, path: Path, global_reference: bool = False):
        import imageio_ffmpeg
        import mediapy

        mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())  # works without an ffmpeg on the machine
        self.robot, self.global_reference = robot, global_reference
        try:
            self.renderer = mujoco.Renderer(robot.model, SIZE[1], SIZE[0])
        except mujoco.FatalError as error:
            raise SystemExit(f"--video: MuJoCo cannot draw here: {error}\n"
                             "Without a display, set MUJOCO_GL=egl (Ubuntu: sudo apt install libegl1 libegl-mesa0)") from error
        self.option, self.camera = mujoco.MjvOption(), mujoco.MjvCamera()
        self.camera.distance, self.camera.azimuth, self.camera.elevation = 3.0, 135, -8
        self.writer = mediapy.VideoWriter(str(path), (SIZE[1], SIZE[0]), fps=FPS)
        self.writer.__enter__()

    def add(self):
        r, scene = self.robot, self.renderer.scene
        self.camera.lookat[:] = r.data.xpos[r.points[0]]
        mujoco.mj_camlight(r.model, r.data)  # places the lights; the first frame comes before any step
        self.renderer.update_scene(r.data, self.camera, self.option)
        first = scene.ngeom
        mujoco.mjv_addGeoms(r.model, r.ghost, self.option, mujoco.MjvPerturb(), mujoco.mjtCatBit.mjCAT_DYNAMIC, scene)
        pelvis = r.points[0]
        shift = 0.0 if self.global_reference else r.data.xpos[pelvis][:2] - r.ghost.xpos[pelvis][:2]
        for g in scene.geoms[first:scene.ngeom]:
            g.rgba[:] = GHOST
            g.pos[:2] += shift
        self.writer.add_image(self.renderer.render())

    def close(self):
        self.writer.__exit__(None, None, None)
        self.renderer.close()


class MotionFiles(References):
    """A folder of PartyMimic's motion files: one <clip>.npz per clip, the joints in the order of the robot's model."""

    def __init__(self, folder: Path, joints: list[str]):
        self.names, self.joints, self.span, start = [], joints, {}, 0
        parts = {"root_pos_w": [], "root_quat_w": [], "joint_pos": []}
        for path in sorted(folder.glob("*.npz")):
            with np.load(path) as clip:
                if round(1 / float(clip["fps"][0]), 6) != CONTROL_DT:
                    raise SystemExit(f"{path.name}: {float(clip['fps'][0]):g} frames per second, not 50")
                n = clip["joint_pos"].shape[1]
                if n != len(joints):
                    hint = (" (motion files fit one model: these are for the 28-joint RP1 of tools/one_robot)"
                            if folder.name == "rp1" and n == 28 else "")
                    raise SystemExit(f"{path} has {n} joints, the policy's robot {len(joints)}{hint}")
                for key, value in zip(parts, (clip["body_pos_w"][:, 0], clip["body_quat_w"][:, 0], clip["joint_pos"])):
                    parts[key].append(value)
            end = start + len(parts["joint_pos"][-1])
            self.names.append(path.stem)
            self.span[path.stem], start = (start, end), end
        self.arrays = {key: np.concatenate(values) for key, values in parts.items()}


def load_references(folder: Path, robot: str, joints: list[str]) -> References:
    if any(folder.glob("*.npz")):
        return MotionFiles(folder, joints)
    references = References(folder if (folder / "motion_names.json").is_file() else folder / robot)
    if references.joints != joints:
        raise SystemExit("the references' joints are not the policy's")
    return references


def straighten_wrists(references: References, joint_map) -> None:
    """Set the wrist joints of every frame to their canonical zero."""
    q = references.arrays["joint_pos"] = np.array(references.arrays["joint_pos"])
    for slot in SLOTS:
        if "_wrist_" in slot and joint_map.joint(slot) in references.joints:
            q[:, references.joints.index(joint_map.joint(slot))] = joint_map.offset.get(slot, 0.0)


def rotvec(q0, q1) -> np.ndarray:
    """The turn from q0 to q1 (wxyz) as a rotation vector in the frame of q0."""
    back, turn, out = np.zeros(4), np.zeros(4), np.zeros(3)
    mujoco.mju_negQuat(back, q0)
    mujoco.mju_mulQuat(turn, back, q1)
    mujoco.mju_quat2Vel(out, turn, 1.0)
    return out


def stand_check(robot: Robot, clip: dict[str, np.ndarray], margin: float = 0.015, foot_speed: float = 0.5,
                upright: float = 0.8, lean_deg: float = 30.0) -> str:
    """'' when the clip's last frame is a still stand on both feet, else what is not. Still: joints slower than
    STILL_JOINT, pelvis slower than STILL_ROOT, turning slower than STILL_TURN (the frames the training lets a reference
    hold at, components.library); on both feet: each foot within margin of its own floor (its 5 % height quantile in the
    clip) and slower than foot_speed, as the training's reference contact (trainer.motion.set_ref_contact); standing:
    the pelvis at least upright x its height above the feet in the card's start pose, and leaning less than lean_deg
    (a still kneel, crawl or sit passes the training's test, not this one)."""
    pos, quat, q = (np.asarray(clip[k], np.float64) for k in ("root_pos_w", "root_quat_w", "joint_pos"))
    if len(pos) < 2:
        return "the clip has one frame"
    d, feet = robot.ghost, [b for b, *_ in robot._feet()]
    z, xy = np.empty((len(pos), len(feet))), np.empty((2, len(feet), 2))
    for f in range(len(pos)):
        robot.place(d, pos[f], quat[f], q[f])
        mujoco.mj_kinematics(robot.model, d)
        z[f] = d.xpos[feet, 2]
        if f >= len(pos) - 2:
            xy[f - len(pos) + 2] = d.xpos[feet, :2]
    speeds = {"joint": np.abs(q[-1] - q[-2]).max() / CONTROL_DT,
              "pelvis": np.linalg.norm(pos[-1] - pos[-2]) / CONTROL_DT,
              "turn": np.linalg.norm(rotvec(quat[-2], quat[-1])) / CONTROL_DT}
    out = [f"{k} {v:.2f}" for (k, v), lim in zip(speeds.items(), (STILL_JOINT, STILL_ROOT, STILL_TURN)) if v >= lim]
    robot.place(d, np.zeros(3), np.array([1.0, 0, 0, 0]), robot.start_q)
    mujoco.mj_kinematics(robot.model, d)
    h0, h = -d.xpos[feet, 2].mean(), pos[-1, 2] - z[-1].mean()  # pelvis above the feet: start pose, last frame
    up = np.zeros(3)
    mujoco.mju_rotVecQuat(up, np.array([0, 0, 1.0]), quat[-1])
    if h < upright * h0:
        out.append(f"pelvis {100 * h:.0f} cm above the feet, standing {100 * h0:.0f} cm")
    if up[2] < np.cos(np.radians(lean_deg)):
        out.append(f"pelvis leaning {np.degrees(np.arccos(np.clip(up[2], -1, 1))):.0f} deg")
    lift = z[-1] - np.quantile(z, 0.05, axis=0)
    fv = np.linalg.norm(xy[1] - xy[0], axis=-1) / CONTROL_DT
    out += [f"{side} foot {100 * h:.1f} cm up" for side, h in zip(("left", "right"), lift) if h >= margin]
    out += [f"{side} foot moving {v:.2f} m/s" for side, v in zip(("left", "right"), fv) if v >= foot_speed]
    return ", ".join(out)


def with_stop(robot: Robot, clip: dict[str, np.ndarray], seconds: float, turn_s: float = 1.0) -> dict:
    """The clip and `seconds` more: the reference turns in turn_s (smoothstep) from the last frame to the same frame
    with level soles (Robot.level_feet) and stays there; root position and attitude stay those of the last frame."""
    n = int(round(seconds / CONTROL_DT))
    if n <= 0:
        return clip
    pos, quat, q = (np.asarray(clip[k], np.float64) for k in ("root_pos_w", "root_quat_w", "joint_pos"))
    rest = robot.level_feet(pos[-1], quat[-1], q[-1])
    t = np.minimum(np.arange(1, n + 1) / max(1, int(round(turn_s / CONTROL_DT))), 1.0)[:, None]
    w = t * t * (3 - 2 * t)
    return {"root_pos_w": np.concatenate([pos, np.repeat(pos[-1:], n, 0)]),
            "root_quat_w": np.concatenate([quat, np.repeat(quat[-1:], n, 0)]),
            "joint_pos": np.concatenate([q, (1 - w) * q[-1] + w * rest])}


def play(robot: Robot, session, clip: dict[str, np.ndarray], video: Video | None = None) -> dict:
    """Run the policy over one clip ({root_pos_w, root_quat_w, joint_pos}); the largest tracking errors."""
    pos, quat, q = (clip[k].astype(np.float64) for k in ("root_pos_w", "root_quat_w", "joint_pos"))
    T = len(pos)
    inputs = {i.name: i.shape for i in session.get_inputs()}
    window = inputs["ref_joint_pos"][1]
    robot.reset(pos[0], quat[0], q[0], (pos[1] - pos[0]) / CONTROL_DT, rotvec(quat[0], quat[1]) / CONTROL_DT,
                (q[1] - q[0]) / CONTROL_DT)
    action, history = (np.zeros(inputs[k], np.float32) for k in ("action", "history"))
    worst = torch.zeros(len(ERRORS), dtype=torch.float64)
    for f in range(T):
        if f:
            robot.step(target[0].astype(np.float64))
        robot.place(robot.ghost, pos[f], quat[f], q[f])
        (P, R), (ref_P, ref_R) = robot.frames(robot.data), robot.frames(robot.ghost)
        if f:
            error = tracking_errors(P, R, ref_P, ref_R)[0]
            worst = torch.where(error.isfinite(), torch.maximum(worst, error), torch.inf)
            if any(robot.data.warning[w].number for w in BROKEN):  # MuJoCo has put the robot back into its start pose
                worst[:] = torch.inf
        if video and round(f * CONTROL_DT * FPS, 6) % 1 == 0:
            video.add()
        ahead = np.minimum(np.arange(f, f + window), T - 1)
        feed = {**robot.measure(), "ref_root_pos": pos[ahead], "ref_root_quat": quat[ahead], "ref_joint_pos": q[ahead],
                "first": np.array([float(f == 0)])}
        feed = {k: np.asarray(v, np.float32)[None] for k, v in feed.items()}
        target, action, history = session.run(None, {**feed, "action": action, "history": history})
    drift = float((P[0, 0, :2] - ref_P[0, 0, :2]).norm())  # at the end, between the two pelvises
    row = {"frames": T, **{e: round(float(x), 6) for e, x in zip(ERRORS, worst)}, "drift": round(drift, 6)}
    return {**row, **{rule: int(bool((worst <= torch.tensor(limit, dtype=torch.float64)).all()))
                      for rule, limit in LIMITS.items()}}


def main(argv=None):
    import onnxruntime

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy", type=Path)
    ap.add_argument("--references", type=Path, help="motions: a folder of canonmimic.retarget.references or of "
                    "PartyMimic's .npz files (default: the held-out clips as canonmimic.evaluate made them for the "
                    "policy's training)")
    ap.add_argument("--clips", nargs="+", metavar="CLIP",
                    help="names, * allowed, or one JSON list of names (default: every clip)")
    ap.add_argument("--still-wrists", action="store_true", help="play the references with straight, still wrists")
    ap.add_argument("--stop", type=float, default=0.0, metavar="SECONDS",
                    help="after each clip, turn in 1 s to its last frame with level soles and stay, for motions that "
                         "end standing; warns when the last frame is not a still stand on both feet (default: 0)")
    ap.add_argument("--out", type=Path, help="CSV file of the results")
    ap.add_argument("--video", type=Path, help="folder for the videos")
    ap.add_argument("--global-reference", action="store_true",
                    help="in the videos, draw the reference where it is in the room, not at the robot")
    ap.add_argument("--data", type=Path, default=Path(os.environ.get("CANONMIMIC_DATA", "data")))
    ap.add_argument("--command-delay", type=int, choices=DELAYS, default=0, metavar="MS", help=DELAY_HELP)
    a = ap.parse_args(argv)
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = onnxruntime.InferenceSession(str(a.policy), options, providers=["CPUExecutionProvider"])
    meta = session.get_modelmeta().custom_metadata_map
    robot_name = meta["robot"]
    if "fingerprint" in meta and meta["fingerprint"] != made.fingerprint(robot_name, a.data / "robots"):
        raise SystemExit(f"the card values or model file of {robot_name} changed since {a.policy} was exported: "
                         "export it again")
    if a.references is None:
        if "corrections" not in meta:
            raise SystemExit(f"{a.policy} does not say how its training's motions were retargeted: name --references")
        listed = a.clips and len(a.clips) == 1 and a.clips[0].endswith(".json")
        clips = Path(a.clips[0]) if listed else made.ROOT / "configs" / "heldout_clips.json"
        record = made.record(robot_name, meta["corrections"] == "1", json.loads(clips.read_text()), a.data)
        a.references = made.folder(robot_name, record, a.data)
        if not a.references.is_dir():
            recipe = "default" if meta["corrections"] == "1" else "paper"
            raise SystemExit(f"no {a.references}: make it on a GPU with python -m canonmimic.retarget.references "
                             f"--robots {robot_name} --clips {clips} --recipe configs/{recipe}.json")
    references = load_references(a.references, robot_name, meta["joint_names"].split(","))
    record = a.references / "made_from.json"
    if record.is_file() and "corrections" in meta and json.loads(record.read_text())["corrections"] != (
            meta["corrections"] == "1"):
        print(f"warning: {a.references} was retargeted with other corrections than the policy's training motions")
    robot = Robot(robot_name, references.joints, a.data)
    if a.still_wrists:
        straighten_wrists(references, robot.card.joint_map)
    robot.command_lag = delay_steps(a.command_delay)
    names = references.names
    if a.clips and a.clips[0].endswith(".json"):
        names = json.loads(Path(a.clips[0]).read_text())
        missing = [n for n in names if n not in references.span]
        if missing:
            raise SystemExit(f"{len(missing)} of {len(names)} clips are not in {a.references}: {missing[:3]}")
    elif a.clips:
        names = [n for n in names if any(fnmatchcase(n, c) for c in a.clips)]
    if not names:
        raise SystemExit(f"{a.references} has no clip {' '.join(a.clips or [])}")
    rows, table = [], None
    if a.out:
        table = csv.DictWriter(open(a.out, "w", newline="", buffering=1), fieldnames=COLUMNS)
        table.writeheader()
    for name in names:
        start, end = references.span[name]
        video = None
        if a.video:
            a.video.mkdir(parents=True, exist_ok=True)
            video = Video(robot, a.video / f"{meta['robot']}_{name}.mp4", a.global_reference)
        clip = {k: np.array(x[start:end]) for k, x in references.arrays.items()}
        if a.stop > 0 and (why := stand_check(robot, clip)):
            print(f"warning: {name} does not end in a still stand on both feet ({why}); --stop holds that frame anyway",
                  flush=True)
        clip = with_stop(robot, clip, a.stop)
        row = {"robot": meta["robot"], "clip": name, **play(robot, session, clip, video)}
        if video:
            video.close()
        rows.append(row)
        if table:
            table.writerow(row)
        print(f"{meta['robot']} {name}: {'pass' if row[RULE] else 'fail'}  largest errors: pelvis height "
              f"{row['pelvis_height']:.3f} m, tilt {row['tilt']:.2f}  drift at the end: {row['drift']:.2f} m", flush=True)
    print(f"passed: {sum(r[RULE] for r in rows)}/{len(rows)}")


if __name__ == "__main__":
    main()
