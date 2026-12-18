"""Export a checkpoint for one robot as an ONNX file that takes what the robot measures and gives joint targets.

  python -m canonmimic.export CHECKPOINT --robot t2 --out t2.onnx

Runs on the CPU. The robot may be any card (canonmimic/robots), trained on or not; its description, joint map and action
scale are constants of the file. Call it every 0.02 s:

  joint_pos, joint_vel     (1, n)        rad, rad/s; joints in the order of the metadata's joint_names
  root_quat                (1, 4)        attitude of the robot's floating base, wxyz
  root_ang_vel             (1, 3)        rad/s in the base's own frame (a gyroscope's reading)
  ref_root_pos, ref_root_quat, ref_joint_pos  (1, 12, .)  the reference motion at 50 Hz: the frame of now and the next
                                         11 (after its end, its last frame again)
  action, history          (1, 29), (1, 10, 126)  what the previous call returned; anything on the first call
  first                    (1, 1)        1 on the first call of a motion, else 0

  joint_target             (1, n)        rad, the set points of the joints' PD controllers
  action_out, history_out                for the next call

Gains, torque limits, start pose and joint names are in the metadata; for a robot whose card has a torque-speed curve
also every motor's stall torque and no-load speed. fingerprint is that of the robot's card values and model file
(canonmimic.retarget.references) and corrections ("1" or "0") the retargeting of the training's motions, when the
checkpoint stores its recipe; canonmimic.play compares both with what it plays. For a robot of the training whose card
values or model file differ from the training's (the checkpoint's args.fingerprints), a warning is printed and the file
is written: it describes the robot as it is now, not the one the policy learned. The heading of root_quat and that of
the reference must agree; positions are not read. canonmimic.play runs the file in MuJoCo."""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import torch
from torch import nn

from canonmimic.components.fk import pelvis_frames
from canonmimic.components.library import Library
from canonmimic.components.mdp import TrackingMDP
from canonmimic.trainer.motion import CONTROL_DT, sparse5_bodies
from canonmimic.interface.rotations import mv3, quat_to_mat, so3_log
from canonmimic.retarget.references import fingerprint

WINDOW = 12  # the frame of now, the 10 frames of the goal and one more for their velocities
STATE = ("joint_pos", "joint_vel", "root_quat", "root_ang_vel")
REFERENCE = ("ref_root_pos", "ref_root_quat", "ref_joint_pos")
INPUTS = (*STATE, *REFERENCE, "action", "history", "first")
OUTPUTS = ("joint_target", "action_out", "history_out")


class ReferenceWindow:
    """WINDOW frames of one robot's reference, as the motion that the observation and the goal read."""

    interface = "joint"

    def __init__(self, kin, key_points):
        self.kin, self.kp = kin, key_points

    def set(self, p, R, q):
        """Central differences, as canonmimic.trainer.motion.MotionLib takes them. Those of frame 0 are not read."""
        def rate(x):
            return torch.cat((x[:1] * 0, (x[2:] - x[:-2]) / (2 * CONTROL_DT), x[:1] * 0))

        turn = so3_log(R[2:] @ R[:-2].transpose(-1, -2)) / (2 * CONTROL_DT)
        self.root_p, self.root_R, self.root_v, self.q, self.qd = p, R, rate(p), q, rate(q)
        self.root_w = torch.cat((p[:1] * 0, turn, p[:1] * 0))
        self.frame_body = torch.zeros(len(p), dtype=torch.long)

    def future_frames(self, f, K):
        return f.unsqueeze(-1) + torch.arange(1, K + 1)


class Observer(TrackingMDP):
    """The observation of TrackingMDP without the trainer around it."""

    def __init__(self, catalog, kin, key_points):
        self.catalog, self.kin, self.motion = catalog, kin, ReferenceWindow(kin, key_points)
        self.pelvis_C, self.pelvis_d = pelvis_frames(self.motion, catalog.q0.shape[-1])


class Controller(nn.Module):
    """One robot's policy between its own joints: measurements and reference in, joint targets out."""

    def __init__(self, actor, catalog, kin, key_points, history_length):
        super().__init__()
        self.history_length = history_length
        self.actor, self.catalog, self.face = actor.eval(), catalog, catalog.families[0].faces[0]
        self.observer = Observer(catalog, kin, key_points)
        self.register_buffer("tokens", actor.body_tokens().detach())

    def forward(self, joint_pos, joint_vel, root_quat, root_ang_vel, ref_root_pos, ref_root_quat, ref_joint_pos, action,
                history, first):
        face, window = self.face, self.observer.motion
        window.set(ref_root_pos[0], quat_to_mat(ref_root_quat[0]), face.to_canonical(ref_joint_pos[0]))
        now = torch.zeros(1, dtype=torch.long)
        R, zero = quat_to_mat(root_quat), torch.zeros_like(root_ang_vel)
        q, qd = face.to_canonical(joint_pos), face.velocity_to_canonical(joint_vel)
        action = torch.where(first > 0, torch.zeros_like(action), action)
        no_bias = torch.zeros(1, 1 + q.shape[-1])  # the encoder bias of training's randomization
        o = self.observer.obs((zero, R, zero, mv3(R, root_ang_vel), q, qd), action, no_bias, now)
        newest = o[:, None, :-1]  # without the body index
        history = torch.where(first[..., None] > 0, newest.expand_as(history), torch.cat((history[:, 1:], newest), 1))
        body = torch.zeros(*history.shape[:2], 1)
        goal = Library.goal(window, now, WINDOW - 2)
        action = self.actor(torch.cat((history, body), -1), goal, self.tokens).clamp(-20, 20)
        return face.joint_targets(action), action, history


def build_controller(checkpoint: Path, robot: str, data: Path) -> tuple[Controller, dict]:
    """(the robot's controller, the checkpoint without its networks), in float32 on the CPU."""
    import canonmimic.trainer.networks as networks
    from canonmimic.components.actor import Actor
    from canonmimic.components import build_catalog, canonical_spec
    from canonmimic.components.fk import BodyFK
    from canonmimic.robots.download import download, downloaded

    if not downloaded(robot, data / "robots"):
        download([robot], data / "robots", donors=False)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    args = ck["args"]
    if args["goal_frames"] != WINDOW - 2 or args["interface"] != "joint" or args["obs_err"] != "kp":
        raise ValueError(f"{checkpoint}: needs --goal_frames {WINDOW - 2} --interface joint --obs_err kp")
    networks.AMP_DTYPE = None
    catalog, g1 = build_catalog({"robots": [robot], "bodies_per_robot": 1}, "cpu", data)
    spec = canonical_spec(g1, (1, 1))
    kin = BodyFK(catalog.families, "cpu")
    J = spec.num_joints
    actor = Actor(3 * J + 12 + 27 + 1, (WINDOW - 2) * (2 * J + 15), J, hist=args["hist"], catalog=catalog,
                  body_capacity=1, **networks.policy_kwargs(args, spec))
    actor.load_state_dict(ck["pi"], strict=True)
    with torch.no_grad():
        controller = Controller(actor, catalog, kin, list(sparse5_bodies(tuple(spec.tracked_bodies))), args["hist"])
    return controller.eval(), {"iteration": ck.get("iteration"), "args": args}


def metadata(controller: Controller, checkpoint: Path, ck: dict, data: Path) -> dict[str, str]:
    family = controller.catalog.families[0]
    acts = [next(a for a in family.cfg.articulation.actuators if any(re.fullmatch(p, j) for p in a.target_names_expr))
            for j in family.joints]

    def row(xs):
        return ",".join(f"{float(x):.8g}" for x in xs)

    curve = {"joint_stall_torque": "saturation_effort", "joint_no_load_speed": "velocity_limit"}
    has_curve = any(getattr(a, "saturation_effort", None) for a in acts)
    recipe = ck["args"].get("recipe")
    return {"robot": family.name, "checkpoint": checkpoint.name, "iteration": str(ck["iteration"]),
            "control_dt": str(CONTROL_DT), "reference_frames": str(WINDOW), "joint_names": ",".join(family.joints),
            "joint_stiffness": row(a.stiffness for a in acts), "joint_damping": row(a.damping for a in acts),
            "torque_limit": row(a.effort_limit for a in acts), "default_joint_pos": row(controller.face.rest),
            **({k: row(getattr(a, v, float("inf")) for a in acts) for k, v in curve.items()} if has_curve else {}),
            "fingerprint": fingerprint(family.name, data / "robots"),
            **({"corrections": str(int(recipe["retarget"]["corrections"]))} if recipe else {})}


def example(controller: Controller) -> dict[str, torch.Tensor]:
    """The robot standing in its start pose."""
    n, J = len(controller.face.rest), controller.catalog.q0.shape[-1]
    q, up = controller.face.rest[None], torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    history = torch.zeros(1, controller.history_length, 3 * J + 39)
    values = (q, torch.zeros(1, n), up, torch.zeros(1, 3), torch.zeros(1, WINDOW, 3), up[None].repeat(1, WINDOW, 1),
              q[None].repeat(1, WINDOW, 1), torch.zeros(1, J), history, torch.ones(1, 1))
    return dict(zip(INPUTS, values, strict=True))


def check(controller: Controller, path: Path, samples: int = 32) -> float:
    """Largest difference of the joint targets (rad) between the file and the network, on random inputs."""
    import onnxruntime

    options, worst = onnxruntime.SessionOptions(), 0.0
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    noise = torch.Generator().manual_seed(0)
    for i in range(samples):
        x = {k: v + 0.1 * torch.randn(v.shape, generator=noise) for k, v in example(controller).items()}
        x["first"] = torch.full((1, 1), float(i % 2))
        with torch.no_grad():
            want = controller(*x.values())[0].numpy()
        worst = max(worst, float(abs(session.run(None, {k: v.numpy() for k, v in x.items()})[0] - want).max()))
    return worst


def main(argv=None):
    import onnx

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--robot", required=True, help="a robot card (canonmimic/robots)")
    ap.add_argument("--out", type=Path, required=True, help="the ONNX file")
    ap.add_argument("--data", type=Path, default=Path(os.environ.get("CANONMIMIC_DATA", "data")))
    a = ap.parse_args(argv)
    controller, ck = build_controller(a.checkpoint, a.robot, a.data)
    trained = ck["args"].get("fingerprints")
    if trained is None:
        print(f"note: {a.checkpoint} does not record its robots' files, so a change since its training is not seen")
    elif a.robot in trained and trained[a.robot] != fingerprint(a.robot, a.data / "robots"):
        print(f"warning: the card values or model file of {a.robot} differ from those {a.checkpoint} was trained with; "
              "the ONNX file describes the robot as it is now")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(controller, tuple(example(controller).values()), str(a.out), input_names=list(INPUTS),
                          output_names=list(OUTPUTS), opset_version=18, dynamo=False)
    model = onnx.load(str(a.out))
    for k, v in metadata(controller, a.checkpoint, ck, a.data).items():
        model.metadata_props.add(key=k, value=v)
    onnx.save(model, str(a.out))
    print(f"{a.out}: {a.robot}, iteration {ck['iteration']}, {a.out.stat().st_size / 1e6:.0f} MB")
    try:
        print(f"largest difference to the network on random inputs: {check(controller, a.out):.1e} rad")
    except ImportError:
        print("onnxruntime is not installed: the file was not checked against the network")


if __name__ == "__main__":
    main()
