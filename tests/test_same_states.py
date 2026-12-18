"""Training and canonmimic.evaluate share the policy code of the trainer; a robot runs the controller of
canonmimic.export (canonmimic.play does too). Do the two compute the same action from the same states? evaluate plays
two motions on the Unitree G1 and records, at every step, the robot's state and the action; the controller is then given
those states, the same references and evaluate's earlier actions, and must return the same actions.

Needs a GPU and a checkpoint of canonmimic.trainer.train in $CANONMIMIC_TEST_CHECKPOINT (the G1's model comes with
mjlab); skipped otherwise. A few minutes, most of it compiling."""

from __future__ import annotations

import argparse
import os
import unittest
from pathlib import Path

import numpy as np
import torch

CHECKPOINT = os.environ.get("CANONMIMIC_TEST_CHECKPOINT")
DATA = Path(os.environ.get("CANONMIMIC_DATA", "data"))
MOTIONS = Path(__file__).resolve().parents[1] / "assets" / "motions" / "kneel_crawl" / "g1"
TOLERANCE = 1e-3  # on the action (the policy's output, clamped to +-20); float32 rounding stays near 1e-5


def test_evaluate_and_controller_agree():
    if not (CHECKPOINT and torch.cuda.is_available()):
        raise unittest.SkipTest("needs a GPU and $CANONMIMIC_TEST_CHECKPOINT")  # pytest reports it as skipped
    import canonmimic.evaluate as ev
    from canonmimic.export import build_controller
    from canonmimic.interface.rotations import mat_to_quat
    from canonmimic.play import MotionFiles

    controller, _ = build_controller(Path(CHECKPOINT), "g1", DATA)
    joints = list(controller.catalog.families[0].joints)
    refs = MotionFiles(MOTIONS, joints)
    clips = sorted(refs.names, key=refs.length)[:2]  # the two shortest; evaluate gives the longer slot 0
    order = sorted(clips, key=lambda c: -refs.length(c))
    args = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)["args"]
    player = ev.Player(Path(CHECKPOINT), argparse.Namespace(**args), ["g1"], 2, ev.window_length(refs.length(order[0])),
                       "cuda:0", DATA)
    rows: dict[int, list] = {0: [], 1: []}
    start = player.start

    def started(slots):
        first = player.env is None
        start(slots)
        if first:
            core = player.env.step_core

            def core_(action):
                for ix, sim in player.env.parts:
                    p, R, v, w, q, qd = sim.state()
                    quat, w_body = mat_to_quat(R), (R.transpose(-1, -2) @ w.unsqueeze(-1)).squeeze(-1)
                    for i, world in enumerate(ix.tolist()):
                        rows[int(player.slot[world])].append(
                            [x.detach().cpu().numpy().copy() for x in (q[i], qd[i], quat[i], w_body[i], action[world])])
                return core(action)

            player.env.step_core = core_

    player.start = started
    with torch.no_grad():
        ev.evaluate(player, clips, {"g1": refs})
    worst = 0.0
    for slot, clip in enumerate(order):
        a0, b0 = refs.span[clip]
        r = {k: np.asarray(v[a0:b0], np.float32) for k, v in refs.arrays.items()}
        steps = rows[slot][: b0 - a0 - 1]  # no action on the clip's last frame
        assert len(steps) == b0 - a0 - 1, (clip, len(steps), b0 - a0)
        history, previous = torch.zeros(10, 126), torch.zeros(29)
        for t, (q, qd, quat, w, action) in enumerate(steps):
            ahead = np.minimum(np.arange(t, t + 12), b0 - a0 - 1)
            feed = [q, qd, quat, w, r["root_pos_w"][ahead], r["root_quat_w"][ahead], r["joint_pos"][ahead], previous,
                    history, np.array([float(t == 0)], np.float32)]
            with torch.no_grad():
                _, a, history = controller(*(torch.as_tensor(np.asarray(x, np.float32))[None] for x in feed))
            history = history[0]
            worst = max(worst, float((a[0] - torch.as_tensor(action)).abs().max()))
            previous = torch.as_tensor(action)
    assert worst < TOLERANCE, f"largest action difference {worst:.2e}"
