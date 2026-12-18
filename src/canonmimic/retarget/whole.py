"""The solver of canonmimic.retarget.references retargets whole clips to robots whose models and calibration lie in
OUT/models. The joint angles go to OUT/solved/<robot>.npz.

  python -m canonmimic.retarget.whole --robots t2 k1 --clips clips.json --out OUT [--corrections]

--corrections: the recipe's retarget.corrections: the body clearance rule, the arms' rest pose, and the check that the
calibration levelled the feet. canonmimic.retarget.references starts it; it is not meant to be run by hand."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

LANES = 64  # clips solved side by side


def solve(models: Path, out: Path, robots: list[str], names: list[str], body_clearance: bool, arm_rest: bool,
          level_feet: bool) -> None:
    """The solver's joint angles of every clip -> <out>/<robot>.npz."""
    import warp as wp

    from canonmimic.retarget import calibration
    from canonmimic.retarget.clips import ClipStore
    from canonmimic.retarget.producer import solve_clip

    wp.init()
    from robokit.helpers.humanoid_retargeting import HumanoidRetargeterOnline

    out.mkdir(parents=True, exist_ok=True)
    human = None
    for robot in robots:
        if (out / f"{robot}.npz").is_file():
            continue
        t0 = time.time()
        cfg = calibration.config(models / robot, arm_rest=arm_rest)
        helper = HumanoidRetargeterOnline(cfg, device="cuda:0")
        calib = json.loads((models / robot / "soma_calib.json").read_text())
        calibration.check_foot_level(calib, f"[references] {robot}", level_feet)
        if human is None:  # the decoded clips are the same for every robot
            print(f"[references] reading {len(names)} clips, then compiling the solver (1.5 minutes the first time)",
                  flush=True)
            joints = helper.human_joint_names
            store = ClipStore(joints, cfg.human_height_assumption, names=names, body_clearance=body_clearance)
            missing = sorted(set(names) - set(store.names))
            if missing:
                raise SystemExit(f"{len(missing)} clips are not on disk: {missing[:3]}")
            at = {n: i for i, n in enumerate(store.names)}
            human = [c for c in store.clips([at[n] for n in names]) if c is not None]
            seconds = time.time() - t0
            print(f"[references] {len(human)} clips ({seconds:.0f} s); left out: {sorted(store.bad)}", flush=True)
        if list(helper.human_joint_names) != list(joints):
            raise ValueError(f"{robot}: the solver reads other human joints")
        lanes = min(LANES, len(human))
        helper.warmup(lanes)
        length = [len(c["T"]) for c in human]
        q, scale = [None] * len(human), np.zeros(len(human))
        by_length = sorted(range(len(human)), key=length.__getitem__)  # less padding
        for k in range(0, len(human), lanes):
            ids = by_length[k:k + lanes]
            clips = [calibration.prepare(human[i], calib) for i in ids]
            clips += [clips[-1]] * (lanes - len(ids))  # the solver's batch is fixed
            steps = np.arange(max(len(c["T"]) for c in clips))
            frames = np.stack([c["T"][np.minimum(steps, len(c["T"]) - 1)] for c in clips], 1)
            helper.reset()
            solved = solve_clip(helper, frames, np.array([c["height"] for c in clips], np.float32))
            for row, c, i in zip(solved, clips, ids):
                q[i], scale[i] = row[:length[i]].copy(), c["root_scale"]
            if k // lanes % 10 == 9:
                print(f"[references] {robot}: {k + lanes} of {len(human)} clips ({time.time() - t0:.0f} s)", flush=True)
        part = out / f".{robot}.part.npz"
        np.savez(part, q=np.concatenate(q), ends=np.cumsum(length), clear=np.concatenate([c["clear"] for c in human]),
                 root_scale=scale, names=np.array([c["name"] for c in human]),
                 solver_joints=np.array(list(helper.robot.spec.actuated_joint_names)))
        os.replace(part, out / f"{robot}.npz")
        print(f"[references] {robot}: {len(human)} clips solved ({time.time() - t0:.0f} s)", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robots", nargs="+", required=True)
    ap.add_argument("--clips", type=Path, required=True, help="JSON list of BONES-SEED clip names")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--corrections", action="store_true", help="the recipe's retarget.corrections")
    a = ap.parse_args(argv)
    on = a.corrections
    solve(a.out / "models", a.out / "solved", a.robots, json.loads(a.clips.read_text()), on, on, on)


if __name__ == "__main__":
    main()
