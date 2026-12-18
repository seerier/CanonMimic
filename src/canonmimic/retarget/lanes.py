"""Retargeting lanes (GPU or CPU): the IK producers of many bodies in one process.

Seeds: body i of the run's body order draws with seed + stride * i (stride 7919), so every body draws its own
motions and a lane's split does not change what a body draws.
  first   per body, batch 0 with --initial K windows (the first library) and <pipe>/initial_state.npz; a body whose
          batch 0 exists is skipped.
  online  round robin over the lane's bodies: a body publishes its next file when its A/ holds fewer than DEPTH
          (canonmimic.retarget). The stream replays initial_state.npz, so it continues the draws that made the first
          library. Every body counts the starts of the lanes it was in, in <pipes>/.lane_starts (a lane starts
          again when its process died, or when the run goes on after a stop, maybe with another number of
          lanes); start r >= 1 of a body draws with seed + 1000003 r and replays only the rejected clips of
          initial_state.npz (no draws, no surplus windows), so it publishes no window twice.
  python -m canonmimic.retarget.lanes first  --pipes DIR --models DIR --order B1,B2,... --clips F [--initial 25]
      BODY ...
  python -m canonmimic.retarget.lanes online --pipes DIR --models DIR --order B1,B2,... --clips F BODY ...
both: --body-clearance, --arm-rest, --level-feet (canonmimic.retarget.producer), the same for first and online of a run.
online only: --one-window-per-clip, --scores F --feedback-share S (canonmimic.retarget.producer)."""

from __future__ import annotations

import argparse
import hashlib
import os
import time
from pathlib import Path

import numpy as np

from canonmimic.retarget import DEPTH

STRIDE = 7919
RESTART = 1000003


def body_start(pipes: Path, body: str) -> int:
    """Start count of a body in the online lanes, whichever lane it is in: an O_EXCL marker per start; returns the
    number of its earlier starts."""
    d = pipes / ".lane_starts"
    d.mkdir(parents=True, exist_ok=True)
    key = "sha256_" + hashlib.sha256(body.encode()).hexdigest()[:32]
    k = 0
    while True:
        try:
            fd = os.open(d / f"{key}.{k}", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, (body + "\n").encode())
            os.close(fd)
            return k
        except FileExistsError:
            k += 1


def restart_state(src: Path, r: int) -> Path:
    """initial_state for start r >= 1: the same rejected clips, no recorded draws and no surplus windows."""
    dst = src.parent / f"restart_r{r}_initial_state.npz"
    if not dst.exists():
        with np.load(src) as z:
            bad = z["bad"]
        tmp = src.parent / f".tmp_restart_r{r}_{os.getpid()}.npz"
        np.savez(tmp, draws=np.zeros((0, 3), dtype=np.int64), bad=bad, q=np.zeros((0,), np.float32),
                 clear=np.zeros((0,), np.float32), root_scale=np.zeros((0,), np.float32), names=np.zeros((0,), str))
        tmp.rename(dst)
    return dst


def producer_args(a, body: str, seed: int, initial: int, state: Path):
    from canonmimic.retarget import producer

    argv = ["--pipe", str(a.pipes / body), "--body", str(a.models / body), "--initial-state", str(state),
            "--initial", str(initial), "--window", str(a.window), "--seed", str(seed), "--batch", str(a.batch),
            "--depth", str(DEPTH)]
    if a.action == "first":  # the first library draws the same clips on any device
        argv += ["--lanes", "64"]
    for flag, value in (("--clips", a.clips), ("--exclude", a.exclude), ("--seed-root", a.seed_root),
                        ("--decode-cache", a.decode_cache), ("--scores", a.scores)):
        if value:
            argv += [flag, str(value)]
    if a.feedback_share:
        argv += ["--feedback-share", str(a.feedback_share)]
    argv += [flag for flag, on in (("--one-window-per-clip", a.one_window_per_clip),
                                   ("--body-clearance", a.body_clearance), ("--arm-rest", a.arm_rest),
                                   ("--level-feet", a.level_feet)) if on]
    return producer.arguments(argv)


def first(a, order) -> None:
    from canonmimic.retarget import producer

    for body in a.bodies:
        pipe = a.pipes / body
        if (pipe / "A" / "batch_0000000.npz").is_file() and (pipe / "initial_state.npz").is_file():
            print(f"[lanes] {body}: first windows exist", flush=True)
            continue
        state = pipe / "initial_state.npz"
        if state.exists():  # the producer writes it after batch 0: a folder made by other code
            raise SystemExit(f"{state} exists without batch 0: remove the body's pipe folder and run again")
        t0 = time.time()
        seed = a.seed + STRIDE * order.index(body)
        n = next(producer.batches(producer_args(a, body, seed, a.initial, state), a.device))
        assert n == 0
        print(f"[lanes] {body}: {a.initial} first windows, seed {seed}, {time.time() - t0:.0f} s", flush=True)


def online(a, order) -> None:
    from canonmimic.retarget import producer

    starts = {body: body_start(a.pipes, body) for body in a.bodies}
    print(f"[lanes] lane {'+'.join(a.bodies)} starts {sorted(set(starts.values()))} seed {a.seed} at "
          f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')}", flush=True)
    streams = {}
    for body in a.bodies:
        r = starts[body]
        state = a.pipes / body / "initial_state.npz"
        if r:
            state = restart_state(state, r)
        seed = a.seed + RESTART * r + STRIDE * order.index(body)
        # --initial is not used on replay
        streams[body] = producer.batches(producer_args(a, body, seed, a.initial, state), a.device)
    while True:
        busy = False
        for body, it in streams.items():
            if len(list((a.pipes / body / "A").glob("batch_*.npz"))) < DEPTH:
                print(body, "published", next(it), flush=True)
                busy = True
        if not busy:
            time.sleep(0.5)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("first", "online"))
    ap.add_argument("--pipes", type=Path, required=True)
    ap.add_argument("--models", type=Path, required=True,
                    help="folder of the per-body folders (canonmimic.retarget.models)")
    ap.add_argument("--order", required=True, help="every body of the run, comma-separated, in the run's order")
    ap.add_argument("--seed", type=int, default=0, help="the run's seed (a lane started again draws anew: see above)")
    ap.add_argument("--clips", default="", help="JSON list of the training clip names")
    ap.add_argument("--exclude", default="")
    ap.add_argument("--seed-root", default="")
    ap.add_argument("--decode-cache", default="")
    ap.add_argument("--initial", type=int, default=25, help="first: windows of the first library per body")
    ap.add_argument("--window", type=int, default=250)
    ap.add_argument("--batch", type=int, default=8, help="online: windows per published file")
    ap.add_argument("--device", default="cuda:0",
                    help="the solver's device: cuda:0 (first visible GPU) or cpu; first solves 64 clips together on "
                    "any device, about ten minutes per body on the CPU")
    ap.add_argument("--body-clearance", action="store_true", help="canonmimic.retarget.producer")
    ap.add_argument("--arm-rest", action="store_true", help="canonmimic.retarget.producer")
    ap.add_argument("--level-feet", action="store_true", help="canonmimic.retarget.producer")
    ap.add_argument("--one-window-per-clip", action="store_true", help="online: canonmimic.retarget.producer")
    ap.add_argument("--scores", default="", help="online: the trainer's clip scores (canonmimic.retarget.producer)")
    ap.add_argument("--feedback-share", type=float, default=0.0, help="online: canonmimic.retarget.producer")
    ap.add_argument("bodies", nargs="+")
    a = ap.parse_args(argv)
    if a.action == "first" and (a.one_window_per_clip or a.scores or a.feedback_share):
        ap.error("--one-window-per-clip, --scores and --feedback-share act on the online stream only")
    if a.feedback_share and not a.scores:
        ap.error("--feedback-share needs --scores")
    order = a.order.split(",")
    missing = [b for b in a.bodies if b not in order]
    if missing:
        ap.error(f"bodies not in --order: {missing}")
    (first if a.action == "first" else online)(a, order)


if __name__ == "__main__":
    main()
