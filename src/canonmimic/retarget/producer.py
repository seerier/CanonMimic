"""IK producer (GPU or CPU): random human clips -> one body's joint angles, cut into windows.

Per body, RoboKit's online humanoid retargeter (HumanoidRetargeterOnline) solves --lanes clips in lockstep (64 on a
GPU, 4 on the CPU, where the solver works frame after frame on one core), starting each from 25 repeats of its first
frame (the solver starts at the default pose and its velocity limit needs up to 0.5 s to reach the first frame); clips
longer than 30 s are cropped at a random start; each clip is cut into windows of 250 frames from a random offset (a clip
shorter than a window gives one window padded with its last frame). With --one-window-per-clip the online files hold
one window of each clip, and only that window and the LEAD frames before it are solved, about a fifth of the frames.
Writes <pipe>/A/batch_<seq>.npz {q [R, L, 7 + n] (root position, wxyz, hinges in the solver's order), clear [R, L]
(the human's clearance), root_scale [R], names [R] "<clip>@<start frame>", solver_joints}. Batch 0 holds --initial
windows; later batches --batch windows each, with at most --depth files waiting.
--initial-state: on the first run, the draws that made batch 0, the rejected clips and the surplus windows are saved;
when the file exists, they are replayed so that the stream continues exactly where batch 0 left it (seq starts at 1).
  python -m canonmimic.retarget.producer --pipe DIR --body DIR ..."""

from __future__ import annotations

import argparse
import functools
import json
import os
import time
from pathlib import Path

import numpy as np

from canonmimic.retarget import DEPTH

PREROLL = 25
LEAD = 15  # frames of the clip solved before a single window (--one-window-per-clip)


def solve_clip(helper, frames, heights):
    """Lockstep solve of frames [T, lanes, J, 7] after PREROLL repeats of frame 0; returns q [lanes, T, 7 + n]."""
    for _ in range(PREROLL):
        helper.solve_numpy(frames[0], heights)
    return np.stack([helper.solve_numpy(frames[t], heights) for t in range(len(frames))], 1)


JUMP_CLEAR = 0.05  # m of human clearance above which a clip holds a jump (--one-window-per-clip)
MIN_SCORED = 200  # scored clips before the trainer's scores steer the draws (--feedback-share)
MAX_CLIP_SHARE = 0.005  # of the draws, for any one clip (--feedback-share)


def one_window(clear, L: int, rng) -> int:
    """Start of one window of a clip with human clearance `clear` [n]: half the time a clip that leaves the ground by
    more than JUMP_CLEAR gets a window holding its highest frame, at least L // 5 frames from the window's ends where
    the clip allows; otherwise one of windows_of at random."""
    n = len(clear)
    peak = int(np.argmax(clear))
    if n > L and clear[peak] > JUMP_CLEAR and rng.random() < 0.5:
        pad = L // 5
        lo, hi = max(0, peak + pad - L), min(n - L, peak - pad)
        if lo > hi:
            lo, hi = max(0, peak - L + 1), min(n - L, peak)
        return int(rng.integers(lo, hi + 1))
    return int(rng.choice(windows_of(n, L, rng)))


@functools.lru_cache(maxsize=1)
def _load_scores(path: Path, mtime_ns: int):
    """({clip: row}, g, fail, n, hard_n) of a clip-score file (components.library.write_clip_scores)."""
    with np.load(path) as z:
        n = z["n"]
        hard_n = z["hard_n"] if "hard_n" in z.files else n
        return {str(name): i for i, name in enumerate(z["names"])}, z["g"], z["fail"], n, hard_n


def feedback_probs(names: list[str], scores, share: float) -> np.ndarray | None:
    """Draw probabilities over names: up to `share` by hardness over scored clips, the rest uniform; None with fewer
    than MIN_SCORED scored clips. Hardness = max(median g - g, 0) + 3 fail. A clip that looks unsolvable (n >= 40,
    hard_n >= 10, g < 2 or fail > 0.8) is capped at 0.05 share / scored clips, and no clip gets more than
    MAX_CLIP_SHARE; what the caps remove goes back to the uniform part."""
    base = np.full(len(names), 1.0 / len(names), dtype=np.float64)
    if share <= 0.0:
        return base
    index, g_all, fail_all, n_all, hard_n_all = scores
    rows = np.array([index.get(name, -1) for name in names])
    known = rows >= 0
    if known.sum() < MIN_SCORED:
        return None
    rk = rows[known]
    g, fail, n, hn = g_all[rk].astype(np.float64), fail_all[rk].astype(np.float64), n_all[rk], hard_n_all[rk]
    hard = np.maximum(np.median(g) - g, 0.0) + 3.0 * fail
    unsolvable = (n >= 40) & (hn >= 10) & ((g < 2.0) | (fail > 0.80))
    p_fb = np.zeros(len(names), dtype=np.float64)
    if hard.sum() > 0:
        raw = share * hard / hard.sum()
        if unsolvable.any():
            raw = np.where(unsolvable, np.minimum(raw, 0.05 * share / max(1, int(known.sum()))), raw)
        p_fb[known] = np.minimum(raw, np.maximum(0.0, MAX_CLIP_SHARE - base[known]))
    out = p_fb + max(0.0, 1.0 - float(p_fb.sum())) * base
    return out / out.sum()


class ScoreFeed:
    """Draw probabilities from the trainer's clip scores, rebuilt when the file changes."""

    def __init__(self, path, share: float):
        if not 0.0 <= share <= 1.0:
            raise ValueError(f"--feedback-share must be in [0, 1], got {share}")
        self.path, self.share, self.seen = Path(path), share, None

    def poll(self, names) -> np.ndarray | None:
        """New probabilities, or None when the file is missing, unchanged or scores too few clips."""
        if not self.path.is_file():
            return None
        mtime_ns = self.path.stat().st_mtime_ns
        if (mtime_ns, len(names)) == self.seen:  # the clip store can grow under an unchanged file
            return None
        self.seen = mtime_ns, len(names)
        return feedback_probs(names, _load_scores(self.path, mtime_ns), self.share)


def windows_of(n: int, L: int, rng) -> list[int]:
    """Window starts covering a clip of n frames: whole windows from a random offset; a short clip gives one."""
    if n <= L:
        return [0]
    off = int(rng.integers(0, n - L * ((n) // L) + 1))
    return list(range(off, n - L + 1, L))


class InitialDraws:
    """Records the bounds of every draw made for batch 0 (clips, crops, offsets), rejected clips included."""

    def __init__(self, rng):
        self.rng = rng
        self.calls = []

    def integers(self, low, high, size=None):
        self.calls.append((low, high, -1 if size is None else size))
        return self.rng.integers(low, high, size=size)


def window_arrays(windows):
    return dict(q=np.asarray([w[0] for w in windows], np.float32),
                clear=np.asarray([w[1] for w in windows], np.float32),
                root_scale=np.asarray([w[2] for w in windows], np.float32),
                names=np.asarray([w[3] for w in windows], dtype=str))


def arguments(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pipe", required=True, help="the body's pipe folder (A/ is written here)")
    ap.add_argument("--body", required=True, type=Path, help="the body's folder (model_ik.xml, meta.json, soma_calib.json)")
    ap.add_argument("--window", type=int, default=250)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--initial", type=int, default=2048)
    ap.add_argument("--depth", type=int, default=DEPTH, help="files waiting (canonmimic.retarget.DEPTH)")
    ap.add_argument("--lanes", type=int, help="clips solved together (default: 64 on a GPU, 4 on the CPU)")
    ap.add_argument("--max-seconds", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clips", default="", help="JSON list of clip names to draw from (default: every clip on disk)")
    ap.add_argument("--seed-root", default="", help="BONES-SEED folder (default: canonmimic.retarget.soma.seed_root())")
    ap.add_argument("--decode-cache", default="", help="folder of decoded clips (default: $CANONMIMIC_DECODE_CACHE)")
    ap.add_argument("--exclude", default="", help="JSON list of clip names never drawn (held-out evaluation clips)")
    ap.add_argument("--initial-state", type=Path, help="save or replay the initial draws and surplus windows")
    ap.add_argument("--body-clearance", action="store_true", help="jumps keep their height (canonmimic.retarget.soma)")
    ap.add_argument("--level-feet", action="store_true", help="the body's calibration has level feet "
                    "(canonmimic.retarget.calibration); refused when soma_calib.json does not")
    ap.add_argument("--arm-rest", action="store_true",
                    help="rest pose and anatomical bounds for the arm joints (canonmimic.retarget.calibration)")
    ap.add_argument("--one-window-per-clip", action="store_true",
                    help="online files: one window of each solved clip (one_window) instead of every window of it")
    ap.add_argument("--scores", type=Path, help="online files: the trainer's clip scores (for --feedback-share)")
    ap.add_argument("--feedback-share", type=float, default=0.0,
                    help="online files: this share of the draws goes to clips --scores finds hard (feedback_probs)")
    return ap.parse_args(argv)


def batches(a, device="cuda:0"):
    """Publish one file per advance, keeping the solver and its exact draw cursor."""
    import warp as wp

    from canonmimic.retarget import calibration
    from canonmimic.retarget.clips import ClipStore

    out = Path(a.pipe) / "A"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    L = a.window
    if a.lanes is None:
        a.lanes = 4 if str(device) == "cpu" else 64
    wp.init()
    from robokit.helpers.humanoid_retargeting import HumanoidRetargeterOnline  # after wp.init()

    cfg = calibration.config(a.body, arm_rest=a.arm_rest)
    helper = HumanoidRetargeterOnline(cfg, device=device)
    store = ClipStore(helper.human_joint_names, cfg.human_height_assumption, Path(a.seed_root) if a.seed_root else None,
                      json.loads(Path(a.clips).read_text()) if a.clips else None,
                      Path(a.decode_cache) if a.decode_cache else None, body_clearance=a.body_clearance)
    if a.exclude:
        held = json.loads(Path(a.exclude).read_text())
        store.exclude(held)
        print(f"[retarget] {len(set(held))} held-out clips excluded", flush=True)
    if not len(store):
        raise SystemExit("[retarget] no clip on disk")
    helper.warmup(a.lanes)
    root_scale0 = cfg.scale_table[cfg.human_root_name] * cfg.human_height_assumption
    calib = json.loads((Path(a.body) / "soma_calib.json").read_text())
    calibration.check_foot_level(calib, f"[retarget] {Path(a.body).name}", a.level_feet)
    pending, seq = [], 0
    draw = rng
    feed = ScoreFeed(a.scores, a.feedback_share) if a.scores and a.feedback_share > 0 else None
    draw_probs = None
    if a.initial_state:
        if a.initial_state.is_file():
            with np.load(a.initial_state) as state:
                for low, high, size in state["draws"]:
                    rng.integers(low, high, size=None if size == -1 else size)
                store.bad.update(state["bad"].tolist())
                if feed is None and not a.one_window_per_clip:  # else the surplus windows of the first draws go
                    pending = list(zip(state["q"], state["clear"], state["root_scale"], state["names"], strict=True))
            rng.shuffle(pending)
            seq = 1
        else:
            draw = InitialDraws(rng)
    maxf = int(a.max_seconds * 50)
    print(f"[retarget] {Path(a.body).name}: {len(store)} clips on disk, lanes {a.lanes}, window {L}", flush=True)
    last_scan = time.time()
    while True:
        if store.todo and time.time() - last_scan > 300:
            new = store.refresh()
            last_scan = time.time()
            print(f"[retarget] rescan: +{new} clips, {len(store)} on disk, {len(store.todo)} not yet", flush=True)
            if new > 0 and feed is not None:
                draw_probs, feed.seen = None, None
        if seq > 0 and feed is not None:
            probs = feed.poll(store.names)
            if probs is not None:
                draw_probs = probs
                print(f"[retarget] clip scores reloaded (effective clips {1.0 / np.sum(probs ** 2):.1f})", flush=True)
        need = a.initial if seq == 0 else a.batch
        while len(pending) < need:
            raw = []
            while len(raw) < a.lanes:  # RoboKit solves a fixed batch: redraw the lanes whose clip was rejected
                if seq > 0 and draw_probs is not None:
                    indices = rng.choice(len(store), size=a.lanes - len(raw), replace=True, p=draw_probs)
                    loaded = store.clips(indices)
                    bad = [int(i) for i, c in zip(indices, loaded, strict=True) if c is None]
                    if bad:
                        draw_probs = draw_probs.copy()
                        draw_probs[bad] = 0.0
                        if not draw_probs.sum() > 0:
                            raise RuntimeError("[retarget] every clip with a positive weight was rejected")
                        draw_probs /= draw_probs.sum()
                    raw += [c for c in loaded if c is not None]
                else:
                    indices = draw.integers(0, len(store), size=a.lanes - len(raw))
                    raw += [c for c in store.clips(indices) if c is not None]
            clips, single = [], a.one_window_per_clip and seq > 0
            for c in raw:
                c = calibration.prepare(c, calib)
                n = len(c["T"])
                if n > maxf:
                    s0 = int(draw.integers(0, n - maxf + 1))
                    c = {**c, "T": c["T"][s0:s0 + maxf], "clear": c["clear"][s0:s0 + maxf]}
                clips.append(c)
            if single:  # nothing but the windows and LEAD frames before them is solved
                starts = [one_window(c["clear"], L, rng) for c in clips]
                clips = [{**c, "first": (f := max(0, s - LEAD)), "T": c["T"][f:s + L], "clear": c["clear"][f:s + L]}
                         for c, s in zip(clips, starts, strict=True)]
            n_max = max(len(c["T"]) for c in clips)
            frames = np.stack([np.concatenate([c["T"], np.repeat(c["T"][-1:], n_max - len(c["T"]), 0)])
                               for c in clips], 1)
            heights = np.array([c["height"] for c in clips], np.float32)
            helper.reset()
            q = solve_clip(helper, frames, heights)
            for b, c in enumerate(clips):
                n = len(c["T"])
                for s in [starts[b]] if single else windows_of(n, L, draw):
                    idx = np.minimum(np.arange(s, s + L) - c.get("first", 0), n - 1)
                    pending.append((q[b, idx], c["clear"][idx], c.get("root_scale", root_scale0 / c["height"]),
                                    f"{c['name']}@{s}"))
        if seq > 0:
            while len(list(out.glob("batch_*.npz"))) >= a.depth:
                time.sleep(0.5)
        take, pending = pending[:need], pending[need:]
        tmp = out / f"tmp_{seq:07d}.npz"
        np.savez(tmp, **window_arrays(take), solver_joints=np.array(list(helper.robot.spec.actuated_joint_names)))
        tmp.rename(out / f"batch_{seq:07d}.npz")
        if seq == 0 and a.initial_state:  # after batch 0 and atomically: a body counts as done when both exist
            part = a.initial_state.with_name(a.initial_state.stem + ".part.npz")
            np.savez(part, draws=np.asarray(draw.calls), bad=np.array(sorted(store.bad), dtype=str),
                     **window_arrays(pending))
            os.replace(part, a.initial_state)
            draw = rng
        seq += 1
        rng.shuffle(pending)
        yield seq - 1


def main(argv=None, device="cuda:0"):
    for _ in batches(arguments(argv), device):
        pass


if __name__ == "__main__":
    main()
