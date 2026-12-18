"""The retargeting producer with a stand-in solver: with one window per clip only that window and the LEAD frames
before it are solved, the published window holds the frames its name says, and the number of clips solved together
follows the device.

  uv run --with pytest pytest tests"""

import json
import sys
import types

import numpy as np

from canonmimic.retarget import calibration, producer
from canonmimic.retarget import clips as clip_store

L = 250
LENGTHS = (150, 600, 1800)


class Solver:
    """Returns each lane's frame: column 7 the clip's number, column 8 its frame index. Records per solve the calls
    made (PREROLL + the longest lane), the lanes solved together and each lane's (clip, first frame)."""

    solves: list[dict] = []

    def __init__(self, cfg, device):
        self.human_joint_names = ["pelvis"]
        self.robot = types.SimpleNamespace(spec=types.SimpleNamespace(actuated_joint_names=["a", "b"]))

    def warmup(self, lanes):
        pass

    def reset(self):
        Solver.solves.append({"calls": 0})

    def solve_numpy(self, frame, heights):
        s = Solver.solves[-1]
        s["calls"] += 1
        s.setdefault("first", {(int(c), int(f)) for c, f in frame[:, 0, :2]})
        s["lanes"] = len(frame)
        return np.concatenate([np.zeros((len(frame), 7), np.float32), frame[:, 0, :2]], 1)


class Store:
    """Clips of 150, 600 and 1,800 frames, the clip's number and frame index in the first joint's position."""

    def __init__(self, *args, **kwargs):
        self.bad, self.todo, self.names = set(), (), [f"clip{i}" for i in range(30)]

    def __len__(self):
        return len(self.names)

    def clips(self, indices):
        out = []
        for i in map(int, indices):
            n = LENGTHS[i % 3]
            T = np.zeros((n, 1, 7), np.float32)
            T[:, 0, 0], T[:, 0, 1] = i, np.arange(n)
            out.append({"name": f"clip{i}", "T": T, "clear": np.arange(n, dtype=np.float32) * 1e-4})
        return out


def stand_ins(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "warp", types.SimpleNamespace(init=lambda: None))
    for name in ("robokit", "robokit.helpers"):
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "robokit.helpers.humanoid_retargeting",
                        types.SimpleNamespace(HumanoidRetargeterOnline=Solver))
    monkeypatch.setattr(clip_store, "ClipStore", Store)
    monkeypatch.setattr(calibration, "config", lambda *a, **k: types.SimpleNamespace(
        human_height_assumption=1.7, scale_table={"pelvis": 1.0}, human_root_name="pelvis"))
    monkeypatch.setattr(calibration, "prepare", lambda c, calib: {**c, "height": 1.0, "root_scale": 1.0})
    (tmp_path / "body").mkdir(parents=True, exist_ok=True)
    (tmp_path / "body" / "soma_calib.json").write_text(json.dumps(  # as the foot level switch asks
        {"foot_rest_pitch_deg": calibration.foot_pitch_deg(False)}))
    Solver.solves.clear()


def args(tmp_path, *more):
    return producer.arguments(["--pipe", str(tmp_path / "pipe"), "--body", str(tmp_path / "body"), "--initial", "8",
                               "--batch", "8", "--depth", "100", "--initial-state", str(tmp_path / "state.npz"), *more])


def test_one_window_per_clip_solves_the_window_only(tmp_path, monkeypatch):
    stand_ins(monkeypatch, tmp_path)
    assert next(producer.batches(args(tmp_path, "--lanes", "8"), "cpu")) == 0  # the first library: whole clips
    assert min(s["calls"] for s in Solver.solves) > producer.PREROLL + producer.LEAD + L
    Solver.solves.clear()
    stream = producer.batches(args(tmp_path, "--lanes", "8", "--one-window-per-clip"), "cpu")  # replays the state
    windows = 0
    for _ in range(4):
        seq = next(stream)
        assert seq >= 1
        with np.load(tmp_path / "pipe" / "A" / f"batch_{seq:07d}.npz") as z:
            for q, clear, name in zip(z["q"], z["clear"], z["names"], strict=True):
                clip, start = name.split("@")
                i, s, n = int(clip[4:]), int(start), LENGTHS[int(clip[4:]) % 3]
                assert (q[:, 7] == i).all()
                frames = np.minimum(np.arange(L), n - 1) if n <= L else q[0, 8] + np.arange(L)
                np.testing.assert_array_equal(q[:, 8], frames)
                np.testing.assert_allclose(clear, frames * 1e-4, rtol=1e-6)
                if n <= 1500:
                    assert q[0, 8] == s
                else:  # cropped to 1,500 frames at a random start first: the name counts from the crop
                    assert 0 <= q[0, 8] - s <= n - 1500
                first = int(q[0, 8]) - min(s, producer.LEAD)  # the solve began LEAD frames before the window
                assert any((i, first) in solve["first"] for solve in Solver.solves)
                windows += 1
    assert windows == 32
    assert max(s["calls"] for s in Solver.solves) <= producer.PREROLL + producer.LEAD + L


def test_lanes_follow_the_device(tmp_path, monkeypatch):
    for device, lanes in (("cpu", 4), ("cuda:0", 64)):
        stand_ins(monkeypatch, tmp_path / device)
        next(producer.batches(args(tmp_path / device), device))
        assert {s["lanes"] for s in Solver.solves} == {lanes}


def test_first_library_solves_64_clips_together():
    import argparse
    from pathlib import Path

    from canonmimic.retarget import lanes
    a = dict(pipes=Path("p"), models=Path("m"), window=250, batch=8, clips=None, exclude=None, seed_root=None,
             decode_cache=None, scores=None, feedback_share=None, one_window_per_clip=False, body_clearance=False,
             arm_rest=False, level_feet=False, device="cpu")
    for action, lanes_wanted in (("first", 64), ("online", None)):
        got = lanes.producer_args(argparse.Namespace(**a, action=action), "g1", 0, 25, Path("s.npz"))
        assert got.lanes == lanes_wanted


def test_whole_clips_are_solved_in_groups_of_similar_length(tmp_path, monkeypatch):
    from canonmimic.retarget import whole

    stand_ins(monkeypatch, tmp_path / "models")  # the robot "body"
    monkeypatch.setattr(whole, "LANES", 8)
    names = [f"clip{i}" for i in range(30)]
    (tmp_path / "clips.json").write_text(json.dumps(names))
    whole.main(["--robots", "body", "--clips", str(tmp_path / "clips.json"), "--out", str(tmp_path)])
    with np.load(tmp_path / "solved" / "body.npz") as z:
        assert list(z["names"]) == names and list(z["solver_joints"]) == ["a", "b"]
        for i, (a, b) in enumerate(zip(np.r_[0, z["ends"][:-1]], z["ends"], strict=True)):
            q = z["q"][a:b]
            assert len(q) == LENGTHS[i % 3] and (q[:, 7] == i).all()
            np.testing.assert_array_equal(q[:, 8], np.arange(len(q)))
    assert len(Solver.solves) == 4 and {s["lanes"] for s in Solver.solves} == {8}
    shortest = [n for n in range(30) if LENGTHS[n % 3] == 150][:8]  # the first group holds the shortest clips
    assert {c for c, _ in Solver.solves[0]["first"]} == set(shortest)
    assert not list((tmp_path / "solved").glob(".*"))  # no part file left
