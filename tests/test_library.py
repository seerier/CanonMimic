"""The library's eviction statistics: those of a few bodies are their rows of the statistics of all.

  uv run --with pytest pytest tests"""

import numpy as np
import torch

from canonmimic.components.library import Library


def test_slot_stats_of_some_bodies():
    g = torch.Generator().manual_seed(11)
    lib = Library.__new__(Library)
    lib.n_bodies, lib.K, lib.bins_per_slot = 6, 8, 5
    n = lib.n_bodies * lib.K * lib.bins_per_slot
    lib.live = torch.rand(n, generator=g) > 0.25
    lib.bin_G = torch.randn(n, generator=g) * 3.0 + 5.0
    lib.bin_G[0::17] = float("nan")
    lib.bin_fail = torch.rand(n, generator=g)
    lib.bin_fail[3::19] = float("inf")
    G, fail = lib.slot_stats()
    some = [4, 1, 5]
    G_some, fail_some = lib.slot_stats(some)
    np.testing.assert_array_equal(G_some, G[some])
    np.testing.assert_array_equal(fail_some, fail[some])
    lib.sampling = {"by_difficulty": True}
    stats = lib.due_stats([((4, 1), None), ((5,), None)])
    np.testing.assert_array_equal(stats[0][[stats[2][b] for b in (4, 1)]], G[[4, 1]])



def fake_derive(L, dt=0.02):
    """derive() stand-in: central differences in time, as PartyMimic's MotionLib; contact where the root is low."""
    from types import SimpleNamespace

    def derive(b, arrays, count):
        p = torch.as_tensor(np.array(arrays["root_pos_w"], dtype=np.float32))
        q = torch.as_tensor(np.array(arrays["joint_pos"], dtype=np.float32))
        v, qd = (torch.gradient(x, spacing=dt, dim=1)[0] for x in (p, q))
        n, flat = count * L, (lambda x: x.reshape(count * L, *x.shape[2:]))
        c = SimpleNamespace(root_p=flat(p), root_R=torch.eye(3).repeat(n, 1, 1), root_v=flat(v),
                            root_w=torch.zeros(n, 3), q=flat(q), qd=flat(qd), root_v_local=flat(v).clone(),
                            root_w_local=torch.zeros(n, 3), body_p=flat(p)[:, None].repeat(1, 14, 1).clone(),
                            body_R=torch.eye(3).repeat(n, 14, 1, 1), body_v=torch.zeros(n, 14, 3),
                            body_w=torch.zeros(n, 14, 3))
        c.ref_contact = (c.root_p[:, 2:3] < 0.05).float().repeat(1, 2)
        return c
    return derive


def windows(q, pos=None):
    W, L = q.shape[:2]
    pos = np.zeros((W, L, 3), np.float32) if pos is None else pos
    return {"root_pos_w": pos, "root_quat_w": np.tile([1, 0, 0, 0], (W, L, 1)).astype(np.float32), "joint_pos": q}


def test_freeze_frames_hold_from_a_still_frame_far_from_the_end():
    from canonmimic.components.library import freeze_frames

    W, L, m = 4000, 250, 100
    still = np.random.default_rng(0).random((W, L)) < 0.01
    still[:1000] = False  # never still
    still[1000:1500] = False
    still[1000:1500, L - m:] = True  # still only too near the end
    at, has = freeze_frames(still, m, 0.1, np.random.default_rng(1))
    assert (at[:1500] == -1).all() and has == int(still[:, : L - m].any(1).sum())
    held = np.flatnonzero(at >= 0)
    assert (at[held] <= L - 1 - m).all() and still[held, at[held]].all()
    assert abs(len(held) / W - 0.1) < 0.02  # the share of all windows, not of those with a still frame
    assert (freeze_frames(still, m, 0.0, None)[0] == -1).all()
    # one window per call in mixed order (online refreshes): the fraction seen so far keeps the share
    rng, seen, cand, frozen = np.random.default_rng(2), 0, 0, 0
    for w in rng.permutation(W):
        one = still[w: w + 1]
        seen, cand = seen + 1, cand + int(one[:, : L - m].any())
        frozen += int(freeze_frames(one, m, 0.1, rng, fraction=cand / seen)[0][0] >= 0)
    assert abs(frozen / W - 0.1) < 0.02


def test_a_window_holds_only_after_movement_and_not_in_a_repeated_tail():
    L = 200
    q = np.zeros((1, L, 1), np.float32)
    q[0, 60:80, 0] = 0.1 * np.arange(1, 21)  # an opening rest (frames 0 to 58), then a movement to 2.0
    q[0, 80:140, 0] = 2.0  # still: frames 80 to 129 have the movement within the 50 frames before them
    q[0, 140:170, 0] = 2.0 + 0.1 * np.arange(1, 31)  # another movement to 5.0 ...
    q[0, 170:, 0] = 5.0  # ... and a padded tail: holding there changes nothing
    lib = Library.__new__(Library)
    lib.L = L
    still = lib.still_frames(fake_derive(L)(0, windows(q), 1), 1)
    assert np.flatnonzero(still[0]).tolist() == list(range(80, 130))


def test_a_frozen_window_holds_its_frame_contact_and_label(monkeypatch):
    from canonmimic.components import library
    from canonmimic.components.library import TABLE_FIELDS

    monkeypatch.setattr(library, "FREEZE_FRAMES", 3)

    L = 10
    derive = fake_derive(L)
    pos = np.zeros((3, L, 3), np.float32)
    pos[0, :, 0] = np.arange(L)  # moving: never still
    pos[2, :, 2] = 1.0  # still but off the floor
    q = np.zeros((3, L, 2), np.float32)
    q[1, :, 0] = [0, 1, 2, 5, 5, 5, 8, 9, 10, 11]  # frame 4 is the only still frame of window 1 (after movement)
    arrays = windows(q, pos)
    lib = Library.__new__(Library)
    lib.L, lib.device, lib.derive = L, "cpu", derive
    lib.stats = {"frozen": 0, "freeze_candidates": 0, "freeze_seen": 0}
    lib.sampling = {"freeze_share": 0.0}
    same, labels = lib.freeze(0, arrays, derive(0, arrays, 3), ["a@0", "b@50", "c@100"])
    assert labels == ["a@0", "b@50", "c@100"] and lib.stats["freeze_seen"] == 0  # off: no draw
    lib.sampling["freeze_share"], lib.freeze_rng = 1.0, np.random.default_rng(0)
    clips, labels = lib.freeze(0, arrays, derive(0, arrays, 3), ["a@0", "b@50", "c@100"])
    assert labels == ["a@0", "b#freeze54@50", "c@100"]
    assert lib.stats == {"frozen": 1, "freeze_candidates": 1, "freeze_seen": 3}
    for name in TABLE_FIELDS:
        got, ref = getattr(clips, name).view(3, L, -1), getattr(same, name).view(3, L, -1)
        torch.testing.assert_close(got[[0, 2]], ref[[0, 2]])  # the other windows are untouched
        torch.testing.assert_close(got[1, :4], ref[1, :4], msg=name)  # before the held frame as before
    assert (clips.q.view(3, L, -1)[1, 4:, 0] == 5).all() and (clips.qd.view(3, L, -1)[1, 4:] == 0).all()
    assert (clips.ref_contact.view(3, L, -1)[1] == 1).all()
