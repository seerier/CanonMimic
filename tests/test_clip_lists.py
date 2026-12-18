"""Lists, limits and records that two programs must agree on: no held-out motion is trained on and the quick list is a
part of the held-out one; evaluation passes a clip by the trainer's termination limits and plays with the trainer's
evaluation friction; decoded clips are kept by what made them; drawn bodies come with their recipe. Run with:
uv run --with pytest pytest tests"""
import json
from pathlib import Path

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def raises(kind, f, *args):
    """f(*args) raises kind (pytest is not a package dependency)."""
    try:
        f(*args)
    except kind:
        return
    raise AssertionError(f"{kind.__name__} not raised")


def load(name):
    return json.loads((CONFIGS / name).read_text())


def test_held_out_motions_are_not_trained_on():
    train, held = load("train_clips.json"), load("heldout_clips.json")
    assert len(set(train)) == len(train) and len(set(held)) == len(held)
    take = lambda name: name.removesuffix("_M")  # a mirrored clip ends in _M
    assert not {take(n) for n in train} & {take(n) for n in held}


def test_quick_list_is_a_part_of_the_held_out_list_in_its_order():
    # 8 whole groups of 64 of the held-out list sorted by length (canonmimic.retarget.references solves clips in such
    # groups), so its references are the motions of the whole list's; the lengths need the data, not checked here
    held, quick = load("heldout_clips.json"), load("heldout_512.json")
    at = {n: i for i, n in enumerate(held)}
    assert len(quick) == 512 == len(set(quick)) and all(n in at for n in quick)
    assert [at[n] for n in quick] == sorted(at[n] for n in quick)


def test_launch_leaves_held_out_motions_out_of_own_lists(tmp_path):
    from canonmimic.launch import parse

    assert parse([tmp_path / "run"]).exclude is None  # the shipped list holds none
    own = tmp_path / "own.json"
    own.write_text(json.dumps(load("train_clips.json")[:3] + load("heldout_clips.json")[:2]))
    assert parse([tmp_path / "run", "--clips", own]).exclude == CONFIGS / "heldout_clips.json"
    held = load("heldout_clips.json")
    twin = next(f"{n}_M" for n in held if not n.endswith("_M") and f"{n}_M" not in held)  # not in the held-out list
    own.write_text(json.dumps(load("train_clips.json")[:3] + [twin]))  # the mirrored copy of a held-out motion
    assert parse([tmp_path / "run", "--clips", own]).exclude == CONFIGS / "heldout_clips.json"
    raises(SystemExit, parse, [tmp_path / "run", "--exclude", own])  # there is no other list to leave out


def test_the_retargeting_leaves_out_mirrored_copies_of_held_out_motions():
    from canonmimic.retarget.clips import ClipStore

    store = ClipStore.__new__(ClipStore)  # only the clip lists: no decoder
    store.todo, store.rows = (), (("a", "a.bvh"), ("a_M", "a_M.bvh"), ("b_M", "b_M.bvh"), ("c", "c.bvh"))
    store.exclude(["a", "b"])
    assert store.names == ("c",)


def test_pass_rule_is_the_training_termination():
    # the lenient rule is a fixed yardstick (canonmimic.evaluate); a change of the trainer's termination must be a
    # decision about both
    from canonmimic.evaluate import LIMITS
    from canonmimic.trainer.mdp import RewardCfg

    assert LIMITS["supermimic"][:2] == (RewardCfg().term_height, RewardCfg().term_tilt)


def test_evaluation_friction_is_the_trainers():
    from canonmimic.evaluate import FRICTION  # canonmimic.play sets it on the robot too
    from canonmimic.trainer.dr import EVAL_FRICTION

    assert FRICTION == EVAL_FRICTION


def test_decoded_clips_are_kept_by_what_made_them(tmp_path):
    import numpy as np

    from canonmimic.retarget.clips import ClipStore, key

    assert len({key("x", 5), key("x", 6), key("y", 5)}) == 3
    store = object.__new__(ClipStore)
    store.cache, store.rule, store.made_for = tmp_path, "body", (["a", "b"], 1.7)
    src = tmp_path / "x.bvh"
    src.write_text("12345")
    store._store("x", src, {"name": "x", "T": np.zeros((2, 2, 7))})
    assert store._cached("x", src)[0]
    store.made_for = (["b", "a"], 1.7)
    assert not store._cached("x", src)[0]  # decoded for other human joints: decoded again
    np.savez(store._cache_file("x", src), T=np.zeros((2, 2, 7)))  # a decode linked in from elsewhere: taken as it is
    assert store._cached("x", src)[0]


def test_drawn_bodies_come_with_their_recipe(tmp_path):
    from canonmimic.body_generator.draw import write_recipe
    from canonmimic.recipe_file import bodies_dir, resolve

    recipe = resolve(write_recipe(tmp_path, ["g1"], 3))
    assert bodies_dir(recipe).resolve() == tmp_path.resolve() and recipe["robots"] == ["g1"]
    assert recipe["bodies_per_robot"] == 3
