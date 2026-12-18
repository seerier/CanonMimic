"""canonmimic.recipe_file.resolve: a recipe states only what differs from configs/default.json. Run with: uv run --with
pytest pytest tests"""
import json
import os
from pathlib import Path

from canonmimic.recipe_file import DEFAULT, bodies_dir, resolve

ROOT = Path(__file__).resolve().parents[1]


def raises(fn, *a):
    try:
        fn(*a)
    except ValueError:
        return
    raise AssertionError("no ValueError")


def test_groups_merge_key_by_key_and_bodies_resolve(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps({"robots": ["g1"], "sampling": {"freeze_share": 0.0},
                                                 "trainer": {"act_lag_per": "episode"}, "bodies": "my_bodies"}))
    a, d = resolve(tmp_path / "a.json"), resolve()
    assert a["robots"] == ["g1"] and bodies_dir(a).resolve() == (tmp_path / "my_bodies").resolve()
    assert not Path(a["bodies"]).is_absolute()  # relative to the checkout
    assert a["sampling"] == {**d["sampling"], "freeze_share": 0.0}
    assert a["trainer"] == {**d["trainer"], "act_lag_per": "episode"}
    assert resolve(a) == a  # a resolved recipe resolves to itself
    assert resolve(DEFAULT) == d and "_comment" not in d


def test_unknown_names_stop(tmp_path):
    for bad in ({"robot": ["g1"]}, {"sampling": {"by_dificulty": False}}, {"library": 3}, {"randomization": 3}):
        (tmp_path / "b.json").write_text(json.dumps(bad))
        raises(resolve, tmp_path / "b.json")


def test_the_recipes():
    paper = resolve(ROOT / "configs" / "paper.json")
    assert paper["retarget"]["corrections"] is False and resolve()["retarget"]["corrections"] is True
    assert "randomization" not in resolve() and "randomization" not in paper  # optional: off unless named


def test_a_copy_of_a_runs_recipe_finds_its_bodies(tmp_path, monkeypatch):
    """RUN/run.json names the bodies relative to the checkout; a copy of that recipe elsewhere (launch's advice for a
    larger max_hours) finds them there, while a folder beside the file still comes first."""
    import canonmimic.recipe_file as R

    monkeypatch.setattr(R, "ROOT", tmp_path / "checkout")
    (tmp_path / "checkout" / "my_bodies").mkdir(parents=True)
    copy = tmp_path / "runs" / "mine" / "more.json"
    copy.parent.mkdir(parents=True)
    copy.write_text(json.dumps({"bodies": "my_bodies", "trainer": {"max_hours": 9}}))
    assert resolve(copy)["bodies"] == "my_bodies"
    (copy.parent / "my_bodies").mkdir()
    assert resolve(copy)["bodies"] == os.path.join("..", "runs", "mine", "my_bodies")
