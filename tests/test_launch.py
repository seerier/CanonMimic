"""canonmimic.launch's run record: a begun run keeps its recipe, seed and clips, takes new values of the settings that
may change, and is refused when it has trained its updates already or was begun by an older version; a robot's
fingerprint follows its card's values, its model file, its table of generated bodies and the robots these borrow from.
No GPU is used (launch --plan writes nothing). Run with: uv run --with pytest pytest tests"""
import json
from pathlib import Path

import torch

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def refused(f, *args):
    try:
        f(*args)
    except SystemExit as e:
        return str(e)
    raise AssertionError(f"{f.__name__}{args} was not refused")


def planned(run, *more):
    from canonmimic.launch import parse, plan

    return plan(parse([run, *more]))


def begin(run, *more):
    """A run as canonmimic.launch leaves it after its first stage: RUN/run.json."""
    p = planned(run, *more)
    run.mkdir(parents=True)
    record = {**p["record"], "starts": []}
    record["inputs"]["fingerprints"] = {}
    (run / "run.json").write_text(json.dumps(record))
    return p


def test_one_interpreter_for_training_and_retargeting(tmp_path, monkeypatch):
    import re
    import sys

    from canonmimic.retarget.references import retargeter

    monkeypatch.setenv("CANONMIMIC_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    p = planned(tmp_path / "run")
    assert p["python"] == sys.executable
    stages = [pr for stage in p["stages"] for pr in stage["procs"]]
    for pr in [*stages, *p["stream"], p["train"]]:
        assert set(pr) == {"name", "argv", "env"}
        assert pr["argv"][0] == "-m"
    assert re.fullmatch("[0-9a-f]{64}", retargeter())


def test_a_begun_run_keeps_what_it_began_with(tmp_path, monkeypatch):
    monkeypatch.setenv("CANONMIMIC_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    run = tmp_path / "run"
    first = begin(run)
    assert "began with" in refused(planned, run, "--seed", "5")
    refused(planned, run, "--recipe", CONFIGS / "paper.json")
    own = tmp_path / "own.json"
    own.write_text(json.dumps(json.loads((CONFIGS / "train_clips.json").read_text())[:3]))
    assert "clips" in refused(planned, run, "--clips", own)
    longer = planned(run, "--iterations", "50000")["record"]["recipe"]["trainer"]
    assert longer["iterations"] == 50000
    later = tmp_path / "later.json"  # how often it saves may change: taken from the recipe named
    later.write_text(json.dumps({"trainer": {"last_every": 500}}))
    assert planned(run, "--recipe", later)["record"]["recipe"]["trainer"]["last_every"] == 500
    assert planned(run)["record"]["machine"]["ik_lanes"] == first["record"]["machine"]["ik_lanes"] == 6
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")  # goes on with one GPU: retargeting processes for that machine
    monkeypatch.setattr("os.sched_getaffinity", lambda pid: set(range(8)))
    assert planned(run)["record"]["machine"]["ik_lanes"] == 3


def test_a_run_that_has_trained_its_updates_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("CANONMIMIC_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    run = tmp_path / "run"
    iterations = begin(run)["record"]["recipe"]["trainer"]["iterations"]
    (run / "train").mkdir()
    torch.save({"iteration": iterations, "wall_time": 60.0}, run / "train" / "last.pt")
    assert "--iterations" in refused(planned, run)
    assert planned(run, "--iterations", str(iterations + 1000))["train"]["argv"].count("--resume") == 1


def test_a_recipe_named_on_resume_changes_only_what_it_sets(tmp_path, monkeypatch):
    monkeypatch.setenv("CANONMIMIC_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    run = tmp_path / "run"
    begin(run, "--iterations", "5000")
    later = tmp_path / "later.json"
    later.write_text(json.dumps({"trainer": {"last_every": 500}}))
    for named in (later, CONFIGS / "default.json"):  # the default's 3,000 updates are not taken over
        trainer = planned(run, "--recipe", named)["record"]["recipe"]["trainer"]
        assert trainer["iterations"] == 5000
    assert planned(run, "--recipe", later)["record"]["recipe"]["trainer"]["last_every"] == 500
    (run / "train").mkdir()
    torch.save({"iteration": 5000, "wall_time": 60.0}, run / "train" / "last.pt")
    for named in (later, CONFIGS / "default.json"):
        assert "--iterations" in refused(planned, run, "--recipe", named)


def test_a_run_that_has_used_its_hours_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("CANONMIMIC_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    hours = {h: tmp_path / f"hours{h}.json" for h in (1, 2)}
    for h, path in hours.items():
        path.write_text(json.dumps({"trainer": {"max_hours": h}}))
    run = tmp_path / "run"
    begin(run, "--recipe", hours[1])
    (run / "train").mkdir()
    torch.save({"iteration": 100, "wall_time": 3600.0}, run / "train" / "last.pt")
    assert "max_hours" in refused(planned, run)
    assert planned(run, "--recipe", hours[2])["record"]["recipe"]["trainer"]["max_hours"] == 2


def test_folders_of_older_versions_and_unfinished_saves_are_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("CANONMIMIC_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    old = tmp_path / "old"
    old.mkdir()
    (old / "launch.json").write_text("{}")
    assert "no run.json" in refused(planned, old)
    run = tmp_path / "run"
    begin(run)
    (run / "train").mkdir()
    (run / "train" / "ckpt_002500.pt").write_bytes(b"")
    assert "no last.pt" in refused(planned, run)


def test_fingerprint_follows_card_model_table_and_donors(tmp_path, monkeypatch):
    import canonmimic.robots.robot as robot_module
    from canonmimic.body_generator import build
    from canonmimic.retarget.references import fingerprint

    # robots whose cards name a model file (the G1's comes with mjlab)
    monkeypatch.setattr(robot_module, "maker_file", lambda card, robots: robots / f"{card.name}.xml")
    table = tmp_path / "t2.json"
    monkeypatch.setattr(build, "table", lambda robot, folder: table)
    for name in ("t2", "k1", "elf3"):
        (tmp_path / f"{name}.xml").write_text(name)
    table.write_text(json.dumps({"bodies": [{"donors": {"feet": "k1"}}]}))
    plain, generated = fingerprint("t2", tmp_path), fingerprint("t2", tmp_path, tmp_path)
    assert plain != generated
    (tmp_path / "k1.xml").write_text("k1, changed")  # the model file of a robot the bodies borrow feet from
    assert fingerprint("t2", tmp_path) == plain
    assert fingerprint("t2", tmp_path, tmp_path) != generated
    generated = fingerprint("t2", tmp_path, tmp_path)
    table.write_text(json.dumps({"bodies": [{"donors": {"feet": "elf3"}}]}))  # the table of variations
    assert fingerprint("t2", tmp_path, tmp_path) != generated
    (tmp_path / "t2.xml").write_text("t2, changed")  # the robot's own model file
    assert fingerprint("t2", tmp_path) != plain


def test_fingerprint_follows_card_values_not_card_text(tmp_path, monkeypatch):
    """The fingerprint reads a card's values, not the text of its file, so a comment, docstring or licence line there
    changes nothing; another value of the card, or another function it names (fix_model), changes it."""
    import dataclasses

    import canonmimic.robots as cards
    import canonmimic.robots.robot as robot_module
    from canonmimic.retarget.references import card_values, fingerprint

    monkeypatch.setattr(robot_module, "maker_file", lambda card, robots: robots / f"{card.name}.xml")
    (tmp_path / "t2.xml").write_text("t2")
    text = Path(cards.__file__).with_name("t2.py").resolve()
    read = Path.read_bytes

    def guarded(self):
        assert self.resolve() != text, "the fingerprint read the card's file"
        return read(self)

    monkeypatch.setattr(Path, "read_bytes", guarded)
    assert fingerprint("t2", tmp_path) == fingerprint("t2", tmp_path)
    card = cards.get("t2")
    assert card_values(dataclasses.replace(card, start_height=card.start_height + 0.01)) != card_values(card)

    def another(root):  # in place of the card's fix_model
        return None

    assert card_values(dataclasses.replace(card, fix_model=another)) != card_values(card)


def test_the_g1s_fingerprint_follows_mjlab(tmp_path, monkeypatch):
    import shutil
    import sys

    from canonmimic.retarget.references import fingerprint, mjlab_g1_files

    files = mjlab_g1_files()
    names = {f.name for f in files}
    assert "g1.xml" in names and not any(f.suffix == ".py" for f in files)  # the model files, not mjlab's code
    here = fingerprint("g1", tmp_path / "a")
    assert here == fingerprint("g1", tmp_path / "b")  # no download for the G1
    package = files[0].parents[[p.name for p in files[0].parents].index("mjlab")]
    for where in ("x", "y"):  # the same package installed in two places
        shutil.copytree(package, tmp_path / where / "mjlab", ignore=shutil.ignore_patterns("__pycache__"))
    with open(tmp_path / "x" / "mjlab" / "__init__.py", "a") as f:
        f.write("# changed\n")  # mjlab's code: not the G1's model
    with monkeypatch.context() as m:
        m.setattr(sys, "path", [str(tmp_path / "x"), *sys.path])
        assert fingerprint("g1", tmp_path) == here
    xml = tmp_path / "y" / "mjlab" / "asset_zoo" / "robots" / "unitree_g1" / "xmls" / "g1.xml"
    xml.write_bytes(xml.read_bytes() + b"\n")
    with monkeypatch.context() as m:
        m.setattr(sys, "path", [str(tmp_path / "y"), *sys.path])
        assert fingerprint("g1", tmp_path) != here
    fake = tmp_path / "fake" / "mjlab"  # a folder that import would not take: no __init__.py
    (fake / "asset_zoo" / "robots" / "unitree_g1").mkdir(parents=True)
    (fake / "asset_zoo" / "robots" / "unitree_g1" / "g1.xml").write_text("<mujoco/>")
    monkeypatch.setattr(sys, "path", [str(tmp_path / "fake"), *sys.path])
    assert mjlab_g1_files() == files


def test_every_body_counts_its_own_starts(tmp_path):
    """A run that goes on with other lanes: each body draws with the count of its own earlier starts, so no body draws
    with a seed it drew with before (canonmimic.retarget.lanes)."""
    from canonmimic.retarget.lanes import body_start

    first = {b: body_start(tmp_path, b) for b in ("a", "b", "c")}  # the first start: three bodies in one lane
    assert first == {"a": 0, "b": 0, "c": 0}
    assert [body_start(tmp_path, b) for b in ("a",)] == [1]  # its process died and started again: one body per lane
    assert [body_start(tmp_path, b) for b in ("b", "c")] == [1, 1]
    assert body_start(tmp_path, "a") == 2
