"""Records carry no path of the machine and no host name: RUN/run.json (canonmimic.launch), the arguments the trainer
stores in every checkpoint (its command line and recipe) and summary.json (canonmimic.evaluate), here with the
recipe's own bodies and a clip list outside the checkout. No GPU is used. Run with: uv run --with pytest pytest tests"""
import json
import os
import shutil
import socket
from pathlib import Path

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def strings(value):
    if isinstance(value, dict):
        for k, v in value.items():
            yield str(k)
            yield from strings(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from strings(v)
    elif value is not None:
        yield str(value)


def machine_paths(value) -> list[str]:
    hosts = {os.uname().nodename, socket.gethostname()}
    return [s for s in strings(value) if os.path.isabs(s) or any(h and h in s for h in hosts)]


def test_records_name_no_path_of_the_machine(tmp_path, monkeypatch):
    import canonmimic.launch as launch
    from canonmimic.body_generator.build import TABLE
    from canonmimic.components import load_recipe
    from canonmimic.evaluate import LIMITS, summary_of

    data = tmp_path / "data"
    monkeypatch.setenv("CANONMIMIC_DATA", str(data))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setattr(launch, "fingerprints", lambda recipe, robots_dir: {r: "hash" for r in recipe["robots"]})
    bodies = tmp_path / "my_bodies"  # the recipe's own bodies, outside the checkout
    bodies.mkdir()
    shutil.copy(TABLE / "g1.json", bodies / "g1.json")
    (bodies / "recipe.json").write_text(json.dumps({"robots": ["g1"], "bodies_per_robot": 3, "bodies": "."}))
    own = tmp_path / "own_clips.json"  # a clip list outside the checkout
    own.write_text(json.dumps(json.loads((CONFIGS / "train_clips.json").read_text())[:3]))
    run = tmp_path / "run"
    p = launch.plan(launch.parse([run, "--recipe", bodies / "recipe.json", "--clips", own]))
    run.mkdir()
    launch.write_record(p)
    record = json.loads((run / "run.json").read_text())
    assert record["inputs"]["clips"] == "own_clips.json" and machine_paths(record) == []
    argv = p["train"]["argv"]
    trainer = argv[argv.index("canonmimic.trainer.train") + 1:]  # what the trainer parses and stores
    assert machine_paths(trainer) == []
    assert machine_paths(load_recipe(record["recipe"])) == []  # args.recipe
    ckpt = tmp_path / "ckpt_000100.pt"
    ckpt.write_bytes(b"")
    rows = [{"robot": "g1", **{rule: 1 for rule in LIMITS}, "return": 0.5, "finite": True}]
    folder = data / "references" / "g1-0123"
    folder.mkdir(parents=True)
    (folder / "made_from.json").write_text(json.dumps({"corrections": True, "clips": "hash", "gpu": "NVIDIA A40"}))
    summary = summary_of(ckpt, 100, {"g1": folder}, data, CONFIGS / "heldout_512.json", 0, 1.0, rows)
    assert summary["references"] == {"g1": "references/g1-0123"} and summary["clips"] == "configs/heldout_512.json"
    assert summary["made_from"]["g1"]["corrections"] is True and machine_paths(summary) == []
