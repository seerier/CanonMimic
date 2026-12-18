"""Reference motions for evaluation: whole human clips of BONES-SEED retargeted to robots, as canonmimic.evaluate reads
them. The same retargeter, calibration and floor rule as in training, without cutting the clips into windows.

  python -m canonmimic.retarget.references --robots t2 k1 [--clips configs/heldout_clips.json]
      [--checkpoint CKPT | --recipe configs/paper.json]

canonmimic.evaluate calls it for the references it lacks. Run it yourself with one GPU to make them ahead.
Robots are names of cards (canonmimic/robots). The motions are retargeted as in training, with retarget.corrections
of the checkpoint's recipe or of --recipe (default configs/default.json). The rest of the recipe is not used.

Each robot's references go to $CANONMIMIC_DATA/references/<robot>-<key>, the key a hash of what they are made from
(made_from.json beside them, with the GPU that made them): the corrections, the clip list, the robot (its card values,
model file and, for a generated body, its table of variations) and the code (canonmimic.retarget,
canonmimic/robots/robot.py, canonmimic/interface/joints.py and uv.lock). Another recipe,
list, robot or code gives another folder; an existing one is used as it is. They are made in a folder
references/.making-*, which a crash leaves behind: delete it. Files: root_pos_w, root_quat_w (wxyz), root_lin_vel_w,
root_ang_vel_w, joint_pos, joint_vel .npy with the frames of all clips one after the other at 50 Hz, motion_ends.npy,
motion_names.json, joint_names.json.

Clips are solved side by side in groups of 64 of similar length, and a clip's solution depends a little on its group
(about 1 clip in 20 ends in another arm or leg posture). The same list on the same type of GPU gives the same motions;
a part of it, retargeted alone, may not. canonmimic.evaluate --clips PART retargets PART alone, so compare scores on
the same list. configs/heldout_512.json is built as 8 whole groups of configs/heldout_clips.json, so that its groups
are the same alone as in the whole list (whether its motions are then the same has not been compared).

Clips whose source file is missing stop the program; clips with non-finite source frames are left out and named in the
output (configs/heldout_clips.json has none)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]


def recipe_of(checkpoint: Path) -> dict:
    """The recipe stored in a checkpoint of canonmimic.trainer.train (args.recipe)."""
    import torch

    recipe = torch.load(checkpoint, map_location="cpu", weights_only=False)["args"].get("recipe")
    if recipe is None:
        raise SystemExit(f"{checkpoint} holds no recipe: name the motions to play with --references")
    return recipe


def mjlab_g1_files() -> list[Path]:
    """The model files of mjlab's G1 (its MJCF and meshes, not mjlab's Python code), in an order that does not depend
    on where the package is installed; found on the import path as import finds the package, without importing it
    (its import sets MUJOCO_GL). Its gains come from mjlab's code, whose version uv.lock fixes."""
    for entry in sys.path:
        package = Path(entry or ".").resolve() / "mjlab"
        if (package / "__init__.py").is_file():
            here = package / "asset_zoo" / "robots" / "unitree_g1"
            if not here.is_dir():
                break
            files = (f for f in here.rglob("*") if f.is_file() and f.suffix != ".py" and "__pycache__" not in f.parts)
            return sorted(files, key=lambda f: f.relative_to(package))
    raise FileNotFoundError("mjlab's G1 (mjlab/asset_zoo/robots/unitree_g1) is not on the import path")


def card_values(card) -> bytes:
    """A robot card's values: its fields, nested ones included, and the source of the functions it names (fix_source,
    fix_model), which change its model. Not the text of the card's file, so that a comment, a docstring or a licence
    line there changes nothing."""
    import dataclasses
    import inspect

    def canon(v):
        if dataclasses.is_dataclass(v):
            return {"type": type(v).__name__, **{f.name: canon(getattr(v, f.name)) for f in dataclasses.fields(v)}}
        if isinstance(v, dict):
            return {str(k): canon(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [canon(x) for x in v]
        if callable(v):
            return {"function": f"{v.__module__}.{v.__qualname__}", "source": inspect.getsource(v)}
        return str(v) if isinstance(v, Path) else v

    return json.dumps(canon(card), sort_keys=True).encode()


def fingerprint(robot: str, robots_dir: Path, bodies=None) -> str:
    """sha256 of what a robot's bodies are made from: its card's values (card_values) and the bytes of the model file
    the card names (for the G1, whose model comes with mjlab, the model files of mjlab's G1); with the folder of
    generated bodies `bodies` (a recipe's "bodies", or canonmimic/body_generator/bodies), also the robot's table of
    variations there, the cards and model files of the robots its variations borrow feet or hands from, and the
    program that builds them."""
    import canonmimic.robots as cards
    from canonmimic.body_generator import build
    from canonmimic.robots.robot import maker_file

    def card_parts(name):
        card = cards.get(name)
        model = mjlab_g1_files() if card.model == "mjlab" else [maker_file(card, robots_dir)] if card.source else []
        return [name.encode() + card_values(card)] + [f.name.encode() + f.read_bytes() for f in model]

    parts = card_parts(robot)
    if bodies is not None:
        path = build.table(robot, bodies)
        lent = {d for b in json.loads(path.read_text())["bodies"] for d in (b.get("donors") or {}).values()}
        parts += [f.name.encode() + f.read_bytes() for f in (path, Path(build.__file__))]
        parts += [x for d in sorted(lent) for x in card_parts(d)]
    return hashlib.sha256(b"".join(parts)).hexdigest()


def retargeter() -> str:
    """sha256 of the code that makes references: canonmimic.retarget, the robot builder (canonmimic/robots/robot.py),
    the joint slots (canonmimic/interface/joints.py) and uv.lock."""
    pkg = Path(__file__).resolve().parents[1]
    files = sorted(Path(__file__).parent.glob("*.py")) + [pkg / "robots" / "robot.py", pkg / "interface" / "joints.py",
                                                         ROOT / "uv.lock"]
    return hashlib.sha256(b"".join(f.name.encode() + f.read_bytes() for f in files)).hexdigest()


def record(body: str, corrections: bool, names: list[str], data: Path, bodies_dir=None) -> dict:
    """What a body's references are made from; their folder is named by its hash (folder)."""
    from canonmimic.body_generator.build import TABLE
    from canonmimic.retarget.finisher import split_name

    robot, k = split_name(body)
    return {"corrections": bool(corrections), "clips": hashlib.sha256(json.dumps(names).encode()).hexdigest(),
            "robot": fingerprint(robot, data / "robots", (bodies_dir or TABLE) if k else None),
            "retargeter": retargeter()}


def folder(body: str, made: dict, data: Path) -> Path:
    key = hashlib.sha256(json.dumps(made, sort_keys=True).encode()).hexdigest()[:16]
    return data / "references" / f"{body}-{key}"


def write(solved: Path, dest: Path, model, tracked, airborne: bool) -> None:
    """The floor rule and the velocities of every solved clip -> the folder dest."""
    from canonmimic.retarget.finisher import finish, robot_of, write_library

    with np.load(solved) as z:
        z = dict(z)
    robot = robot_of(model, tracked, z["solver_joints"])
    ends = z["ends"]
    clips = [finish(robot, z["q"][a:b], z["clear"][a:b], float(s), airborne)
             for a, b, s in zip(np.r_[0, ends[:-1]], ends, z["root_scale"], strict=True)]
    write_library(dest, clips, robot.joints, z["names"])


def gpu() -> str | None:
    import torch

    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None


def make(bodies: list[str], clips: Path, corrections: bool, data: Path,
         bodies_dir: str | None = None) -> dict[str, Path]:
    """The references of every body: its folder under data/references, made where it is missing. Two programs that make
    the same folder at once both solve; the second keeps the first one's folder."""
    from canonmimic.retarget import models as robot_models
    from canonmimic.retarget.finisher import body_models, split_name
    from canonmimic.robots.download import download

    names = json.loads(clips.read_text())
    robots = sorted({split_name(b)[0] for b in bodies})
    download(robots, data / "robots", donors=any(split_name(b)[1] for b in bodies), bodies=bodies_dir)
    made = {b: record(b, corrections, names, data, bodies_dir) for b in bodies}
    want = {b: folder(b, made[b], data) for b in bodies}
    todo = [b for b in bodies if not (want[b] / "motion_names.json").is_file()]
    if todo:
        human = Path(os.environ["BONES_SEED_DIR"]) if os.environ.get("BONES_SEED_DIR") else data / "bones-seed"
        if not human.is_dir():  # where the retargeting step below reads them (soma.seed_root with CANONMIMIC_DATA=data)
            raise SystemExit(f"no {human}: get the human motions with tools/bones_seed.sh")
        (data / "references").mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=".making-", dir=data / "references"))

        def retarget(*args):
            env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "CANONMIMIC_DATA": str(Path(data).resolve())}
            env.setdefault("CANONMIMIC_DECODE_CACHE", os.path.abspath(data / "decodes"))  # as canonmimic.launch
            subprocess.run([sys.executable, "-m", *map(str, args)], check=True, env=env)

        robot_models.export(todo, stage / "models", data=data, folder=bodies_dir)
        retarget("canonmimic.retarget.calibration", "--models", stage / "models", *(["--level-feet"] * corrections),
                 *todo)
        retarget("canonmimic.retarget.whole", "--robots", *todo, "--clips", clips.resolve(), "--out", stage,
                 *(["--corrections"] * corrections))
        card = gpu()
        for body, (model, tracked) in body_models(todo, data=data, folder=bodies_dir).items():
            t0, solved = time.time(), stage / "solved" / f"{body}.npz"
            write(solved, stage / body, model, tracked, corrections)
            (stage / body / "made_from.json").write_text(json.dumps({**made[body], "gpu": card}, indent=1))
            try:
                os.replace(stage / body, want[body])
            except OSError:  # another program made it meanwhile
                if not (want[body] / "motion_names.json").is_file():
                    raise
                print(f"[references] {body}: {want[body]} was made meanwhile by another program; kept", flush=True)
                continue
            print(f"[references] {body}: {want[body]} ({time.time() - t0:.0f} s)", flush=True)
        shutil.rmtree(stage)
    return want


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robots", nargs="+", required=True)
    ap.add_argument("--clips", type=Path, default=ROOT / "configs" / "heldout_clips.json",
                    help="JSON list of BONES-SEED clip names (default: configs/heldout_clips.json)")
    how = ap.add_mutually_exclusive_group()
    how.add_argument("--checkpoint", type=Path, help="motions retargeted as for this policy's training")
    how.add_argument("--recipe", type=Path, help="as for a training with this recipe (default: configs/default.json)")
    a = ap.parse_args(argv)
    from canonmimic.recipe_file import bodies_dir, resolve

    recipe = recipe_of(a.checkpoint) if a.checkpoint else resolve(a.recipe)  # None: configs/default.json
    corrections, bodies_dir = recipe["retarget"]["corrections"], bodies_dir(recipe)
    data = Path(os.environ.get("CANONMIMIC_DATA", "data"))
    for body, path in make(a.robots, a.clips, corrections, data, bodies_dir).items():
        print(body, path)


if __name__ == "__main__":
    main()
