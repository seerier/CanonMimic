"""Recipes (configs/*.json). configs/default.json holds every setting; any other recipe states only what differs from
it. resolve() lays a recipe over the default: a group (a JSON object such as "sampling") key by key, any other value in
place of the default's. A name the default does not have stops with an error, so that a misspelt setting is not
ignored; one group is optional, "randomization" (canonmimic.components.randomize), off when absent. The "trainer"
group takes any flag of canonmimic.trainer.train (canonmimic.launch checks the names). "_comment" is for the reader.
A resolved recipe, as a run and its checkpoints store it, resolves to itself. Standard library only. Records
(RUN/run.json, checkpoints, summary.json) name files and folders relative to the checkout or the data folder, never by
a path of the machine (recorded)."""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # the checkout
DEFAULT = ROOT / "configs" / "default.json"
OPEN = ("trainer",)  # groups that may name keys the default does not set
OPTIONAL = ("randomization",)  # groups the default does not have: off unless a recipe names them


def resolve(recipe=None) -> dict:
    """The recipe in a file, or a dict, laid over configs/default.json (None: the default). "bodies" in a file, a folder
    relative to the file, becomes relative to the checkout (bodies_dir reads it); a folder that is not there but is
    relative to the checkout (as RUN/run.json's recipe names it) is taken from the checkout."""
    out = {k: v for k, v in json.loads(DEFAULT.read_text()).items() if not k.startswith("_")}
    own = recipe if isinstance(recipe, dict) else {} if recipe is None else json.loads(Path(recipe).read_text())
    for k, v in own.items():
        if k.startswith("_"):
            continue
        if k in OPTIONAL and k not in out:
            if not isinstance(v, dict):
                raise ValueError(f"{recipe}: {k} {v!r}: not a group")
            out[k] = dict(v)
            continue
        if k not in out:
            raise ValueError(f"{recipe}: unknown setting {k!r}; configs/default.json has {sorted(out)}")
        if isinstance(out[k], dict):
            extra = set(v) - set(out[k]) if isinstance(v, dict) else None
            if extra is None or (extra and k not in OPEN):
                raise ValueError(f"{recipe}: {k} {v!r}: not a group of the settings {sorted(out[k])}")
            out[k] = {**out[k], **v}
        else:
            out[k] = v
    if isinstance(own.get("bodies"), str) and not isinstance(recipe, dict):
        folder = Path(recipe).parent / own["bodies"]
        if not folder.is_dir() and (ROOT / own["bodies"]).is_dir():
            folder = ROOT / own["bodies"]
        out["bodies"] = os.path.relpath(folder.resolve(), ROOT)
    return out


def bodies_dir(recipe: dict) -> Path | None:
    """The folder of a recipe's own generated bodies ("bodies", relative to the checkout), or None."""
    return ROOT / recipe["bodies"] if recipe.get("bodies") else None


def recorded(path, *bases) -> str:
    """How a record names a file or folder: relative to the first of bases (default: the checkout) that holds it, else
    by its name alone (a sha256 beside it identifies the content)."""
    path = Path(path).resolve()
    for base in bases or (ROOT,):
        if path.is_relative_to(Path(base).resolve()):
            return path.relative_to(Path(base).resolve()).as_posix()
    return path.name
