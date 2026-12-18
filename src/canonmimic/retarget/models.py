"""Per-body files for retargeting, written on the CPU:
<out>/<body>/model.xml       the body's model (MjSpec.to_xml, mesh paths absolute)
<out>/<body>/model_ik.xml    the same without the root's free joint (the IK solver's model)
<out>/<body>/meta.json       {body, robot, tracked (the 14 role links), hinges (model order), slots [{joint, slot, sign,
                             offset}]}
The robot itself is written from its raw model file (the entity's spec_fn; its free joint element removed for the IK
file), a generated body from build_spec (the free joint removed from a copy of the spec). A generated body's XML,
rounded by to_xml, can fail MuJoCo's inertia check (A + B >= C) on a link; its files then get compiler
balanceinertia="true" (only kinematics and geometry are read from them; the finisher and the trainer compile the exact
body).
  python -m canonmimic.retarget.models --out DIR BODY ..."""

from __future__ import annotations

import argparse
import json
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from canonmimic.retarget.finisher import split_name


def hinges(m) -> list[str]:
    return [m.joint(j).name for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]


def _absolute_meshes(spec):
    for mesh in spec.meshes:
        if mesh.file and not Path(mesh.file).is_absolute():
            mesh.file = str((Path(spec.modelfiledir or ".") / (spec.meshdir or "") / mesh.file).resolve())


def _loads(path: Path) -> mujoco.MjModel | None:
    try:
        return mujoco.MjModel.from_xml_path(str(path))
    except ValueError as e:
        if "A + B >= C" not in str(e):
            raise
        return None


def _balance_inertia(path: Path) -> None:
    tree = ET.parse(path)
    root = tree.getroot()
    comp = root.find("compiler")
    if comp is None:
        comp = ET.Element("compiler")
        root.insert(0, comp)
    comp.set("balanceinertia", "true")
    tree.write(path, encoding="utf-8")


def pinned_copy(spec):
    """Copy with the root's free joint removed (keyframes shortened accordingly)."""
    s = spec.copy()
    for j in s.joints:
        if int(j.type) == int(mujoco.mjtJoint.mjJNT_FREE):
            s.delete(j)
            for k in s.keys:
                q = list(k.qpos)
                if len(q) >= 7:
                    k.qpos = q[7:]
                v = list(k.qvel)
                if len(v) >= 6:
                    k.qvel = v[6:]
            break
    return s


def _robot_files(folder: Path, spec) -> None:
    """The robot itself: mesh file paths made absolute; model.xml = to_xml (materials dropped if the reload fails on
    one); model_ik.xml = model.xml without the root's free joint element."""
    _absolute_meshes(spec)
    xml = spec.to_xml()
    p = folder / "model.xml"
    p.write_text(xml)
    try:
        mujoco.MjModel.from_xml_path(str(p))
    except ValueError as exc:
        if "material" not in str(exc):
            raise
        p.write_text(re.sub(r'\s+material="[^"]*"', "", xml))
    tree = ET.parse(p)
    root = tree.find("worldbody/body")
    (free,) = [j for j in root if j.tag == "freejoint" or j.get("type") == "free"]
    root.remove(free)
    tree.write(folder / "model_ik.xml", encoding="utf-8")


def _generated_files(folder: Path, spec, model_dir: str) -> None:
    """A generated body: mesh and texture folders made absolute (from the robot's model folder); model.xml = to_xml,
    model_ik.xml = to_xml of the copy without the free joint."""
    s = spec.copy()
    for attr in ("meshdir", "texturedir"):
        v = getattr(s, attr) or ""
        if not os.path.isabs(v):
            setattr(s, attr, os.path.join(model_dir, v))
    (folder / "model.xml").write_text(s.to_xml())
    (folder / "model_ik.xml").write_text(pinned_copy(s).to_xml())


def write_body(folder: Path, spec, compiled, tracked, slots, body: str, robot: str, model_dir: str | None) -> dict:
    """model.xml, model_ik.xml and meta.json of one body (model_dir None: the robot itself); returns meta."""
    folder.mkdir(parents=True, exist_ok=True)
    if model_dir is None:
        _robot_files(folder, spec)
    else:
        _generated_files(folder, spec, model_dir)
    edit = None
    for f in ("model.xml", "model_ik.xml"):
        if _loads(folder / f) is None:
            _balance_inertia(folder / f)
            edit = "compiler balanceinertia=true (to_xml rounding fails the inertia check)"
    reloaded = mujoco.MjModel.from_xml_path(str(folder / "model.xml"))
    names = hinges(compiled)
    if hinges(reloaded) != names or reloaded.nbody != compiled.nbody:
        raise ValueError(f"{body}: model.xml reloads with other joints or bodies")
    if not all(reloaded.body(b).id > 0 for b in tracked):
        raise ValueError(f"{body}: a tracked link is missing from model.xml")
    meta = {"body": body, "robot": robot, "tracked": list(tracked), "hinges": names, "slots": slots}
    if edit:
        meta["xml_edit"] = edit
    part = folder / "meta.json.part"  # meta.json marks the body done: written last, atomically
    part.write_text(json.dumps(meta, indent=1) + "\n")
    os.replace(part, folder / "meta.json")
    return meta


def export(names, out: Path, data=None, folder=None) -> None:
    from canonmimic.body_generator.build import Base, build_spec, load_bodies
    from canonmimic.interface.joints import SLOTS
    from canonmimic.robots import get
    from canonmimic.robots.robot import build

    data = Path(data or os.environ.get("CANONMIMIC_DATA", "data"))
    bases = {}

    def base(name):
        if name not in bases:
            bases[name] = Base(build(get(name), data / "robots", data / "models"))
        return bases[name]

    for name in names:
        if (out / name / "meta.json").exists():
            continue
        robot, k = split_name(name)
        B = base(robot)
        if k == 0:
            spec = B.built.entity_cfg(0).spec_fn()
            jmap = B.robot.joint_map
            # a robot's zero offsets rounded to float32: with --arm-rest, a few clips end in another arm pose when an
            # offset moves by 1e-8 rad, so the rounding is part of the retargeting
            slots = [{"joint": jmap.joint(s), "slot": s, "sign": float(jmap.sign.get(s, 1.0)),
                      "offset": float(np.float32(jmap.offset.get(s, 0.0)))} for s in SLOTS]
        else:
            (body,) = [b for b in load_bodies(robot, folder) if b["name"] == name]
            donors = {d: base(d) for d in sorted((body.get("donors") or {}).values())}
            spec = build_spec(B, body, donors)
            slots = [{"joint": r["joint"], "slot": r["slot"], "sign": float(r["sign"]), "offset": float(r["offset"])}
                     for r in body["joint_map"]]
        compiled = spec.compile()
        write_body(out / name, spec, compiled, B.robot.tracked, slots, name, robot,
                   None if k == 0 else (B.fresh().modelfiledir or ""))
        print(f"[models] {name}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bodies-dir", type=Path, help="folder of the generated bodies (a recipe's \"bodies\")")
    ap.add_argument("bodies", nargs="+")
    a = ap.parse_args(argv)
    export(a.bodies, a.out, folder=a.bodies_dir)


if __name__ == "__main__":
    main()
