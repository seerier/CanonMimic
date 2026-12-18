"""Write the robot card of a robot that comes as one MuJoCo file, for example one an AI agent designed with the
instructions on the project page (https://canonmimic.github.io):

  python -m canonmimic.robots.from_file mybot/robot.xml --name mybot

writes mybot.py beside the other cards; export, references, evaluation and training then take the robot by its name. A
.zip with robot.xml, meshes and textures is unpacked into the data folder first. The file must follow the page's rules:

  - metres, kilograms, radians; z up, the robot faces +x, its left is +y;
  - the pelvis (or the torso) is the root with a free joint, every other joint a named hinge with a range and a position
    servo (kp, kv, forcerange);
  - what is only drawn does not collide, and some shapes do (contype and conaffinity 1);
  - the damping of a motor is the kv of its servo, not the damping of the joint;
  - no <frame>, <include> or <replicate> elements;
  - sites lm_pelvis, lm_torso, lm_<side>_{hip,knee,foot,shoulder,elbow,hand}, each at the joint, on the link below it.
    Of the three links of a hip or a shoulder take the roll link, as the cards here do; where the pitch joint comes last,
    take the last link (the thigh, the upper arm);
  - with all joints at 0 the robot stands with its arms down or out to the sides. It starts in that pose, or in the
    keyframe "stand" if the file has one.

The joints are recognised by the limb they are on and the axis they turn about (pitch y, roll x, yaw z), in any order
and under any name. Read the printed table: a joint in the wrong slot, or a wrong sign, makes the policy fail. The motor
values are the file's servos; for a real robot check that they are the ones it runs with. After a change of the file
write the card again, with --replace."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import itertools
import keyword
import os
import re
import xml.etree.ElementTree as ET
import zipfile
from math import pi
from pathlib import Path

import mujoco
import numpy as np

from canonmimic.interface.joints import SLOTS
from canonmimic.robots.robot import TORSO_POINT

ROLES = ("pelvis", *(f"left_{p}" for p in ("hip", "knee", "foot")), *(f"right_{p}" for p in ("hip", "knee", "foot")),
         "torso", *(f"left_{p}" for p in ("shoulder", "elbow", "hand")),
         *(f"right_{p}" for p in ("shoulder", "elbow", "hand")))  # the order of Robot.tracked
AXES = {"pitch": (0, 1, 0), "roll": (1, 0, 0), "yaw": (0, 0, 1), "knee": (0, 1, 0), "elbow": (0, 1, 0)}
MIN_COS = 0.65          # an axis within 49 degrees of a slot's can fill it
HAND_AWAY = 0.01        # m: a hand site farther from its link's origin becomes a hand point
STAND_S, MAX_DROP = 3.0, 0.05
DEEP = 0.005            # m: shapes deeper inside each other than this in the start pose are reported
MARK = "Written by canonmimic.robots.from_file"


class CardError(Exception):
    pass


def axis_of(slot: str) -> np.ndarray:
    return np.array(next(v for k, v in AXES.items() if slot.endswith(f"{k}_joint")), float)


def hinges(m, b: int) -> list[int]:
    first = int(m.body_jntadr[b])
    return [j for j in range(first, first + int(m.body_jntnum[b])) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]


def chain(m, start: int, end: int, with_end: bool) -> list[int]:
    """The hinges between two bodies, the start body's own left out."""
    bodies, b = [], end
    while b != start:
        if b == 0:
            raise CardError(f"body {m.body(end).name} is not below body {m.body(start).name}")
        bodies.append(b)
        b = int(m.body_parentid[b])
    return [j for b in reversed(bodies[0 if with_end else 1:]) for j in hinges(m, b)]


def assign(d, joints: list[int], slots: list[str]) -> dict[str, tuple[int, float]]:
    """slot -> (joint, sign): as many pairs as possible, with the best aligned axes in all (of equally good ones, the
    one that turns fewer joints around)."""
    k, best, score = min(len(joints), len(slots)), {}, -1.0
    while k and not best:  # a joint about an odd axis leaves its slot empty
        for js in itertools.permutations(joints, k):
            for ss in itertools.combinations(slots, k):
                c = [float(d.xaxis[j] @ axis_of(s)) for j, s in zip(js, ss)]
                fit = sum(map(abs, c)) + 1e-3 * sum(x > 0 for x in c)
                if min(map(abs, c)) >= MIN_COS and fit > score:
                    score, best = fit, {s: (j, 1.0 if x > 0 else -1.0) for s, j, x in zip(ss, js, c)}
        k -= 1
    return best


def bottom(m, d, g: int) -> float:
    """Height of the lowest point of a geom."""
    z, row, s, t = d.geom_xpos[g][2], np.abs(d.geom_xmat[g][6:9]), m.geom_size[g], m.geom_type[g]
    kind = mujoco.mjtGeom
    if t == kind.mjGEOM_SPHERE:
        return z - s[0]
    if t == kind.mjGEOM_CAPSULE:
        return z - s[0] - row[2] * s[1]
    if t == kind.mjGEOM_CYLINDER:
        return z - row[2] * s[1] - s[0] * np.sqrt(max(0.0, 1 - row[2] ** 2))
    if t == kind.mjGEOM_BOX:
        return z - row @ s
    if t == kind.mjGEOM_ELLIPSOID:
        return z - np.linalg.norm(row * s)
    if t == kind.mjGEOM_MESH:
        k = m.geom_dataid[g]
        return z + (m.mesh_vert[m.mesh_vertadr[k]:][:m.mesh_vertnum[k]] @ d.geom_xmat[g][6:9]).min()
    raise CardError(f"geom {m.geom(g).name or g} collides and has a shape this program does not know")


def colliding(m) -> list[int]:
    return [g for g in range(m.ngeom) if m.geom_bodyid[g] > 0 and (m.geom_contype[g] or m.geom_conaffinity[g])]


def check_structure(m) -> int:
    """The root body; CardError with every rule the file breaks."""
    bad = []
    roots = [b for b in range(1, m.nbody) if m.body_parentid[b] == 0 and m.body_jntnum[b]]
    if len(roots) != 1 or m.jnt_type[m.body_jntadr[roots[0]]] != mujoco.mjtJoint.mjJNT_FREE:
        bad.append("the pelvis (or the torso) must be the one body below the world with a joint, and that a free joint")
    if m.neq or m.ntendon:
        bad.append(f"equality constraints and tendons are not supported ({m.neq}, {m.ntendon} found)")
    position = (mujoco.mjtTrn.mjTRN_JOINT, mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE)
    servo = {}
    for a in range(m.nu):
        kind, j = (m.actuator_trntype[a], m.actuator_gaintype[a], m.actuator_biastype[a]), int(m.actuator_trnid[a, 0])
        if kind != position or not np.isclose(m.actuator_biasprm[a, 1], -m.actuator_gainprm[a, 0]) or j in servo:
            bad.append(f"actuator {m.actuator(a).name or a}: every joint has one position servo, and nothing else acts")
        servo[j] = a
    for j in range(m.njnt):
        name, kind = m.joint(j).name, m.jnt_type[j]
        if kind == mujoco.mjtJoint.mjJNT_FREE:
            continue
        if kind != mujoco.mjtJoint.mjJNT_HINGE or not re.fullmatch(r"[\w.-]+", name):
            bad.append(f"joint {name or j}: every joint below the root must be a hinge named with letters, digits, _")
        elif not m.jnt_limited[j] or m.qpos0[m.jnt_qposadr[j]]:
            bad.append(f"joint {name}: it needs a range, and no ref")
        elif j not in servo:
            bad.append(f"joint {name} has no position servo")
        else:
            a = servo[j]
            (low, high), kp, gear = m.actuator_forcerange[a], m.actuator_gainprm[a, 0], m.actuator_gear[a, 0]
            if not m.actuator_forcelimited[a] or low != -high or kp <= 0 or gear != 1:
                bad.append(f"joint {name}: its servo needs kp > 0, a forcerange from -x to x and gear 1")
    sites = {m.site(s).name for s in range(m.nsite)}
    missing = [f"lm_{r}" for r in ROLES if f"lm_{r}" not in sites]
    if missing:
        bad.append(f"sites are missing: {', '.join(missing)}")
    if "imu" in sites and m.site_bodyid[m.site("imu").id] not in roots:
        bad.append("the site imu is not on the root body: give it another name")
    if not colliding(m):
        bad.append("nothing on the robot collides: set contype and conaffinity of its collision shapes to 1")
    if bad:
        raise CardError("\n".join(bad))
    return roots[0]


def recognise(m, d, at: dict[str, int], site: dict[str, int]) -> tuple[dict, dict]:
    """(slot -> (joint, sign), slot -> offset) of a standing robot; d is left in the canonical zero pose."""
    found, offset = {}, {}
    waist = [s for s in SLOTS if s.startswith("waist")]
    if at["torso"] == m.body_rootid[at["pelvis"]] != at["pelvis"]:  # torso is the root: the pelvis turns the other way
        found |= {s: (j, -x) for s, (j, x) in assign(d, chain(m, at["torso"], at["pelvis"], True)[::-1], waist).items()}
    else:
        found |= assign(d, chain(m, at["pelvis"], at["torso"], True), waist)
    for side, out in (("left", 1.0), ("right", -1.0)):
        slots = lambda part: [s for s in SLOTS if s.startswith(f"{side}_{part}")]  # noqa: E731
        knee, elbow = at[f"{side}_knee"], at[f"{side}_elbow"]
        found |= assign(d, chain(m, at["pelvis"], knee, False), slots("hip"))
        found |= assign(d, hinges(m, knee), slots("knee"))
        found |= assign(d, chain(m, knee, at[f"{side}_foot"], True), slots("ankle"))

        # the canonical zero has the upper arm down and the forearm forward
        def along(a, b):
            v = d.site_xpos[site[f"{side}_{b}"]] - d.site_xpos[site[f"{side}_{a}"]]
            return v / np.linalg.norm(v)

        def turn(slot, joint, angle):
            offset[slot] = angle
            d.qpos[m.jnt_qposadr[joint]] += angle
            mujoco.mj_forward(m, d)

        shoulder = chain(m, at["torso"], elbow, False)
        if abs(along("shoulder", "elbow")[1]) > 0.7 and shoulder:
            roll = max(shoulder, key=lambda j: abs(d.xaxis[j][0]))
            turn(f"{side}_shoulder_roll_joint", roll, -np.sign(d.xaxis[roll][0]) * out * pi / 2)
        found |= assign(d, shoulder, slots("shoulder"))
        found |= assign(d, hinges(m, elbow), slots("elbow"))
        if along("elbow", "hand")[2] < -0.7 and (bend := found.get(f"{side}_elbow_joint")):
            turn(f"{side}_elbow_joint", bend[0], -bend[1] * pi / 2)
        found |= assign(d, chain(m, elbow, at[f"{side}_hand"], True), slots("wrist"))
    need = [f"{side}_{j}_joint" for side in ("left", "right") for j in ("hip_pitch", "knee", "ankle_pitch",
                                                                        "shoulder_pitch", "elbow")]
    lost = [s for s in need if s not in found]
    if lost:
        raise CardError(f"no joint recognised for {', '.join(lost)}: check the axes (pitch y, roll x, yaw z) and that "
                        "each lm_ site is on the link below its joint")
    return found, offset


def stands(xml: Path, qpos: np.ndarray) -> float:
    """How far (m) the pelvis sinks in STAND_S seconds on the file's own servos."""
    spec = mujoco.MjSpec.from_file(str(xml))
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.01], contype=2**31 - 1,
                            conaffinity=2**31 - 1)  # it carries every colliding shape
    spec.option.timestep = 0.002
    m = spec.compile()
    d = mujoco.MjData(m)
    d.qpos[:] = qpos
    for a in range(m.nu):
        d.ctrl[a] = qpos[m.jnt_qposadr[m.actuator_trnid[a, 0]]]
    for _ in range(round(STAND_S / m.opt.timestep)):
        mujoco.mj_step(m, d)
    return float(qpos[2] - d.qpos[2])


def overlaps(xml: Path, qpos: np.ndarray) -> list[str]:
    """Pairs of links whose shapes are inside each other by more than DEEP in the pose, when all of them collide, as in
    the simulator."""
    spec = mujoco.MjSpec.from_file(str(xml))
    for g in spec.geoms:
        if g.contype or g.conaffinity:
            g.contype = g.conaffinity = 1
    m = spec.compile()
    d = mujoco.MjData(m)
    d.qpos[:] = qpos
    mujoco.mj_forward(m, d)
    pairs = {tuple(sorted(int(m.geom_bodyid[g]) for g in c.geom)) for c in d.contact if c.dist < -DEEP}
    return [f"{m.body(a).name} and {m.body(b).name}" for a, b in sorted(pairs) if a]  # a = 0: a floor in the file


def card(xml: Path, name: str) -> tuple[str, str]:
    """(the card's text, the table of recognised joints) of a robot file."""
    m = mujoco.MjModel.from_xml_path(str(xml))
    tree = ET.parse(xml).getroot()
    if any(tree.find(f".//{tag}") is not None for tag in ("frame", "include", "replicate")):
        raise CardError("<frame>, <include> and <replicate> are not supported. This writes the file without them, next to "
                        "it:\n  uv run python -c \"import mujoco, sys; s = mujoco.MjSpec.from_file(sys.argv[1]); "
                        "[(setattr(f, 'name', ''), setattr(f, 'childclass', '')) for f in s.frames]; s.compile(); "
                        f"open(sys.argv[2], 'w').write(s.to_xml())\" '{xml}' '{xml.with_name('flat.xml')}'")
    root = check_structure(m)
    d = mujoco.MjData(m)
    key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "stand")
    d.qpos[:] = m.key_qpos[key] if key >= 0 else m.qpos0
    d.qpos[:7] = (0, 0, 0, 1, 0, 0, 0)
    stand = d.qpos.copy()
    mujoco.mj_kinematics(m, d)
    site = {r: m.site(f"lm_{r}").id for r in ROLES}
    at = {r: int(m.site_bodyid[s]) for r, s in site.items()}
    if root not in (at["pelvis"], at["torso"]):
        raise CardError(f"lm_pelvis (or lm_torso) must be on the root body {m.body(root).name}")
    stand[2] = -min(bottom(m, d, g) for g in colliding(m))
    sunk = stands(xml, stand)
    d.qpos[7:] = 0  # the card's zeros count from the file's
    mujoco.mj_forward(m, d)
    for part in ("hip", "shoulder"):
        if d.site_xpos[site[f"left_{part}"]][1] <= d.site_xpos[site[f"right_{part}"]][1]:
            raise CardError(f"lm_left_{part} is to the right of lm_right_{part}: the robot faces +x, its left is +y")
    found, offset = recognise(m, d, at, site)
    backwards = [k for k in ("left_knee_joint", "right_knee_joint") if found[k][1] * sum(m.jnt_range[found[k][0]]) < 0]

    body = {r: m.body(b).name for r, b in at.items()}
    hand = {side: m.site_pos[site[f"{side}_hand"]] for side in ("left", "right")}
    points = any(np.linalg.norm(p) > HAND_AWAY for p in hand.values())
    tracked = [f"{r.split('_')[0]}_hand_point" if points and r.endswith("_hand") else body[r] for r in ROLES]
    if at["torso"] == at["pelvis"]:
        tracked[ROLES.index("torso")] = TORSO_POINT

    groups: dict[tuple, list[str]] = {}
    for a in range(m.nu):
        j = int(m.actuator_trnid[a, 0])
        dof = m.jnt_dofadr[j]
        values = (m.actuator_gainprm[a, 0], -m.actuator_biasprm[a, 2], m.actuator_forcerange[a, 1], m.dof_armature[dof])
        groups.setdefault(tuple(float(f"{v:.9g}") for v in values), []).append(m.joint(j).name)
    names = {j: m.joint(j).name for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE}
    used = {j for j, _ in found.values()}
    pose = {n: float(f"{stand[m.jnt_qposadr[j]]:.6g}") for j, n in names.items() if abs(stand[m.jnt_qposadr[j]]) > 1e-6}
    joints = {s: names[found[s][0]] if s in found else None for s in SLOTS}
    angle = lambda v: "PI / 2" if v > 0 else "-PI / 2"  # noqa: E731
    items = lambda pairs: ", ".join(f"{k!r}: {v}" for k, v in pairs)  # noqa: E731
    motors = [f"        Motors(({''.join(f'{n!r}, ' for n in ns)}), {', '.join(f'{v:.9g}' for v in values)}),"
              for values, ns in groups.items()]
    if points:
        points = [f"    hand_points={{{items((k, tuple(round(float(x), 5) for x in p)) for k, p in hand.items())}}},",
                  f"    forearms=({body['left_hand']!r}, {body['right_hand']!r}),"]
    held = [n for j, n in names.items() if j not in used]
    lines = [
        f'"""{name}: {len(names)} joints, {len(found)} of them in canonical slots.',
        f'{MARK} from {xml.name}; the motor values are the servos of that file."""',
        "",
        "from math import pi as PI",
        "",
        "from canonmimic.interface.joints import JointMap",
        "from canonmimic.robots.robot import Motors, Robot, Source",
        "",
        "ROBOT = Robot(",
        f"    name={name!r},",
        f"    source=Source(path={str(xml)!r}, sha256={hashlib.sha256(xml.read_bytes()).hexdigest()!r}),",
        '    model="training",',
        "    motors=(  # joints, stiffness, damping, effort limit (N m), armature (kg m^2)",
        *motors,
        "    ),",
        f"    start_height={stand[2]:.4f},",
        f"    start_pose={pose!r},",
        "    tracked=(",
        *(f"        {t!r}," for t in tracked),
        "    ),",
        f"    root={m.body(root).name!r},",
        *(["    imu_site='imu',"] if any(m.site(s).name == "imu" for s in range(m.nsite)) else ()),
        f"    torso={body['torso']!r},",
        "    joint_map=JointMap(",
        "        joints={",
        *(f"            {s!r}: {j!r}," for s, j in joints.items()),
        "        },",
        f"        sign={{{items((s, -1.0) for s in SLOTS if s in found and found[s][1] < 0)}}},",
        f"        offset={{{items((s, angle(v)) for s, v in offset.items())}}},",
        "    ),",
        f"    held={tuple(held)!r},",
        *(points or ()),
        ")",
        "",
    ]
    table = [f"  {s:27s} " + ("-" if s not in found else names[found[s][0]] + " (turned)" * (found[s][1] < 0)
                              + (f", zero at {np.degrees(offset[s]):.0f} degrees" if s in offset else ""))
             for s in SLOTS]
    inside = overlaps(xml, stand)
    if inside:
        table.append(f"  warning: these links are inside each other in the start pose and push each other away: "
                     f"{'; '.join(inside)}. Change their shapes or add an <exclude>")
    loose = [m.joint(int(m.actuator_trnid[a, 0])).name for a in range(m.nu) if m.actuator_biasprm[a, 2] == 0]
    if loose:
        table.append(f"  warning: servos without damping (kv): {', '.join(loose)}. export refuses them. If the file has the "
                     "motor's damping on the joint, move it to kv")
    if backwards:
        table.append(f"  {', '.join(backwards)}: bends forwards, unlike a human knee. Does the robot face +x?")
    table += [f"  held at the start angle: {', '.join(held) or 'none'}",
              f"  stands at {stand[2]:.3f} m; held by its servos alone, without a policy, it sinks {100 * sunk:.0f} cm "
              f"in {STAND_S:g} s" + (" (a robot designed for the page should stand)" if sunk > MAX_DROP else "")]
    return "\n".join(lines), "\n".join(table)


def check(name: str, data: Path) -> None:
    """Build the robot from its new card, as every other program does."""
    from canonmimic.body_generator.build import Base, robot_body
    from canonmimic.robots import get
    from canonmimic.robots.robot import build

    importlib.invalidate_caches()
    robot_body(Base(build(get(name), data / "robots", data / "models")))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", type=Path, help="robot.xml, or a .zip that holds one with its meshes and textures")
    ap.add_argument("--name", required=True, help="the robot's name: letters, digits, _")
    ap.add_argument("--data", type=Path, default=Path(os.environ.get("CANONMIMIC_DATA", "data")),
                    help="where a .zip is unpacked, as my_robots/NAME (default: $CANONMIMIC_DATA, else data)")
    ap.add_argument("--replace", action="store_true", help="write over the card of an earlier version")
    a = ap.parse_args(argv)
    out = Path(__file__).parent / f"{a.name}.py"
    if (not a.name.isidentifier() or keyword.iskeyword(a.name) or a.name in ("robot", "download", "from_file")
            or re.search(r"_\d+$", a.name)):  # g1_01: a generated body of the G1
        raise SystemExit(f"{a.name!r} is not a usable name: letters, digits and _, but not a number after the last _")
    if out.exists() and not a.replace:
        raise SystemExit(f"{out} exists: choose another name, or add --replace")
    if out.exists() and MARK not in out.read_text():
        raise SystemExit(f"{out} was not written by this program: choose another name")
    xml = a.file.resolve()
    if xml.suffix == ".zip":
        folder = (a.data / "my_robots" / a.name).resolve()
        with zipfile.ZipFile(xml) as z:
            z.extractall(folder)
            inside = [n for n in z.namelist() if n.split("/")[-1] == "robot.xml"]
        if len(inside) != 1:
            raise SystemExit(f"{xml} holds {len(inside)} files named robot.xml, not one")
        xml = folder / inside[0]
    try:
        text, table = card(xml, a.name)
    except (CardError, ValueError) as e:  # ValueError: MuJoCo cannot read the file
        raise SystemExit(f"{xml}:\n{e}")
    before = out.read_text() if out.exists() else None
    out.write_text(text)
    try:
        check(a.name, a.data)
    except Exception as e:
        out.unlink() if before is None else out.write_text(before)
        raise SystemExit(f"{xml}:\nthe robot cannot be built from this file: {e}")
    print(f"{table}\nwrote {out}")


if __name__ == "__main__":
    main()
