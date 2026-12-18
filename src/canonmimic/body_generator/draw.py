"""Draw new bodies from robots (CPU; a fraction of a second per draw once the models are loaded):

    python -m canonmimic.body_generator.draw OUT --robots g1 h2 n1 --bodies 20

writes OUT/<robot>.json for every robot, the robot itself first and then its generated bodies, in the format of the
files in ``bodies``, OUT/ranges.json, what they were drawn from, and OUT/recipe.json, a recipe that trains on them
(robots, bodies per robot, "bodies": the folder; the rest as configs/default.json): python -m canonmimic.launch RUN
--recipe OUT/recipe.json. The ranges come from the robots given here and from no other robot; --ranges FILE takes
those of an earlier fit, for example ``ranges.json`` in this folder, the ranges of the 15 training robots.

A generated body is one robot's joint tree with other numbers (body_generator.build):

  structure     Which axes the hips, the ankles and the waist turn about and in which order, and whether a wrist has all
                its joints or the roll joint only: mostly as often as in the robots; hip and waist orders that no robot
                has get a small share. With probability 0.1, independently for hips, ankles, wrists, shoulders and
                elbows, the part takes a kind this rule never gives: fewer joints, the others locked. Shoulders and
                wrists keep the axes and the order of their robot.
  size          Leg length, widths, limb thicknesses, mass shares and the torques of the joint groups from one Gaussian
                over the robots, 1.5 times as wide, cut at two standard deviations; mass, torso, arm and foot length and
                the torques of hip and knee follow the leg length or the weight.
  motors        Armature, stiffness and damping ratio: a level per body, a pattern over the joints, a deviation per
                joint.
  from others   Joint limits, default angles, damping and friction of the legs, the waist and the arms, the hips' tilt,
                the feet and the hands: each from one robot drawn at random.

A draw is kept if its model compiles, no two parts overlap by more than 1 cm that do not in the robot itself, its joints
hold the default pose still for two seconds with the pelvis fixed, and it survives half a second of falling onto its
feet; otherwise it is drawn again. Body k of a robot depends only on the ranges, the seed, the robot and k.

    python -m canonmimic.body_generator.draw --check

draws the bodies in ``bodies`` again from their seeds and compares every number.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import multiprocessing
import os
import zlib
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import mujoco
import numpy as np

from .build import HINGE, LOCK_HALF, Base, build_spec, is_collision, load_bodies, part, robot_body
from .ranges import GRAVITY, LETTER, LIMBS, MOTOR, RANGES, SEGMENTS, WIDTHS, fit, measure, write

SEED = 2026612815000
WIDER, CUT = 1.5, 2.0
NEW = 0.1  # probability of a kind of hip, ankle, wrist, shoulder or elbow that the usual rule never gives
AXIS = {"P": (0.0, 1.0, 0.0), "R": (1.0, 0.0, 0.0), "Y": (0.0, 0.0, 1.0)}
WORD = {v: k for k, v in LETTER.items()}
SIDES = ("left_", "right_")
TRIES, OVERLAP = 5000, 0.01
SAME = 1e-9


def orders(letters, longest) -> list[str]:
    """Every choice of at most ``longest`` different letters, in every order."""
    return ["".join(o) for k in range(longest + 1) for c in itertools.combinations(letters, k)
            for o in itertools.permutations(c)]


def pick(rng, weights: dict):
    kinds = [k for k, v in weights.items() if v > 0]
    p = np.array([weights[k] for k in kinds], float)
    return kinds[int(rng.choice(len(kinds), p=p / p.sum()))]


def left(slot):
    return "left_" + slot.removeprefix("right_") if slot.startswith("right_") else slot


class Draw:
    """Bodies from ranges (body_generator.ranges.fit)."""

    def __init__(self, ranges: dict):
        self.ranges, self.robots = ranges, ranges["robots"]
        seen = ranges["classes"]
        self.hip = self.weights(seen["hip"], [o for o in orders("PRY", 3) if len(o) == 3])
        self.ankle = self.weights(seen["ankle"], [])
        self.waist = self.weights(seen["waist"], [w for w in orders("YRP", 3) if self.having(self.waist_slots(w))])
        self.wrist = {int(k): v for k, v in self.weights(seen["wrist"], []).items()}

    @staticmethod
    def waist_slots(letters):
        return [f"waist_{WORD[x]}_joint" for x in letters]

    def having(self, slots) -> list[str]:
        """The robots that have all these joints."""
        return [r for r in self.robots if all(s in self.ranges["joints"][r] for s in slots)]

    def weights(self, seen: dict, all_kinds) -> dict:
        """The frequency of every kind among the robots; kinds of all_kinds that no robot has share the weight of those
        that exactly one robot has (Good-Turing), at most half: five robots with five kinds would get none of their
        own."""
        n, new = len(self.robots), [k for k in all_kinds if k not in seen]
        share = min(0.5, sum(v == 1 for v in seen.values()) / n) if new else 0.0
        return {**{k: (1 - share) * v / n for k, v in seen.items()}, **{k: share / len(new) for k in new}}

    @staticmethod
    def gauss(rng, g: dict) -> dict:
        for _ in range(100000):
            z = np.asarray(g["root"]) @ rng.standard_normal(len(g["names"]))
            if np.all(np.abs(z) <= CUT):
                return dict(zip(g["names"], (np.asarray(g["mean"]) + WIDER * np.asarray(g["sd"]) * z).tolist()))
        raise RuntimeError("no draw inside the cut")

    def structure(self, B: Base, rng):
        """(record, {joint position: slot it plays or None for a locked joint})"""
        fresh = []

        def choose(name, usual, others):
            u, kind = float(rng.random()), usual()
            if u < NEW and others:
                fresh.append(name)
                return others[int(rng.integers(len(others)))]
            return kind

        hips, ankles, waists, wrists, shoulders = (B.chains[k] for k in (
            ("left_", "hip"), ("left_", "ankle"), ("waist", "waist"), ("left_", "wrist"), ("left_", "shoulder")))
        hip = choose("hip", lambda: pick(rng, self.hip),
                     [o for o in orders("PRY", len(hips)) if 0 < len(o) < len(hips)])
        own = "".join(LETTER[s.split("_")[-2]] for s in ankles)
        ankle = choose("ankle", lambda: pick(rng, self.ankle) if len(ankles) == 2 else own,
                       [o for o in orders("PR", len(ankles)) if 0 < len(o) < len(ankles)])
        waist = pick(rng, {k: v for k, v in self.waist.items() if len(k) <= len(waists)})

        def subsets(n):
            return [c for k in range(n + 1) for c in itertools.combinations(range(n), k)]

        whole, roll = tuple(range(len(wrists))), tuple(i for i, s in enumerate(wrists) if "_roll_" in s)
        wrist = choose("wrist", lambda: whole if pick(rng, {k: v for k, v in self.wrist.items() if k <= len(wrists)})
                       >= len(wrists) else roll, [c for c in subsets(len(wrists)) if c not in (whole, roll)])
        shoulder = choose("shoulder", lambda: tuple(range(len(shoulders))), subsets(len(shoulders))[:-1])
        elbow = choose("elbow", lambda: True, [False])

        plays = {s: s for s in B.native}
        for side in SIDES:
            for group, letters in (("hip", hip), ("ankle", ankle)):
                for i, s in enumerate(B.chains[(side, group)]):
                    plays[s] = f"{side}{group}_{WORD[letters[i]]}_joint" if i < len(letters) else None
            for group, keep in (("wrist", wrist), ("shoulder", shoulder)):
                for i, s in enumerate(B.chains[(side, group)]):
                    if i not in keep:
                        plays[s] = None
            if not elbow:
                plays[f"{side}elbow_joint"] = None
        for i, s in enumerate(waists):
            plays[s] = self.waist_slots(waist)[i] if i < len(waist) else None
        record = {"hip_order": hip, "ankle_order": ankle, "waist": waist, "wrist_joints": len(wrist),
                  "wrist_keep": [wrists[i] for i in wrist], "shoulder_keep": [shoulders[i] for i in shoulder],
                  "elbow": elbow, "new_parts": fresh, "p_new": NEW,
                  "locked": sorted(B.native[s] for s, f in plays.items() if f is None)}
        return record, plays

    def sizes(self, c: dict):
        """(target measures, mass of every segment, torque of every joint group) from the Gaussian's coordinates."""
        laws, leg, share = self.ranges["laws"], math.exp(c["log_leg"]), math.exp(c["log_share"])
        t = {"leg": leg, "len_thigh": share * leg, "len_shank": (1 - share) * leg}
        for k in ("mass", "torso", "upper_arm", "foot"):
            t[k] = math.exp(laws[k]["a"] + laws[k]["b"] * math.log(leg) + c[f"res_{k}"])
        for k in WIDTHS:
            t[k] = math.exp(c[f"log_{k}"])
        t["len_upper_arm"], t["len_forearm_hand"] = t["upper_arm"], t["forearm"]
        for k in LIMBS:
            t["thick_" + ("forearm_hand" if k == "forearm" else k)] = math.exp(c[f"log_thick_{k}"])
        r = {k: math.exp(c[f"log_share_{k}"]) for k in SEGMENTS}
        torso = t["mass"] / (1 + 2 * sum(r.values()))
        mass = {"torso": torso, **{side + k: v * torso for k, v in r.items() for side in SIDES}}
        torque, load = {}, math.log(t["mass"] * GRAVITY * leg)
        for g in ("hip", "knee"):
            law = laws[f"torque_{g}"]
            torque[g] = math.exp(law["a"] + law["b"] * load + c[f"res_torque_{g}"])
        for g in ("ankle", "waist", "shoulder", "elbow", "wrist"):
            torque[g] = math.exp(c[f"log_torque_{g}"])
        return t, mass, torque

    def motor(self, slot, torque, c, deviation) -> dict:
        motors = self.ranges["motors"]
        v = {q: math.exp(motors[q]["pattern"][slot] + c[f"family_{q}"] + deviation[q][slot]) for q in MOTOR}
        return {"torque": torque[part(slot)] * math.exp(self.ranges["torque_pattern"].get(slot, 0.0)),
                "armature": v["armature"], "kp": v["kp"], "kd": 2 * v["zeta"] * math.sqrt(v["kp"] * v["armature"])}

    def body(self, B: Base, rng) -> dict:
        """One draw on the robot B: the part of a body's record that build_spec reads, and where it comes from."""
        if B.name not in self.robots:
            raise ValueError(f"{B.name} is not one of the robots of these ranges, {self.robots}")

        def one_of(robots):
            return robots[int(rng.integers(len(robots)))]

        joints = self.ranges["joints"]
        structure, plays = self.structure(B, rng)
        arm = [f for f in plays.values() if f and part(f) in ("shoulder", "elbow", "wrist")]
        sources = {"leg": one_of(self.robots)}
        sources["waist"] = one_of(self.having(self.waist_slots(structure["waist"]))) if structure["waist"] else None
        sources["arm"] = one_of(self.having(arm))
        sources["tilt"] = one_of(self.robots)
        roll_yaw, pitch = self.ranges["tilts"][sources["tilt"]]
        c = self.gauss(rng, self.ranges["sizes"])
        targets, mass, torque = self.sizes(c)
        deviation = {q: self.gauss(rng, self.ranges["motors"][q]) for q in MOTOR}

        def source(slot):
            p = part(slot)
            return sources["leg" if p in ("hip", "knee", "ankle") else "waist" if p == "waist" else "arm"]

        def axis(position, slot):
            """The drawn axis in the world; None: the robot's own."""
            group, letter = part(position), LETTER.get(slot.split("_")[-2])
            if group not in ("hip", "ankle", "waist"):
                return None
            v = np.array(AXIS[letter])
            if group == "hip":  # roll and yaw axes tilt about the lateral axis, the pitch axis about the forward one
                a = roll_yaw if letter != "P" else pitch * (1.0 if position.startswith("left_") else -1.0)
                cos, sin = math.cos(a), math.sin(a)
                v = (np.array([[1, 0, 0], [0, cos, -sin], [0, sin, cos]]) if letter == "P"
                     else np.array([[cos, 0, sin], [0, 1, 0], [-sin, 0, cos]])) @ v
            return v.tolist()

        def turns(position, name):
            """+1, or -1 where the joint carries the pelvis instead of the limb (the waist of elf3 and t1): the
            canonical angle (interface.robot) turns the other way than the joint. Read from the robot's own joint at
            this place: its sign times the direction of its axis against the canonical one."""
            own = B.d.xaxis[B.jid[name]]
            along = float(np.dot(own, AXIS[LETTER[position.split("_")[-2]]])) / float(np.linalg.norm(own))
            if abs(along) < 0.5:
                raise ValueError(f"{B.name} {name}: axis {own} is not near the canonical one of {position}")
            return 1.0 if B.sign[name] * along > 0 else -1.0

        out = {}
        for position, name in B.native.items():
            slot = plays[position]
            row = {"position": position, "slot": slot, "locked": slot is None, "axis_world": None, "sign": B.sign[name],
                   "offset": B.offset[name]}
            if slot is None:
                own = joints[B.name][position]
                row.update(range_c=[-LOCK_HALF, LOCK_HALF], nominal_c=0.0, damping=own["damping"],
                           frictionloss=own["frictionloss"], armature=own["armature"], kp=0.0, kd=0.0,
                           torque=own["torque"])
            else:
                from_robot, motor = joints[source(slot)][slot], self.motor(left(slot), torque, c, deviation)
                row["axis_world"] = axis(position, slot)
                if row["axis_world"] is not None:  # the joint turns about the slot's canonical direction:
                    row["sign"] = turns(position, name)  # its sign is the robot's turn at this place in the tree
                row.update(range_c=list(from_robot["range"]), nominal_c=from_robot["nominal"],
                           damping=from_robot["damping"], frictionloss=from_robot["frictionloss"],
                           armature=motor["armature"], kp=motor["kp"], kd=motor["kd"], torque=motor["torque"])
            out[name] = row
        donors = {"feet": one_of(self.robots), "hands": one_of(self.ranges["hands"])}
        return {"structure": structure, "sources": sources,
                "tilt": {"source": sources["tilt"], "roll_yaw_deg": math.degrees(roll_yaw),
                         "pitch_deg": math.degrees(pitch)},
                "donors": donors, "targets": targets, "group_mass": mass, "joints": out}


# ---- which draws are kept --------------------------------------------------------------------------------------------


def start(m) -> mujoco.MjData:
    """The default pose, every motor holding it."""
    d = mujoco.MjData(m)
    d.qpos[:] = m.key_qpos[0] if m.nkey else m.qpos0
    for a in range(m.nu):
        d.ctrl[a] = d.qpos[m.jnt_qposadr[int(m.actuator_trnid[a, 0])]]
    return d


def overlaps(spec) -> set:
    m = spec.compile()
    d = start(m)
    mujoco.mj_forward(m, d)
    return {tuple(sorted(m.body(int(m.geom_bodyid[g])).name for g in (c.geom1, c.geom2)))
            for c in (d.contact[i] for i in range(d.ncon)) if c.dist < -OVERLAP}


def holds_still(spec) -> bool:
    """With the pelvis fixed, the joints are still in the second of two seconds."""
    s = spec.copy()
    for j in s.joints:
        if int(j.type) == int(mujoco.mjtJoint.mjJNT_FREE):
            s.delete(j)
            for k in s.keys:
                k.qpos, k.qvel = list(k.qpos)[7:], list(k.qvel)[6:]
            break
    m = s.compile()
    d = start(m)
    steps, speeds = int(round(2.0 / m.opt.timestep)), []
    for i in range(steps):
        mujoco.mj_step(m, d)
        if not np.all(np.isfinite(d.qvel)):
            return False
        if i >= steps // 2:
            speeds.append(d.qvel.copy())
    v = np.asarray(speeds)
    return float(np.sqrt(np.mean(v**2))) <= 0.5 and float(np.max(np.abs(v))) <= 5.0


def lands(spec) -> bool:
    """Half a second on a floor 3 mm or more below the feet, without a joint speeding up beyond reason."""
    s = spec.copy()
    s.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 1], name="floor_check")
    m = s.compile()
    d = start(m)
    mujoco.mj_kinematics(m, d)
    lowest = min(float(d.geom_xpos[g][2] - m.geom_rbound[g]) for g in range(m.ngeom)
                 if is_collision(m, g) and int(m.geom_bodyid[g]) > 0)
    d.qpos[2] += -lowest + 0.003
    for _ in range(int(round(0.5 / m.opt.timestep))):
        mujoco.mj_step(m, d)
        if not np.all(np.isfinite(d.qvel)):
            return False
    return float(np.max(np.abs(d.qvel))) < 100


def motors(spec, B: Base, joints: dict) -> dict:
    """What the compiled body's joints have: the record's "motors"."""
    m, out = spec.compile(), {}
    act = {int(m.actuator_trnid[a, 0]): a for a in range(m.nu)}
    default = m.key_qpos[0] if m.nkey else m.qpos0
    for j in range(m.njnt):
        if m.jnt_type[j] != HINGE:
            continue
        name, dof, a = m.joint(j).name, int(m.jnt_dofadr[j]), act.get(j)
        locked = bool(name in joints and joints[name]["locked"])
        out[name] = {"kp": float(m.actuator_gainprm[a, 0]) if a is not None else 0.0,
                     "kd": float(-m.actuator_biasprm[a, 2]) if a is not None else 0.0,
                     "torque_limit": float(m.actuator_forcerange[a, 1]) if a is not None else 0.0,
                     "action_scale": 0.0 if locked else None, "armature": float(m.dof_armature[dof]),
                     "damping": float(m.dof_damping[dof]), "frictionloss": float(m.dof_frictionloss[dof]),
                     "nominal": float(default[m.jnt_qposadr[j]]), "range": m.jnt_range[j].tolist(), "locked": locked,
                     "held": name in B.held}
    return out


def generate(draw: Draw, bases: dict[str, Base], robot: str, index: int, seed: int) -> Iterator[tuple[dict, int]]:
    """(the record of body ``index`` of a robot, how many draws it took); then, if asked on, the next one that is kept.
    bases: the robots of the ranges."""
    B = bases[robot]
    own = overlaps(B.fresh())
    for k in range(TRIES):
        record = {"name": f"{robot}_{index:02d}", "robot": robot, "index": index, "generated": True, "seed": seed}
        record.update(draw.body(B, np.random.default_rng([seed, k])))
        try:
            spec = build_spec(B, record, bases)
            if overlaps(spec) - own:
                continue
        except ValueError:  # MuJoCo refuses the model
            continue
        if holds_still(spec) and lands(spec):
            rows = [{"joint": n, "position": j["position"], "slot": j["slot"], "sign": j["sign"], "offset": j["offset"]}
                    for n, j in record["joints"].items()]
            record["joint_map"] = rows
            record["locked"] = [{"joint": n, "position": j["position"], "angle_native": j["offset"]}
                                for n, j in record["joints"].items() if j["locked"]]
            record["held"] = list(B.held)
            record["motors"] = motors(spec, B, record["joints"])
            yield record, k + 1
    raise RuntimeError(f"{record['name']}: no draw of {TRIES} passed")


# ---- command line ----------------------------------------------------------------------------------------------------


def base(robot: str, data: Path) -> Base:
    from canonmimic.robots import get
    from canonmimic.robots.robot import build

    return Base(build(get(robot), data / "robots", data / "models"))


_shared = None  # (Draw, {robot: Base}), read by the processes that run() forks
_work = None  # (job, todo) of run()


def _body(robot, index, seed):
    draw, bases = _shared
    return (robot_body(bases[robot]), 0) if index == 0 else next(generate(draw, bases, robot, index, seed))


def _again(stored):
    """(largest relative difference of a stored body from the kept draw that is nearest to it, where it is, which of
    the kept draws that is, counted from 0)"""
    kept = itertools.islice(generate(*_shared, stored["robot"], stored["index"], stored["seed"]), 5)
    found = []
    for i, (record, _) in enumerate(kept):
        where, worst = max(differences(stored, record), key=lambda d: d[1], default=("", 0.0))
        found.append((worst, where, i))
        if worst < SAME:
            break
    return min(found)


def _entry(i):
    job, todo = _work
    return job(*todo[i])


def run(ranges, bases, job, todo: list[tuple], processes: int) -> Iterator:
    """job(*arguments) for every entry of todo, in its order. The processes are forked: they share the robots' models,
    which take several GB, and todo. Only its index goes to them: with whole bodies in the queue, Python 3.10 waits
    forever when the system kills a process for lack of memory."""
    global _shared, _work
    _shared, _work = (Draw(ranges), bases), (job, todo)
    try:
        with ProcessPoolExecutor(processes, mp_context=multiprocessing.get_context("fork")) as pool:
            for f in [pool.submit(_entry, i) for i in range(len(todo))]:
                yield f.result()
    except BrokenProcessPool:
        raise SystemExit("a drawing process was killed, probably for lack of memory: try fewer --processes") from None


def differences(a, b, path="") -> list[tuple[str, float]]:
    """Where two records differ, with the relative difference of numbers (inf: not comparable)."""
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        return [x for k in a for x in differences(a[k], b[k], f"{path}.{k}")]
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
        return [x for i, (u, v) in enumerate(zip(a, b)) for x in differences(u, v, f"{path}[{i}]")]
    number = all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (a, b))
    if number:
        return [] if a == b else [(path, abs(a - b) / max(abs(a), abs(b)))]
    return [] if a == b else [(path, math.inf)]


def check(data: Path, processes: int) -> None:
    ranges = json.loads(RANGES.read_text())
    bases = {r: base(r, data) for r in ranges["robots"]}
    stored = [b for r in ranges["robots"] for b in load_bodies(r) if b["generated"]]
    found = list(zip([b["name"] for b in stored], run(ranges, bases, _again, [(b,) for b in stored], processes)))
    same = [x for x in found if x[1][0] < SAME]
    print(f"{len(same)} of {len(found)} bodies have the same numbers (largest relative difference "
          f"{max((x[0] for _, x in same), default=0.0):.1e})")
    for name, (_, _, i) in same:
        if i:
            print(f"{name}: now draw {i + 1} of the kept ones; an earlier one passes the tests since its robot's card "
                  "has changed")
    if len(same) < len(found):
        raise SystemExit("\n".join(f"{name} {where}: {d:.1e}" for name, (d, where, _) in found if d >= SAME))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path, nargs="?")
    ap.add_argument("--robots", nargs="+", help="cards in canonmimic/robots; at least three, unless --ranges is given")
    ap.add_argument("--bodies", type=int, default=20, help="per robot, the robot itself included")
    ap.add_argument("--ranges", type=Path, help="an earlier fit instead of one on --robots")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--processes", type=int, default=max(1, len(os.sched_getaffinity(0)) // 2))
    ap.add_argument("--check", action="store_true", help="draw the shipped bodies again and compare")
    a = ap.parse_args(argv)
    data = Path(os.environ.get("CANONMIMIC_DATA", "data"))
    if a.check:
        return check(data, a.processes)
    if a.out is None or not a.robots or a.bodies < 1:
        ap.error("give OUT, --robots and --bodies >= 1 (or --check)")
    if a.out.exists() and any(a.out.iterdir()):
        ap.error(f"{a.out} is not empty")
    from canonmimic.robots.download import download

    ranges = json.loads(a.ranges.read_text()) if a.ranges else None
    if ranges and (unknown := sorted(set(a.robots) - set(ranges["robots"]))):
        ap.error(f"{a.ranges} has no {', '.join(unknown)}; its robots: {', '.join(ranges['robots'])}")
    download(ranges["robots"] if ranges else a.robots, data / "robots", donors=False)
    bases = {r: base(r, data) for r in (ranges["robots"] if ranges else a.robots)}
    ranges = ranges or fit({r: measure(B) for r, B in bases.items()})
    todo = [(r, k, a.seed + zlib.crc32(r.encode()) % 100000 * 10000 + k) for r in a.robots for k in range(a.bodies)]
    bodies = {r: [] for r in a.robots}
    for record, tries in run(ranges, bases, _body, todo, a.processes):
        bodies[record["robot"]].append(record)
        print(f"[draw] {record['name']}: {tries} draws", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    write(ranges, a.out / "ranges.json")
    for r, records in bodies.items():
        lines = ",\n".join(json.dumps(b) for b in records)
        (a.out / f"{r}.json").write_text(f'{{"robot": {json.dumps(r)}, "bodies": [\n{lines}\n]}}\n')
    print(f"[draw] train on them: python -m canonmimic.launch RUN --recipe {write_recipe(a.out, a.robots, a.bodies)}",
          flush=True)


def write_recipe(out: Path, robots: list[str], bodies: int) -> Path:
    """OUT/recipe.json: the default recipe with these robots and bodies; "bodies": "." is OUT
    (canonmimic.recipe_file)."""
    path = out / "recipe.json"
    path.write_text(json.dumps({"robots": robots, "bodies_per_robot": bodies, "bodies": "."}, indent=1) + "\n")
    return path


if __name__ == "__main__":
    main()
