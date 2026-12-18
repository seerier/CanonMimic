"""A robot card and how it becomes a simulated robot.

A card (`Robot`) records what the maker publishes: where the model file is, the motor values of the maker's
own training configuration, the start pose, which bodies play the 14 tracked roles, and how the joints fill
the canonical slots. `build` turns a card into the files and the mjlab entity the trainer uses:

* the maker's model file, checked against its sha256 (a URDF is first imported by MuJoCo's own importer);
* the training model: every colliding geom gets a name (feet ``<side>_foot<k>_collision``), geom margins
  become 0, and static world geoms, actuators, keyframes and actuator sensors are removed, so that the
  physics is the maker's file and the motors are the card's;
* an IMU (gyro ``imu_ang_vel`` and velocimeter ``imu_lin_vel``) on the root body;
* one position actuator per joint with the card's stiffness, damping, effort limit and armature, and
  the action scale 0.25 * effort limit / stiffness (BeyondMimic's rule).

Three Unitree robots keep the form of the maker's mjlab configuration instead: the G1 is mjlab's own
entity; the H2 and H1-2 use the shipped MJCF with one actuator per joint group (the H1-2 with its torso IMU sensors
renamed and an IMU site at the pelvis; both get absolute asset paths and the IMU above).
"""

from __future__ import annotations

import dataclasses
import hashlib
import os
import re
import uuid
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from canonmimic.interface.joints import JointMap

FOOT_GEOMS = r"^(left|right)_foot[0-9]+_collision$"
UNITREE_FOOT_GEOMS = r"^(left|right)_foot[1-7]_collision$"
TORSO_POINT = "torso_point"


@dataclass(frozen=True)
class Source:
    """A file in a maker's public repository, pinned to a commit; or, without ``repo``, a file on this computer."""

    path: str
    """Path in the repository, or the whole path on this computer."""
    repo: str = ""
    commit: str = ""
    sha256: str = ""
    """Of the file. A file on this computer is not checked when this is empty."""
    license: str = ""
    folders: tuple[str, ...] = ()
    """Repository folders to download (the model file's folder and its meshes); empty: the model file's folder."""

    @property
    def folder(self) -> str:
        """Folder name of the repository checkout under the robots directory."""
        return f"{self.repo.rstrip('/').split('/')[-1].removesuffix('.git')}@{self.commit[:7]}"


@dataclass(frozen=True)
class Motors:
    """Motor values of the joints whose name matches one of ``joints`` (regular expressions)."""

    joints: str | tuple[str, ...]
    stiffness: float
    damping: float
    effort: float
    armature: float | None = None
    velocity: float | None = None  # no-load speed; without ``stall`` a record only, which the simulator does not use
    stall: float | None = None
    """Stall torque. With it the motor is a DC motor: the torque that accelerates the joint falls linearly from the
    stall torque at rest to 0 at ``velocity``, and the effort limit still holds."""
    friction: float | None = None  # joint friction loss; None keeps the model's

    @property
    def patterns(self) -> tuple[str, ...]:
        return (self.joints,) if isinstance(self.joints, str) else tuple(self.joints)


@dataclass(frozen=True)
class Robot:
    name: str
    source: Source | None
    """None for the G1, whose model comes with mjlab."""
    model: str
    """"training": the maker's file turned into a training model, one actuator per joint;
    "shipped": the maker's MJCF as it is, one actuator per motor group (as the maker's mjlab configuration);
    "mjlab": mjlab's own entity."""
    motors: tuple[Motors, ...]
    start_height: float
    start_pose: dict[str, float]
    """Joint name (or, for shipped models, regular expression) -> start angle; other joints start at 0."""
    tracked: tuple[str, ...]
    """The 14 role bodies: root, left hip / knee / foot, right hip / knee / foot, torso, left shoulder /
    elbow / hand, right shoulder / elbow / hand."""
    root: str
    """The body with the free joint."""
    torso: str
    """The body whose center of mass is randomized and whose frame anchors the motion."""
    joint_map: JointMap = field(default_factory=JointMap)
    held: tuple[str, ...] = ()
    """Joints no slot drives (heads); they stay at their start angle."""
    feet: str | None = None
    """Regular expression of the colliding foot geoms, for a shipped model that does not name them as Unitree's do."""
    imu_site: str | None = None
    """Site carrying the IMU; None adds a site ``imu`` at the root body's origin."""
    hand_points: dict[str, tuple[float, float, float]] | None = None
    """For a robot without hand links: a point in each forearm frame that becomes a ``<side>_hand_point`` body."""
    forearms: tuple[str, str] | None = None
    exclude_contacts: tuple[tuple[str, str], ...] = ()
    more_sources: tuple[Source, ...] = ()
    """Other repositories the model needs (for example a separate mesh repository)."""
    fix_source: Callable[[Path, Path, Path], Path] | None = None
    """Edits the maker file before use: (maker file, robots folder, output folder) -> edited copy."""
    fix_model: Callable[[ET.Element], None] | None = None
    """Edits a shipped model before its IMU is checked."""

    @property
    def end_effectors(self) -> tuple[str, str, str, str]:
        """Left foot, right foot, left hand, right hand."""
        t = self.tracked
        return t[3], t[6], t[10], t[13]

    @property
    def foot_geoms(self) -> str:
        return self.feet or (FOOT_GEOMS if self.model == "training" else UNITREE_FOOT_GEOMS)


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_if_changed(path: Path, text: str) -> Path:
    """Write atomically, and only when the content changes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text() != text:
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
        tmp.write_text(text)
        os.replace(tmp, path)
    return path


def maker_file(robot: Robot, robots_dir: Path) -> Path:
    """The maker's file, in the downloaded repository or on this computer, after checking its sha256."""
    source = robot.source
    path = robots_dir / source.folder / source.path if source.repo else Path(source.path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"{robot.name}: no model file {path}")
    if source.repo or source.sha256:
        got = sha256(path)
        if got != source.sha256:
            again = ("" if source.repo else
                     " (the file changed since its card was made: run canonmimic.robots.from_file again)")
            raise ValueError(f"{robot.name}: {path} has sha256 {got}, expected {source.sha256}{again}")
    return path


def hinge_joints(xml: str | Path) -> list[str]:
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(xml))
    return [m.joint(j).name for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]


def import_urdf(urdf: Path, out_dir: Path, root_body: str) -> Path:
    """MuJoCo's URDF importer, keeping fixed links as bodies and visual geoms (non-colliding), followed by a
    free joint on the root link. The joint force clamps the importer makes from ``<limit effort>`` are
    dropped: the effort limit is the actuator's."""
    import mujoco

    text = urdf.read_text()
    if "<mujoco" in text:
        raise ValueError(f"{urdf}: the URDF already has a <mujoco> block")
    compiler = (f'<mujoco><compiler meshdir="{urdf.parent.resolve()}" balanceinertia="true" discardvisual="false" '
                f'fusestatic="false" strippath="false"/></mujoco>')
    tmp = write_if_changed(out_dir / f"import_{urdf.stem}.urdf",
                           re.sub(r"(<robot\b[^>]*>)", r"\1" + compiler, text, count=1))
    model = mujoco.MjModel.from_xml_path(str(tmp))
    n_urdf = len(ET.parse(urdf).getroot().findall("link/collision"))
    n_model = sum(1 for g in range(model.ngeom) if model.geom_contype[g] or model.geom_conaffinity[g])
    if n_model != n_urdf:
        raise ValueError(f"{urdf}: {n_model} colliding geoms after import, the URDF has {n_urdf}")
    # one file per process: several processes may import the same robot at once
    raw = out_dir / f".raw_{urdf.stem}.{os.getpid()}.{uuid.uuid4().hex}.xml"
    mujoco.mj_saveLastXML(str(raw), model)
    root = ET.parse(raw).getroot()
    raw.unlink()
    for mesh in root.iter("mesh"):  # MuJoCo adds content_type on a second import in one process
        mesh.attrib.pop("content_type", None)
    for joint in root.iter("joint"):
        joint.attrib.pop("actuatorfrcrange", None)
        joint.attrib.pop("actuatorfrclimited", None)
    bodies = root.find("worldbody").findall("body")
    if len(bodies) != 1 or bodies[0].get("name") != root_body:
        raise ValueError(f"{urdf}: expected the single root body {root_body}, got {[b.get('name') for b in bodies]}")
    top = bodies[0]
    if top.find("freejoint") is None and not any(j.get("type") == "free" for j in top.findall("joint")):
        top.insert(0, ET.Element("freejoint", {"name": "floating_base_joint"}))
    return write_if_changed(out_dir / f"src_{urdf.stem}.xml", ET.tostring(root, encoding="unicode"))


def without_mujoco_block(maker_file: Path, robots_dir: Path, out_dir: Path) -> Path:
    """The maker's URDF without its <mujoco> block (``import_urdf`` adds its own), written beside it (mesh paths are
    relative)."""
    text, n = re.subn(r"<mujoco>.*?</mujoco>\s*", "", maker_file.read_text(), flags=re.S)
    if n != 1:
        raise ValueError(f"{maker_file}: expected one <mujoco> block, found {n}")
    return write_if_changed(maker_file.with_name(f"{maker_file.stem}_nomujoco.urdf"), text)


def absolute_assets(root: ET.Element, src: Path) -> None:
    """Mesh and texture folders as absolute paths, so the model can be written anywhere."""
    if list(root.iter("include")):
        raise ValueError(f"{src}: <include> is not supported")
    compilers = list(root.iter("compiler"))
    if not compilers:
        compilers = [ET.Element("compiler")]
        root.insert(0, compilers[0])
    if any(c.get("assetdir") is not None for c in compilers):
        raise ValueError(f"{src}: compiler assetdir is not supported")
    for key in ("meshdir", "texturedir"):
        base = next((c.get(key) for c in compilers if c.get(key) is not None), None)
        for c in compilers:
            c.attrib.pop(key, None)
        folder = (src.parent / base) if base is not None else src.parent
        compilers[0].set(key, str(folder.resolve()))


def collisions_first(urdf_text: str) -> str:
    """In every URDF link, the <collision> elements moved before the first <visual>; nothing else moves."""
    root = ET.fromstring(urdf_text)
    signature = lambda e: ET.tostring(e, encoding="unicode").strip()
    for link in root.iter("link"):
        children = list(link)
        before = sorted(signature(c) for c in children)
        visuals = [i for i, c in enumerate(children) if c.tag == "visual"]
        if not visuals:
            continue
        collisions = [c for c in children if c.tag == "collision"]
        rest = [c for c in children if c.tag != "collision"]
        first = rest.index(children[visuals[0]])
        for c in children:
            link.remove(c)
        link.extend(rest[:first] + collisions + rest[first:])
        if sorted(signature(c) for c in link) != before:
            raise ValueError(f"collisions_first changed the content of link {link.get('name')}")
    return ET.tostring(root, encoding="unicode")


def floating_body(root: ET.Element) -> ET.Element:
    for b in root.iter("body"):
        if b.find("freejoint") is not None or any(j.get("type") == "free" for j in b.findall("joint")):
            return b
    raise ValueError("the model has no free joint")


def add_imu(root: ET.Element, site: str | None) -> None:
    """Gyro ``imu_ang_vel`` and velocimeter ``imu_lin_vel`` on ``site`` (None: a new site ``imu`` at the root
    body's origin), unless the model has both already."""
    have = {s.get("name") for sec in root.findall("sensor") for s in sec}
    if {"imu_ang_vel", "imu_lin_vel"} <= have:
        return
    if have & {"imu_ang_vel", "imu_lin_vel"}:
        raise ValueError(f"the model has only one of imu_ang_vel and imu_lin_vel: {sorted(have)}")
    body = floating_body(root)
    if site is None:
        site = "imu"
        if any(s.get("name") == site for s in root.iter("site")):
            raise ValueError("a site named imu exists already; name the IMU site in the card")
        ET.SubElement(body, "site", {"name": site, "pos": "0 0 0", "size": "0.01"})
    elif not any(s.get("name") == site for s in body.findall("site")):
        raise ValueError(f"site {site} is not on the root body {body.get('name')}")
    sensor = ET.SubElement(root, "sensor")
    ET.SubElement(sensor, "gyro", {"name": "imu_ang_vel", "site": site})
    ET.SubElement(sensor, "velocimeter", {"name": "imu_lin_vel", "site": site})


def training_model(robot: Robot, src: Path) -> ET.Element:
    """The maker's model with named colliding geoms, zero geom margins, and without static world geoms,
    actuators, keyframes and actuator sensors. Hand-point bodies are added for robots without hand links."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(src))
    root = ET.parse(src).getroot()
    world = root.find("worldbody")
    elements, owners = [], []

    def walk(body, owner):
        for el in body.findall("geom"):
            elements.append(el)
            owners.append(owner)
        for child in body.findall("body"):
            walk(child, child.get("name"))

    walk(world, "world")
    body_name = lambda i: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
    if len(elements) != model.ngeom or owners != [body_name(int(model.geom_bodyid[g])) for g in range(model.ngeom)]:
        raise ValueError(f"{robot.name}: the geoms of {src} do not match its compiled model")
    foot_side = {}
    for side, foot in zip(("left", "right"), (robot.tracked[3], robot.tracked[6])):
        top = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, foot)
        for b in range(model.nbody):
            k = b
            while k > 0 and k != top:
                k = model.body_parentid[k]
            if k == top:
                foot_side[b] = side
    count = {"left": 0, "right": 0}
    per_body: dict[int, int] = {}
    for g, el in enumerate(elements):
        body = int(model.geom_bodyid[g])
        if body == 0 or not (model.geom_contype[g] or model.geom_conaffinity[g]):
            continue
        if body in foot_side:
            side = foot_side[body]
            count[side] += 1
            el.set("name", f"{side}_foot{count[side]}_collision")
        else:
            per_body[body] = per_body.get(body, 0) + 1
            old = el.get("name")
            if old and not old.endswith("_collision"):
                el.set("name", f"{old}_collision")
            elif not old:
                el.set("name", f"{body_name(body)}_{per_body[body]}_collision")
    if not count["left"] or not count["right"]:
        raise ValueError(f"{robot.name}: no colliding foot geoms")
    if robot.hand_points:
        for side, forearm in zip(("left", "right"), robot.forearms):
            parent = next(b for b in world.iter("body") if b.get("name") == forearm)
            ET.SubElement(parent, "body", {"name": f"{side}_hand_point",
                                           "pos": " ".join(f"{v:.6g}" for v in robot.hand_points[side])})
    for el in root.iter("geom"):
        if el.get("margin") not in (None, "0"):
            el.set("margin", "0")
    for g in list(world.findall("geom")):
        world.remove(g)
    for tag in ("actuator", "keyframe"):
        for el in list(root.findall(tag)):
            root.remove(el)
    for sensor in list(root.findall("sensor")):
        for s in list(sensor):
            if s.get("actuator"):
                sensor.remove(s)
    return root


def model_source(robot: Robot, robots_dir: Path, out_dir: Path) -> Path:
    """The MJCF the training model starts from: the maker's file, edited and imported as needed."""
    src = maker_file(robot, robots_dir)
    if robot.fix_source is not None:
        src = robot.fix_source(src, robots_dir, out_dir)
    if src.suffix.lower() == ".urdf":
        src = import_urdf(src, out_dir, robot.root)
    return src


def build_model(robot: Robot, robots_dir: Path, out_dir: Path) -> Path:
    """Write the model file the simulator loads; returns its path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    src = model_source(robot, robots_dir, out_dir)
    if robot.model == "training":
        root = training_model(robot, src)
        if robot.tracked[7] == TORSO_POINT:
            trunk = next(b for b in root.find("worldbody").iter("body") if b.get("name") == robot.root)
            ET.SubElement(trunk, "body", {"name": TORSO_POINT, "pos": "0 0 0"})
        if robot.exclude_contacts:
            contact = root.find("contact")
            if contact is None:
                contact = ET.SubElement(root, "contact")
            for b1, b2 in robot.exclude_contacts:
                ET.SubElement(contact, "exclude", {"body1": b1, "body2": b2})
        absolute_assets(root, src)
        add_imu(root, robot.imu_site)
    elif robot.model == "shipped":
        root = ET.parse(src).getroot()
        absolute_assets(root, src)
        if robot.fix_model is not None:
            robot.fix_model(root)
        add_imu(root, robot.imu_site)
    else:
        raise ValueError(f"{robot.name}: build_model does not handle model kind {robot.model!r}")
    return write_if_changed(out_dir / "model.xml", ET.tostring(root, encoding="unicode"))


def motors_of(robot: Robot, joint: str) -> Motors:
    hits = [m for m in robot.motors if any(re.fullmatch(p, joint) for p in m.patterns)]
    if len(hits) != 1:
        raise ValueError(f"{robot.name}: joint {joint} matches {len(hits)} motor groups")
    return hits[0]


def actuators(robot: Robot, joints: list[str]) -> tuple:
    from mjlab.actuator import BuiltinPositionActuatorCfg, DcMotorActuatorCfg

    def actuator(targets, m):
        values = dict(target_names_expr=tuple(targets), stiffness=m.stiffness, damping=m.damping,
                      effort_limit=m.effort, armature=m.armature, frictionloss=m.friction)
        if m.stall is None:
            return BuiltinPositionActuatorCfg(**values)
        return DcMotorActuatorCfg(**values, saturation_effort=m.stall, velocity_limit=m.velocity)

    if robot.model == "training":
        return tuple(actuator((f"^{re.escape(j)}$",), motors_of(robot, j)) for j in joints)
    return tuple(actuator(m.patterns, m) for m in robot.motors)


def action_scale(robot: Robot, joints: list[str]) -> dict[str, float]:
    """Radians per unit of action: 0.25 * effort limit / stiffness."""
    if robot.model == "training":
        return {f"^{re.escape(j)}$": 0.25 * motors_of(robot, j).effort / motors_of(robot, j).stiffness for j in joints}
    return {t: 0.25 * m.effort / m.stiffness for m in robot.motors for t in m.patterns}


def start_pose(robot: Robot, joints: list[str]) -> dict[str, float]:
    if robot.model != "training":
        return dict(robot.start_pose)
    unknown = set(robot.start_pose) - set(joints)
    if unknown:
        raise ValueError(f"{robot.name}: the start pose names unknown joints {sorted(unknown)}")
    return {f"^{re.escape(j)}$": robot.start_pose.get(j, 0.0) for j in joints}


def entity_cfg(robot: Robot, model_path: Path, joints: list[str], delay_lag: int = 0):
    """The mjlab entity: the model file, its start state, contact settings and actuators."""
    import mujoco
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
    from mjlab.utils.spec_config import CollisionCfg

    acts = actuators(robot, joints)
    if delay_lag:
        acts = tuple(dataclasses.replace(a, delay_min_lag=0, delay_max_lag=delay_lag, delay_hold_prob=0.0,
                                         delay_update_period=2**40, delay_per_env_phase=False) for a in acts)
    feet = robot.foot_geoms
    collisions = CollisionCfg(geom_names_expr=(".*_collision",), contype=1, conaffinity=1,
                              condim={feet: 3, ".*_collision": 1}, priority={feet: 1, ".*": 0},
                              friction={feet: (0.6,)})
    path = str(model_path)
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(pos=(0, 0, robot.start_height), joint_pos=start_pose(robot, joints),
                                             joint_vel={".*": 0.0}),
        collisions=(collisions,),
        spec_fn=lambda: mujoco.MjSpec.from_file(path),
        articulation=EntityArticulationInfoCfg(actuators=acts, soft_joint_pos_limit_factor=0.9),
    )


def mjlab_g1_cfg(delay_lag: int = 0):
    from mjlab.asset_zoo.robots import get_g1_robot_cfg

    cfg = get_g1_robot_cfg()
    if delay_lag:
        acts = tuple(dataclasses.replace(a, delay_min_lag=0, delay_max_lag=delay_lag, delay_hold_prob=0.0,
                                         delay_update_period=2**40, delay_per_env_phase=False)
                     for a in cfg.articulation.actuators)
        cfg = dataclasses.replace(cfg, articulation=dataclasses.replace(cfg.articulation, actuators=acts))
    return cfg


@dataclass(frozen=True)
class BuiltRobot:
    """A card after `build`: its model file, its joints in model order, its entity and action scale."""

    robot: Robot
    model_path: Path
    joints: tuple[str, ...]

    def entity_cfg(self, delay_lag: int = 0):
        if self.robot.model == "mjlab":
            return mjlab_g1_cfg(delay_lag)
        return entity_cfg(self.robot, self.model_path, list(self.joints), delay_lag)

    def action_scale(self) -> dict[str, float]:
        if self.robot.model == "mjlab":
            from mjlab.asset_zoo.robots import G1_ACTION_SCALE

            return dict(G1_ACTION_SCALE)
        return action_scale(self.robot, list(self.joints))


def build(robot: Robot, robots_dir: Path, models_dir: Path) -> BuiltRobot:
    """Build ``robot`` from the downloaded repositories in ``robots_dir`` into ``models_dir/<name>``."""
    if robot.model == "mjlab":
        import mjlab.asset_zoo.robots.unitree_g1 as g1

        path = Path(g1.__file__).parent / "xmls" / "g1.xml"
    else:
        path = build_model(robot, robots_dir, models_dir / robot.name)
    return BuiltRobot(robot, path, tuple(hinge_joints(path)))
