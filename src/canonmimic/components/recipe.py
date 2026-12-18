"""PartyMimic's trainer on many robot bodies: ``python -m canonmimic.trainer.train --components canonmimic.components
RUN/run.json ...``. canonmimic.launch writes RUN/run.json and starts the trainer with the flags of the recipe's
"trainer" group: start the training with canonmimic.launch.

The trainer takes its robot, kinematics, motion library, simulator, MDP, observation layout, mirror, world model, policy
and replay buffer from build(); every one of them works on the 29 canonical joint slots and the 14 tracked roles of the
Unitree G1, so the trainer itself is unchanged. The recipe (canonmimic.recipe_file: configs/default.json and what a
recipe changes in it) names the robots and the library and sampling settings:

  robots              robot names, in catalog order (canonmimic.robots); each brings its own body and its generated ones
  bodies_per_robot    how many of each robot's bodies train (the robot itself first). A robot with a card but without
                      generated bodies, such as one you added, trains as one body
  bodies              the folder of the generated bodies, as canonmimic.body_generator.draw writes it; null:
                      canonmimic/body_generator/bodies, 20 bodies of each of the 15 training robots
  library             {"slots", "window", "period", "per_refresh"}: windows per body, their length in frames, the
                      collection steps between refreshes, windows replaced per refresh and body
  sampling            which windows the library keeps and where episodes start (components.library)
  retarget            the online retargeting (canonmimic.launch passes it on)
  randomization       optional, not in configs/default.json; contact, motor and joint parameters drawn per world
                      (components.randomize, all off when absent): solref, kp, kd, armature, damping,
                      foot_torsion / foot_torsion_robots, floor_friction
  action_rate_radians the action-rate penalty on the change of the joint targets in radians, divided by 0.45 rad (about
                      G1's action scale), over the body's own joints only; false: on the change of the raw policy
                      outputs over all 29 slots (the paper's)
  trainer             canonmimic.trainer.train flags (canonmimic.launch)

build() stores the recipe in the trainer's arguments (args.recipe), so every checkpoint carries it. The run's files are
found from the folder of the file: RUN/retarget/pipes (the online library; absent: a fixed one) and the clip scores
RUN/retarget/clip_scores.npz. RUN/run.json's machine.sim_streams says how the simulator runs on this machine (0: one
CUDA graph steps every robot in turn; n > 0: one graph per robot, replayed on n CUDA streams side by side, the same
computation up to rounding and the order of random draws).

Robot models and generated bodies are built from the files that ``python -m canonmimic.robots.download`` fetched into
$CANONMIMIC_DATA/robots, with compiled models cached in $CANONMIMIC_DATA/models ($CANONMIMIC_DATA defaults to ./data).
"""

from __future__ import annotations

import json
import os
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

from canonmimic.recipe_file import ROOT, bodies_dir, resolve
from canonmimic.trainer import buffer

CONTACT_CAPACITY = (256, 2731)  # nconmax, njmax of every robot's simulator
BODY_CAPACITY = 256  # rows of the actor's body tables
# clips whose reset statistics are pooled over the whole clip; every other clip is pooled per second
# (components.library)
POOL_CLIP_LEVEL = Path(__file__).resolve().parents[3] / "configs" / "pool_clip_level.json"


def load_recipe(path, bodies=None) -> dict:
    """The recipe in a file (or a dict), resolved and checked. bodies: a folder to take in place of the one it names."""
    from canonmimic.body_generator.build import TABLE, has_table, load_bodies

    recipe = resolve(path)
    if bodies is not None:
        recipe["bodies"] = os.path.relpath(Path(bodies).resolve(), ROOT)
    s, rt = recipe["sampling"], recipe["retarget"]
    if not 0.0 <= float(rt["feedback_share"]) <= 1.0 or not 0.0 <= float(s["freeze_share"]) <= 1.0:
        raise ValueError(f"{path}: retarget.feedback_share or sampling.freeze_share not in [0, 1]")
    if float(rt["feedback_share"]) > 0 and not int(s["clip_scores_every"]):
        raise ValueError(f"{path}: retarget.feedback_share needs sampling.clip_scores_every")
    if float(s["freeze_share"]) > 0 and not s["by_difficulty"]:
        raise ValueError(f"{path}: sampling.freeze_share needs sampling.by_difficulty (held frames must not start "
                         "episodes)")
    if not all(isinstance(v, bool) for v in (s["by_difficulty"], rt["corrections"], recipe["action_rate_radians"])):
        raise ValueError(f"{path}: by_difficulty, corrections and action_rate_radians are true or false")
    if "randomization" in recipe:
        from .randomize import randomization_settings

        recipe["randomization"] = randomization_settings(recipe["randomization"])
        if set(recipe["randomization"]["foot_torsion_robots"]) - set(recipe["robots"]):
            raise ValueError(f"{path}: randomization.foot_torsion_robots names robots that do not train")
    folder, n = bodies_dir(recipe), int(recipe["bodies_per_robot"])
    if folder is not None and not any(has_table(r, folder) for r in recipe["robots"]):
        raise ValueError(f"{path}: no bodies of {recipe['robots']} in {folder}")
    folder = folder or TABLE
    short = [r for r in recipe["robots"] if has_table(r, folder) and len(load_bodies(r, folder)) < n]
    if n < 1 or short:
        raise ValueError(f"{path}: bodies_per_robot {n}" + (f", more than {short} have" if short else ""))
    return recipe


def env_counts(families, num_envs: int) -> dict:
    """Worlds per robot: equal shares in catalog order, the first num_envs % robots robots one world more."""
    base, extra = divmod(num_envs, len(families))
    return {f.name: base + (1 if i < extra else 0) for i, f in enumerate(families)}


def canonical_spec(g1, capacity):
    """The canonical robot the trainer sees: the G1 (its hinges are the 29 slots, its tracked bodies the 14 roles)."""
    from canonmimic.trainer.g1.g1_constants import SPEC as PM_G1
    from canonmimic.trainer.robot import RobotSpec

    from .family import hinges, resolve

    cfg = g1.entity_cfg(0)
    m = cfg.build().compile()
    joints = tuple(hinges(m))
    alpha = resolve(g1.action_scale(), joints)
    return RobotSpec(name="g1", mjcf_path=str(g1.model_path), joint_names=joints, tracked_bodies=tuple(g1.robot.tracked),
                     default_joint_pos=dict(cfg.init_state.joint_pos), action_scale=dict(zip(joints, alpha.tolist())),
                     com_body=g1.robot.torso, com_range=PM_G1.com_range, robot_cfg=lambda: cfg, motion_dir="",
                     motion_glob="", load_motion=None, nconmax=capacity[0], njmax=capacity[1])


def build_catalog(recipe, device, data=None):
    """The run's robots, their bodies and the catalog every component reads."""
    from canonmimic.body_generator.build import TABLE, Base, has_table, load_bodies, robot_body
    from .family import Catalog, Family, contact_datum, morph_bounds
    from canonmimic.robots import get
    from canonmimic.robots.robot import build

    data = Path(data or os.environ.get("CANONMIMIC_DATA", "data"))
    robots_dir, models_dir = data / "robots", data / "models"
    t0 = time.time()
    bases = {}

    def base(name):
        if name not in bases:
            bases[name] = Base(build(get(name), robots_dir, models_dir))
        return bases[name]

    families, start, folder = [], 0, bodies_dir(recipe) or TABLE
    for name in recipe["robots"]:
        bodies = load_bodies(name, folder) if has_table(name, folder) else [robot_body(base(name))]
        bodies = bodies[: int(recipe["bodies_per_robot"])]
        donors = {d: base(d) for b in bodies for d in sorted((b.get("donors") or {}).values())}
        f = Family(base(name), bodies, start, device, donors)
        families.append(f)
        start += len(f.names)
        print(f"[canonmimic] {name}: {len(f.names)} bodies built ({time.time() - t0:.0f} s)", flush=True)
    g1 = base("g1").built
    catalog = Catalog(families, morph_bounds(families), device, contact_datum(g1))
    return catalog, g1


def build(config, args, device):
    from .actor import Actor
    from .context import Mirror, WorldModel, XiLayout
    from .fk import BodyFK
    from .library import Library
    from .mdp import TrackingMDP
    from .randomize import randomization_settings, with_context
    from .sim import MixedSim, world_bodies

    own = json.loads(Path(config).read_text())
    record = own if "machine" in own else None  # RUN/run.json of canonmimic.launch, else a recipe file
    recipe = load_recipe(record["recipe"] if record else config)
    args.recipe = recipe  # the trainer stores its arguments in every checkpoint
    from canonmimic.retarget.references import fingerprint  # card values and model file, for export

    robots = Path(os.environ.get("CANONMIMIC_DATA", "data")) / "robots"
    args.fingerprints = {r: fingerprint(r, robots) for r in recipe["robots"]}
    run = Path(config).resolve().parent
    streams = int(record["machine"]["sim_streams"]) if record else 0
    catalog, g1 = build_catalog(recipe, device)
    counts = env_counts(catalog.families, args.num_envs)
    print("[canonmimic] bodies and worlds per robot", json.dumps({"bodies": catalog.names, "worlds": counts}),
          flush=True)
    lib_cfg, sampling = recipe["library"], recipe["sampling"]
    drawn = randomization_settings(recipe.get("randomization"))  # all off when the recipe has none
    pipes = run / "retarget" / "pipes"
    pipes = {n: str(pipes / n) for n in catalog.names} if pipes.is_dir() else None
    scores = str(run / "retarget" / "clip_scores.npz") if int(sampling["clip_scores_every"]) else None
    clip_level = json.loads(POOL_CLIP_LEVEL.read_text())
    library = None

    def make_kinematics(spec, device):
        fk = BodyFK(catalog.families, device)
        fk.body_names = list(spec.tracked_bodies)
        return fk

    class OnlineMotion:
        @staticmethod
        def from_dir(path, spec, kin, device):
            nonlocal library
            library = Library(catalog.names, catalog.tr, lib_cfg["slots"], lib_cfg["window"], args.buffer_steps, device,
                              kin, pipes=pipes, div_k=args.div_k, div_tau=args.div_tau, lazy=True, pool=True,
                              clip_level=clip_level, sampling=sampling, clip_scores=scores, freeze_seed=args.seed)
            library.horizon_goals = True
            library.load_initial(path, catalog.joints)
            return library

    def make_sim(sim_cfg, n, spec, lib, heads, device, gamma=0.99, fail_reset=0.0, **kw):
        worlds = world_bodies(catalog, counts, n, device)
        return MixedSim(catalog, lib, heads, worlds, device, spec, {f.name: CONTACT_CAPACITY for f in catalog.families},
                        gamma=gamma, fail_reset=fail_reset, payload=args.wrist_payload, payload_p0=args.payload_p0,
                        streams=streams, randomization=drawn)

    class ClockBuffer(buffer.ReplayBuffer):
        def advance_host(self):
            super().advance_host()
            library.step(lib_cfg["period"], lib_cfg["per_refresh"])
            if library.clock % 500 == 0:
                print("ONLINE_LIB", json.dumps(library.state()), flush=True)

    return SimpleNamespace(
        robot=lambda name: with_context(canonical_spec(g1, CONTACT_CAPACITY), drawn), kinematics=make_kinematics,
        motion=OnlineMotion, sim=make_sim, replay=ClockBuffer,
        mdp=partial(TrackingMDP, catalog=catalog, action_rate_radians=recipe["action_rate_radians"]),
        layout=partial(XiLayout, catalog=catalog, foot_torsion=drawn["foot_torsion"]),
        mirror=partial(Mirror, catalog=catalog),
        world_model=partial(WorldModel, catalog=catalog),
        policy=partial(Actor, catalog=catalog, body_capacity=BODY_CAPACITY, body_tokens_once=True),
    )
