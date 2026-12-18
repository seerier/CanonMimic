"""Train on many robot bodies with online retargeting, in one command:

  python -m canonmimic.launch RUN [--recipe configs/default.json] [--iterations N] [--num-envs N] [--seed N]
      [--clips configs/train_clips.json] [--gpus 0,1] [--prepare] [--plan]

Stages, each skipped where its output exists:
  0 robots       $CANONMIMIC_DATA/robots: the makers' models (canonmimic.robots.download; network, git)
  1 models       RUN/retarget/models/<body>/{model.xml, model_ik.xml, meta.json}     CPU
  2 calibration  RUN/retarget/models/<body>/soma_calib.json                          CPU
  3 first IK     RUN/retarget/pipes/<body>/{A/batch_0000000.npz, initial_state.npz}  GPUs
  4 first        RUN/retarget/first/<body>/*.npy (the first library)                 CPU
  5 training     retargeting processes (process k: bodies k, k + n, ...) and FINISHERS finishing processes stream
                 new windows into RUN/retarget/pipes/<body>/B while canonmimic.trainer.train reads RUN/run.json and
                 writes RUN/train. A streaming process that dies is started again (it then draws a new random
                 stream, canonmimic.retarget.lanes): Warp stops a retargeting process with "CUDA error 700" now and
                 then, on an A40 every 10 to 30 minutes. One that dies more than RESTARTS times in a row, each time
                 within ten minutes of its start, stops the training (exit code 3, RUN/logs/FAILED_<name>). A process
                 of stage 3 that dies is started again at most four times.

The recipe (default configs/default.json, the same on one GPU or two) holds every setting of the training, the
trainer's flags in its "trainer" group; --iterations, --num-envs and --seed replace those of the recipe. Held-out
motions (configs/heldout_clips.json) are never trained on: when --clips holds some, they are left out.

GPUs: with two (the first two of --gpus; default every visible GPU) the trainer has one to itself and the retargeting
works on the other, far ahead of what the trainer uses; more are not used yet. With one GPU the retargeting runs on
the processor when there are CPU_IK_CORES cores or more (the cores less 6 processes), and otherwise shares the
trainer's GPU with 3 processes. The choice is printed. A process solves 64 clips together on a GPU and 4 on the
processor (one core each), the first library 64 everywhere, and keeps canonmimic.retarget.DEPTH files waiting per
body. Sharing a GPU, the simulator runs as one CUDA graph: with the robots' graphs on SIM_STREAMS streams the trainer
crashed within two minutes on a shared A40, in the driver or with an illegal memory access, in every test, and never
on a GPU of its own.

--prepare stops after stage 4; the same command without it then starts the training at once. Every process runs in
RUN/logs, where MuJoCo writes its MUJOCO_LOG.TXT.

RUN/run.json, written after stage 0, records the run: "recipe" (the resolved recipe, which the trainer reads), "inputs"
(the clip list and the held-out list left out of it, with their sha256; the fingerprint of every robot: its card values,
model file and generated bodies, canonmimic.retarget.references.fingerprint), "machine" (GPUs, retargeting processes,
simulator streams) and "starts" (one entry per start: time, GPU names and driver, retargeting processes, the code's
commit and whether src, configs, pyproject.toml or uv.lock differ from it, untracked files included, PM_* variables
set in the caller's shell). The same command on a begun RUN goes on with its recipe, clips and robots; the number of
retargeting processes is chosen for the machine of each start (every body counts its own starts,
canonmimic.retarget.lanes, so none draws a motion window twice). A recipe it names must be the same except
trainer.iterations, max_hours, ckpt_minutes, last_every and log_every, and the last four are taken from what that file
itself sets; the number of updates changes only by --iterations. The GPUs may differ. The training continues from
RUN/train/last.pt (the trainer writes it at its last iteration, at max_hours and every last_every iterations) to
--iterations updates; a run already there, or one that has used its max_hours, is refused. A start records the code's
commit and does not compare it with the earlier starts'. max_hours counts the wall time of all starts together (it is
stored in last.pt): give a later start a larger value. The default writes last.pt every 2,500 updates, at the same
updates as the checkpoints (keep last_every equal to ckpt_every), so a run stopped at any point continues from its
newest checkpoint. A continued run is not the same computation as an uninterrupted one: it rebuilds the motion library
from RUN/retarget/first (the first library), the streams go on from the windows waiting in RUN/retarget/pipes, and the
trainer's random stream starts again from the seed. The trainer restores its reset statistics per bin index
(PartyMimic), and after the rebuild those bins hold other windows; the pooled statistics average them over each motion
again, and with sampling.by_difficulty the pooled statistics of every motion are restored instead.

--plan prints every process the command would start (interpreter, arguments, environment) and the run record as JSON
and exits without writing anything; the run itself starts exactly those processes.

BONES-SEED is read from $BONES_SEED_DIR (default $CANONMIMIC_DATA/bones-seed). Decoded clips are cached in
$CANONMIMIC_DECODE_CACHE (default $CANONMIMIC_DATA/decodes). Logs: RUN/logs."""

from __future__ import annotations

import argparse
import ast
import ctypes
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from canonmimic.recipe_file import bodies_dir, recorded

ROOT = Path(__file__).resolve().parents[2]
TRAINER = ROOT / "src" / "canonmimic" / "trainer" / "train.py"
FIRST_IK_STARTS = 5
CPU_IK_CORES = 20  # with one GPU and this many cores the online retargeting runs on the processor: one A40 and 20 cores
#                    trained at 15.0 min per 1,000 updates, two A40 at 14.6; with fewer it shares the GPU
QUICK_DEATH = 600.0  # s: a streaming process that ran longer counts as healthy
RESTARTS = 10  # restarts in a row of a streaming process that dies within QUICK_DEATH of its start
FINISHERS = 3  # processes that turn the online retargeting's joint angles into library windows
MIN_CUDA = 12040  # CUDA 12.4
LIBRARY_ENV = {  # set for every process unless the caller has set them
    # less fragmentation; torch 2.9 ignores the newer name PYTORCH_ALLOC_CONF
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "MALLOC_ARENA_MAX": "2", "NUMPY_MADVISE_HUGEPAGE": "0",  # less RAM for the same data
    "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",  # many processes share the CPU
    "TORCHINDUCTOR_COMPILE_THREADS": "2",
}


def bodies_of(recipe: dict) -> list[str]:
    from canonmimic.body_generator.build import has_table, load_bodies

    n, folder = int(recipe["bodies_per_robot"]), bodies_dir(recipe)
    return [b["name"] for r in recipe["robots"]
            for b in (load_bodies(r, folder)[:n] if has_table(r, folder) else [{"name": r}])]


def flags(group: dict) -> list[str]:
    """The recipe's "trainer" group {flag: value} as canonmimic.trainer.train arguments (true: --flag, false: --no-flag
    where the flag has one, null: the trainer's default)."""
    src, out = TRAINER.read_text(), []
    for k, v in group.items():
        if v is None:
            continue
        if isinstance(v, bool):
            if f'"--{k}", action="store_true"' in src:
                out += [f"--{k}"] if v else []
            else:
                out.append(f"--{k}" if v else f"--no-{k}")
        else:
            out += [f"--{k}", str(v)]
    return out


class Pool:
    """Processes started together in the folder logs, each with its own log there."""

    def __init__(self, logs: Path):
        self.logs, self.procs = logs, []

    def start(self, name, cmd, env):
        log = open(self.logs / f"{name}.log", "a")
        log.write(f"\n# {time.strftime('%Y-%m-%d %H:%M:%S %Z')} {' '.join(map(str, cmd))}\n")
        log.flush()
        p = subprocess.Popen([str(c) for c in cmd], env=env, cwd=self.logs, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True)
        self.procs.append((name, p, log))
        return p

    def wait(self) -> dict[str, str]:
        """Wait for all of them; {name: exit code and log} of those that failed."""
        for _, p, log in self.procs:
            p.wait()
            log.close()
        bad = {name: f"exit {p.returncode}, {log.name}" for name, p, log in self.procs if p.returncode}
        self.procs = []
        return bad


def kill_group(p, sig):
    try:
        os.killpg(p.pid, sig)
    except ProcessLookupError:  # it ended in between
        pass


def terminate(procs, grace: float = 30.0):
    """SIGTERM to the process group of every process still running; SIGKILL, after at most grace seconds, to what is
    left of these groups."""
    procs = [p for p in procs if p.poll() is None]
    for p in procs:
        kill_group(p, signal.SIGTERM)
    end = time.time() + grace
    while any(p.poll() is None for p in procs) and time.time() < end:
        time.sleep(0.2)
    for p in procs:
        kill_group(p, signal.SIGKILL)
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:  # stuck in a driver or on a network disk
            print(f"[launch] process {p.pid} does not end", flush=True)


def split(items, n):
    return [items[k::n] for k in range(n) if items[k::n]]


SIM_STREAMS = 4  # CUDA streams the robots' simulator graphs run on when the trainer has a GPU to itself
RESUME_FREE = {"--iterations", "--max_hours", "--ckpt_minutes", "--last_every", "--log_every"}  # may change
LAUNCH_SETS = {"--resume", "--init", "--log_dir", "--motion_dir", "--components"}


def options(argv: list[str]) -> list[list[str]]:
    """Trainer flags as [option, values...] groups, in order."""
    out = []
    for t in argv:
        if t.startswith("--") or not out:
            out.append([t])
        else:
            out[-1].append(t)
    return out


def check_options(argv: list[str]):
    """Refuse, before any stage runs, what canonmimic.trainer.train's parser would refuse when the training starts.
    The options are read from its source: importing the trainer starts it."""
    ap = argparse.ArgumentParser("canonmimic.trainer.train", usage=argparse.SUPPRESS, allow_abbrev=False)
    known = {"int": int, "float": float, "str": str, "ON": argparse.BooleanOptionalAction}
    for call in ast.walk(ast.parse(TRAINER.read_text())):
        if isinstance(call, ast.Call) and getattr(call.func, "attr", None) == "add_argument":
            ap.add_argument(call.args[0].value, **{
                k.arg: known[k.value.id] if isinstance(k.value, ast.Name) else ast.literal_eval(k.value)
                for k in call.keywords if k.arg in ("type", "action", "choices", "nargs")})
    joined = [g[0] for g in options(argv) if "=" in g[0]]
    if joined:
        raise SystemExit(f"write {joined} as --option value")
    ap.parse_args(argv)


def gpu_query(field: str) -> list[str]:
    """nvidia-smi's value of field for every GPU of the machine; empty without an NVIDIA driver."""
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader"], capture_output=True,
                             text=True)
    except FileNotFoundError:
        return []
    return out.stdout.split() if out.returncode == 0 else []


def check_driver():
    """Refuse at once a driver on which the parallel simulation stops: MuJoCo Warp ends the solver's iterations early
    with a feature of CUDA 12.4."""
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
    except OSError:
        raise SystemExit("no NVIDIA driver on this machine (libcuda.so.1); this program needs an NVIDIA GPU") from None
    version = ctypes.c_int()
    cuda.cuDriverGetVersion(ctypes.byref(version))  # 12080: CUDA 12.8
    if version.value < MIN_CUDA:
        raise SystemExit(f"the NVIDIA driver is too old: it supports CUDA {version.value // 1000}."
                         f"{version.value // 10 % 100}, the simulation needs 12.4 (driver 550 or newer)")


def visible_gpu(index: str) -> str:
    """The CUDA_VISIBLE_DEVICES entry of a GPU counted among those visible to this command."""
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        return index
    visible = [d for d in os.environ["CUDA_VISIBLE_DEVICES"].split(",") if d]
    if not index.isdigit() or int(index) >= len(visible):
        raise SystemExit(f"GPU {index}: CUDA_VISIBLE_DEVICES shows {len(visible)} GPUs, counted from 0")
    return visible[int(index)]


def sha256(path) -> str | None:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None


def write_atomic(path: Path, text: str):
    part = path.with_name(path.name + ".part")
    part.write_text(text)
    os.replace(part, path)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    ap.add_argument("run", type=Path)
    ap.add_argument("--recipe", type=Path, help="default: configs/default.json; a begun run goes on with its own")
    ap.add_argument("--iterations", type=int, help="updates (default: the recipe's trainer.iterations); a begun run "
                    "goes on to this many")
    ap.add_argument("--num-envs", type=int, help="parallel simulated worlds (default: the recipe's trainer.num_envs)")
    ap.add_argument("--seed", type=int, help="of the trainer and the retargeting (default: the recipe's trainer.seed)")
    ap.add_argument("--clips", type=Path, default=ROOT / "configs" / "train_clips.json",
                    help="JSON list of the training clip names (default: the 120,700 of configs/train_clips.json); "
                    "held-out motions (configs/heldout_clips.json) in it are left out")
    ap.add_argument("--gpus", help="GPUs counted among the visible ones, such as 0 or 0,1 (default: every visible "
                    "GPU); the first trains, the second retargets, more are not used yet")
    ap.add_argument("--prepare", action="store_true", help="stop after the first library (stages 0 to 4)")
    ap.add_argument("--plan", action="store_true", help="print the processes as JSON and exit, writing nothing")
    return ap


def gpus_of(a, cores: int, notes: list) -> tuple[str, str]:
    """(the trainer's GPU, where the online retargeting runs: a GPU or "cpu"), counted among the visible GPUs."""
    seen = os.environ.get("CUDA_VISIBLE_DEVICES")
    seen = gpu_query("index") if seen is None else [d for d in seen.split(",") if d]
    gpus = [g for g in a.gpus.split(",") if g] if a.gpus else [str(k) for k in range(len(seen))]
    if len(set(gpus)) != len(gpus) or any(not g.isdigit() or seen and int(g) >= len(seen) for g in gpus):
        raise SystemExit(f"--gpus {a.gpus}: {len(seen)} GPUs are visible, counted from 0")
    if len(gpus) > 2:
        notes.append(f"{len(gpus)} GPUs: this version uses two, GPU {gpus[0]} for the trainer and GPU {gpus[1]} for "
                     "the retargeting")
    trainer = gpus[0] if gpus else "0"
    ik = gpus[1] if len(gpus) > 1 else "cpu" if cores >= CPU_IK_CORES else trainer
    where = {"cpu": f"the processor ({cores} cores)", trainer: "the trainer's GPU, shared"}.get(ik, f"GPU {ik}")
    notes.append(f"trainer on GPU {trainer}, retargeting on {where}: {len(seen)} GPU(s) and {cores} cores seen")
    return trainer, ik


def fingerprints(recipe: dict, robots_dir: Path) -> dict:
    """{robot: fingerprint} (canonmimic.retarget.references.fingerprint) of the recipe's robots and their bodies."""
    from canonmimic.body_generator.build import TABLE, has_table
    from canonmimic.retarget.references import fingerprint

    folder = bodies_dir(recipe) or TABLE
    return {r: fingerprint(r, robots_dir, folder if has_table(r, folder) else None) for r in recipe["robots"]}


def plan(a) -> dict:
    """Every process the run starts, computed from the arguments, the environment and which stage outputs exist,
    writing nothing. Every process runs under the same interpreter ("python") in the folder "cwd". Its "argv"
    follows the interpreter and its "env" adds to the shared variables in "env". "record" is RUN/run.json without
    the robots' fingerprints, which execute() adds once the robots are downloaded."""
    from canonmimic.components import load_recipe

    run = a.run.resolve()
    models, pipes, first = (run / "retarget" / d for d in ("models", "pipes", "first"))
    logs = run / "logs"
    notes, cores = [], len(os.sched_getaffinity(0))
    begun = json.loads((run / "run.json").read_text()) if (run / "run.json").is_file() else {}
    last = run / "train" / "last.pt"
    some = sorted(last.parent.glob("ckpt_*.pt"))
    if not begun and (last.exists() or some or (run / "launch.json").exists()):
        raise SystemExit(f"{run} has no run.json but holds a run (begun by an older version?): start a new run folder")
    if some and not last.is_file():
        raise SystemExit(f"{last.parent} holds {some[-1].name} but no last.pt (the trainer writes it at its last "
                         "iteration, at --max_hours and every --last_every iterations): the training stopped before it "
                         "wrote one; start a new run folder")
    trainer_gpu, ik_gpu = gpus_of(a, cores, notes)
    shared, ik_cpu = ik_gpu == trainer_gpu, ik_gpu == "cpu"
    given = {"seed": a.seed, "num_envs": a.num_envs, "iterations": a.iterations}

    def fixed(r):  # what a run keeps when it goes on
        return {**r, "trainer": {k: v for k, v in r["trainer"].items() if f"--{k}" not in RESUME_FREE}}

    try:
        if begun:  # a run goes on with its own recipe
            recipe = load_recipe(begun["recipe"])
            if a.recipe is not None:
                other = load_recipe(a.recipe)
                other["trainer"].update({k: v for k, v in given.items() if v is not None})
                if fixed(other) != fixed(recipe):
                    raise SystemExit(f"{a.recipe} is not the recipe {run} began with (RUN/run.json): a run keeps its "
                                     "recipe; leave out --recipe, or start a new run folder")
                own = json.loads(Path(a.recipe).read_text()).get("trainer") or {}  # what the file itself sets
                if a.iterations is None and own.get("iterations", recipe["trainer"]["iterations"]) != recipe["trainer"][
                        "iterations"]:
                    print(f"note: {a.recipe} sets trainer.iterations {own['iterations']}; a run goes on to the number "
                          "it began with unless --iterations is given", file=sys.stderr)
                recipe["trainer"].update({k: v for k, v in own.items()
                                          if f"--{k}" in RESUME_FREE and k != "iterations"})
        else:
            recipe = load_recipe(a.recipe or ROOT / "configs" / "default.json")
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(f"{e}" + ("; start a new run folder" if begun else "")) from e
    tr = recipe["trainer"]
    for k, v in given.items():
        if v is not None and begun and k != "iterations" and tr.get(k) != v:
            raise SystemExit(f"--{k.replace('_', '-')} {v}: {run} began with {tr.get(k)}")
        if v is not None:
            tr[k] = v
    if last.is_file():
        import torch

        state = torch.load(last, map_location="cpu", weights_only=False, mmap=True)
        done, hours, wall = state["iteration"], tr.get("max_hours"), state.get("wall_time")
        if wall is None:
            raise SystemExit(f"{last} records no wall_time: not a file of canonmimic.trainer.train to go on from")
        if done >= int(tr["iterations"]):
            raise SystemExit(f"{run} has trained {done} updates, the recipe's iterations are {tr['iterations']}: give "
                             "--iterations to go on to more")
        if hours is not None and wall >= float(hours) * 3600:
            raise SystemExit(f"{run} has used its max_hours ({hours} h, counted over all starts): name a copy of the "
                             "run's recipe with a larger trainer.max_hours to go on")
    seed = int(tr["seed"])
    rt, on = recipe["retarget"], recipe["retarget"]["corrections"]
    grounding = ["--airborne-grounding"] if on else []
    solve = ["--body-clearance", "--arm-rest", "--level-feet"] if on else []
    level = ["--level-feet"] if on else []  # canonmimic.retarget.calibration
    folder = ["--bodies-dir", bodies_dir(recipe)] if recipe["bodies"] else []  # the recipe's own generated bodies
    scores = run / "retarget" / "clip_scores.npz" if int(recipe["sampling"]["clip_scores_every"]) else None
    feedback = ["--scores", scores, "--feedback-share", rt["feedback_share"]] if float(rt["feedback_share"]) else []
    online_ik = (["--one-window-per-clip"] if rt["one_window_per_clip"] else []) + feedback
    bodies = bodies_of(recipe)
    order = ",".join(bodies)
    data = Path(os.environ.get("CANONMIMIC_DATA", "data")).resolve()
    env = {"CANONMIMIC_DATA": str(data), "PYTHONPATH": str(ROOT / "src"),  # the caller's PYTHONPATH is not passed on
           "CANONMIMIC_DECODE_CACHE": os.path.abspath(os.environ.get("CANONMIMIC_DECODE_CACHE", data / "decodes"))}
    env.update({k: v for k, v in LIBRARY_ENV.items() if k not in os.environ})
    if "BONES_SEED_DIR" in os.environ:
        env["BONES_SEED_DIR"] = os.path.abspath(os.environ["BONES_SEED_DIR"])
    streams = 0 if shared else SIM_STREAMS
    if shared:
        notes.append("trainer and retargeting share a GPU: one simulator graph (with the robots' graphs on four "
                     "streams the trainer crashed within two minutes on a shared A40)")
    lanes = max(2, cores - 6) if ik_cpu else 3 if shared else 6
    trainer_dev = visible_gpu(trainer_gpu)
    cpu, ik = {"CUDA_VISIBLE_DEVICES": ""}, {"CUDA_VISIBLE_DEVICES": "" if ik_cpu else visible_gpu(ik_gpu)}
    ik_dev = ["--device", "cpu"] if ik_cpu else []
    # the first IK runs before the training, with at least six processes on each GPU (a body's draws do not depend on
    # the process it is in); with the online retargeting on the CPU, six on the trainer's GPU, which is free until then
    first_gpu = ([{"CUDA_VISIBLE_DEVICES": trainer_dev}] if ik_cpu else [ik] if shared
                 else [ik, {"CUDA_VISIBLE_DEVICES": trainer_dev}])
    n_first = 6 if ik_cpu else max(6, lanes)
    if ik_cpu and min(lanes, cores - 6) < CPU_IK_CORES - 6:  # one core per process; 6 for trainer and finishers
        notes.append(f"online retargeting: {lanes} processes on {cores} cores, probably fewer windows than the "
                     f"trainer uses ({CPU_IK_CORES - 6} processes on {CPU_IK_CORES} cores fed one A40 trainer)")
    common = ["--pipes", pipes, "--models", models, "--order", order, "--clips", a.clips.resolve(), *solve]
    if a.exclude:
        common += ["--exclude", a.exclude.resolve()]

    def proc(name, argv, penv):
        return {"name": name, "argv": [str(x) for x in argv], "env": penv}

    from canonmimic.robots.download import downloaded, with_donors

    robots_dir = data / "robots"
    missing = [r for r in with_donors(list(recipe["robots"]), bodies_dir(recipe)) if not downloaded(r, robots_dir)]
    todo = {
        "robots": missing,
        "models": [b for b in bodies if not (models / b / "meta.json").exists()],
        "calibration": [b for b in bodies if not (models / b / "soma_calib.json").exists()],
        "first IK": [b for b in bodies if not ((pipes / b / "A" / "batch_0000000.npz").is_file()
                                                and (pipes / b / "initial_state.npz").is_file())],
        "first library": [b for b in bodies if not (first / b / "motion_names.json").exists()],
    }
    bodies_arg = ["--bodies", bodies_dir(recipe)] if recipe["bodies"] else []
    stages = [
        ("robots", [proc("robots_0", ["-m", "canonmimic.robots.download", "--dir", robots_dir,
                                      *bodies_arg, *recipe["robots"]], cpu)] if missing else []),
        ("models", [proc(f"models_{k}", ["-m", "canonmimic.retarget.models", "--out", models, *folder, *part], cpu)
                    for k, part in enumerate(split(todo["models"], 4))]),
        ("calibration", [proc(f"calibration_{k}",
                              ["-m", "canonmimic.retarget.calibration", "--models", models, *level, *part], cpu)
                         for k, part in enumerate(split(todo["calibration"], 8))]),
        ("first IK", [proc(f"first_ik_{k}",
                           ["-m", "canonmimic.retarget.lanes", "first", *common, "--seed", seed, "--initial",
                            recipe["library"]["slots"], "--window", recipe["library"]["window"], *part],
                           first_gpu[k % len(first_gpu)])
                      for k, part in enumerate(split(todo["first IK"], n_first * len(first_gpu)))]),
        ("first library", [proc(f"first_{k}",
                                ["-m", "canonmimic.retarget.finisher", "initial", "--pipes", pipes, "--out", first,
                                 *grounding, *folder, *part], cpu)
                           for k, part in enumerate(split(todo["first library"],
                                                          max(1, cores // 4)))]),
    ]
    # every body counts its starts (canonmimic.retarget.lanes): a run that goes on draws new clips with the same seed
    stream = [proc(f"ik_{k}", ["-m", "canonmimic.retarget.lanes", "online", *common, "--seed", seed,
                               "--window", recipe["library"]["window"], *online_ik, *ik_dev, *part], ik)
              for k, part in enumerate(split(bodies, lanes))]
    stream += [proc(f"finisher_{k}", ["-m", "canonmimic.retarget.finisher", "online", "--pipes", pipes,
                                      *grounding, *folder, *part], cpu)
               for k, part in enumerate(split(bodies, FINISHERS))]
    train_flags = flags(tr)
    check_options(train_flags)
    taken = {g[0] for g in options(train_flags)} & LAUNCH_SETS
    if taken:
        raise SystemExit(f"trainer.{sorted(taken)[0][2:]} is set by canonmimic.launch")
    if last.is_file():
        notes.append(f"the training goes on from {last}")
    shell = sorted(k for k in os.environ if k.startswith("PM_") and k != "PM_LAZY_FK")
    if shell:
        notes.append(f"{', '.join(shell)} set in the shell: the trainer reads them (recorded in RUN/run.json)")
    # paths from RUN/logs, where the trainer runs: its arguments are stored in every checkpoint
    resume = ["--resume", "../train/last.pt"] if last.is_file() else []
    train = proc("train", ["-m", "canonmimic.trainer.train", *train_flags, *resume, "--log_dir", "../train",
                           "--motion_dir", "../retarget/first", "--components", "canonmimic.components", "../run.json"],
                 {"CUDA_VISIBLE_DEVICES": trainer_dev, "PYTHONUNBUFFERED": "1"})

    # relative to this checkout (another clone of it can continue the run), else the name: the sha256 identifies it
    inputs = {"clips": recorded(a.clips), "clips_sha256": sha256(a.clips),
              "exclude": recorded(a.exclude) if a.exclude else None, "exclude_sha256": sha256(a.exclude)}
    if begun:
        old = {k: v for k, v in begun["inputs"].items() if k != "fingerprints"}
        if old != inputs:
            diff = sorted(k for k in set(old) | set(inputs) if old.get(k) != inputs.get(k))
            raise SystemExit(f"{run}/run.json: the run began with other {diff}; a run keeps its clips (its first "
                             "library was made from them): start a new run folder")
    machine = {"gpus": [trainer_gpu] + ([ik_gpu] if ik_gpu not in ("cpu", trainer_gpu) else []),
               "retargeting": "processor" if ik_cpu else "shared GPU" if shared else "own GPU", "ik_lanes": lanes,
               "sim_streams": streams}
    return {"run": str(run), "dirs": [str(d) for d in (models, pipes, first, logs)], "cwd": str(logs),
            "python": sys.executable,
            "env": env, "record": {"recipe": recipe, "inputs": inputs, "machine": machine},
            "begun_fingerprints": begun.get("inputs", {}).get("fingerprints"), "robots_dir": str(robots_dir),
            "begun_starts": begun.get("starts", []),
            "stages": [{"stage": label, "bodies": len(todo[label]), "procs": procs} for label, procs in stages],
            "stream": stream, "train": train, "prepare": a.prepare, "notes": notes}


def output(*cmd) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def this_start(machine: dict) -> dict:
    """Where and with what code this start runs, for RUN/run.json's "starts"."""
    cards = [output("nvidia-smi", "-i", visible_gpu(g), "--query-gpu=name,driver_version", "--format=csv,noheader")
             for g in machine["gpus"]]
    commit = output("git", "-C", str(ROOT), "rev-parse", "HEAD")
    differs = (output("git", "--no-optional-locks", "-C", str(ROOT), "status", "--porcelain", "--", "src", "configs",
                      "pyproject.toml", "uv.lock") if commit else None)
    return {"time": time.strftime("%Y-%m-%d %H:%M:%S %z"), "gpus": cards, "ik_lanes": machine["ik_lanes"],
            "commit": commit,
            "checkout_differs": bool(differs) if differs is not None else None,
            "shell": {k: v for k, v in os.environ.items() if k.startswith("PM_") and k != "PM_LAZY_FK"}}


def write_record(p: dict):
    """RUN/run.json, with the fingerprints of the robots (downloaded by now); a run that goes on must have the same."""
    record = p["record"]
    record["inputs"]["fingerprints"] = now = fingerprints(record["recipe"], Path(p["robots_dir"]))
    old = p["begun_fingerprints"]
    if old is not None and old != now:
        changed = sorted(r for r in set(old) | set(now) if old.get(r) != now.get(r))
        raise SystemExit(f"{changed}: the card values, model file or generated bodies changed since {p['run']} began "
                         "(its models, calibration and first library were made from the old ones): start a new run "
                         "folder")
    record["starts"] = p["begun_starts"] + [this_start(record["machine"])]
    write_atomic(Path(p["run"]) / "run.json", json.dumps(record, indent=1))


def changes(p: dict) -> list[str]:
    """Every setting of plan p that differs from configs/default.json, and the clips, with the default value; how
    often the trainer saves and logs is left out."""
    from canonmimic.recipe_file import resolve

    def flat(d, prefix=""):
        for k, v in d.items():
            if isinstance(v, dict):
                yield from flat(v, f"{prefix}{k}.")
            else:
                yield prefix + k, v

    new, old = dict(flat(p["record"]["recipe"])), dict(flat(resolve()))
    quiet = {f"trainer.{k[2:]}" for k in RESUME_FREE - {"--iterations"}}
    old.update(clips="configs/train_clips.json", exclude=None)
    new.update(clips=p["record"]["inputs"]["clips"], exclude=p["record"]["inputs"]["exclude"])
    return [f"{k} {new.get(k, 'not given')} (default {old.get(k, 'not given')})" for k in sorted(set(new) | set(old))
            if new.get(k) != old.get(k) and k not in quiet]


def execute(p: dict):
    """Start the processes of plan p, in its order."""
    print("[launch] settings that differ from configs/default.json: "
          + ("; ".join(changes(p)) or "none"), flush=True)
    for note in p["notes"]:
        print(f"[launch] {note}", flush=True)
    logs = Path(p["cwd"])
    for d in p["dirs"]:
        Path(d).mkdir(parents=True, exist_ok=True)
    base = {k: v for k, v in os.environ.items() if k != "PM_LAZY_FK"}  # the recipe decides, not the caller's shell
    base.update(p["env"])

    def cmd(pr):
        return [p["python"], *pr["argv"]]

    t0 = time.time()
    for st in p["stages"]:
        if st["stage"] == "models":  # the robots are downloaded: their fingerprints go into RUN/run.json
            write_record(p)
        if not st["procs"]:
            print(f"[launch] {st['stage']}: done already", flush=True)
            continue
        what = f"downloading {st['bodies']} models" if st["stage"] == "robots" else f"{st['bodies']} bodies"
        print(f"[launch] {st['stage']}: {what}, started after {time.time() - t0:.0f} s", flush=True)
        pool, procs = Pool(logs), st["procs"]
        starts = FIRST_IK_STARTS if st["stage"] == "first IK" else 1  # it goes on with the bodies not done yet
        for left in reversed(range(starts)):
            try:
                for pr in procs:
                    pool.start(pr["name"], cmd(pr), dict(base, **pr["env"]))
                bad = pool.wait()
            finally:
                terminate([proc for _, proc, _log in pool.procs])
            if not bad:
                break
            text = "; ".join(f"{name} ({why})" for name, why in bad.items())
            if not left:
                raise SystemExit(f"failed: {text}")
            print(f"[launch] {st['stage']}: {text}; starting them again", flush=True)
            procs = [pr for pr in procs if pr["name"] in bad]

    if p["prepare"]:
        print(f"[launch] prepared ({time.time() - t0:.0f} s)", flush=True)
        return

    stop, lock, failed, trainer = threading.Event(), threading.Lock(), [], []
    stream = Pool(logs)

    def keep(pr):
        """Start the process, and start it again when it exits, until it has died too often in a row (QUICK_DEATH,
        RESTARTS); then stop the training."""
        starts = quick = 0
        while quick <= RESTARTS:
            with lock:  # nothing starts after the shutdown below
                if stop.is_set():
                    return
                proc = stream.start(pr["name"], cmd(pr), dict(base, **pr["env"]))
            began, starts = time.time(), starts + 1
            while proc.poll() is None and not stop.is_set():
                time.sleep(2)
            if stop.is_set():
                return
            ran = time.time() - began
            quick = quick + 1 if ran < QUICK_DEATH else 0
            print(f"[launch] {pr['name']} (start {starts}) exited with {proc.returncode} after {ran:.0f} s"
                  + ("; starting it again, the training goes on" if quick <= RESTARTS else ""), flush=True)
        print(f"[launch] {pr['name']}: no restarts left; stopping the training", flush=True)
        write_atomic(logs / f"FAILED_{pr['name']}", f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')} no restarts left\n")
        with lock:
            failed.append(pr["name"])
            for t in trainer:
                if t.poll() is None:
                    kill_group(t, signal.SIGTERM)

    for pr in p["stream"]:
        (logs / f"FAILED_{pr['name']}").unlink(missing_ok=True)  # of an earlier start of this run
    threads = [threading.Thread(target=keep, args=(pr,), daemon=True) for pr in p["stream"]]
    train = cmd(p["train"])
    print(f"[launch] training ({time.time() - t0:.0f} s): {' '.join(train)}", flush=True)
    print("[launch] the simulator and the networks are compiled now. At the first start this can take 20 minutes, most of "
          "it without a word and with the GPU idle. Then one line comes every 50 updates", flush=True)
    rc = 1
    try:
        for t in threads:
            t.start()
        with lock:
            if not failed:
                trainer.append(subprocess.Popen(train, env=dict(base, **p["train"]["env"]), cwd=logs,
                                                start_new_session=True))
        if trainer:
            rc = trainer[0].wait()
    finally:
        on_signals(signal.SIG_IGN)
        with lock:
            stop.set()
            terminate([proc for _, proc, _log in stream.procs] + trainer)
        for t in threads:
            if t.is_alive():
                t.join(timeout=30)
    if failed:
        print(f"[launch] stopped: {failed} ran out of restarts ({time.time() - t0:.0f} s)", flush=True)
        sys.exit(3)
    print(f"[launch] training exited with {rc} ({time.time() - t0:.0f} s)", flush=True)
    sys.exit(rc)


def parse(argv=None):
    """The launch arguments. Trainer flags are the recipe's "trainer" group."""
    argv = sys.argv[1:] if argv is None else [str(x) for x in argv]
    if "--" in argv:
        raise SystemExit("trainer flags go into the recipe's \"trainer\" group (configs/default.json), not after --")
    a = parser().parse_args(argv)
    if not a.clips.is_file():
        raise SystemExit(f"--clips {a.clips}: no such file")
    held = ROOT / "configs" / "heldout_clips.json"
    take = {n.removesuffix("_M") for n in json.loads(held.read_text())}  # a mirrored clip ends in _M
    found = [n for n in json.loads(a.clips.read_text()) if n.removesuffix("_M") in take]
    if found:
        print(f"[launch] {len(found)} clips of {a.clips} are held-out motions or their mirrored copies "
              "(configs/heldout_clips.json): the training leaves them out", file=sys.stderr, flush=True)
    a.exclude = held if found else None  # held-out motions are never trained on
    return a


def on_signals(handler):
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        if signal.getsignal(s) != signal.SIG_IGN:  # nohup ignores SIGHUP
            signal.signal(s, handler)


def stop_once(signum, _frame):
    """A stopped launcher stops what it started; a second signal does not cut this short."""
    on_signals(signal.SIG_IGN)
    try:  # print is not safe here
        os.write(1, b"\n[launch] stopping; the same command goes on from the newest checkpoint, if there is one\n")
    except OSError:  # the terminal or the pipe is gone
        pass
    sys.exit(128 + signum)


def main(argv=None):
    a = parse(argv)
    p = plan(a)
    if a.plan:
        print(json.dumps(p, indent=1))
        return
    if not a.prepare:
        check_driver()
    on_signals(stop_once)
    execute(p)


if __name__ == "__main__":
    main()
