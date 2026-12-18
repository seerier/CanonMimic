# Details

The full reference, written for coding agents: every requirement, time and message. For people, the [README](../README.md),
[Results](results.md) and [Your own robot](your_robot.md) are easier to read.

## The released checkpoint

It is the recipe `configs/default.json` trained for 20,000 updates (`--iterations 20000`) on two NVIDIA A40, in simulation, on 15 robots and 285 generated
variations of them. It passes 97.4 % of the 9,049 held-out motions on the eight robots it never
trained on. We used these eight robots to choose between versions of the method. Since that training, the code has changed only in options that the default recipe does not use, in comments
and in the default number of updates. The retargeting, which had its own Python
environment with MuJoCo 3.16 and Warp 1.19, now runs in the main one with MuJoCo 3.11 and Warp 1.16. On the four robots
we compared (512 motions each), it makes exactly the same motions.

The method is the one in the paper. Since we wrote it, we have corrected the retargeting and made training faster. The scores in
the paper are from the policies we had then, after 3,000 updates in its tables and on 16 unseen robots: these eight and eight
more. To train with the settings we used then, see [`configs/paper.json`](#recipes).

The film in the README and the 98.5 % on the project page are from an earlier policy, trained for 40,000 updates with
the settings we used when we wrote the paper. It is not released here. In the film's box carrying, that policy follows motions that a
geometric planner makes during the simulation, and the stairs and other terrain use a separate policy. HOI
(human-object interaction) and terrain are not included in this version of CanonMimic. The code trains on a flat floor only. PartyMimic's own repository
has training on terrain.

## Trying it

You need Linux (x86_64), git 2.25 or newer, curl and uv. On Windows, WSL2 may work, but we have not tried it. macOS is not
supported.

`export` writes the policy for one robot as an ONNX file, and `play` runs it on a motion of eight seconds in about half a
minute. `play` ends by printing how many motions passed. A motion passes if, from its
start to its end, the pelvis height stays within 0.25 m of the reference and the pelvis tilt stays close to the
reference's (the vertical components of the gravity direction, seen from the pelvis, differ by less than 0.8). Leave
out `--clips` for all motions of the folder. Add `--video results/videos` to save a
video of the robot with the reference motion drawn transparent over it. The reference is drawn at the robot's horizontal
position, so the video compares the poses and not the paths. Add `--global-reference` to see the reference on its own path.
The look of the videos is the same for every robot and is set in one function, `paint` in `src/canonmimic/play.py`.
The robot drifts away from that path, because the policy does not know where it stands in the room, and the pass rule does
not check it. `play` prints the distance at the end. After these eight-second motions it is up to 1.6 m. Warnings about
the TorchScript export, `TracerWarning` and `Attach conflict` are harmless. On a machine without a display, `--video`
draws with EGL, which needs the system library libEGL.

The ten motions in `assets/motions/everyday` come from the [100STYLE](https://www.ianxmason.com/100style/) dataset, which
we did not train on. We chose them as examples, so they say nothing about how often the policy succeeds. They are there
for the G1 and for three robots it never trained on: `t2` (Booster T2), `k1` (Booster K1) and `jaka_pi` (JAKA Pi). Other
robots need motions retargeted to them: see [Motions for another robot](#motions-for-another-robot).

## Training

Check the installation first with a short training: two robots, four bodies, 700 updates. It downloads the models of
most training robots, because the generated bodies borrow feet and hands from them.

```bash
uv run python -m canonmimic.launch runs/smoke --recipe tests/smoke.json
```

Count on about 35 minutes the first time. After the line `[launch] training`, the simulator and the networks are compiled,
which took about 20 minutes in our test on a busy machine. For most of that time nothing is printed and the GPU is idle.
The next start took about two minutes. The check has passed if it reaches update 700 and the last `ONLINE_LIB` line says
`overwritten` with a number above 0. This count starts again when a training is resumed, so judge it on a check that ran
without a stop. Ctrl-C stops a training, and the same command goes on from its newest checkpoint. In a batch job, stop it
with `kill` and the process id of the launch command.

If you already have BONES-SEED, set `BONES_SEED_DIR` to its folder, the one that holds `metadata`, `soma_shapes` and the
unpacked `soma_proportional`, instead of running `tools/bones_seed.sh`. The evaluation reads the same variable.

You need an NVIDIA GPU with 32 GB of memory and driver 550 or newer, 100 GB of RAM, 350 GB of disk space and git-lfs. The
retargeting, which turns the human motions into motions for each robot, runs at the same time. It needs a second GPU with at least
8 GB of memory, or 20 processor cores. On the disk, the unpacked motions take 274 GB, their archive 45 GB (you can
delete it after unpacking), the Python packages 8 GB and a run about 24 GB, of which the compiled robot models are 19 GB and each
checkpoint 27 MB. The processes of a run use about 61 GB of RAM. The model of the AgiBot A3 comes from its maker's
repository and is stored there with git-lfs. If the download stops because git-lfs is missing, install it and run the
command again. `hf auth login` asks for your token; you can also set `HF_TOKEN`.

`canonmimic.launch` downloads the robots' models on first use and builds the 300 bodies (the 15 robots and their 285 variations). It
then retargets a first set of motions to each body and trains 3,000 updates of the recipe
`configs/default.json`, or as many as `--iterations` says: the released policy has 20,000. The retargeting prints nothing until it is done. It took 15 minutes on two NVIDIA A40, and on one
we estimate 40. On two NVIDIA A40, 1,000 updates take about 15 minutes. With the preparation and the start, about an hour together, the
command takes about 1 hour 45 minutes for 3,000 updates and about 6 hours for 20,000. On one A40 and 20 CPU
cores we expect about the same time, from runs of 3,000 updates. The training uses 26 GB of GPU memory, and the retargeting 7 GB on the second GPU.

With two GPUs, one trains and the other keeps retargeting new motions. With one GPU, the retargeting runs on the CPU if
the machine has 20 cores or more, and shares the GPU otherwise, which then needs more than 32 GB (we have not measured it). On the CPU it takes motions in groups of 4 instead of
64, so they come in another order than with two GPUs and the two runs are not the same computation. With more than two
GPUs, the command uses two. Support for more comes in a later version. At the start, the command prints how it split the
work and every setting that differs from the default recipe.

Checkpoints go to `runs/first/train` every 2,500 updates. After an interruption, run the same command again and the
training resumes from the newest one. The result is not bit for bit that of an uninterrupted run, because recent
simulation data is not saved and is collected anew. To train a finished run further, run it again with a larger
`--iterations`.
`runs/first/run.json` records the recipe, the motions, the robots' files, and the machine and code of each start.

A training can collapse and recover. Watch `term_frac` in `runs/first/train/train_log.csv`: it is the share of episodes
that ended early because the robot lost the motion. In our run it fell to 0.2 by 2,500 updates and to 0.1 by 12,500. It
jumped to 0.87 at about 11,300 and was back to normal 350 updates later. We trained that run on past the released
20,000 (its stored settings therefore say 40,000), and it collapsed again at 39,500. After we resumed it from its 40,000 checkpoint, it recovered by about 41,250.
We have not found the cause. If your training ends in a collapse, train on with a larger `--iterations`, or use the last checkpoint from before it.

### The motions

BONES-SEED holds 142,220 motions, half of them mirrored copies, in several formats. `tools/bones_seed.sh` downloads the
one our retargeting reads, `soma_proportional.tar.gz` (45.5 GB), and by default unpacks only the motions in our two lists, 264 hours of motion:

| List | Motions | Used for |
|---|---|---|
| `configs/train_clips.json` | 120,700 | training |
| `configs/heldout_clips.json` | 9,049 | evaluation, never training |

The other 12,471 are not unpacked, and we have not tried this recipe on them. Nearly all of them were left out by the
list of words that [SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl) applies to the motions' names: sitting,
chairs and tables, boxes to climb on, crutches, stairs, ladders and other obstacles, but also cartwheels and handstands.
The simulation has a flat floor and no objects, so a motion that leans on one cannot be followed.

We chose motions by name and did not try each one, so some motions in the lists also fail. The word list misses a few: a
small number of motions with a box, a chair or a wall are still in. To train on your own choice, give a JSON list of
names with `--clips`. `tools/bones_seed.sh --clips LIST.json` unpacks only the motions of a list (2.1 MB each on average, after
the same 45.5 GB download), and a later call adds what is missing. Motions outside our two lists are unpacked the same way.

BONES-SEED's terms allow non-commercial academic research and companies with less than $1M yearly revenue. Others need a
license from Bones Studio.

### A quick check and small GPUs

The default 3,000 updates show, in about 1 hour 45 minutes with the preparation, that your training goes as ours did. Then
[evaluate](#evaluation) it on `configs/heldout_512.json`: our one run passed 96.3 % there. For a policy like the released one, add
`--iterations 20000`: the same run continues if you give it the same folder. On GPUs with 24 GB, add `--num-envs 2048` (the default is 4,096). We have not tried this,
and the policy may need more updates.

### Recipes

The default recipe retargets with corrections: in a jump the feet may leave the floor, the arms have a rest pose, and
the soles are levelled. It draws harder motions more often and trains in bfloat16.

It is a recipe for simulation, not yet for real robots. It varies the friction under the feet, the trunk's center of
mass, the joints' zero positions and a load on the wrists, but it does not delay the commands, vary the motors or push
the robot. With every command 20 ms late, the released checkpoint passes 78.8 % of `configs/heldout_512.json` on the
eight unseen robots instead of 98.0 %. A recipe can ask for more disturbances with the group `randomization`
([what it takes](../src/canonmimic/components/randomize.py)), but the released checkpoint was not trained with it.

One more recipe states only what differs from the default:

- `--recipe configs/paper.json` has the settings we used when we wrote the paper. Use it to reproduce the paper's results; for
  anything else, the default is the newer version of the same method. It retargets without the corrections: every frame is put
  on the floor, also in a jump, the arms have no rest pose and the soles are not levelled. It draws motions evenly,
  trains in 32-bit and leaves out the other changes its file lists. It does not repeat
  that training exactly.
  These differences remain, and we have not measured how much they change the scores:
  - The AgiBot A3 and its 19 variations: two pairs of collision shapes, the pelvis with the torso and the right
    wrist's roll link with its yaw link, no longer collide with each other. In the paper's training they did.
  - In 38 of the 300 bodies, the generated variations of the BXI Elf3 and the Booster T1, the waist now turns as on
    the real robot. The paper's policy was trained with it turning the other way.
  - Three speed-ups that the paper's training did not have are always on: when the trainer has its GPU to itself,
    the simulator steps each robot in its own CUDA graph, four side by side; and the goals of an imagined rollout and
    the body encoder's joint tokens are computed once per rollout instead of once per step. They change the rounding
    and the order of random draws.
  - The paper's 20,000 updates were trained in four parts, and the motion library was built again at each start. The
    command trains them in one.
  - With one GPU and 20 or more cores, motions are retargeted on the CPU in groups of 4 instead of 64. This recipe
    takes every window of a motion, so neighbouring windows of a body come from fewer motions. The paper's policy was
    trained on two GPUs.
  - The retargeting keeps 4 finished batches of windows waiting instead of 16. Without score feedback, as in this
    recipe, this changes nothing.

To change one setting, write a file with only that setting, for example `configs/mine.json`, and train with
`--recipe configs/mine.json`:

```json
{"sampling": {"by_difficulty": false, "freeze_share": 0.0}}
```

Everything else stays as in `configs/default.json`, which lists and explains the settings. A misspelt name stops the
command with an error.

### Bodies of your own

```bash
uv run python -m canonmimic.body_generator.draw my_bodies --robots g1 h2 t1 n1 e1 --bodies 30
uv run python -m canonmimic.launch runs/mine --recipe my_bodies/recipe.json
```

The first command reads the robots you name and sets the ranges of its random draws from how they differ. For each
robot it makes 30 bodies, the robot itself and 29 variations. It writes the bodies and a recipe that trains on them,
and the second command runs that recipe. Draw the bodies inside the checkout, as here: a run's records and checkpoints
name their folder relative to the checkout, so a folder elsewhere would appear there as a path like ../../my_bodies.

### Tests

`uv run --with pytest pytest tests` runs the tests.

## Evaluation

The README's command is a short test. This is the full one, behind the numbers at the top of the README:

```bash
uv run python -m canonmimic.evaluate checkpoints/canonmimic.pt --robots t2 k1 r1 h1 igris_c jaka_pi dr02_pro lus2 \
    --out results/released
```

`canonmimic.evaluate` retargets the 9,049 held-out motions of `configs/heldout_clips.json` with the same retargeting settings the
checkpoint was trained with. Then it simulates all of them in parallel on the GPU, in MuJoCo Warp, and applies the pass
rule of [Try it](#trying-it). It prints the pass rate of each robot at the end. `results/released/summary.json` has
the number of motions (`clips`) and of passes under each rule, and `results/released/clips.csv` one row per robot and motion.
The `--out` folder must not exist yet. This takes about 70 minutes on an NVIDIA A40. The retargeted motions
are kept in `data/references` for the next time.

`--clips configs/heldout_512.json` takes 512 of them: 14 minutes for two robots on an A40 at the first run, which also
compiles the simulator and prints nothing for minutes, and 6 minutes for a third robot. Compare a score only with scores on the same
list ([ours](#two-pass-rules)). For your own training, give its checkpoint, for example `runs/first/train/last.pt`.

The motions follow the retargeting settings of the checkpoint's recipe, and `summary.json` records them with the clip
list. A checkpoint of `configs/paper.json` and one of the default recipe are therefore scored on different motions: to
compare two recipes, give both the same motions with `--references`, a folder with one folder of motions per robot.

### Motions for another robot

This needs the human motions of [Train](../README.md#training) and one NVIDIA GPU. The first command retargets 512 of them to
your robot, and the second plays one with the policy exported for it:

```bash
uv run python -m canonmimic.retarget.references --robots mybot --clips configs/heldout_512.json
uv run python -m canonmimic.play results/mybot.onnx --references data/references/mybot-* --clips walk_arc_cw_start_002__A096
```

### Two pass rules

The score in this repository is the first rule, the one of [SuperMimic](https://arxiv.org/abs/2610.28480). The second is
the rule of [SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl)'s evaluation code (commit `b042411`), with its
limits and error formulas. `summary.json` and `clips.csv` have both. A motion fails if one of these differences between
robot and reference goes over its limit at any moment:

| | SuperMimic's rule | The rule in SONIC's code (stricter) |
|---|---|---|
| Pelvis height | 0.25 m | 0.25 m |
| Pelvis orientation | tilt, 0.8 (vertical component of gravity in the pelvis frame) | full rotation, 1 rad |
| Height of the ankles and wrists | not checked | 0.25 m |
| Position of the ankles relative to the pelvis | not checked | 0.2 m |

We compare robot and reference at the same moment. SONIC's code compares the robot with the reference 20 ms earlier. We
have not measured what this changes, and our robots and simulator are not SONIC's, so do not compare these numbers with
those of its paper.

| 9,049 motions per robot, 20,000 updates | SuperMimic's rule | The rule in SONIC's code (stricter) |
|---|---|---|
| `t2` | 99.4 % | 85.9 % |
| `k1` | 99.3 % | 92.0 % |
| `r1` | 99.2 % | 89.1 % |
| `h1` | 88.2 % | 31.3 % |
| `igris_c` | 97.9 % | 80.8 % |
| `jaka_pi` | 98.6 % | 89.6 % |
| `dr02_pro` | 99.2 % | 77.9 % |
| `lus2` | 97.2 % | 75.8 % |
| all eight | 97.4 % | 77.8 % |

The Unitree H1 is the weakest. It keeps the poses but not its place: on the ten [example motions](#trying-it), each eight
seconds long and retargeted to it as well (not in the repository), it ended 3 to 10 m from the reference, and it stepped
sideways even when it should wave on the spot.

The same for the 512 motions of `configs/heldout_512.json`:

| 512 motions per robot, 20,000 updates | SuperMimic's rule | The rule in SONIC's code (stricter) |
|---|---|---|
| `t2` | 99.8 % | 84.4 % |
| `k1` | 99.6 % | 93.6 % |
| `r1` | 99.4 % | 88.9 % |
| `h1` | 90.4 % | 32.4 % |
| `igris_c` | 98.6 % | 80.3 % |
| `jaka_pi` | 99.2 % | 91.0 % |
| `dr02_pro` | 99.2 % | 75.8 % |
| `lus2` | 97.9 % | 76.0 % |
| all eight | 98.0 % | 77.8 % |

Between two evaluations of the same checkpoint, about 1 motion in 100 changes between pass and fail, because the simulation
on the GPU is not exactly repeatable. The totals change less.

### The robots and their codes

| Code | Robot | Code | Robot |
|---|---|---|---|
| `g1` | Unitree G1 | `a3` | AgiBot A3 |
| `h1_2` | Unitree H1-2 | `x2` | AgiBot X2 Ultra |
| `h2` | Unitree H2 | `t1` | Booster T1 |
| `h2x` | Unitree H2X | `oli` | LimX Oli |
| `elf3` | BXI Elf3 | `luna` | LimX Luna |
| `rp1` | RoboParty RP1 | `pm01` | EngineAI PM01 |
| `e1` | Noetix E1 | `z1` | MagicLab Z1 |
| `n1` | Fourier N1 | | |

These 15 are the training robots. The eight robots the policy never trained on are `t2` (Booster T2), `k1` (Booster
K1), `r1` (Unitree R1), `h1` (Unitree H1), `igris_c` (ROBROS IGRIS-C), `jaka_pi` (JAKA Pi), `dr02_pro` (DEEP
Robotics DR02 Pro) and `lus2` (Lumos LUS2). [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) says where each model
comes from.

## Your own robot

To run the policy on your robot, make its card. `canonmimic.robots.from_file` reads a MuJoCo model, `robot.xml`, or
`robot.zip` with its meshes. It checks the model, works out what each joint is (for example, which is the left hip
pitch) and writes the card:

```bash
uv run python -m canonmimic.robots.from_file robot.xml --name mybot
```

The model needs 14 marked points on the body, which MuJoCo calls sites, and a position-controlled motor on every joint.
`canonmimic.robots.from_file --help` lists what the model must contain. Robots that an AI agent designed with the prompt
of our [project page](https://canonmimic.github.io/build-your-own-robot/) are such files. You can also copy the card
whose robot is closest to yours, for example [`src/canonmimic/robots/k1.py`](../src/canonmimic/robots/k1.py), to
`mybot.py`, change its `name="k1"` to `name="mybot"`, and then replace the model, the joints and the motors. [`src/canonmimic/robots/robot.py`](../src/canonmimic/robots/robot.py) explains every field. `export`, `evaluate`
and `retarget.references` then take the robot by its name. To train on it, name it in the `robots` of a recipe.

### A model as its maker publishes it

A maker's MuJoCo file usually needs a few changes first. We tried it with the Apptronik Apollo of
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), a robot that is not in this repository. After
these changes the released policy passed 94.3 % of `configs/heldout_512.json` on it:

1. Add the 14 marker sites. Of the three links of a hip or a shoulder take the roll link, as our cards do. Where
   the pitch joint comes last, as in Apollo's hips and shoulders, take the last link: the thigh or the upper arm.
2. Let the collision shapes collide: `contype` and `conaffinity` 1. Some files switch contacts off and list pairs in a
   scene file instead.
3. Move a damping that stands on the joints to the `kv` of the servos, if the maker wrote the motor's damping there.
4. Write the file out without `<frame>`, `<include>` and `<replicate>` elements. `from_file` prints the command for it.
5. Rename a site called `imu` that is not on the root body, also in the sensors that use it.
6. Read the warnings of `from_file`. Links that are inside each other in the start pose need an `<exclude>`.

### Motor values

Enter the real motor values: stiffness and damping of the joint controllers, torque limit, rotor inertia and speed. The
policy reads them from the card and does not notice a wrong one. In training it saw the
values of the 15 training robots, whose cards are in `src/canonmimic/robots`, and of their generated variations. We have
not measured how far outside these it still works. Robots differ in how well they
work: of the eight it never trained on, the Unitree H1 is the weakest (see the [table](#two-pass-rules)).

`canonmimic.export --robot mybot` writes the policy for your robot as an ONNX file. Call it every 0.02 s with the joint
positions and velocities, the orientation and angular velocity of the robot's floating base (from its IMU), and the
reference motion from now to 0.22 s ahead. It returns joint position targets for PD controllers whose gains it stores
with the joint names. `canonmimic.export --help` lists every input.

Do not clip these targets to the joint limits. The gains are low, so the policy asks for torque by putting the target
far from the joint, often past the joint's limit, and training allows that. Limit the torque instead, as the training
simulation does. With clipped targets, a policy of ours that otherwise stayed within 0.3 m walked off by 2 to 6 m during
a 15 s dance in simulation.

The policy does not know where it stands in the
room, so on long motions the robot drifts away from the reference. This repository has no
code that talks to robot hardware, and all results here are from simulation.

## The interface in your own code

[`src/canonmimic/interface`](../src/canonmimic/interface) turns any humanoid's joint angles, action scale and pelvis frame
into one form, the same for every robot. It needs only PyTorch, NumPy and MuJoCo, works with any simulator, and can be
copied into another project. [`robot.py`](../src/canonmimic/interface/robot.py) says what it offers.

## One robot with PartyMimic

The trainer, `src/canonmimic/trainer`, is [PartyMimic][partymimic] with training on many bodies added. It still trains
the Unitree G1 or the RoboParty RP1 by itself, in half an hour on an RTX 4090:

```bash
tools/one_robot/download_data.sh             # the G1 and RP1 models, 40 LAFAN1 motions
tools/one_robot/data/build_library.sh g1     # the G1's 10,745 training motions
tools/one_robot/train.sh logs/g1 --robot g1mj --motion_dir data/motions/g1_mix
```

The second command builds the motions from four public datasets and the kneeling motions below. One of the datasets is BONES-SEED's own retargets to the G1, a
23.5 GB download other than the human motions of [Train](#training). It needs the same Hugging Face login.

`assets/motions/kneel_crawl` holds 56 kneeling and crawling motions for the G1 that came with PartyMimic and belong to
this training. With `canonmimic.play`, our released policy passes about 25 of them, and 49 with `--still-wrists`, which
keeps the reference's wrists still.

[PartyMimic's README](https://github.com/Roboparty/PartyMimic/blob/b67af29051bcb5aba6d06148c188823a455fcb27/README.md) describes these programs. Some of
those that prepare or analyze data also need `scikit-learn` and `pyarrow`, which `uv sync` does not install. `g1mj` is its name for the G1, its `partymimic.train` is
`canonmimic.trainer.train` here, and its `scripts` and `tools` are in `tools/one_robot`.

[partymimic]: https://github.com/Roboparty/PartyMimic/tree/b67af29051bcb5aba6d06148c188823a455fcb27
