# Use the policy on your own robot

You need a MuJoCo model of your robot (`robot.xml`). This page takes it from that file to a video of the robot moving in simulation.
Step 4, where you see the robot move, needs an NVIDIA GPU and a 45 GB download of the dataset.

## 1. Prepare the model

A model from a robot maker usually needs a few changes:

- **Mark 14 points on the body.** The policy has to know where the pelvis, torso, hips, knees, feet, shoulders, elbows and hands
  are. Add a MuJoCo `site` at each: `lm_pelvis`, `lm_torso`, then `lm_left_hip`, `lm_right_hip` and so on for `knee`, `foot`,
  `shoulder`, `elbow` and `hand`.
- **Give every joint a position motor** (`position` in MuJoCo) with its stiffness, damping and torque limit. Use the values of
  the real motors. If the file has torque motors (`motor`), replace them: the maker's training or control code usually has
  the values.
- **Let the body touch the ground.** Set `contype` and `conaffinity` to 1 on the collision shapes.

`uv run python -m canonmimic.robots.from_file --help` has the full list.

## 2. Describe the robot

```bash
uv run python -m canonmimic.robots.from_file robot.xml --name mybot
```

Choose a name that no robot in `src/canonmimic/robots` already has.

This checks the model and writes `mybot.py`, a small file that describes your robot. It also prints which joint it took for which.
Look through that table: if a joint is in the wrong place, the policy will fail.

## 3. Export the policy

```bash
uv run python -m canonmimic.export checkpoints/canonmimic.pt --robot mybot --out results/mybot.onnx
```

## 4. Watch it move

Every robot needs motions retargeted to its own body. This step needs an NVIDIA GPU and human motions from BONES-SEED (see
[Training](../README.md#training) for its terms). The first command unpacks 512 of them, the second retargets them to your robot, and
the third plays one and saves a video. The second takes about six minutes on a GPU with 11 GB of memory:

```bash
tools/bones_seed.sh --clips configs/heldout_512.json
uv run python -m canonmimic.retarget.references --robots mybot --clips configs/heldout_512.json
uv run python -m canonmimic.play results/mybot.onnx --references data/references/mybot-* \
    --clips walk_arc_cw_start_002__A096 --video results/videos
```

If you change the robot's file and repeat these steps, `data/references` has two folders for your robot. Give `--references` the
newer one.

## If the robot falls

Check the motor values and the joint table first. The policy reads both from the description and cannot tell when one is wrong. A
robot that is very different from the [robots we trained on](details.md#the-robots-and-their-codes) may also be too far from what
the policy knows.

We tried these steps with the Apptronik Apollo, a robot that is not in this repository. It passed 94.3 % of the 512 motions.
