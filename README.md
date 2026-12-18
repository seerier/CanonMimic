<h1><picture><source media="(prefers-color-scheme: dark)" srcset="assets/media/wordmark_dark.svg"><img src="assets/media/wordmark_light.svg" alt="CanonMimic" width="440"></picture></h1>

[![Play the one-minute film](assets/media/film.jpg)](https://canonmimic.github.io/static/videos/launch/canonmimic_demo_v6_web.mp4)

**CanonMimic is a cross-embodiment motion tracker for humanoid robots. It works on robots it was never trained on.**
This repository has the code and the trained checkpoint, so you can run it, train it, or apply it to your own robot model without retraining.

[Project page](https://canonmimic.github.io) · [Paper](https://arxiv.org/abs/2612.17317) ·
[Checkpoint](https://github.com/seerier/CanonMimic/releases) · [Interactive demo](https://canonmimic.github.io/build-your-own-robot/)

*The film shows an earlier version of our policy, trained for 40,000 updates. The released one is newer.*

In simulation, the released policy (trained for 20,000 updates) passes 97.4 % of 9,049 test motions on eight robots it was never
trained on ([results for each robot](docs/results.md)).

## Requirements

CanonMimic runs on Linux and uses [uv](https://docs.astral.sh/uv/) to install its dependencies. We recommend training
with two GPUs (one for training, one for online retargeting). We tested with the following:

| | GPU | RAM |
|---|---|---|
| Run the policy | None | - |
| Evaluate | One NVIDIA GPU | - |
| Train | One GPU with 32 GB of memory, and one GPU with 8 GB of memory (or 20 CPU cores instead) | 100 GB in total |

The online retargeting converts human motions into robot motions during training. The human motions must be on your disk. You do not have to use
the full dataset.
Training also needs [git-lfs](https://git-lfs.com).

## Installation

CanonMimic uses [uv](https://docs.astral.sh/uv/) for installation:

```bash
git clone https://github.com/seerier/CanonMimic.git && cd CanonMimic
uv sync
```

## Quick start

You can download the policy and make a Unitree G1 move in simulation:

```bash
# Download the policy
url=https://github.com/seerier/CanonMimic/releases/download/v1.0
curl -fL --create-dirs -o checkpoints/canonmimic.pt $url/canonmimic.pt

# Export it for the G1
uv run python -m canonmimic.export checkpoints/canonmimic.pt --robot g1 --out results/g1.onnx

# Run it in simulation and save a video in results/videos
uv run python -m canonmimic.play results/g1.onnx --references assets/motions/everyday/g1 --clips wave \
    --video results/videos
```

To see a robot the policy was never trained on, replace every `g1` in the two commands above with `t2` (Booster T2), `k1` (Booster K1) or `jaka_pi` (JAKA Pi).

## Your own robot

With a MuJoCo model of your robot, you can use the same policy on it:

```bash
# Read the model and write a small file that describes the robot
uv run python -m canonmimic.robots.from_file robot.xml --name mybot

# Export the policy for this robot
uv run python -m canonmimic.export checkpoints/canonmimic.pt --robot mybot --out results/mybot.onnx
```

[The guide for your own robot](docs/your_robot.md) shows how to prepare the model and watch the robot move in simulation. Code for
running the policy on a real robot is not included.

You can also build a robot in your browser and watch our policy move it, without installing anything:
[interactive demo](https://canonmimic.github.io/build-your-own-robot/).

## Training

Our training dataset is [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed). To use it, log in to Hugging Face and accept
its terms on [this page](https://huggingface.co/datasets/bones-studio/seed). You can then download it and start training:

```bash
uvx --from huggingface_hub hf auth login
tools/bones_seed.sh
uv run python -m canonmimic.launch runs/first
```

By default, training runs for 3,000 updates, and `--iterations` sets any other number. We tested on two NVIDIA A40, one for training and one for
retargeting:

| Updates | Training time | Motions passed on the eight unseen robots |
|---|---|---|
| 3,000 (default) | about 45 minutes | 96.1 % |
| 20,000 (`--iterations 20000`, as the released policy) | about 5 hours | 97.4 % |

The first time, the training command (the last one above) spends about one hour preparing before it starts to train.

To continue a training, run `canonmimic.launch` again with the same folder (here `runs/first`). It starts from the last checkpoint
and does not prepare again.

You can set the number of training updates with `--iterations <N>`.

## Evaluation

With our checkpoint, you can test the policy on three robots it was never trained on. The test uses 512 motions from the dataset.
The first command downloads the dataset file (45 GB) and takes only these 512 motions out of it (1 GB). Skip it if you already have
the full dataset:

```bash
tools/bones_seed.sh --clips configs/heldout_512.json
uv run python -m canonmimic.evaluate checkpoints/canonmimic.pt --robots t2 k1 r1 \
    --clips configs/heldout_512.json --out results/quick
```

This prints each robot's pass rate on the 512 motions ([what counts as a pass](docs/results.md#what-counts-as-a-pass)). It needs an
NVIDIA GPU and takes about 20 minutes on an A40.

## Using a coding agent

Ask it to read [docs/details.md](docs/details.md) first. It has every requirement, how long each step takes and what normal output
looks like.

## Citation and license

```bibtex
@misc{zhao2026canonmimiccanonicalinterfacezeroshot,
      title={CanonMimic: A Canonical Interface for Zero-Shot Motion Tracking on Unseen Humanoids},
      author={Gaoxiang Zhao and Geng Chen and Lingjie Liu},
      year={2026},
      eprint={2612.17317},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2612.17317},
}
```

- **Code:** MIT ([LICENSE](LICENSE)). The trainer is built on
  [PartyMimic](https://github.com/Roboparty/PartyMimic/tree/b67af29051bcb5aba6d06148c188823a455fcb27).
- **Checkpoint:** [CC BY-NC 4.0](LICENSES/CC-BY-NC-4.0.txt), for non-commercial use with attribution.
- **Robot models and motions:** their sources' terms ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

The checkpoint was trained on BONES-SEED. This repository does not contain the dataset: you download it from Bones Studio under its
terms. Training data includes [Motion Data by Bones Studio](https://bones.studio/). Use of the underlying dataset is subject to the
[BONES Motion Capture Dataset License Agreement](https://bones.studio/info/seed-license).
