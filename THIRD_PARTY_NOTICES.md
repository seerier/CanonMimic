# Third-party notices

Our training code, `src/canonmimic/trainer/` and `tools/one_robot/`, is built on
[PartyMimic](https://github.com/Roboparty/PartyMimic) at commit b67af29 (MIT License, notice in `LICENSE`).
`src/canonmimic/interface/rotations.py` and parts of `src/canonmimic/components/` also come from it. PartyMimic is derived from
[BlinkMimic](https://github.com/fuyichen0725/blinkmimic) (Fuyi Chen, MIT License, notice in
`LICENSE`). Portions of it come from
[supermimic_vibed](https://github.com/zita-ch/supermimic_vibed) (Chong Zhang) and
[InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack) (Huy-Quang-Dao), used under their MIT Licenses,
reproduced below.

## InstantTrack

```
MIT License

Copyright (c) 2026 Huy-Quang-Dao

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## supermimic_vibed

```
MIT License

Copyright (c) 2026 ETH Zurich, Chong Zhang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Dependencies and data

The Python dependencies are installed by `uv sync` from their own distributions under their own licenses and are not
redistributed here. Most are under MIT, BSD or Apache-2.0. Some are not: torchrunx (GPL-3.0, installed by mjlab and not used
by this code), paramiko (LGPL-2.1) and NVIDIA's CUDA libraries (proprietary). Check them before you pass on an image with
everything installed.
The Unitree G1 description (BSD-3-Clause) is downloaded by `tools/one_robot/download_data.sh`.

One folder of robot files comes with PartyMimic at b67af29 and is unchanged here. `assets/hhtools_robots` holds the
robot presets that `tools/one_robot/data/rp1_retarget.sh` gives to
[human-humanoid-tools](https://github.com/Roboparty/human-humanoid-tools) (Apache-2.0):

- `g1/g1_custom_collision_29dof.urdf`: the Unitree G1 URDF in `assets/unitree_g1/` of
  [GMR](https://github.com/YanjieZe/GMR) (commit `decb12a`), with one `<mujoco><compiler meshdir="." .../></mujoco>`
  element added. That folder carries Unitree's BSD-3-Clause license, not GMR's MIT License. Its text is under
  [Unitree G1 URDF](#unitree-g1-urdf) below.
- `rp1/rp1.urdf`: `urdf/rp1.urdf` of RoboParty's
  [rp1_description](https://github.com/Roboparty/rp1_description) (commit `19081d6`, which has no license file), with
  the mesh paths changed from `../meshes/` to `meshes/` and the same element added. RoboParty, the robot's maker,
  also ships this file in PartyMimic under the MIT License.
- `g1/robot.yaml`, `rp1/robot.yaml`: written from these URDFs by `hhtools robot scaffold` of human-humanoid-tools.
- `rp1/r2r_calibration_g1.yaml`: a calibration for retargeting from the G1 to the RP1 that sets every joint to 0.

`tools/one_robot/download_data.sh` also downloads PartyMimic's MuJoCo model of the RP1 with capsule collision shapes,
`rp1_28dof.xml`. PartyMimic names it as UFO's `rp1_28dof_mjlab` and gives no link, so it is not redistributed here.

This repository holds two sets of motion clips. The ten in `assets/motions/everyday` are retargeted from
[The 100STYLE Dataset - Ian Mason](https://www.ianxmason.com/100style/) and shared under its license,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (the folder's README says what was changed). The 56 kneeling and
crawling clips in `assets/motions/kneel_crawl` (G1, and their retargets for the 28-joint RP1 of `tools/one_robot`) come
with PartyMimic at b67af29 and are released under its MIT License (the PartyMimic notice in `LICENSE`). All other motion
data are downloaded from their sources by `tools/one_robot/download_data.sh` and `tools/one_robot/data/build_library.sh`
and are not redistributed:

- LAFAN1 (Ubisoft La Forge), as the G1 retarget of
  [lvhaidong/LAFAN1_Retargeting_Dataset](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset):
  CC BY-NC-ND 4.0.
- BONES-SEED ([bones-studio/seed](https://huggingface.co/datasets/bones-studio/seed), gated):
  [BONES-SEED license](https://bones.studio/info/seed-license).
- KungfuAthlete ([LuluCao/KungfuAthleteBot](https://huggingface.co/datasets/LuluCao/KungfuAthleteBot),
  [NPCLEI/KungFuAthleteBot](https://github.com/NPCLEI/KungFuAthleteBot)): Apache-2.0 (dataset), MIT (code repository).
- XtremeMotion, the curated motion subset linked from the README of
  [Perkins729/OmniXtreme](https://github.com/Perkins729/OmniXtreme): Apache-2.0, the license of that repository (the
  file carries no separate terms).
- MotionDecode ([CMRobot/MotionDecode](https://huggingface.co/datasets/CMRobot/MotionDecode), test sets only):
  non-commercial access terms.

The checkpoint on the Releases page, `canonmimic.pt`, was trained on BONES-SEED. We release
it under CC BY-NC 4.0 (`LICENSES/CC-BY-NC-4.0.txt`), not under this repository's MIT License. The ONNX files that `export`
writes from it are under the same license. If you pass any of these files on, keep the lines about Bones Studio at the
end of the README with them. Bones Studio's license also forbids using models trained on its data where a failure is dangerous
(weapons systems, critical infrastructure, medical equipment), or to make a dataset or a generative model that competes with
BONES-SEED. Please keep to this when you use the checkpoint. Other files derived from
these datasets (rendered videos, built motion libraries, checkpoints you train) are not covered by the MIT License either and
follow the licenses of the data they come from.

## Unitree G1 URDF

`assets/hhtools_robots/g1/g1_custom_collision_29dof.urdf`, from `assets/unitree_g1/LICENSE` of GMR at
`decb12a`:

```
BSD 3-Clause License

Copyright (c) 2016-2022 HangZhou YuShu TECHNOLOGY CO.,LTD. ("Unitree Robotics")
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## canonmimic

The body vector in `components/family.py` is adapted from [MorphMimic](https://github.com/lzyang2000/morphmimic) (Apache-2.0,
Copyright 2026 The MorphMimic Authors). The goal encoder and `build_mlp` in `components/actor.py` are adapted from
[SuperMimic](https://github.com/HybridRobotics/supermimic) (Apache-2.0, Copyright 2026 The SuperMimic Authors). The rest of
`src/canonmimic/` is ours, apart from the PartyMimic parts named at the top.

The Apache License 2.0 is in [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt). This package installs
[RoboKit](https://github.com/openrobokit/robokit) (commit `736f112`, MIT), MuJoCo and NVIDIA Warp (Apache-2.0) from their own
sources; nothing of them is copied here.

`tests/test_sonic_rule.py` writes out formulas of [SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl) (commit `b042411`,
source code Apache-2.0, Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES) and of
[Isaac Lab](https://github.com/isaac-sim/IsaacLab) (BSD-3-Clause, text below), to check the second pass rule of
`canonmimic.evaluate` against them. The limits of that rule, and the list of words that chose the motions, are SONIC's.

```
Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).

All rights reserved.

SPDX-License-Identifier: BSD-3-Clause

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice,
   this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

`assets/media/film.jpg` is a frame of our own film. The robots in it are their makers' designs (see the table below).

The human motions are the BVH files of BONES-SEED (above). This repository holds the names of the clips it uses, not
the clips.

Robot models are downloaded by `python -m canonmimic.robots.download` from the repositories below, at fixed commits, and
are not redistributed here. The cards in `src/canonmimic/robots/` and the first body of each file in
`src/canonmimic/body_generator/bodies/` state values read from the makers' files, such as motor gains, torque limits and joint
ranges; each card names its source. The other bodies and `ranges.json` are our own numbers, computed from 15 of these robots.

| Robot | Repository | License at that commit |
|---|---|---|
| G1 (Unitree) | comes with [mjlab](https://github.com/mujocolab/mjlab) (Apache-2.0); Unitree's own copy is in [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco) | BSD-3-Clause (Unitree's copy) |
| H1 (Unitree) | [one_policy_to_run_them_all](https://github.com/nico-bohlinger/one_policy_to_run_them_all) | MIT |
| H1-2, H2, H2X, R1 (Unitree) | [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab) | Apache-2.0 |
| A3 (AgiBot) | [sonic_for_a3](https://github.com/AgibotTech/sonic_for_a3) | Apache-2.0 |
| X2 (AgiBot) | [agibot_x2_urdf](https://github.com/AgibotTech/agibot_x2_urdf) | Mulan PSL v2 |
| T1, K1 (Booster) | [booster_assets](https://github.com/BoosterRobotics/booster_assets) | BSD-3-Clause |
| T2 (Booster) | [morphmimic](https://github.com/lzyang2000/morphmimic) | Apache-2.0 according to that repository; Booster gave it no license file |
| Oli (LimX) | [humanoid-description](https://github.com/limxdynamics/humanoid-description) | Apache-2.0 |
| Luna (LimX) | [luna-description](https://github.com/limxdynamics/luna-description) | Apache-2.0 |
| Z1 (MagicLab) | [magicbot-z1_description](https://github.com/MagiclabRobotics/magicbot-z1_description) | BSD-3-Clause |
| E1 (Noetix) | [noetix_e1_lab](https://github.com/Noetix-Robotics/noetix_e1_lab) | BSD-3-Clause |
| PM01 (EngineAI) | [engineai_amp](https://github.com/engineai-robotics/engineai_amp) | BSD-3-Clause |
| PM01, meshes | [engineai_robotics_description](https://github.com/engineai-robotics/engineai_robotics_description) | no license file |
| N1 (Fourier) | [GMR](https://github.com/YanjieZe/GMR), `assets/fourier_n1` | LGPL-3.0 |
| IGRIS-C (ROBROS) | [robros_lab_public](https://github.com/robrosinc/robros_lab_public) | Apache-2.0 |
| DR02 Pro (DEEP Robotics) | [deep-robotics-mimic](https://github.com/DeepRoboticsLab/deep-robotics-mimic) | BSD-3-Clause |
| ELF3 (BXI) | [bxi_controller_ros2](https://github.com/bxirobotics/bxi_controller_ros2) | no license file |
| RP1 (RoboParty) | [rp1_description](https://github.com/Roboparty/rp1_description) | no license file |
| JAKA Pi (JAKA) | [JAKA_RL_Lab](https://github.com/JAKARobotics/JAKA_RL_Lab) | no license file |
| LUS2 (Lumos) | [lumos_assets](https://github.com/LumosRobot/lumos_assets) | no license file |

Without a license file the maker has not said what you may do with the model: ask before you pass it on.
