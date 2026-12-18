# Everyday motions

Short human motions (walking, waving, a few playful walks) retargeted to four robots, for trying a policy with
`canonmimic.play`. They are examples, not a benchmark: the scores we report come from the held-out motions of
BONES-SEED (see the main README).

```bash
uv run python -m canonmimic.export checkpoints/canonmimic.pt --robot g1 --out results/g1.onnx
uv run python -m canonmimic.play results/g1.onnx --references assets/motions/everyday/g1 --clips wave
```

For the other robots, write `t2`, `k1` or `jaka_pi` in place of `g1`.

`g1/`, `t2/`, `k1/` and `jaka_pi/` hold the same motions for the Unitree G1, the Booster T2, the Booster K1 and the
JAKA Pi. Each `<motion>.npz` is one motion at 50 frames per second: `fps`, `body_pos_w` and `body_quat_w` (the pelvis's
position and orientation, w x y z, one body), `joint_pos` (the robot's joints in the order of its model). A motion
starts while the person is already moving, and `canonmimic.play` starts the robot in its first frame.

| motion | what it shows | 100STYLE recording | from s | to s |
|---|---|---|---|---|
| `walk` | ordinary walking along a curve (Neutral) | `Neutral/Neutral_FW.bvh` | 46.45 | 54.45 |
| `walk_turn` | ordinary walking with a half turn (Neutral) | `Neutral/Neutral_FW.bvh` | 31.45 | 39.45 |
| `side_step` | side steps (Neutral, sideways walk) | `Neutral/Neutral_SW.bvh` | 35.90 | 43.90 |
| `wave` | walking along a curve, waving at somebody (Waving) | `Waving/Waving_FW.bvh` | 16.12 | 24.12 |
| `wave_standing` | standing and waving at somebody (Waving, idle) | `Waving/Waving_ID.bvh` | 9.85 | 17.85 |
| `old` | hunchbacked, very slow walk (Old) | `Old/Old_FW.bvh` | 218.55 | 226.55 |
| `robot` | stiff walk, arms bending at the elbows (Robot) | `Robot/Robot_FW.bvh` | 30.87 | 38.87 |
| `zombie` | walking with the arms in front (Zombie) | `Zombie/Zombie_FW.bvh` | 10.38 | 18.38 |
| `wiggle_hips` | walking with swaying hips, hands in front (WiggleHips) | `WiggleHips/WiggleHips_FW.bvh` | 13.98 | 21.98 |
| `penguin` | waddling with the feet close together (Penguin) | `Penguin/Penguin_FW.bvh` | 20.17 | 28.17 |

## Source and licence

The motions come from the 100STYLE dataset, The 100STYLE Dataset - Ian Mason
(https://www.ianxmason.com/100style/, archived at https://zenodo.org/records/8127870), released under the Creative
Commons Attribution 4.0 International licence (https://creativecommons.org/licenses/by/4.0/). The files in this folder
are derived from it and are shared under the same licence.

If you use them, please cite the paper that introduced the dataset:

> Ian Mason, Sebastian Starke and Taku Komura. Real-Time Style Modelling of Human Locomotion via Feature-Wise
> Transformations and Local Motion Phases. Proceedings of the ACM on Computer Graphics and Interactive Techniques 5(1),
> 2022. https://doi.org/10.1145/3522618

## What we changed

- Cut: one 8 s window of one 100STYLE recording per motion (table above: recording and start time).
- Re-expressed: the recording's joint positions unchanged; its joint rotations turned into the joint frames of the
  skeleton our retargeter reads (BONES-SEED's SOMA skeleton), by the rotation between the two skeletons' standing poses;
  a toe tip added under each toe joint at that skeleton's offset.
- Retargeted: with this repository's retargeter and its default settings (`configs/default.json`), resampled from 60 to
  50 frames per second, placed on the floor by its floor rule.
- Nothing else: no smoothing, no hand edits, no mirroring.

## Known limits

- The 100STYLE performers walk in loops, so most motions follow a curved path. At some steps the feet slide a
  little on the floor.
- JAKA Pi: the feet stand about 2 cm above the floor. The retargeter places a foot made of a mesh by the mesh's
  bounding box, which on this robot's feet reaches about 2 cm below the sole.
