# Results

Every number here is from simulation. The policy is the released one, `canonmimic.pt`, trained for 20,000 updates on 15 robots. It was
never trained on the eight robots below, or on the 9,049 test motions. We used these eight robots to choose between versions of
the method.

## How many motions each robot passes

| Robot | SuperMimic's rule | The rule in SONIC's code (stricter) |
|---|---|---|
| Booster T2 | 99.4 % | 85.9 % |
| Booster K1 | 99.3 % | 92.0 % |
| Unitree R1 | 99.2 % | 89.1 % |
| Unitree H1 | 88.2 % | 31.3 % |
| ROBROS IGRIS-C | 97.9 % | 80.8 % |
| JAKA Pi | 98.6 % | 89.6 % |
| DEEP Robotics DR02 Pro | 99.2 % | 77.9 % |
| Lumos LUS2 | 97.2 % | 75.8 % |
| **All eight** | **97.4 %** | **77.8 %** |

The README gives the first column. The Unitree H1 is the weakest: it keeps the poses but moves away from its place.

## What counts as a pass

We compare the robot with the motion it should follow, from start to end. The motion fails as soon as one difference goes over its
limit:

| Difference | SuperMimic's rule | The rule in SONIC's code (stricter) |
|---|---|---|
| Height of the pelvis | 0.25 m | 0.25 m |
| Orientation of the pelvis | tilt only, 0.8 (no unit, see below) | full rotation, 1 rad |
| Height of the ankles and wrists | not checked | 0.25 m |
| Position of each ankle relative to the pelvis | not checked | 0.2 m |

The first is the rule of the [SuperMimic](https://arxiv.org/abs/2610.28480) paper. The second is what the evaluation code of
[SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl) checks (commit `b042411`). Neither rule checks how far the robot drifts
from its path.

The tilt is the difference between the vertical parts of the gravity direction as the two pelvises see it: 0 is the same tilt, and 1
is upright against lying down.

Our robots and simulator are not SONIC's, so please do not compare the second column with the numbers in its paper.
