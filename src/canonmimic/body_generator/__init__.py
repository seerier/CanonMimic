"""The body generator: new bodies from a robot, with other limbs, masses, joint axes, ranges, motors, feet and hands.

  draw         draws new bodies from a set of robots (a command)
  ranges       measures the robots and fits the ranges that draw uses
  build        a robot's model with the numbers of one body put in
  bodies       the numbers of the 285 bodies the policy was trained on, 19 for each of the 15 training robots
  ranges.json  the ranges these were drawn from"""
