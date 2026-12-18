"""CanonMimic: one tracking policy for many humanoid robots.

  launch, export, play, evaluate   the programs to run
  interface                        what the policy reads and writes, the same for every robot
  body_generator                   new bodies made from the training robots
  robots                           robot cards and models from their makers; a robot of your own from a file
  retarget                         human motions to all bodies, before and during the training
  trainer                          PartyMimic's trainer (``python -m canonmimic.trainer.train``)
  components                       what the trainer loads to train on many bodies at once"""
