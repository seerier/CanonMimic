"""What PartyMimic's trainer loads to train on many bodies at once (``--components canonmimic.components RECIPE``).

  recipe       reads a recipe file and builds the parts below from it
  family       the bodies of one robot, the catalog of all bodies
  union        one simulator model for all bodies of a robot
  sim          the simulators, side by side
  randomize    parameters drawn per simulated world
  fk           forward kinematics of a batch of many bodies
  library      the motion library, refilled during the training
  mdp          observation, reward and termination
  context      the body's numbers for world model and critic
  actor        the policy network"""

from canonmimic.components.recipe import build, build_catalog, canonical_spec, load_recipe

__all__ = ["build", "build_catalog", "canonical_spec", "load_recipe"]
