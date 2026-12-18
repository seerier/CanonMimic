"""The canonical interface: what the policy reads and writes, the same for every robot.

  robot        Interface: one robot between its maker's conventions and the canonical ones
  joints       29 joint slots in the order of the Unitree G1; which joint of a robot plays a slot, its sign and its zero
  pelvis       the pelvis frame: axes and origin (the midpoint of the two hips) that do not depend on the maker's file
  description  the 27 numbers per joint that tell the policy about a body; the radians one unit of action moves a joint
  rotations    the rotation functions they and the trainer use

Nothing here imports another folder of this package."""

from .joints import SLOTS, JointMap
from .robot import Interface

__all__ = ["SLOTS", "Interface", "JointMap"]
