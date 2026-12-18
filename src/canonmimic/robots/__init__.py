"""The robots: one card per robot (see ``robot.py`` for what a card holds and how it is built)."""

from __future__ import annotations

import importlib
from pathlib import Path

from canonmimic.robots.robot import Robot

ROBOTS: tuple[str, ...] = ("g1", "elf3", "h2x", "oli", "luna", "h1_2", "rp1", "a3", "pm01", "e1", "h2", "t1", "z1",
                           "x2", "n1")
"""The 15 training robots, in the order the recipe lists them."""

UNSEEN: tuple[str, ...] = ("t2", "k1", "r1", "h1", "igris_c", "jaka_pi", "dr02_pro", "lus2")
"""Robots that no recipe trains on; they have no generated bodies and only serve evaluation."""


def cards() -> tuple[str, ...]:
    """Every robot with a card: the training robots, the evaluation robots, and any card added to this folder."""
    files = sorted(p.stem for p in Path(__file__).parent.glob("*.py") if p.stem.isidentifier())
    return (*ROBOTS, *UNSEEN, *(f for f in files if f not in (*ROBOTS, *UNSEEN, "__init__", "robot", "download", "from_file")))


def get(name: str) -> Robot:
    if name not in cards():
        raise ValueError(f"no robot card {name!r}; the robots are: {', '.join(cards())}")
    robot = importlib.import_module(f"canonmimic.robots.{name}").ROBOT
    if robot.name != name:
        raise ValueError(f"{name}.py: the card's name is {robot.name!r}; it must be the file's name")
    return robot
