"""Distances in metres, angles in radians (+left). No field pose in the player API."""

from dataclasses import dataclass
from math import inf

HALF = 1.1
SIDE = 0.72
MOUTH = 0.45
RADIUS = 0.046
TEAMS = ("red", "blue")


@dataclass(frozen=True)
class Target:
    angle: float
    distance: float


@dataclass(frozen=True)
class View:
    ball: Target | None = None
    goal: Target | None = None
    own: Target | None = None
    near: float = inf
    fallen: bool = False


@dataclass(frozen=True)
class Command:
    state: str
    x: float = 0
    y: float = 0
    yaw: float = 0
    action: str | None = None
