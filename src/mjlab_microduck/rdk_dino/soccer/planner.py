"""Ego-centric state machine shared by physical and virtual players."""

from .config import Command, View


def clamp(x, limit):
    return max(-limit, min(limit, x))


class Planner:
    def __init__(self, kick=False):
        self.kick = kick
        self.last_kick = -10
        self.anchor = None
        self.until = -1
        self.scan = 1

    def step(self, v: View, role: str, t: float):
        b, g = v.ball, v.goal
        if v.fallen:
            return Command("fallen")
        if v.near < 0.22:
            return Command("avoid", -0.04, yaw=-0.42)
        if t < self.until:
            return Command("escape", -0.06, yaw=0.5)
        if not b:
            self.anchor = None
            return Command(
                "search", yaw=self.scan * (0.6 if role == "striker" else 0.32)
            )
        self.scan = 1 if b.angle >= 0 else -1
        yaw = clamp(2 * b.angle, 0.7)
        if role == "support":
            self.anchor = None
            return Command(
                "support",
                0.085
                if b.distance > 0.85 and abs(b.angle) < 0.32
                else (-0.05 if b.distance < 0.42 else 0),
                yaw=yaw,
            )
        if (
            self.anchor is None
            or abs(self.anchor[0] - b.distance) > 0.045
            or abs(self.anchor[1] - b.angle) > 0.2
        ):
            self.anchor = (b.distance, b.angle, t)
        elif t - self.anchor[2] > 4:
            self.until = t + 0.65
            self.anchor = None
            return Command("escape", -0.06, yaw=0.5)
        if abs(b.angle) > 0.34:
            return Command("face", yaw=yaw)
        if b.distance > 0.36:
            return Command("approach", 0.16, yaw=yaw)
        # With own goal ahead or target missing, orbit without a forward impulse.
        unsafe = v.own and abs(v.own.angle - b.angle) < 0.45
        error = g.angle - b.angle if g else 0.5
        if not g or unsafe or abs(error) > 0.24 or g.distance <= b.distance:
            side = -1 if error >= 0 else 1
            return Command(
                "orbit",
                -0.045 if b.distance < 0.18 else 0,
                side * 0.085,
                clamp(yaw - side * 0.32, 0.65),
            )
        if abs(b.angle) > 0.14:
            return Command("align", y=clamp(0.4 * b.angle, 0.08), yaw=yaw)
        if (
            self.kick
            and b.distance < 0.17
            and g.distance < 0.65
            and t - self.last_kick > 3
        ):
            self.last_kick = t
            return Command("kick", action="kick_left" if b.angle >= 0 else "kick_right")
        return Command("push", 0.15, yaw=clamp(2.2 * b.angle + 0.35 * g.angle, 0.45))
