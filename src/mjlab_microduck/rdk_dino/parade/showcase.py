"""Effects follow a monotonic clock. Formation changes cancel pending cues."""

from dataclasses import dataclass

from .config import FORMS, SHOWS


@dataclass(frozen=True)
class Cue:
    at: float
    robot: int
    text: str
    gesture: str


def cues(name):
    if name == "snake":
        return []
    step = 0.45 if name == "wave" else 0.38

    def effect(i):
        if name == "roll_call":
            return (
                "一二三四"[i] + "号到！",
                "kick_left" if i % 2 == 0 else "kick_right",
            )
        if name == "wave":
            return ("哇哦！", "crouch")
        if name == "spin_cheer":
            return ("转呀转！", "flap")
        return ("好呀！", "flap" if name == "flap" else name)

    return [Cue(round(i * step, 3), i, *effect(i)) for i in range(4)]


class Plan:
    def __init__(self):
        self.form = "line"
        self.show = ""
        self.start = None
        self.cruise = True
        self.sitting = False
        self.locked = False

    def select(self, key):
        if key == "stop":
            self.locked = True
            self.show = ""
            self.cruise = False
            self.start = None
        if self.locked:
            return
        self.show = ""
        self.start = None
        if key in FORMS:
            self.form = key
        elif key in ("cruise", "hold"):
            self.cruise = key == "cruise"
        elif key in SHOWS or key in ("sit", "stand", "flap"):
            self.show = key
            if key in ("wave", "roll_call"):
                self.form = "abreast"
                self.cruise = False
            if key == "snake":
                self.form = "line"
                self.cruise = True
            if key in ("spin_cheer", "sit", "stand"):
                self.cruise = False
            if key in ("sit", "stand"):
                self.sitting = key == "sit"

    def tick(self, now, settled):
        if (
            self.show
            and self.start is None
            and (self.show not in ("roll_call", "wave") or settled)
        ):
            self.start = now
        return None if self.start is None else now - self.start
