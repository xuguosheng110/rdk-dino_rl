"""Observer only. Scores and tracks come from pixels, never from the simulator state."""

import json
import math
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from .config import HALF, MOUTH, RADIUS, SIDE
from .onboard_vision import BALL, blob, markers

# Simulated roof patches have four distinct hues.
PATCHES = [
    ((12, 110, 85), (34, 255, 255)),
    ((145, 140, 75), (166, 255, 255)),
    ((85, 140, 85), (98, 255, 255)),
    ((130, 140, 70), (144, 255, 255)),
]


class OverheadReferee:
    def __init__(self, out, corners=None, fps=10, sim=False):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.log = (self.out / "events.jsonl").open("x")
        self.writer = None
        self.fps, self.sim = fps, sim
        self.score = {"red": 0, "blue": 0}
        self.recent = deque(maxlen=40)
        self.h = None
        self.prev = None
        self.scored = False
        self.elapsed = 0
        self.tracks = {}
        self.anchors = {}
        self.alarms = set()
        if corners is not None:
            self.calibrate(corners)

    def calibrate(self, corners):
        src = np.float32(corners)
        if (
            src.shape != (4, 2)
            or not cv2.isContourConvex(src)
            or not np.isfinite(src).all()
            or cv2.contourArea(src, oriented=True) < 500
        ):
            raise ValueError("需要按顺序选四个场角")
        self.h = cv2.getPerspectiveTransform(
            src,
            np.float32([[-HALF, SIDE], [HALF, SIDE], [HALF, -SIDE], [-HALF, -SIDE]]),
        )
        self.prev = None
        self.anchors.clear()

    def point(self, xy):
        return (
            cv2.perspectiveTransform(np.float32([[xy]]), self.h)[0, 0]
            .astype(float)
            .tolist()
        )

    def event(self, kind, **detail):
        row = dict(t=round(self.elapsed, 3), event=kind, **detail)
        if kind != "track":
            self.recent.append(row)
        print(json.dumps(row, ensure_ascii=False), file=self.log, flush=True)

    def alarm(self, key, active):
        if active and key not in self.alarms:
            self.event("alert", reason=key)
            self.alarms.add(key)
        if not active:
            self.alarms.discard(key)

    def judge(self, ball):
        if ball is None:
            self.prev = None
            return
        x, y = ball
        if abs(x) < HALF - 0.12:
            self.scored = False
        if self.prev is not None and not self.scored:
            a, b = self.prev
            for end, team in [(1, "red"), (-1, "blue")]:
                line = HALF + RADIUS
                if end * a < line <= end * x:
                    cross = b + (y - b) * (end * line - a) / (x - a)
                    if abs(cross) <= MOUTH - RADIUS:
                        self.score[team] += 1
                        self.scored = True
                        self.event(
                            "goal",
                            team=team,
                            score=self.score.copy(),
                            ball=ball,
                            previous=self.prev,
                        )
        self.alarm(
            "out",
            abs(y) > SIDE + RADIUS
            or (abs(x) > HALF + RADIUS and abs(y) > MOUTH - RADIUS),
        )
        self.prev = ball

    def process(self, frame, t, behaviors=None, playing=True):
        self.elapsed = t
        height, width = frame.shape[:2]
        if self.writer is None:
            self.writer = cv2.VideoWriter(
                str(self.out / "referee.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"),
                self.fps,
                (width, height),
            )
            if not self.writer.isOpened():
                raise RuntimeError("MP4 writer")
        frame = frame.copy()
        if self.h is not None:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            dot = blob(hsv, BALL)
            ball = self.point(dot[:2]) if dot else None
            if playing:
                self.judge(ball)
            else:
                self.prev = None
            if self.sim:
                self.tracks = {
                    i: self.point(p[:2])
                    for i, band in enumerate(PATCHES)
                    if (p := blob(hsv, band))
                }
            else:
                self.tracks = {}
                for i, q in markers(frame).items():
                    if i >= 4:
                        continue
                    self.tracks[i] = self.point(q.mean(axis=0))
                    lengths = np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1)
                    self.alarm(f"possible_fall:{i}", min(lengths) < 0.48 * max(lengths))
            for i, pos in self.tracks.items():
                anchor, when = self.anchors.get(i, (pos, t))
                if math.dist(anchor, pos) > 0.035:
                    anchor, when = pos, t
                self.anchors[i] = (anchor, when)
                self.alarm(f"stuck:{i}", playing and t - when > 6)
                self.alarm(f"out:{i}", abs(pos[0]) > HALF or abs(pos[1]) > SIDE)
            for i, state in (behaviors or {}).items():
                self.alarm(f"fallen:{i}", state == "fallen")
            self.event(
                "track", ball=ball, robots=self.tracks, behaviors=behaviors or {}
            )
            if dot:
                cv2.circle(
                    frame,
                    tuple(map(int, dot[:2])),
                    int(dot[2] / 2 + 4),
                    (255, 255, 255),
                    1,
                )
        label = f"RED {self.score['red']}  -  {self.score['blue']} BLUE    {int(t) // 60:02}:{int(t) % 60:02}"
        cv2.putText(
            frame, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2
        )
        self.writer.write(frame)
        return frame

    def close(self):
        if self.writer is not None:
            self.writer.release()
        self.log.close()
