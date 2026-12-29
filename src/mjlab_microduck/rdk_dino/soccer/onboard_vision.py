"""Raw webpadd detections and upright mediad images, scoped to one player."""

import asyncio
import math
import time

import aiohttp
import cv2
import numpy as np

from .config import RADIUS, Target, View

DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
BALL = ((35, 100, 65), (84, 255, 255))
RED = ((0, 125, 75), (9, 255, 255))
BLUE = ((102, 120, 60), (133, 255, 255))


def markers(frame):
    corners, ids, _ = cv2.aruco.ArucoDetector(DICT).detectMarkers(frame)
    if ids is None:
        return {}
    return {int(k): p.reshape(4, 2) for k, p in zip(ids.flat, corners)}


def blob(hsv, band, minimum=8):
    mask = cv2.inRange(hsv, *band)
    if band == RED:
        mask |= cv2.inRange(hsv, (171, 125, 75), (179, 255, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < minimum:
        return None
    x, y, w, h = cv2.boundingRect(c)
    return x + w / 2, y + h / 2, w


def target(x, w, width, size=2 * RADIUS):
    focal = 0.5 * width / math.tan(math.radians(45))
    return Target(math.atan2(width * 0.5 - x, focal), size * focal / max(1, w))


def detection(msg, objects=True, rotation=0):
    if msg.get("type") != "frame":
        return None
    width, height = msg["width"], msg["height"]
    if objects:
        balls = [o for o in msg["objects"] if o["class"] == 32 and o["score"] >= 0.35]
        if not balls:
            return None
        x, y, r, b = max(balls, key=lambda o: o["score"])["bounds"]
        w, h = r - x, b - y
    elif msg.get("bounds"):
        x, y, w, h = msg["bounds"]
    else:
        return None
    if not (0 <= x < x + w <= width + 1 and 0 <= y < y + h <= height + 1):
        return None
    cx, cy = x + w / 2, y + h / 2
    if rotation == 90:
        return target(height - cy, h, height)
    if rotation == 270:
        return target(cy, h, height)
    return target(width - cx if rotation == 180 else cx, w, width)


def analyze(image, team):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    width = image.shape[1]
    dot = blob(hsv, BALL, 25)
    ball = target(dot[0], dot[2], width) if dot else None
    goals = {}
    for name, band in [("red", RED), ("blue", BLUE)]:
        box = blob(hsv, band, 150)
        if box and box[2] > 0.035 * width:
            goals[name] = target(box[0], box[2], width, 0.25)
    near = math.inf
    for i, quad in markers(image).items():
        x = float(quad[:, 0].mean())
        size = float(np.linalg.norm(quad[0] - quad[1]))
        if i in (10, 11):
            goals["red" if i == 10 else "blue"] = target(x, size, width, 0.16)
        elif i < 4:
            near = min(near, target(x, size, width, 0.055).distance)
    return View(
        ball, goals.get("red" if team == "blue" else "blue"), goals.get(team), near
    )


class Camera:
    def __init__(self, team, gate, hz=6, rotation=0):
        if not 1 <= hz <= 8:
            raise ValueError("frame rate")
        self.team, self.gate, self.hz, self.rotation = team, gate, hz, rotation
        self.image = View()
        self.updated = -math.inf
        self.sources = {}
        self.frames = self.busy = 0

    def view(self, now):
        v = self.image if now - self.updated < 0.55 else View()

        def fresh(source):
            stamp, value = self.sources.get(source, (-math.inf, None))
            return value if now - stamp < 0.4 else None

        return View(
            fresh("objects") or v.ball or fresh("colors"), v.goal, v.own, v.near
        )

    async def frames_loop(self, http, url, offset=0):
        await asyncio.sleep(offset)
        backoff = 0
        while True:
            start = time.monotonic()
            try:
                async with (
                    self.gate,
                    http.get(
                        url,
                        allow_redirects=False,
                        timeout=aiohttp.ClientTimeout(total=0.75),
                    ) as res,
                ):
                    if res.status == 503:
                        self.busy += 1
                    if res.status != 200:
                        raise ValueError("frame unavailable")
                    raw = await res.read()

                def decode(raw=raw):
                    return analyze(
                        cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR),
                        self.team,
                    )

                self.image = await asyncio.to_thread(decode)
                self.updated = start
                self.frames += 1
                backoff = 0
            except (ValueError, cv2.error, TimeoutError, aiohttp.ClientError):
                backoff = min(2, max(0.4, backoff * 2))
            await asyncio.sleep(
                max(0, start + max(backoff, 1 / self.hz) - time.monotonic())
            )

    async def stream(self, http, url, source):
        objects = source == "objects"
        endpoint = "/objects?model=yolo26n&confidence=0.35" if objects else "/colors"
        while True:
            try:
                async with http.ws_connect(url + endpoint, heartbeat=3) as ws:
                    if not objects:
                        rgb = [70, 240, 40]
                        lab = cv2.cvtColor(np.uint8([[rgb]]), cv2.COLOR_RGB2Lab)[
                            0, 0
                        ].tolist()
                        await ws.send_json(
                            {
                                "type": "configure",
                                "generation": 1,
                                "reference": {"rgb": rgb, "lab": lab},
                                "threshold": 0.32,
                            }
                        )
                    last = -1
                    async for message in ws:
                        obj = message.json()
                        stamp = obj.get("captured_at_unix_us", 0)
                        if obj.get("type") == "frame" and stamp > last:
                            self.sources[source] = (
                                time.monotonic(),
                                detection(
                                    obj, objects, 0 if objects else self.rotation
                                ),
                            )
                            last = stamp
            except (TimeoutError, aiohttp.ClientError, ValueError, KeyError, TypeError):
                pass
            await asyncio.sleep(1)
