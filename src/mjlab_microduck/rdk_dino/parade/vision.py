"""Only camera observations enter the real controller. Missing data fail closed."""

import asyncio
import math
import time

import aiohttp
import cv2
import numpy as np

from .config import LEAD, SPACING
from .markers import BOOK


def markers(image):
    corners, ids, _ = cv2.aruco.ArucoDetector(BOOK).detectMarkers(image)
    if ids is None or len(set(ids.flat)) != len(ids):
        return {}
    return {int(i): p.reshape(4, 2) for i, p in zip(ids.flat, corners)}


def calibration(corners, width, height):
    src = np.array(corners, np.float32)
    if src.shape != (4, 2) or not cv2.isContourConvex(src) or min(width, height) <= 0:
        raise ValueError("需要按顺序给出场地左上、右上、右下、左下四角与实际宽高")
    return cv2.getPerspectiveTransform(
        src, np.float32([[0, height], [width, height], [width, 0], [0, 0]])
    )


def overhead(image, H):
    found = markers(image)
    poses = []
    for i in (0, 1, 2, 3, 20):
        if i not in found:
            return None
        p = cv2.perspectiveTransform(found[i][None], H)[0]
        x, y = p.mean(0)
        dx, dy = p[:2].mean(0) - p[2:].mean(0)
        if not np.isfinite(p).all() or not 0.045 < math.hypot(dx, dy) < 0.18:
            return None
        poses.append((x, y, math.atan2(dy, dx)))
    return np.array(poses)


def person(frame):
    if frame.get("type") != "frame":
        return None
    w, h = frame["width"], frame["height"]
    candidates = [
        o["bounds"] for o in frame["objects"] if o["class"] == 0 and o["score"] >= 0.65
    ]
    if len(candidates) != 1:
        return None
    a, b, c, d = candidates[0]
    if not (0 <= a < c <= w and 0 <= b < d <= h):
        return None
    return 0.58 * h * LEAD / (d - b), (w - a - c) / w


def tag(image, i, fx):
    p = markers(image).get(20 + i)
    if p is None:
        return None
    size = np.linalg.norm(p[1] - p[2])
    w = image.shape[1]
    if size < 14 or p[:, 0].min() < 0.04 * w or p[:, 0].max() > 0.96 * w:
        return None
    return float(0.1 * fx / size), float((w / 2 - p[:, 0].mean()) / fx)


def follow(i, sight, form, snake=None):
    """Rear tags cannot be seen at 90 degrees. Keep a forward stagger."""
    distance, bearing = sight
    if (
        not math.isfinite(distance + bearing)
        or not 0.30 < distance < 3
        or abs(bearing) > 0.85
    ):
        return (0.0, 0.0, 0.0)
    offset = {
        "line": [0] * 4,
        "abreast": [0, 0.18, 0.18, 0.18],
        "vee": [0, -0.14, 0.18, -0.09],
        "square": [0, 0.16, -0.16, 0.16],
        "circle": [0, 0.1, 0.1, 0.1],
    }[form][i]
    if snake is not None and i:
        offset += 0.07 * math.sin(snake * 1.15 - i * 1.25)
    err = bearing - offset / SPACING
    gap = LEAD if not i else SPACING
    return (
        float(np.clip(0.7 * (distance - gap), 0, 0.14)),
        float(np.clip(0.3 * err, -0.07, 0.07)) if i else 0.0,
        float(np.clip(err, -0.45, 0.45)),
    )


class Cameras:
    def __init__(
        self,
        addresses,
        fx,
        use_badge=False,
        camera=None,
        H=None,
        frame_port=8080,
        object_port=8081,
    ):
        if not math.isfinite(fx) or fx <= 0:
            raise ValueError("fx must be positive")
        self.frame_port = frame_port
        self.object_port = object_port
        self.addresses = addresses
        self.fx = fx
        self.use_badge = use_badge
        self.camera = camera
        self.H = H
        self.mode = "chain"
        self.seen = [None] * 4
        self.global_pose = None

    def switch(self, mode):
        self.mode = mode
        self.seen = [None] * 4
        self.global_pose = None

    def read(self):
        now = time.monotonic()
        if self.mode == "overhead":
            if self.global_pose and now - self.global_pose[0] < 0.4:
                return self.global_pose[1]
        elif all(s and now - s[0] < 0.4 and s[1] is not None for s in self.seen):
            return [s[1] for s in self.seen]
        return None

    async def frames(self, session, i):
        delay = 1 / 6
        await asyncio.sleep(i / 24)
        while True:
            if self.mode != "chain":
                await asyncio.sleep(0.1)
                continue
            start = time.monotonic()
            try:
                async with session.get(
                    f"http://{self.addresses[i]}:{self.frame_port}/frame",
                    timeout=aiohttp.ClientTimeout(total=0.35),
                ) as r:
                    r.raise_for_status()
                    raw = await r.read()

                def decode(raw=raw):
                    return tag(
                        cv2.imdecode(
                            np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE
                        ),
                        i,
                        self.fx,
                    )

                self.seen[i] = (start, await asyncio.to_thread(decode))
                delay = 1 / 6
            except (aiohttp.ClientError, TimeoutError, cv2.error, ValueError):
                self.seen[i] = None
                delay = min(delay * 2, 2.0)
            await asyncio.sleep(max(0, delay - time.monotonic() + start))

    async def objects(self, session):
        while True:
            if self.mode == "chain":
                try:
                    async with session.ws_connect(
                        f"http://{self.addresses[0]}:{self.object_port}/objects?model=yolo26n"
                    ) as ws:
                        async for msg in ws:
                            if self.mode != "chain":
                                break
                            frame = msg.json()
                            age = (
                                time.time() - frame.get("captured_at_unix_us", 0) / 1e6
                            )
                            self.seen[0] = (
                                (time.monotonic() - age, person(frame))
                                if -0.1 <= age < 0.4
                                else None
                            )
                except (
                    aiohttp.ClientError,
                    TimeoutError,
                    ValueError,
                    KeyError,
                    TypeError,
                ):
                    pass
                self.seen[0] = None
            await asyncio.sleep(0.5)

    async def top(self):
        cap = await asyncio.to_thread(cv2.VideoCapture, self.camera)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        try:
            while True:
                start = time.monotonic()
                ok, img = await asyncio.to_thread(cap.read)
                if self.mode == "overhead" and ok:
                    self.global_pose = (
                        start,
                        await asyncio.to_thread(overhead, img, self.H),
                    )
                else:
                    self.global_pose = None
                await asyncio.sleep(0.01 if ok else 0.25)
        finally:
            cap.release()

    def jobs(self, session):
        jobs = [self.frames(session, i) for i in range(0 if self.use_badge else 1, 4)]
        if not self.use_badge:
            jobs.append(self.objects(session))
        if self.camera is not None:
            jobs.append(self.top())
        return jobs
