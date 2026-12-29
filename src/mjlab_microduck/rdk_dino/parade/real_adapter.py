"""webpadd adapters. No automatic reconnect, arming or firmware stand-up calls."""

import asyncio
import logging
import time

import numpy as np

from .config import ZERO
from .formation import drive, slots
from .vision import follow


class Peer:
    def __init__(self, base):
        self.base = base
        self.ws = None
        self.seq = 0
        self.status = {}
        self.last = 0.0
        self.down = None
        self.buffer = 0.0
        self.blocked = False
        self.speaking = 0.0

    def update(self, status, now):
        self.status = status
        self.last = now
        if status.get("fallen") is True:
            if self.down is None:
                self.down = now
            self.buffer = now + 1.0
        elif status.get("fallen") is False and now >= self.buffer:
            self.down = None
        if self.down is not None and now - self.down >= 8 and not self.blocked:
            self.blocked = True
            logging.getLogger(__name__).error("fallen timeout %s", self.base)

    def ready(self):
        s = self.status
        return (
            not self.blocked
            and self.down is None
            and time.monotonic() - self.last < 0.65
            and s.get("fallen") is False
            and s.get("limp") is False
            and s.get("robotd_connected") is True
            and s.get("motion_enabled") is True
            and s.get("healthy") is not False
        )

    async def axes(self, v=ZERO, speak=False):
        self.seq += 1
        x, y, h = np.clip(np.array(v) / [0.18, 0.18, 0.75], -1, 1).tolist()
        flap = speak and self.status.get("wing_flap_enabled") is True
        await self.ws.send_json(
            {
                "type": "input",
                "seq": self.seq,
                "left_x": -y,
                "left_y": x,
                "right_x": -h,
                "right_y": 0.0,
                "left_trigger": 0.0,
                "right_trigger": 0.0,
                "buttons": [],
                "active": True,
                "mouth_auto": speak,
                "mouth_held": speak,
                "wing_flap": "fast" if flap else "off",
            }
        )

    async def stop(self):
        if self.ws is not None and not self.ws.closed:
            async with asyncio.timeout(0.2):
                await self.axes()
                await self.ws.send_json({"type": "action", "name": "stop"})


class Fleet:
    def __init__(self, session, bases, cameras, plan):
        if len(bases) != 4 or len(set(bases)) != 4:
            raise ValueError("four distinct robots required")
        self.session = session
        self.peers = [Peer(base) for base in bases]
        self.cameras = cameras
        self.plan = plan
        self.enabled = False
        self.alarms = []
        self.tasks = []
        self.lost = True
        self.elapsed = None
        self.heartbeat = 0.0
        self.generation = 0

    async def connect(self):
        for p in self.peers:
            p.ws = await self.session.ws_connect(p.base + "/control")
            self.tasks.append(asyncio.create_task(self.receive(p)))

    async def receive(self, p):
        try:
            async for msg in p.ws:
                event = msg.json()
                if event["type"] == "status":
                    old = p.down
                    p.update(event["status"], time.monotonic())
                    if self.enabled and p.down is not None and old is None:
                        await self.freeze()
                    if self.enabled and p.down is None and not p.ready():
                        await self.stop("telemetry unsafe")
                elif event["type"] == "error" and self.enabled:
                    await self.stop("webpadd rejected command")
        finally:
            if self.enabled:
                await self.stop("control disconnected")

    async def arm_local(self):
        if (
            self.plan.locked
            or not all(p.ready() for p in self.peers)
            or self.cameras.read() is None
        ):
            raise RuntimeError("缺少稳定遥测或视觉目标，拒绝解锁")
        self.enabled = True
        self.heartbeat = time.monotonic()
        for p in self.peers:
            for request in (
                {"type": "set_speed", "linear_speed": 0.18, "turn_speed": 0.75},
                {
                    "type": "set_obstacle",
                    "enabled": True,
                    "threshold_mm": 300,
                    "clear_delay_ms": 500,
                },
                {"type": "action", "name": "drive_mode"},
            ):
                if not self.enabled or not p.ready():
                    return
                await p.ws.send_json(request)
            await p.axes()

    async def freeze(self):
        self.generation += 1
        self.lost = True
        self.plan.select("hold")
        for p in self.peers:
            p.speaking = 0
        if self.enabled:
            await asyncio.gather(*(p.axes() for p in self.peers if not p.ws.closed))

    async def stop(self, reason):
        active = self.enabled
        self.enabled = False
        self.generation += 1
        self.plan.select("stop")
        self.alarms.append(reason)
        if active:
            results = await asyncio.gather(
                *(p.stop() for p in self.peers), return_exceptions=True
            )
            for i, r in enumerate(results):
                if isinstance(r, BaseException):
                    self.alarms.append(f"#{i + 1} stop failed")

    def allowed(self):
        return (
            self.enabled
            and not self.plan.locked
            and time.monotonic() - self.heartbeat <= 1.5
            and self.cameras.read() is not None
            and all(p.ready() for p in self.peers)
        )

    async def tick(self):
        if not self.enabled:
            return
        now = time.monotonic()
        if now - self.heartbeat > 1.5 or any(now - p.last > 0.65 for p in self.peers):
            await self.stop("heartbeat timeout")
            return
        for i, p in enumerate(self.peers):
            alarm = f"#{i + 1} fallen timeout"
            if p.blocked and alarm not in self.alarms:
                self.alarms.append(alarm)
        if not self.allowed():
            await self.freeze()
            return
        self.lost = False
        plan = self.plan
        data = self.cameras.read()
        if data is None:
            await self.freeze()
            return
        if self.cameras.mode == "chain":
            # No proof of side-by-side placement from rear tags alone.
            t = plan.tick(now, False)
            cmd = np.array(
                [
                    follow(i, s, plan.form, t if plan.show == "snake" else None)
                    for i, s in enumerate(data)
                ]
            )
            if plan.show in ("roll_call", "wave", "spin_cheer"):
                cmd[:] = 0
                plan.start = t = None
        else:
            robots, leader = data[:4], data[4]
            if (
                min(
                    np.linalg.norm(r[:2] - q[:2])
                    for i, r in enumerate(data)
                    for q in data[i + 1 :]
                )
                < 0.28
            ):
                await self.stop("insufficient clearance")
                return
            targets = slots(plan.form, leader)
            error = np.linalg.norm(targets[:, :2] - robots[:, :2], axis=1).max()
            t = plan.tick(now, error < 0.10)
            if plan.show == "snake":
                targets = slots("line", leader, t)
            cmd = drive(robots, targets)
            if plan.show == "spin_cheer" and t is not None and t < 9:
                cmd[:] = [0, 0, 0.7]
        self.elapsed = t
        if (
            plan.sitting
            or plan.show in ("sit", "stand")
            or (not plan.cruise and plan.show in ("", "flap"))
            or (plan.show == "spin_cheer" and t is not None and t >= 9)
            or (t is not None and plan.show in ("roll_call", "wave"))
        ):
            cmd[:] = 0
        for p, v in zip(self.peers, cmd):
            if not self.allowed():
                break
            if p.status.get("sitting") or p.status.get("active_skill"):
                v = ZERO
            await p.axes(v, now < p.speaking)

    async def perform(self, cue, wav):
        if not self.allowed():
            return
        generation = self.generation
        p = self.peers[cue.robot]

        def safe():
            return self.allowed() and generation == self.generation

        p.speaking = time.monotonic() + max(
            0.5, (len(wav) - 44) / 2 / int.from_bytes(wav[24:28], "little")
        )
        await p.axes(ZERO, True)

        async def voice():
            if safe():
                async with self.session.post(
                    p.base + "/voice-message",
                    data=wav,
                    headers={"Content-Type": "audio/wav"},
                ) as r:
                    r.raise_for_status()
                    await r.read()

        async def gesture():
            if not safe() or p.status.get("active_skill"):
                return
            if (
                cue.gesture in ("kick_left", "kick_right")
                and p.status.get("sitting") is False
            ):
                await p.ws.send_json({"type": "action", "name": cue.gesture})
            if cue.gesture in ("crouch", "sit", "stand"):
                want = cue.gesture != "stand"
                if p.status.get("sitting") is (not want):
                    await p.ws.send_json({"type": "action", "name": "sit_toggle"})
                    if cue.gesture == "crouch":
                        await asyncio.sleep(1.8)
                        if (
                            safe()
                            and p.status.get("sitting") is True
                            and not p.status.get("active_skill")
                        ):
                            await p.ws.send_json(
                                {"type": "action", "name": "sit_toggle"}
                            )

        await asyncio.gather(voice(), gesture())

    async def close(self):
        await self.stop("shutdown")
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        for p in self.peers:
            if p.ws:
                await p.ws.close()
