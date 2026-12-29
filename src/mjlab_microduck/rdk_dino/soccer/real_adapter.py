"""webpadd transport. Only explicit, local arming can clear an interlock."""

import asyncio
import math
import time
from dataclasses import replace
from ipaddress import ip_address, ip_network

import aiohttp

from .config import Command
from .onboard_vision import Camera
from .planner import Planner, clamp
from .team import Roles

NETWORK = ip_network("192.168.10.0/24")


def validate(ip):
    addr = ip_address(ip)
    if addr not in NETWORK or addr in (
        NETWORK.network_address,
        NETWORK.broadcast_address,
    ):
        raise ValueError("仅限比赛网段")
    return str(addr)


async def check(http, ip):
    ip = validate(ip)
    row = {"ip": ip, "health": False, "studio": False}
    for port, path in [(8081, "health"), (8090, "api/info")]:
        try:
            async with http.get(
                f"http://{ip}:{port}/{path}",
                allow_redirects=False,
                timeout=aiohttp.ClientTimeout(total=0.55),
            ) as res:
                if res.status not in (200, 503):
                    continue
                data = await res.json()
                if not isinstance(data, dict):
                    continue
                if (
                    port == 8081
                    and isinstance(data.get("ready"), bool)
                    and isinstance(data.get("version"), str)
                ):
                    row.update(
                        health=True,
                        ready=res.status == 200 and data["ready"],
                        version=data["version"][:32],
                    )
                if port == 8090 and all(
                    k in data for k in ("joints", "device_versions", "registers")
                ):
                    row.update(
                        studio=True,
                        demo=data.get("demo", True),
                        joints=len(data["joints"]),
                    )
        except (aiohttp.ClientError, TimeoutError, ValueError, TypeError):
            pass
    return row


async def discover(addresses=None):
    gate = asyncio.Semaphore(4)
    async with aiohttp.ClientSession() as http:

        async def probe(ip):
            async with gate:
                return await check(http, ip)

        rows = await asyncio.gather(
            *(probe(str(ip)) for ip in (addresses or NETWORK.hosts()))
        )
    return [r for r in rows if addresses or r["health"] or r["studio"]]


def heartbeat(seq, c, team_sound=False):
    return {
        "type": "input",
        "active": True,
        "seq": seq,
        "left_y": clamp(c.x / 0.16, 1),
        "left_x": clamp(-c.y / 0.16, 0.55),
        "right_x": clamp(-c.yaw / 0.7, 1),
        "right_y": 0,
        "left_trigger": 0.7 if team_sound else 0,
        "right_trigger": 0,
        "buttons": [],
    }


def action(name):
    return {"type": "action", "name": name}


class Player:
    def __init__(self, i, team, gate, emit, timeout=14, hz=6, kick=False, rotation=0):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("invalid timeout")
        self.i, self.team, self.emit, self.timeout = i, team, emit, timeout
        self.cam = Camera(team, gate, hz, rotation)
        self.planner = Planner(kick)
        self.lock = "disarmed"
        self.fall = self.upright = None
        self.status = {}
        self.seen = -math.inf
        self.ws = None
        self.speed = False
        self.seq = 0
        self.command = Command("idle")
        self.pending_stop = False
        self.armed_at = -math.inf

    def alert(self, reason):
        self.emit("alert", robot=self.i, reason=reason)

    def halt(self, reason):
        if self.lock == "estop" and reason != "estop":
            self.alert(reason)
            return
        if self.lock != reason:
            self.alert(reason)
        self.lock = reason
        self.pending_stop = True
        self.command = Command(reason)

    def safe(self, now):
        s = self.status
        return (
            self.ws is not None
            and self.speed
            and now - self.seen < 0.45
            and s.get("robotd_connected")
            and s.get("motion_enabled")
            and s.get("motion_homed")
            and s.get("fallen") is False
            and not s.get("sitting")
            and not s.get("limp")
            and not s.get("health_degraded")
            and s.get("healthy") is not False
            and self.fall is None
            and not self.pending_stop
            and now - self.cam.updated < 0.55
        )

    def arm(self, now):
        if not self.safe(now):
            raise ValueError("状态、机载帧或速度确认未就绪")
        self.lock = None
        self.armed_at = now
        self.emit("armed", robot=self.i, team=self.team)

    def observe(self, status, now):
        self.seen, self.status = now, status
        if status.get("fallen") or status.get("tracking_phase") == "fallen":
            if self.fall is None:
                self.fall = now
                self.alert("fallen")
            self.upright = None
            self.command = Command("fallen")
        elif self.fall is not None and status.get("fallen") is False:
            if self.upright is None:
                self.upright = now
            if self.upright - self.fall >= self.timeout and not self.lock:
                self.halt("fall_timeout")
            if now - self.upright >= 0.8:
                self.fall = None
                self.emit("upright", robot=self.i)
        if (
            self.fall is not None
            and (self.upright if self.upright is not None else now) - self.fall
            >= self.timeout
            and not self.lock
        ):
            self.halt("fall_timeout")

    def decide(self, view, role, now):
        if self.lock:
            return Command(self.lock)
        if now - self.seen >= 0.45:
            self.halt("telemetry_timeout")
        if self.lock:
            return Command(self.lock)
        if self.fall is not None:
            return Command("fallen")
        if not self.safe(now):
            self.halt("interlock")
            return Command("interlock")
        if now - self.armed_at < 1.3:
            return Command("team_cue")
        if self.status.get("active_skill"):
            return Command("skill")
        return self.planner.step(view, role, now)

    async def send(self, c, now):
        if self.ws is None:
            return
        if self.lock or self.fall is not None:
            c = Command(self.lock or "fallen")
        if not self.lock and self.fall is None and not self.safe(time.monotonic()):
            self.halt("interlock")
            c = Command("interlock")
        self.command = c
        self.seq += 1
        elapsed = now - self.armed_at
        cue = c.state == "team_cue" and (
            0.15 < elapsed < 0.42 or self.team == "blue" and 0.7 < elapsed < 0.97
        )
        await self.ws.send_json(heartbeat(self.seq, c, cue))
        if self.pending_stop:
            await self.ws.send_json(action("stop"))
            self.pending_stop = False
        elif c.action and not self.lock and self.fall is None:
            await self.ws.send_json(action(c.action))

    async def connect(self, http, url):
        while True:
            try:
                async with http.ws_connect(url + "/control", heartbeat=2) as ws:
                    self.ws = ws
                    await self.send(Command("idle"), time.monotonic())
                    await ws.send_json(
                        {"type": "set_speed", "linear_speed": 0.16, "turn_speed": 0.7}
                    )
                    async for msg in ws:
                        obj = msg.json()
                        if obj["type"] == "status":
                            first_fall = self.fall is None
                            self.observe(obj["status"], time.monotonic())
                            if first_fall and self.fall is not None:
                                await self.send(Command("fallen"), time.monotonic())
                        if obj["type"] == "controls":
                            c = obj["controls"]
                            self.speed = (
                                c["mode"] == "drive"
                                and 0 < c["linear_speed"] <= 0.16
                                and 0 < c["turn_speed"] <= 0.7
                                and not c.get("human_busy")
                            )
                        if obj["type"] == "action_result":
                            self.emit(
                                "action_result",
                                robot=self.i,
                                name=obj["name"],
                                accepted=obj["accepted"],
                            )
                        if obj["type"] == "error" or (
                            obj["type"] == "action_result" and not obj["accepted"]
                        ):
                            if not self.lock:
                                self.halt("rejected")
                            else:
                                self.alert("rejected")
            except (
                TimeoutError,
                ValueError,
                KeyError,
                TypeError,
                aiohttp.ClientError,
                OSError,
            ):
                pass
            finally:
                self.ws = None
                self.seen = -math.inf
                if self.lock and self.lock != "disarmed":
                    self.pending_stop = True
                self.speed = False
                if not self.lock:
                    self.halt("disconnect")
            await asyncio.sleep(0.7)


class Fleet:
    def __init__(self, urls, teams, emit, **options):
        self.urls = urls
        self.teams = teams
        self.roles = Roles()
        gate = asyncio.Semaphore(2)
        self.players = {i: Player(i, teams[i], gate, emit, **options) for i in range(4)}
        self.estop = True
        self.emit = emit

    def arm(self):
        now = time.monotonic()
        if not all(p.safe(now) for p in self.players.values()):
            raise ValueError("四机未就绪")
        for p in self.players.values():
            p.arm(now)
        self.estop = False

    async def stop(self):
        self.estop = True
        for p in self.players.values():
            p.halt("estop")
        await asyncio.gather(
            *(
                self.transmit(p, Command("estop"), time.monotonic())
                for p in self.players.values()
            )
        )

    async def transmit(self, p, c, now):
        try:
            await asyncio.wait_for(p.send(c, now), timeout=0.04)
        except (TimeoutError, ConnectionError, aiohttp.ClientError, RuntimeError):
            p.halt("send_failure")

    async def run(self):
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=3)
        ) as http:
            tasks = []
            for i, p in self.players.items():
                ws, frame = self.urls[i]
                for loop in (
                    p.connect(http, ws),
                    p.cam.frames_loop(http, frame, i / (4 * p.cam.hz)),
                    p.cam.stream(http, ws, "objects"),
                    p.cam.stream(http, ws, "colors"),
                ):
                    tasks.append(asyncio.create_task(loop))
            try:
                deadline = time.monotonic()
                last = None
                while True:
                    now = time.monotonic()
                    views = {}
                    for i, p in self.players.items():
                        v = p.cam.view(now)
                        tof = p.status.get("tof_distance_mm") or 9999
                        views[i] = replace(
                            v,
                            near=min(
                                v.near,
                                tof / 1000
                                if not v.ball or tof / 1000 < v.ball.distance - 0.09
                                else math.inf,
                            ),
                            fallen=p.fall is not None or bool(p.lock),
                        )
                    roles = self.roles.assign(self.teams, views)
                    cmds = {
                        i: p.decide(views[i], roles[i], now)
                        for i, p in self.players.items()
                    }
                    await asyncio.gather(
                        *(
                            self.transmit(p, cmds[i], now)
                            for i, p in self.players.items()
                        )
                    )
                    states = {i: c.state for i, c in cmds.items()}
                    if last != (roles, states):
                        self.emit("behavior", roles=roles, states=states)
                        last = (roles, states)
                    deadline = max(deadline + 0.05, time.monotonic())
                    await asyncio.sleep(deadline - time.monotonic())
            finally:
                await self.stop()
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
