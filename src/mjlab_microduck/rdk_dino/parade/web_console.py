"""Same-origin LAN console. Only the local process may enable hardware."""

import asyncio
import logging
import ssl
import time
import wave
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from aiohttp import web

from .config import FORMS
from .llm import responder
from .showcase import Cue, cues
from .voice import command


class Console:
    def __init__(self, plan, speech, fleet=None, sim=None):
        self.plan, self.speech, self.fleet, self.sim = plan, speech, fleet, sim
        self.mode = "simulation" if sim else "chain"
        self.bot = responder()
        self.events = deque(maxlen=16)
        self.blobs = {}
        self.jobs = set()
        self.serial = 0
        self.note = "等待口令"
        self.gen = 0
        self.tts = ThreadPoolExecutor(1, thread_name_prefix="tts")
        self.asr = ThreadPoolExecutor(2, thread_name_prefix="asr")
        self.pending = 0

    def bubbles(self):
        texts = [""] * 4
        for event in self.events:
            if time.monotonic() - event["when"] < 1.8:
                texts[event["robot"]] = event["text"] + " · " + event["gesture"]
        return texts

    def state(self):
        fleet = self.fleet
        return {
            "mode": self.mode,
            "form": self.plan.form,
            "show": self.plan.show,
            "locked": self.plan.locked,
            "enabled": fleet.enabled if fleet else False,
            "events": list(self.events),
            "note": self.note,
            "bubbles": self.bubbles(),
            "alarms": fleet.alarms
            if fleet
            else [self.sim.fault]
            if self.sim and self.sim.fault
            else [],
            "tracked": fleet.cameras.read() is not None if fleet else None,
            "robots": [
                {
                    "ready": p.ready(),
                    "fallen": p.status.get("fallen"),
                    "locked": p.blocked,
                    "age": round(time.monotonic() - p.last, 2) if p.last else None,
                }
                for p in fleet.peers
            ]
            if fleet
            else [],
            "simulation": self.sim.snapshot() if self.sim else None,
        }

    def spawn(self, job):
        task = asyncio.create_task(job)
        self.jobs.add(task)

        def done(t):
            self.jobs.discard(t)
            if not t.cancelled() and t.exception():
                self.note = "播报或动作失败，请检查日志"
                logging.getLogger(__name__).warning(
                    "cue failed: %s", type(t.exception()).__name__
                )

        task.add_done_callback(done)

    def cancel(self):
        self.gen += 1
        for job in self.jobs:
            job.cancel()
        self.events.clear()
        self.blobs.clear()
        if self.fleet:
            self.fleet.generation += 1
            for p in self.fleet.peers:
                p.speaking = 0

    async def issue(self, text):
        key = command(text)
        if key == "stop":
            self.plan.select("stop")
            self.cancel()
            self.note = "急停锁定"
            if self.fleet:
                await self.fleet.stop("emergency")
            return key
        if self.plan.locked:
            if (
                key == "chat"
                and text == "reset_sim"
                and self.sim
                and not self.sim.fault
            ):
                self.plan.locked = False
                self.note = "仿真已解锁，等待出发"
                return "reset_sim"
            return "locked"
        if self.fleet and not self.fleet.enabled and key not in ("chain", "overhead"):
            self.note = "只观察，未本地解锁"
            return "observe"
        if key in ("chain", "overhead"):
            if not self.fleet:
                self.note = "仿真使用公开的虚拟位姿，双感知切换请进入相机控制台"
                return "simulation"
            self.cancel()
            self.plan.select("hold")
            self.mode = key
            self.fleet.cameras.switch(key)
            await self.fleet.freeze()
            self.note = "等待新目标，确认后点出发"
            return key
        if (
            self.fleet
            and self.mode == "chain"
            and key in ("roll_call", "wave", "spin_cheer")
        ):
            self.cancel()
            self.plan.select("hold")
            await self.fleet.freeze()
            self.note = "横排站定和原地转圈需顶视确认，已停步"
            return "need_overhead"
        self.cancel()
        if key != "chat":
            self.plan.select(key)
            if key in FORMS:
                self.plan.cruise = True
        self.note = "已收到 · " + text
        if key not in ("hold",):
            self.spawn(self.sequence(key, text, self.gen))
        return key

    async def sequence(self, key, text, generation):
        entries = cues(key)
        if key == "chat":
            answer = await self.bot.reply(text)
            entries = [Cue(i * 0.38, i, answer, "chat") for i in range(4)]
        elif key in FORMS or key == "cruise":
            entries = [
                Cue(i * 0.38, i, t, "flap")
                for i, t in enumerate(["出发啦！", "跟上啦！", "来啦！", "我也来！"])
            ]
        epoch = self.fleet.generation if self.fleet else None
        clips = []
        for c in entries:
            clips.append(
                await asyncio.get_running_loop().run_in_executor(
                    self.tts, self.speech.wav, c.text, c.robot
                )
            )
        if key in ("wave", "roll_call"):
            while self.plan.start is None:
                if self.plan.locked or (self.fleet and self.fleet.generation != epoch):
                    return
                await asyncio.sleep(0.02)
        start = time.monotonic()
        for c, wav in zip(entries, clips):
            await asyncio.sleep(max(0, start + c.at - time.monotonic()))
            if generation != self.gen or self.plan.locked:
                return
            if self.fleet and (
                not self.fleet.allowed() or self.fleet.generation != epoch
            ):
                return
            self.serial += 1
            if len(self.events) == self.events.maxlen:
                self.blobs.pop(self.events[0]["id"], None)
            self.blobs[self.serial] = wav
            self.events.append(
                {
                    "id": self.serial,
                    "when": time.monotonic(),
                    "robot": c.robot,
                    "text": c.text,
                    "gesture": c.gesture,
                }
            )
            if self.fleet:
                self.spawn(self.fleet.perform(c, wav))

    def app(self):
        @web.middleware
        async def local(req, handler):
            if req.method == "POST" and (
                req.headers.get("Origin", req.scheme + "://" + req.host)
                != req.scheme + "://" + req.host
                or req.headers.get("X-Parade") != "1"
            ):
                raise web.HTTPForbidden()
            return await handler(req)

        app = web.Application(middlewares=[local], client_max_size=800000)

        async def index(req):
            return web.FileResponse(Path(__file__).with_name("console.html"))

        async def state(req):
            return web.json_response(
                self.state(), headers={"Cache-Control": "no-store"}
            )

        async def audio(req):
            blob = self.blobs.get(int(req.match_info["id"]))
            if blob is None:
                raise web.HTTPNotFound()
            return web.Response(
                body=blob,
                content_type="audio/wav",
                headers={"Cache-Control": "no-store"},
            )

        async def submit(req):
            ms = None
            if req.path == "/api/voice":
                raw = await req.read()
                if self.pending >= 2:
                    raise web.HTTPTooManyRequests()
                self.pending += 1
                try:
                    start = time.perf_counter()
                    text = await asyncio.get_running_loop().run_in_executor(
                        self.asr, self.speech.hear, raw
                    )
                    ms = round(1000 * (time.perf_counter() - start), 2)
                except (ValueError, wave.Error, EOFError):
                    raise web.HTTPBadRequest()
                finally:
                    self.pending -= 1
            elif req.path == "/api/stop":
                text = "急停"
            else:
                text = (await req.text()).strip()
            if not text or len(text) > 100:
                raise web.HTTPBadRequest()
            start = time.perf_counter()
            key = await self.issue(text)
            return web.json_response(
                {
                    "text": text,
                    "command": key,
                    "asr_ms": ms,
                    "dispatch_ms": round(1000 * (time.perf_counter() - start), 3),
                }
            )

        async def heartbeat(req):
            if self.fleet:
                self.fleet.heartbeat = time.monotonic()
            return web.Response(status=204)

        app.router.add_get("/", index)
        app.router.add_get("/api/state", state)
        app.router.add_get("/api/audio/{id:[0-9]+}", audio)
        for route in ("command", "voice", "stop"):
            app.router.add_post("/api/" + route, submit)
        app.router.add_post("/api/heartbeat", heartbeat)
        return app

    async def serve(self, args):
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(args.cert, args.key)
        runner = web.AppRunner(self.app(), access_log=None)
        await runner.setup()
        await web.TCPSite(runner, args.host, args.http).start()
        await web.TCPSite(runner, args.host, args.https, ssl_context=ctx).start()
        return runner

    def shutdown(self):
        self.cancel()
        for pool in [self.tts, self.asr]:
            pool.shutdown(wait=False, cancel_futures=True)
