"""Operator console. LAN buttons cannot arm hardware. SIGUSR1 is local only."""

import asyncio
import json
import signal
import time
from datetime import datetime

import cv2
from aiohttp import web

from .real_adapter import Fleet, discover, validate
from .referee import OverheadReferee
from .team import group

PAGE = """<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>RDK-Dino · 球场</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;max-width:1320px;padding:3vw;background:#101920;color:#f0f6fa;font:16px system-ui}
header,.bar{display:flex;gap:10px;align-items:center;flex-wrap:wrap}header{justify-content:space-between}
main{display:grid;grid-template-columns:1.8fr 1fr;gap:20px}section{background:#1a2934;padding:18px;border-radius:14px}
b{letter-spacing:2px}h1{font-size:clamp(30px,4vw,58px);text-align:center;margin:12px}
button,a{font:inherit;border:0;padding:10px 13px;color:white;background:#314958;border-radius:7px;cursor:pointer;text-decoration:none}
button:hover,a:hover{background:#376473}button.stop{background:#cf313a;font-weight:bold;padding:14px 26px}
img{width:100%;min-height:140px;cursor:crosshair}pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:310px;overflow:auto;font:14px/1.6 monospace}
p,small{color:#a2c1d3}#hint{color:#ffe18e}#red{color:#ff767a}#blue{color:#73b7ff}
@media(max-width:820px){main{display:block}section{margin-top:12px}}
</style>
<header><b>RDK-DINO　/　2 V 2</b><span id=mode>连接中</span><button class=stop onclick="post('stop')">■ 全员急停</button></header>
<h1><span id=red>红 0</span>　<span id=clock>00:00</span>　<span id=blue>0 蓝</span></h1>
<main><section><img id=topview alt="等待置顶相机"><p id=hint></p>
<div class=bar><button onclick="calibrate()">四角标定</button><a href=/events.jsonl>行为日志</a><a href=/referee.mp4>下载录像</a></div>
<p>从红门侧左上角起，按左上、右上、右下、左下点选四角。真机仅可在服务器本地解锁，急停后须人工复核。</p>
</section><section><div class=bar><button onclick="post('scan')">发现设备</button><button onclick="post('random')">随机组队</button><button onclick="post('half')">按半场</button></div>
<pre id=devices></pre><div id=players></div>
<p>手动换队时选择两台红队机器人，其余自动归蓝队。</p><div class=bar id=boxes></div><button onclick="post('manual',{red:Array.from(document.querySelectorAll('input:checked'),x=>Number(x.value))})">应用换队</button>
<h3>裁判事件</h3><pre id=events></pre></section></main>
<script>
const el=id=>document.getElementById(id);
let points=null;
for(let i=0;i<4;i++)el('boxes').insertAdjacentHTML('beforeend','<label><input type=checkbox value='+i+'> '+i+'</label>');
async function post(cmd,obj={}){
 el('hint').textContent=cmd==='scan'?'扫描中，约 70 秒':'处理中';
 try{const r=await fetch('/'+cmd,{method:'POST',headers:{'X-Dino':'console','Content-Type':'application/json'},body:JSON.stringify(obj)});
 el('hint').textContent=await r.text()}catch(e){el('hint').textContent='命令失败，请立即检查本机和物理急停'}}
function calibrate(){points=[];el('hint').textContent='请点选左上角'}
el('topview').onclick=e=>{if(!points)return;const v=e.target;
 points.push([e.offsetX*v.naturalWidth/v.clientWidth,e.offsetY*v.naturalHeight/v.clientHeight]);
 el('hint').textContent='已选择 '+points.length+' 个角';
 if(points.length===4){post('calibrate',{points});points=null}}
async function tick(){
 try{const d=await (await fetch('/state',{cache:'no-store'})).json();
 el('mode').textContent=d.mode;el('red').textContent='红 '+d.score.red;el('blue').textContent=d.score.blue+' 蓝';
 el('clock').textContent=[Math.floor(d.t/60),Math.floor(d.t%60)].map(n=>('0'+n).slice(-2)).join(':');
 el('events').textContent=d.events.reverse().map(e=>JSON.stringify(e)).join('\\n');
 el('devices').textContent=d.devices.map(r=>r.ip+'  '+(r.ready?'在线':'未就绪')+' / Studio '+r.studio).join('\\n');
 el('players').textContent=d.players;
 if(d.frame&&el('topview').complete)el('topview').src='/top.jpg?t='+Date.now();
 }catch(e){el('mode').textContent='裁判台失联，检查物理急停'}finally{setTimeout(tick,150)}}
tick()
</script></html>"""


class Console:
    def __init__(self, args):
        self.args = args
        self.teams = group(manual=True)
        self.devices = []
        self.scanning = False
        self.tasks = []
        self.fleet = None
        self.started = None
        self.frame = None
        self.last = -1
        self.folder = args.out / datetime.now().strftime("%Y%m%d_%H%M%S")
        self.ref = OverheadReferee(self.folder)
        self.video = None
        self.sim_path = None
        self.sim_events = []
        self.sim_time = 0

    async def startup(self, app):
        a = self.args
        if a.sim:
            self.tasks.append(asyncio.create_task(self.spectate()))
        elif a.camera is not None:
            self.tasks.append(asyncio.create_task(self.capture()))
        if a.robots:
            if not a.camera or len(set(a.robots)) != 4:
                raise ValueError("四台设备和顶视相机必填")
            self.devices = await discover(a.robots)
            if not all(
                d.get("ready") and d["studio"] and not d.get("demo")
                for d in self.devices
            ):
                raise ValueError("四台设备未通过检查")
            urls = [
                (f"ws://{validate(ip)}:8081", f"http://{ip}:8080/frame")
                for ip in a.robots
            ]
            self.fleet = Fleet(
                urls,
                self.teams,
                self.ref.event,
                timeout=a.timeout,
                hz=a.hz,
                kick=a.kick,
                rotation=a.rotation,
            )
            self.tasks.append(asyncio.create_task(self.fleet.run()))
            self.tasks.append(asyncio.create_task(self.watchdog()))
            asyncio.get_running_loop().add_signal_handler(signal.SIGUSR1, self.start)

    def start(self):
        try:
            if (
                self.tasks[0].done()
                or self.ref.h is None
                or time.monotonic() - self.last > 0.6
                or self.ref.log.closed
                or self.tasks[1].done()
                or self.tasks[-1].done()
            ):
                raise ValueError("缺少标定或服务异常")
            if not self.fleet.estop:
                raise ValueError("比赛进行中")
            self.fleet.arm()
            self.started = time.monotonic()
            self.ref.event("start", teams=self.teams)
        except ValueError as e:
            self.ref.event("alert", reason=str(e))

    async def watchdog(self):
        while True:
            await asyncio.sleep(0.1)
            if not self.fleet.estop and (
                time.monotonic() - self.last > 0.8 or self.tasks[1].done()
            ):
                await self.fleet.stop()
                self.started = None
                self.ref.event("alert", reason="camera_or_control_lost")

    async def shutdown(self, app):
        if self.fleet:
            await self.fleet.stop()
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        self.ref.close()
        if self.video is not None:
            self.video.release()

    async def capture(self):
        source = self.args.camera
        if source.isdigit():
            source = int(source)
        cap = await asyncio.to_thread(cv2.VideoCapture, source)
        pending = None
        try:
            while True:
                start = time.monotonic()
                # VideoCapture.release must never race the native decoder thread.
                pending = asyncio.create_task(asyncio.to_thread(cap.read))
                ok, frame = await asyncio.shield(pending)
                if not ok:
                    self.ref.alarm("camera_offline", True)
                    await asyncio.sleep(0.5)
                    continue
                self.last = time.monotonic()
                self.ref.alarm("camera_offline", False)
                states = (
                    {i: p.command.state for i, p in self.fleet.players.items()}
                    if self.fleet
                    else {}
                )
                playing = self.started is not None or self.fleet is None
                if self.fleet is None and self.started is None:
                    self.started = start
                t = (
                    start - self.started
                    if self.started is not None
                    else self.ref.elapsed
                )
                output = self.ref.process(frame, t, states, playing)
                self.frame = cv2.imencode(".jpg", output)[1].tobytes()
                await asyncio.sleep(max(0, start + 0.1 - time.monotonic()))
        finally:
            if pending is not None and not pending.done():
                pending.add_done_callback(lambda _: cap.release())
            else:
                cap.release()

    async def spectate(self):
        # Read-only feed from the renderer. Once finalised, replay the actual MP4.
        while True:
            await asyncio.sleep(0.1)
            logs = sorted(self.args.sim.glob("*/events.jsonl"))
            if not logs:
                continue
            path = logs[-1].parent
            if self.sim_path != path:
                if self.video is not None:
                    self.video.release()
                self.video = None
                self.sim_path = path
                self.sim_events = []
                self.sim_time = 0
            if self.video is None:
                lines = logs[-1].read_text().splitlines(keepends=True)
                self.sim_events = [
                    json.loads(s)
                    for s in lines
                    if s.endswith("\n") and '"track"' not in s and '"roles"' not in s
                ]
                if (path / "top.jpg").exists():
                    self.frame = (path / "top.jpg").read_bytes()
                if lines and lines[-1].endswith("\n"):
                    self.sim_time = json.loads(lines[-1])["t"]
                if self.sim_events and self.sim_events[-1]["event"] == "finish":
                    cap = cv2.VideoCapture(str(path / "referee.mp4"))
                    if cap.isOpened():
                        self.video = cap
            else:
                ok, frame = self.video.read()
                if not ok:
                    self.video.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                self.sim_time = (
                    self.video.get(cv2.CAP_PROP_POS_FRAMES) - 1
                ) / 10 + 0.02
                self.frame = cv2.imencode(".jpg", frame)[1].tobytes()

    async def state(self, request):
        events = list(self.ref.recent)
        score = self.ref.score
        t = self.ref.elapsed
        mode = "仅观察 · 真机运动禁用"
        players = str(self.teams)
        if self.args.sim:
            t = self.sim_time
            events = [e for e in self.sim_events if e["t"] <= t] + events
            score = next(
                (e["score"] for e in reversed(events) if e["event"] == "goal"),
                {"red": 0, "blue": 0},
            )
            mode = "仿真录像循环回放" if self.video else "仿真直播"
            players = "仿真场上 0、1 红队 / 2、3 蓝队。候场分组 " + players
        if self.fleet:
            mode = "急停锁定" if self.fleet.estop else "真机比赛"
            players = " | ".join(
                f"{i} {self.args.robots[i]} {p.team} {p.command.state} 503×{p.cam.busy}"
                for i, p in self.fleet.players.items()
            )
        return web.json_response(
            {
                "mode": mode,
                "t": t,
                "events": events[-24:],
                "score": score,
                "devices": self.devices,
                "players": players,
                "frame": self.frame is not None,
            }
        )

    async def command(self, request):
        if request.headers.get("X-Dino") != "console":
            raise web.HTTPForbidden()
        cmd = request.match_info["cmd"]
        if cmd == "stop":
            if self.fleet:
                await self.fleet.stop()
            self.started = None
            self.ref.event("estop")
            if self.args.camera and self.ref.writer is not None:
                self.ref.writer.release()
                self.ref.writer = None
                self.tasks[0].cancel()
                self.last = -1
            return web.Response(
                text="已锁停，现场确认四机状态" if self.fleet else "真机运动未启用"
            )

        try:
            data = await request.json()
            if self.fleet and not self.fleet.estop:
                raise web.HTTPConflict(text="比赛中禁止更改")
            if cmd == "scan":
                if self.scanning:
                    raise ValueError("已在扫描")
                self.scanning = True
                try:
                    self.devices = await discover()
                finally:
                    self.scanning = False
                return web.Response(text=f"发现 {len(self.devices)} 台候选设备")
            if cmd == "calibrate":
                if self.args.sim:
                    raise ValueError("仿真相机已标定")
                self.ref.calibrate(data["points"])
                self.ref.event("calibration", corners=data["points"])
            else:
                if cmd == "random":
                    teams = group()
                elif cmd == "half":
                    if time.monotonic() - self.last > 0.6:
                        raise ValueError("需要实时顶视画面")
                    teams = group(positions=self.ref.tracks)
                elif cmd == "manual":
                    red = data["red"]
                    if len(set(red)) != 2 or not set(red) <= set(range(4)):
                        raise ValueError("选择两台红队")
                    teams = group(red + sorted(set(range(4)) - set(red)), manual=True)
                else:
                    raise web.HTTPNotFound()
                self.teams.clear()
                self.teams.update(teams)
                if self.fleet:
                    for i, p in self.fleet.players.items():
                        p.team = p.cam.team = teams[i]
                self.ref.event("teams", teams=teams)
        except (TypeError, ValueError, KeyError) as e:
            raise web.HTTPBadRequest(text=str(e))
        return web.Response(text="已应用")

    async def get(self, request):
        if request.path == "/":
            return web.Response(text=PAGE, content_type="text/html")
        if request.path == "/top.jpg":
            if self.frame is None:
                raise web.HTTPNotFound()
            return web.Response(body=self.frame, content_type="image/jpeg")
        name = request.path[1:]
        if name not in ("events.jsonl", "referee.mp4"):
            raise web.HTTPNotFound()
        path = (self.sim_path or self.folder) / name
        if name == "referee.mp4" and (
            self.ref.writer is not None or (self.args.sim and not self.video)
        ):
            raise web.HTTPConflict(text="本轮结束后可下载")
        if not path.exists():
            raise web.HTTPNotFound()
        return web.FileResponse(
            path, headers={"Content-Disposition": f'attachment; filename="{name}"'}
        )


def application(args):
    app = web.Application(client_max_size=4096)
    console = Console(args)
    app.on_startup.append(console.startup)
    app.on_cleanup.append(console.shutdown)
    app.router.add_get("/state", console.state)
    app.router.add_get("/{file:.*}", console.get)
    app.router.add_post("/{cmd}", console.command)
    return app
