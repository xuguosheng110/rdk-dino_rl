import asyncio
import os
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer

from mjlab_microduck.rdk_dino.parade.config import FORMS, ZERO
from mjlab_microduck.rdk_dino.parade.formation import drive, slots
from mjlab_microduck.rdk_dino.parade.llm import LLMResponder, LocalResponder
from mjlab_microduck.rdk_dino.parade.markers import BOOK, IDS, sheet
from mjlab_microduck.rdk_dino.parade.real_adapter import Fleet, Peer
from mjlab_microduck.rdk_dino.parade.showcase import Plan, cues
from mjlab_microduck.rdk_dino.parade.vision import (
    Cameras,
    calibration,
    follow,
    markers,
    overhead,
    person,
    tag,
)
from mjlab_microduck.rdk_dino.parade.voice import Speech, command
from mjlab_microduck.rdk_dino.parade.web_console import Console


def test_offline():
    voice = Speech(Path(os.environ["PARADE_MODELS"]))
    for phrase, expected in [
        ("排成横排", "abreast"),
        ("开始点名", "roll_call"),
        ("坐下", "sit"),
        ("请你拍翅膀", "flap"),
        ("马上急停", "stop"),
    ]:
        wav = voice.wav(phrase, 2)
        assert wav.startswith(b"RIFF")
        heard = voice.hear(wav)
        print(phrase, heard)
        assert command(heard) == expected


@pytest.mark.parametrize(
    "form,xy",
    list(
        zip(
            FORMS,
            [
                [[0, 0], [-1, 0], [-2, 0], [-3, 0]],
                [[0, 1.5], [0, 0.5], [0, -0.5], [0, -1.5]],
                [[0, 0], [-1, 1], [-1, -1], [-2, 0]],
                [[0, 0.5], [0, -0.5], [-1, 0.5], [-1, -0.5]],
                [[0.55, 1.48], [-0.48, 0.6], [-0.48, -0.6], [0.55, -1.48]],
            ],
        )
    ),
)
def test_formation(form, xy):
    p = Plan()
    p.select(form)
    actual = slots(p.form, (0.85, 0, 0))
    np.testing.assert_allclose(actual[:, :2], np.array(xy) * 0.55, atol=1e-6)
    if form == "circle":
        assert actual[0, 2] < 0 < actual[3, 2]
    assert not drive(actual, actual).any()


def test_cues_and_lock():
    p = Plan()
    p.select("roll_call")
    assert p.form == "abreast" and p.tick(1, False) is None and p.tick(2, True) == 0
    assert [c.text for c in cues(p.show)] == [
        "一号到！",
        "二号到！",
        "三号到！",
        "四号到！",
    ]
    assert [c.at for c in cues("wave")] == [0, 0.45, 0.9, 1.35]
    assert all(c.gesture == "crouch" for c in cues("wave"))
    assert [c.at for c in cues("spin_cheer")] == [0, 0.38, 0.76, 1.14]
    p.select("snake")
    assert p.form == "line" and p.cruise
    assert np.ptp(slots(p.form, snake=0.5)[:, 1]) > 0.15
    p.select("stop")
    p.select("wave")
    assert p.locked and not p.cruise and not p.show
    for word in ("停", "马上急停", "拍翅别动", "坐下停"):
        assert command(word) == "stop"


def test_print_all_pages(tmp_path):
    path = tmp_path / "all.pdf"
    sheet(path)
    subprocess.run(
        ["pdftoppm", "-r", "96", "-png", str(path), str(tmp_path / "p")], check=True
    )
    scanned = []
    for page in sorted(tmp_path.glob("p-*.png")):
        img = cv2.imread(str(page), 0)
        assert abs(img.shape[1] / img.shape[0] - 0.707) < 0.005
        scanned.extend(markers(img))
    assert tuple(scanned) == IDS


def test_chain_and_top():
    img = np.full((600, 900), 255, np.uint8)
    for i in range(5):
        x = 40 + 165 * i
        img[260:340, x : x + 80] = cv2.aruco.generateImageMarker(
            BOOK, i if i < 4 else 20, 80
        )
    H = calibration([[0, 0], [900, 0], [900, 600], [0, 600]], 1.125, 0.75)
    result = overhead(img, H)
    assert result.shape == (5, 3)
    np.testing.assert_allclose(result[0], [0.1, 0.375, np.pi / 2], atol=0.002)
    img[:, 0:160] = 255
    assert overhead(img, H) is None
    assert tag(img, 1, 440) is None
    img.fill(255)
    for i in (1, 2, 3):
        img[260:340, 410:490] = cv2.aruco.generateImageMarker(BOOK, 20 + i, 80)
        sight = tag(img, i, 440)
        assert abs(sight[0] - 0.55) < 0.01
        assert follow(i, sight, "abreast")[1] < 0
    assert follow(1, (0.2, 0), "line") == ZERO
    frame = {
        "type": "frame",
        "width": 640,
        "height": 480,
        "objects": [{"class": 0, "bounds": [100, 30, 300, 240], "score": 0.8}],
    }
    assert follow(0, person(frame), "line")[2] > 0
    frame["objects"][0]["class"] = 1
    assert person(frame) is None
    cam = Cameras(["localhost"] * 4, 440)
    cam.seen = [(time.monotonic(), (0.55, 0.1))] * 4
    assert cam.read()
    cam.seen[3] = (time.monotonic() - 0.5, (0.55, 0))
    assert cam.read() is None
    cam.switch("overhead")
    assert cam.read() is None
    cam.global_pose = time.monotonic(), result
    assert cam.read() is result


def test_llm(monkeypatch):
    monkeypatch.delenv("PARADE_LLM_KEY", raising=False)

    async def chat(req):
        data = await req.json()
        assert data["messages"][-1]["content"] == "你好"
        return web.json_response({"choices": [{"message": {"content": "你好呀"}}]})

    async def run():
        app = web.Application()
        app.router.add_post("/v1/chat/completions", chat)
        async with TestServer(app) as server:
            bot = LLMResponder(str(server.make_url("/v1")), "mock")
            assert await bot.reply("你好") == "你好呀"
            assert await LocalResponder().reply("你好")

    asyncio.run(run())


HEALTH = {
    "robotd_connected": True,
    "motion_enabled": True,
    "limp": False,
    "fallen": False,
    "wing_flap_enabled": True,
    "sitting": False,
}


class Board:
    def __init__(self):
        self.log = []
        app = web.Application()
        app.router.add_get("/control", self.control)
        app.router.add_post("/voice-message", self.voice)
        self.server = TestServer(app)

    async def control(self, req):
        ws = self.ws = web.WebSocketResponse()
        await ws.prepare(req)
        await self.emit()
        async for msg in ws:
            self.log.append((time.monotonic(), msg.json()))
        return ws

    async def emit(self, **kw):
        await self.ws.send_json({"type": "status", "status": HEALTH | kw})

    async def voice(self, req):
        assert req.content_type == "audio/wav"
        assert (await req.read()).startswith(b"RIFF")
        self.log.append((time.monotonic(), {"type": "voice"}))
        await asyncio.sleep(0.7)
        return web.Response()

    def get(self, kind):
        return [(t, m) for t, m in self.log if m["type"] == kind]


async def exercise(source):
    voice = Speech(Path(os.environ["PARADE_MODELS"]))
    phrase = voice.wav("马上急停", 2)
    for cue in cues("roll_call"):
        voice.wav(cue.text, cue.robot)
    boards = [Board() for _ in range(4)]
    for b in boards:
        await b.server.start_server()
    async with ClientSession() as session:
        cam = Cameras([], 440)
        cam.switch("overhead")
        plan = Plan()
        fleet = Fleet(
            session,
            [str(b.server.make_url("/")).rstrip("/") for b in boards],
            cam,
            plan,
        )
        ui = Console(plan, voice, fleet=fleet)
        ui.mode = "overhead"
        issued = []
        dispatch = ui.issue

        async def measure(text):
            issued.append(time.monotonic())
            return await dispatch(text)

        ui.issue = measure

        async def refresh():
            while True:
                cam.global_pose = (
                    time.monotonic(),
                    np.vstack([slots(plan.form), [0.0, 0.0, 0.0]]),
                )
                for b in boards:
                    if not b.ws.closed:
                        await b.emit()
                fleet.heartbeat = time.monotonic()
                await fleet.tick()
                await asyncio.sleep(0.04)

        await fleet.connect()
        await asyncio.sleep(0.03)
        await fleet.tick()
        assert all(not b.log for b in boards)
        cam.global_pose = time.monotonic(), np.vstack([slots("line"), [0.0, 0.0, 0.0]])
        await fleet.arm_local()
        await asyncio.sleep(0.02)
        assert all(b.get("set_speed") and b.get("set_obstacle") for b in boards)
        cam.global_pose = time.monotonic(), np.vstack([slots("line"), [0.25, 0.0, 0.0]])
        await fleet.tick()
        await asyncio.sleep(0.01)
        assert all(b.get("input")[-1][1]["left_y"] > 0 for b in boards)
        cam.switch("chain")
        await fleet.tick()
        await asyncio.sleep(0.01)
        assert all(b.get("input")[-1][1]["left_y"] == 0 for b in boards)
        cam.switch("overhead")
        await boards[1].emit(fallen=True)
        await asyncio.sleep(0.03)
        assert not fleet.peers[1].ready()
        assert all(b.get("input")[-1][1]["left_y"] == 0 for b in boards)
        await fleet.perform(cues("roll_call")[1], phrase)
        assert not boards[1].get("voice")
        await boards[1].emit()
        await asyncio.sleep(0.03)
        assert not fleet.peers[1].ready()
        task = asyncio.create_task(refresh())
        try:
            await asyncio.sleep(1.08)
            assert fleet.peers[1].ready()
            if source == "disconnect":
                await boards[2].ws.close()
                await asyncio.sleep(0.06)
                assert not fleet.enabled and plan.locked
                return
            await ui.issue("点名")
            await asyncio.sleep(1.32)
            stamps = [b.get("voice")[0][0] for b in boards]
            gaps = np.diff(stamps)
            print("voice gaps", gaps)
            assert np.all((gaps >= 0.3) & (gaps <= 0.45))
            for b in boards:
                assert any(
                    m["mouth_held"] and m["mouth_auto"] and m["wing_flap"] == "fast"
                    for _, m in b.get("input")
                )
                assert any(m["name"].startswith("kick_") for _, m in b.get("action"))
            await ui.issue("你好")
            async with TestServer(ui.app()) as webserver:
                url = webserver.make_url("/api/" + source)
                begin = time.monotonic()
                async with session.post(
                    url,
                    data=phrase if source == "voice" else b"",
                    headers={"X-Parade": "1"},
                ) as r:
                    reply = await r.json()
                await asyncio.sleep(0.05)
                received = []
                for board in boards:
                    assert board.get("action")[-1][1]["name"] == "stop"
                    received.append(board.get("action")[-1][0])
                    last = board.get("input")[-1][1]
                    assert not any(
                        last[k]
                        for k in (
                            "left_x",
                            "left_y",
                            "right_x",
                            "right_y",
                            "mouth_auto",
                        )
                    )
                end = max(received)
                print(
                    source,
                    reply,
                    "to_all_received_ms",
                    round((end - begin) * 1000, 3),
                    "after_asr_ms",
                    round((end - issued[-1]) * 1000, 3),
                )
                assert end - issued[-1] < 0.1
                assert reply["command"] == "stop" and not fleet.enabled and plan.locked
                assert await ui.issue("出发") == "locked"
                await asyncio.sleep(0.45)
                assert all(len(b.get("voice")) == 1 for b in boards)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            ui.shutdown()
            await fleet.close()
            for board in boards:
                await board.server.close()


@pytest.mark.parametrize("source", ["voice", "stop", "disconnect"])
def test_four_boards(source):
    asyncio.run(exercise(source))


def test_single_timeout():
    peer = Peer("local")
    peer.update(HEALTH | {"fallen": True}, 1.0)
    peer.update(HEALTH | {"fallen": True}, 9.1)
    peer.update(HEALTH, time.monotonic())
    assert peer.blocked and not peer.ready()


def test_real_camera_transport():
    async def scenario():
        times = []
        img = np.full((320, 480), 255, np.uint8)
        img[120:200, 200:280] = cv2.aruco.generateImageMarker(BOOK, 21, 80)

        async def snapshot(req):
            times.append(time.monotonic())
            if len(times) == 1:
                raise web.HTTPServiceUnavailable()
            return web.Response(
                body=cv2.imencode(".png", img)[1].tobytes(), content_type="image/png"
            )

        async def objects(req):
            assert req.query["model"] == "yolo26n"
            ws = web.WebSocketResponse()
            await ws.prepare(req)
            await ws.send_json(
                {
                    "type": "frame",
                    "width": 640,
                    "height": 480,
                    "captured_at_unix_us": int(time.time() * 1e6),
                    "objects": [
                        {"class": 0, "bounds": [100, 20, 200, 310], "score": 0.95}
                    ],
                }
            )
            await ws.receive()
            return ws

        app = web.Application()
        app.router.add_get("/frame", snapshot)
        app.router.add_get("/objects", objects)
        async with TestServer(app) as server, ClientSession() as session:
            cam = Cameras(
                ["127.0.0.1"] * 4, 440, frame_port=server.port, object_port=server.port
            )
            jobs = [
                asyncio.create_task(cam.frames(session, 1)),
                asyncio.create_task(cam.objects(session)),
            ]
            try:
                await asyncio.sleep(0.15)
                assert cam.seen[0][1][0] > 0 and cam.seen[1] is None
                await asyncio.sleep(0.50)
                assert cam.seen[1][1] is not None
                print("frame intervals", np.diff(times))
                assert times[1] - times[0] >= 0.32 and times[2] - times[1] >= 0.16
            finally:
                for job in jobs:
                    job.cancel()
                await asyncio.gather(*jobs, return_exceptions=True)

    asyncio.run(scenario())
