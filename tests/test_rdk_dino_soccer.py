import asyncio
import json
import time

import cv2
import numpy as np
import pytest
from aiohttp import web

from mjlab_microduck.rdk_dino.soccer.config import Target, View
from mjlab_microduck.rdk_dino.soccer.onboard_vision import (
    DICT,
    analyze,
    detection,
    markers,
)
from mjlab_microduck.rdk_dino.soccer.planner import Planner
from mjlab_microduck.rdk_dino.soccer.real_adapter import Fleet, validate
from mjlab_microduck.rdk_dino.soccer.referee import OverheadReferee
from mjlab_microduck.rdk_dino.soccer.sim_arena import run
from mjlab_microduck.rdk_dino.soccer.team import Roles, group


def test_group_roles():
    assert sorted(group().values()) == ["blue", "blue", "red", "red"]
    teams = group([3, 1, 2, 0], {i: [i - 1.5, 0] for i in range(4)})
    assert teams == {0: "red", 1: "red", 2: "blue", 3: "blue"}
    with pytest.raises(ValueError):
        group([1, 1, 2, 3])
    roles = Roles()
    views = {i: View(ball=Target(0, i + 1)) for i in teams}
    assert roles.assign(teams, views)[0] == "striker"
    views[0] = View()
    assert roles.assign(teams, views)[1] == "striker"


def test_safe_push():
    p = Planner(kick=True)
    ball = Target(0, 0.14)
    for v in [
        View(ball),
        View(ball, own=Target(0, 0.6)),
        View(ball, Target(0, 0.45), Target(0.1, 0.9)),
    ]:
        cmd = p.step(v, "striker", 0)
        assert cmd.x <= 0 and not cmd.action
    assert p.step(View(ball, Target(0.5, 0.6)), "striker", 1).state == "orbit"
    assert p.step(View(ball, Target(0, 0.55)), "striker", 2).action == "kick_left"
    assert p.step(View(ball, Target(0, 0.55), near=0.13), "striker", 3).x <= 0


def test_onboard():
    msg = {
        "type": "frame",
        "width": 640,
        "height": 480,
        "objects": [{"class": 32, "score": 0.7, "bounds": [130, 100, 200, 190]}],
        "bounds": [130, 100, 70, 90],
    }
    assert detection(msg) == detection(msg, False)
    assert detection(msg).angle > 0
    msg["objects"][0]["class"] = 0
    assert detection(msg) is None
    f = np.full((480, 640, 3), 255, np.uint8)
    f[50:150, 300:400] = cv2.cvtColor(
        cv2.aruco.generateImageMarker(DICT, 11, 100), cv2.COLOR_GRAY2BGR
    )
    cv2.circle(f, (250, 350), 20, (0, 255, 0), -1)
    assert 11 in markers(f)
    assert analyze(f, "red").goal.angle < 0 and analyze(f, "blue").ball.angle > 0
    with pytest.raises(ValueError):
        validate("192.168.11.2")


def test_referee(tmp_path):
    ref = OverheadReferee(tmp_path, [[100, 56], [540, 56], [540, 344], [100, 344]])
    for n, (x, y) in enumerate(
        [
            (320, 200),
            (545, 200),
            (550, 200),
            (565, 200),
            (320, 200),
            (80, 310),
            (320, 200),
            (75, 200),
        ]
    ):
        f = np.zeros((400, 640, 3), np.uint8)
        cv2.circle(f, (x, y), 9, (0, 255, 0), -1)
        ref.process(f, n / 10)
        if n == 1:
            assert ref.score["red"] == 0
    ref.close()
    assert ref.score == {"red": 1, "blue": 1}
    assert cv2.VideoCapture(str(tmp_path / "referee.mp4")).read()[0]
    log = [json.loads(s) for s in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert any(e.get("reason") == "out" for e in log)
    assert len([e for e in log if e["event"] == "goal"]) == 2


def test_headless(tmp_path):
    score = run(tmp_path, 12)
    rows = [json.loads(s) for s in (tmp_path / "events.jsonl").read_text().splitlines()]
    goal = next(e for e in rows if e["event"] == "goal")
    assert score == {"red": 1, "blue": 0} and goal["team"] == "red"
    assert any(
        e["event"] == "contact"
        and e["body"].startswith(("p0_", "p1_"))
        and e["physics_time"] < goal["t"]
        for e in rows
    )
    tracks = [e for e in rows if e["event"] == "track"]
    assert len(tracks) == 120 and sum(len(e["robots"]) == 4 for e in tracks) > 100
    v = cv2.VideoCapture(str(tmp_path / "referee.mp4"))
    assert int(v.get(cv2.CAP_PROP_FRAME_COUNT)) == 120


def test_four_webpadd(tmp_path):
    asyncio.run(mock_match(tmp_path))


async def mock_match(out):
    ref = OverheadReferee(out)
    frame = np.zeros((180, 320, 3), np.uint8)
    cv2.rectangle(frame, (130, 15), (190, 50), (255, 0, 0), -1)
    cv2.circle(frame, (160, 130), 13, (0, 255, 0), -1)
    png = cv2.imencode(".png", frame)[1].tobytes()
    received = [[] for _ in range(4)]
    calls = [[] for _ in range(4)]
    falls = [False] * 4
    sockets = {}

    async def handler(req):
        i = int(req.match_info["i"])
        path = req.match_info["kind"]
        if path == "frame":
            calls[i].append(time.monotonic())
            if len(calls[i]) == 1:
                return web.Response(status=503)
            return web.Response(body=png, content_type="image/png")
        ws = web.WebSocketResponse()
        await ws.prepare(req)
        if path == "control":
            sockets[i] = ws
        if path == "colors":
            assert (await ws.receive_json())["type"] == "configure"
        if path == "objects":
            assert req.query["model"] == "yolo26n"

        async def telemetry():
            while not ws.closed:
                if path == "control":
                    status = {
                        "robotd_connected": True,
                        "motion_enabled": True,
                        "motion_homed": True,
                        "fallen": falls[i],
                        "healthy": True,
                    }
                    await ws.send_json({"type": "status", "status": status})
                else:
                    await ws.send_json(
                        {
                            "type": "frame",
                            "captured_at_unix_us": time.time_ns() // 1000,
                            "width": 320,
                            "height": 180,
                            "objects": [
                                {
                                    "class": 32,
                                    "score": 0.8,
                                    "bounds": [147, 117, 173, 143],
                                }
                            ],
                            "bounds": [147, 117, 26, 26],
                        }
                    )
                await asyncio.sleep(0.1)

        send = asyncio.create_task(telemetry())
        try:
            async for msg in ws:
                m = msg.json()
                received[i].append((time.monotonic(), m))
                if m["type"] == "set_speed":
                    assert m["linear_speed"] == 0.16 and m["turn_speed"] == 0.7
                    await ws.send_json(
                        {
                            "type": "controls",
                            "controls": {
                                "mode": "drive",
                                "linear_speed": 0.16,
                                "turn_speed": 0.7,
                            },
                        }
                    )
        finally:
            send.cancel()
            await asyncio.gather(send, return_exceptions=True)
        return ws

    app = web.Application()
    app.router.add_get("/{i}/{kind}", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    port = runner.addresses[0][1]
    urls = [
        (f"ws://127.0.0.1:{port}/{i}", f"http://127.0.0.1:{port}/{i}/frame")
        for i in range(4)
    ]
    fleet = Fleet(urls, group(manual=True), ref.event, timeout=1.2)
    task = asyncio.create_task(fleet.run())

    def inputs(i, since=0):
        return [m for t, m in received[i] if t >= since and m["type"] == "input"]

    def moving(m):
        return any(
            m[k]
            for k in (
                "left_x",
                "left_y",
                "right_x",
                "right_y",
                "left_trigger",
                "right_trigger",
            )
        )

    try:
        await asyncio.sleep(0.95)
        assert all(not any(map(moving, inputs(i))) for i in range(4))
        assert all(
            len(p.cam.sources) == 2 and p.cam.busy == 1 for p in fleet.players.values()
        )
        fleet.arm()
        await asyncio.sleep(1.7)
        assert inputs(0)[-1]["left_y"] > 0
        falls[0] = True
        await asyncio.sleep(0.2)
        assert not moving(inputs(0)[-1])
        falls[0] = False
        await asyncio.sleep(0.5)
        assert not moving(inputs(0)[-1])
        await asyncio.sleep(0.6)
        assert fleet.players[0].command.state == "support" and moving(inputs(1)[-1])
        falls[2] = True
        await asyncio.sleep(1.55)
        assert [p.lock for p in fleet.players.values()] == [
            None,
            None,
            "fall_timeout",
            None,
        ]
        assert any(
            e.get("reason") == "fall_timeout" and e["robot"] == 2 for e in ref.recent
        )
        assert any(m.get("name") == "stop" for _, m in received[2])
        await sockets[1].close()
        await asyncio.sleep(1)
        assert fleet.players[1].lock == "disconnect" and not moving(inputs(1)[-1])
        await fleet.stop()
        await asyncio.sleep(0.12)
        await sockets[0].close()
        since = time.monotonic()
        await asyncio.sleep(1)
        for i in range(4):
            assert inputs(i, since) and not any(map(moving, inputs(i, since)))
            assert any(m.get("name") == "stop" for _, m in received[i])
            assert min(np.diff(calls[i])) >= 0.153 and calls[i][1] - calls[i][0] >= 0.38
            before = [
                (t, m)
                for t, m in received[i]
                if t < since - 1.2 and m["type"] == "input"
            ]
            rate = (len(before) - 1) / (before[-1][0] - before[0][0])
            print(
                "mock",
                i,
                "input Hz",
                round(rate, 2),
                "frames",
                len(calls[i]),
                "503 delay",
                round(calls[i][1] - calls[i][0], 3),
            )
            assert 18 < rate < 22 and fleet.players[i].lock == "estop"
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await runner.cleanup()
        ref.close()


def test_goals_and_stuck_recovery():
    planner = Planner(kick=True)
    view = View(Target(-0.05, 0.14), Target(0, 0.5))
    assert planner.step(view, "striker", 0).action == "kick_right"
    assert planner.step(view, "striker", 0.1).action is None
    assert planner.step(view, "striker", 4.2).state == "escape"
    assert planner.step(View(fallen=True), "striker", 4.3).state == "fallen"


def test_printed_ids(tmp_path):
    from mjlab_microduck.rdk_dino.soccer.markers import generate

    generate(tmp_path)
    assert (tmp_path / "dino-a4.pdf").read_bytes().startswith(b"%PDF")
    for i in (0, 1, 2, 3, 10, 11):
        image = cv2.imread(str(tmp_path / f"id-{i}.png"), cv2.IMREAD_GRAYSCALE)
        assert set(markers(np.pad(image, 100, constant_values=255))) == {i}


def test_console(tmp_path):
    from types import SimpleNamespace

    from aiohttp.test_utils import TestClient, TestServer

    from mjlab_microduck.rdk_dino.soccer.web_console import application

    async def inspect():
        args = SimpleNamespace(out=tmp_path, sim=None, camera=None, robots=None)
        async with TestClient(TestServer(application(args))) as client:
            assert (await client.get("/")).status == 200
            assert (await client.post("/manual", json={"red": [1, 2]})).status == 403
            headers = {"X-Dino": "console"}
            assert (
                await client.post("/manual", json={"red": [1, 2]}, headers=headers)
            ).status == 200
            state = await (await client.get("/state")).json()
            assert "1: 'red'" in state["players"] and "禁用" in state["mode"]
            assert (await client.post("/arm", json={}, headers=headers)).status == 404
            assert (await client.post("/stop", headers=headers)).status == 200
            assert "estop" in await (await client.get("/events.jsonl")).text()

    asyncio.run(inspect())
