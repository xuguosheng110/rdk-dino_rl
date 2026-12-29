"""One contact world. Four independent walking policy histories. No scripted ball motion."""

import copy
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import mujoco as mj
import numpy as np

from ..robot import contact_profiles, resources
from .config import HALF, MOUTH, RADIUS, SIDE, Target, View
from .planner import Planner
from .referee import OverheadReferee
from .team import Roles, group

WIDTH, HEIGHT = 800, 520
SPAN = 1.95
COLORS = [(1, 0.65, 0, 1), (1, 0, 0.67, 1), (0, 1, 1, 1), (0.53, 0, 1, 1)]
KIT = [(0.95, 0.03, 0.03, 1), (0.03, 0.16, 1, 1)]


def build():
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))
    import infer_policy as replay

    single, initial, motor, policy = replay.load_velocity_replay(
        lightweight_visuals=True
    )
    replay.reset_velocity_replay(single, initial, motor, policy)
    spec = mj.MjSpec()
    world = spec.worldbody
    spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.timestep = 0.005
    spec.option.iterations = 10
    spec.option.ls_iterations = 20
    spec.option.ls_tolerance = 0.01

    def box(pos, size, rgba, solid=False):
        world.add_geom(
            type=mj.mjtGeom.mjGEOM_BOX,
            pos=pos,
            size=size,
            rgba=rgba,
            contype=int(solid),
            conaffinity=int(solid),
        )

    world.add_geom(
        type=mj.mjtGeom.mjGEOM_PLANE, size=[1.7, 1.1, 0.1], rgba=[0.13, 0.22, 0.26, 1]
    )
    world.add_camera(name="referee", pos=[0, 0, 3], proj=1, fovy=SPAN)
    world.add_light(pos=[0, 0, 2], dir=[0, 0, -1], castshadow=False)
    white = [0.9, 0.9, 0.9, 1]
    for sign, kit in zip([-1, 1], KIT):
        x = sign * HALF
        box([x, 0, 0.001], [0.006, SIDE, 0.001], kit)
        box([0, sign * SIDE, 0.001], [HALF, 0.005, 0.001], white)
        for side in [-1, 1]:
            box([x, side * MOUTH, 0.15], [0.012, 0.012, 0.15], kit, True)
            box(
                [x + sign * 0.135, side * MOUTH, 0.15],
                [0.135, 0.005, 0.15],
                [*kit[:3], 0.26],
                True,
            )
        box([x, 0, 0.30], [0.01, MOUTH, 0.01], kit, True)
        box([x + sign * 0.27, 0, 0.15], [0.008, MOUTH, 0.15], [*kit[:3], 0.35], True)
        for y in np.arange(-MOUTH, MOUTH, 0.05):
            box([x + sign * 0.27, y, 0.15], [0.002, 0.002, 0.15], kit)
        for z in np.arange(0.04, 0.31, 0.05):
            box([x + sign * 0.27, 0, z], [0.002, MOUTH, 0.002], kit)
    box([0, 0, 0.001], [0.003, SIDE, 0.001], white)
    for i in range(4):
        child = mj.MjSpec.from_file(str(resources.ROBOT_XML))
        resources.apply_visual_lod(child)
        contact_profiles.apply_contact_profile(child, profile="walk", rdk_dino=True)
        trunk = child.body("trunk_base")
        for z, size, color in [
            (0.19, [0.049, 0.049, 0.003], KIT[i // 2]),
            (0.197, [0.032, 0.032, 0.002], COLORS[i]),
        ]:
            trunk.add_geom(
                type=mj.mjtGeom.mjGEOM_BOX,
                pos=[0, 0, z],
                size=size,
                rgba=color,
                contype=0,
                conaffinity=0,
                mass=0,
            )
        spec.attach(child, prefix=f"p{i}_", frame=world.add_frame())
    ball = world.add_body(name="ball", pos=[0.64, 0, RADIUS])
    ball.add_freejoint()
    ball.add_geom(
        name="football",
        type=mj.mjtGeom.mjGEOM_SPHERE,
        size=[RADIUS, 0, 0],
        mass=0.043,
        rgba=[0.22, 1, 0.04, 1],
        condim=6,
        friction=[0.55, 0.002, 0.0010],
    )
    model, data, bam, _ = replay.load_mujoco_with_bam(
        spec, motor.model, 0.005, None, replay.BAM_VIN_MIN
    )
    model.vis.global_.offwidth = WIDTH
    model.vis.global_.offheight = HEIGHT
    players = []
    assert model.nu == 56 and model.nq == 91
    # Attacking restart. Both defenders initially mark the support lane.
    for i, (x, y, yaw) in enumerate(
        [(0.29, 0, 0), (-0.67, -0.42, 0.3), (0.65, 0.55, 2.8), (0.87, -0.56, -2.9)]
    ):
        local = copy.copy(policy)
        local.data = mj.MjData(single)
        local.action_buffer = copy.deepcopy(policy.action_buffer)
        pose = data.qpos[21 * i : 21 * i + 21]
        pose[:] = initial.qpos
        pose[:2] = x, y
        pose[3:7] = math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)
        players.append(local)
    mj.mj_forward(model, data)
    bam.reset(data.qpos)
    for i, p in enumerate(players):
        p.bam_ctrl = SimpleNamespace(q_target=bam.q_target[14 * i : 14 * i + 14])
    return model, data, bam, players


def perceive(data, i):
    # Ideal pinhole detections only. Project into local horizontal FOV and
    # reject targets above/below a forward/downward camera's vertical FOV.
    base = data.body(f"p{i}_trunk_base")
    front = base.xmat.reshape(3, 3)[:2, 0]
    yaw = math.atan2(front[1], front[0])

    def project(pos, z):
        x, y = pos[:2] - base.xpos[:2]
        depth = x * math.cos(yaw) + y * math.sin(yaw)
        if depth <= 0:
            return None
        angle = math.atan2(y * math.cos(yaw) - x * math.sin(yaw), depth)
        pitch = math.atan2(z - base.xpos[2] - 0.07, depth)
        if abs(angle) > 0.91 or not -1.16 < pitch < 0.38:
            return None
        return Target(angle, math.hypot(x, y))

    end = HALF if i < 2 else -HALF
    others = [
        project(data.body(f"p{j}_trunk_base").xpos, 0.12) for j in range(4) if j != i
    ]
    return View(
        project(data.body("ball").xpos, RADIUS),
        project(np.array([end, 0]), 0.15),
        project(np.array([-end, 0]), 0.15),
        min((p.distance for p in others if p), default=math.inf),
        bool(base.xmat[8] < 0.43),
    )


def run(out, seconds=12, headless=True, host="127.0.0.1", port=8084, server=None):
    model, data, bam, players = build()
    teams = group(manual=True)
    roles = Roles()
    planners = [Planner() for _ in players]
    scale = HEIGHT / SPAN
    corners = [
        [WIDTH / 2 + x * scale, HEIGHT / 2 - y * scale]
        for x, y in [(-HALF, SIDE), (HALF, SIDE), (HALF, -SIDE), (-HALF, -SIDE)]
    ]
    ref = OverheadReferee(out, corners, sim=True)
    ref.event("teams", teams=teams)
    print("teams", teams, flush=True)
    if not headless:
        import viser
        from mjviser import ViserMujocoScene

        server = server or viser.ViserServer(host=host, port=port)
        if server.get_port() != port:
            raise RuntimeError("port in use")
        server.initial_camera.position = (0, -2.2, 2.5)
        server.initial_camera.look_at = (0, 0, 0)
        scene = ViserMujocoScene(server, model, num_envs=1)
        score = server.gui.add_text("2v2", initial_value="0 - 0", disabled=True)
    hits = set()
    try:
        with mj.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
            start = time.monotonic()
            for step in range(round(seconds * 50)):
                views = {i: perceive(data, i) for i in teams}
                assigned = roles.assign(teams, views)
                commands = [
                    planners[i].step(views[i], assigned[i], data.time) for i in teams
                ]
                actions = []
                for i, (p, c) in enumerate(zip(players, commands)):
                    p.data.qpos[:] = data.qpos[21 * i : 21 * i + 21]
                    p.data.qvel[:] = data.qvel[20 * i : 20 * i + 20]
                    p.data.time = data.time
                    mj.mj_forward(p.model, p.data)
                    p.command[:3] = (c.x, c.y, c.yaw)
                    actions.append(p.infer())
                for _ in range(4):
                    for p, a in zip(players, actions):
                        p.apply_action(a)
                    bam.update()
                    mj.mj_step(model, data)
                    for contact in data.contact:
                        if model.geom("football").id in contact.geom:
                            geom = next(
                                int(g)
                                for g in contact.geom
                                if g != model.geom("football").id
                            )
                            body = model.body(model.geom_bodyid[geom]).name
                            if body.startswith("p") and body not in hits:
                                hits.add(body)
                                ref.event("contact", body=body, physics_time=data.time)
                if step % 5 == 0:
                    renderer.update_scene(data, camera="referee")
                    frame = ref.process(
                        renderer.render()[:, :, ::-1],
                        data.time,
                        {i: c.state for i, c in enumerate(commands)},
                    )
                    ref.event("roles", roles=assigned)
                    if step % 50 == 0:
                        print(
                            round(data.time, 2),
                            ref.prev,
                            ref.score,
                            [c.state for c in commands],
                            flush=True,
                        )
                    if not headless:
                        cv2.imwrite(str(ref.out / "tmp.jpg"), frame)
                        (ref.out / "tmp.jpg").replace(ref.out / "top.jpg")
                        scene.update_from_mjdata(data)
                        score.value = f"{ref.score['red']} - {ref.score['blue']}   {data.time:.1f}s"
                if not headless:
                    time.sleep(max(0, start + data.time - time.monotonic()))
            print(
                "result",
                ref.score,
                "contacts",
                hits,
                "wall",
                time.monotonic() - start,
                flush=True,
            )
            ref.event("finish", score=ref.score)
            return ref.score
    finally:
        ref.close()
