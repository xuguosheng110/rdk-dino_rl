"""Four independent official replay worlds. No teleporting after HOME."""

import json
import math
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort
from infer_policy import (
    load_velocity_replay,
    reset_velocity_replay,
    step_velocity_physics,
)

from .config import STEP
from .formation import drive, slots
from .showcase import Plan, cues


def robot(x, y):
    m, d, c, p = load_velocity_replay(lightweight_visuals=True)
    # Small 61->14 inputs: avoid four pools spinning between ticks.
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    path = Path(__file__).resolve().parents[1] / "teachers/walking.onnx"
    p.ort_session = p.walking_session = ort.InferenceSession(
        str(path), options, providers=["CPUExecutionProvider"]
    )
    reset_velocity_replay(m, d, c, p)
    d.qpos[:2] = x, y
    mujoco.mj_forward(m, d)
    return m, d, c, p


class Simulation:
    def __init__(self):
        self.plan = Plan()
        self.time = self.distance = 0.0
        self.owner = np.zeros(3)
        self.pack = [robot(x, y) for x, y, _ in slots("line")]
        self.error = 0.0
        self.fault = ""
        self.elapsed = None

    def poses(self):
        return np.array(
            [
                [
                    *d.qpos[:2],
                    math.atan2(d.xmat[p.trunk_base_id, 3], d.xmat[p.trunk_base_id, 0]),
                ]
                for m, d, c, p in self.pack
            ]
        )

    def step(self):
        plan = self.plan
        if plan.locked:
            return
        speed = (
            (0.025 if self.error > 0.28 else 0.075)
            if plan.cruise and not plan.sitting
            else 0.0
        )
        self.distance += STEP * speed
        # Periodic virtual promenade, smooth turns on a long oval.
        h = self.distance / 5
        self.owner[:] = 5 * math.sin(h), 5 * (1 - math.cos(h)), h
        poses = self.poses()
        target = slots(plan.form, self.owner)
        self.error = float(np.linalg.norm(target[:, :2] - poses[:, :2], axis=1).max())
        t = self.elapsed = plan.tick(self.time, self.error < 0.065)
        if plan.show == "snake":
            target = slots("line", self.owner, t)
        cmd = drive(poses, target, speed * np.array([math.cos(h), math.sin(h)]))
        if plan.sitting or (plan.show in ("roll_call", "wave") and t is not None):
            cmd[:] = 0
        elif plan.show == "spin_cheer" and t is not None and t < 9:
            cmd[:] = [0, 0, 0.75]
        for (m, d, c, p), v in zip(self.pack, cmd):
            p.vel_cmd = np.asarray(v, dtype=np.float32)
            p._update_policy_session()
            p._update_command()
            action = p.infer()
            if not np.isfinite(action).all():
                self.fault = "policy"
                break
            step_velocity_physics(m, d, c, p, action)
            if (
                not np.isfinite(d.qpos).all()
                or d.xmat[p.trunk_base_id, 8] < 0.64
                or d.qpos[2] < 0.06
            ):
                self.fault = "fallen"
                break
        if self.fault:
            plan.select("stop")
        self.time += STEP

    def snapshot(self):
        return {
            "time": round(self.time, 3),
            "owner": self.owner.tolist(),
            "poses": self.poses().tolist(),
            "form": self.plan.form,
            "show": self.plan.show,
            "max_error": self.error,
            "fault": self.fault,
        }


class Stage:
    def __init__(self, sim, host, port):
        import viser
        from mjviser import ViserMujocoScene

        self.server = s = viser.ViserServer(
            host=host, port=port, label="小鸭巡游 · 4 Dino"
        )
        if s.get_port() != port:
            s.stop()
            raise RuntimeError("Viser port occupied")
        s.scene.set_up_direction("+z")
        s.initial_camera.position = (0.48, -1.95, 1.40)
        s.initial_camera.look_at = (-1.14, 0.0, 0.15)
        self.scene = ViserMujocoScene(s, sim.pack[0][0], num_envs=4)
        self.scene.camera_tracking_enabled = False
        self.wings = [
            [
                s.scene.add_box(
                    f"/wing/{i}/{j}",
                    dimensions=(0.055, 0.064, 0.009),
                    color=(243, 159, 40),
                )
                for j in range(2)
            ]
            for i in range(4)
        ]
        self.display = [mujoco.MjData(m) for m, _, _, _ in sim.pack]
        self.leader = s.scene.add_icosphere(
            "/leader", radius=0.09, color=(245, 161, 26)
        )
        self.labels = [
            s.scene.add_label("/tag" + str(i), text=f"{i + 1} 号") for i in range(4)
        ]
        self.status = s.gui.add_text("巡游", "准备", disabled=True)

    def draw(self, sim, bubbles):
        if not self.server.get_clients():
            return
        self.status.value = (
            f"{sim.plan.form} · {sim.plan.show} {sim.time:.1f}s {sim.fault}"
        )
        # Keep the leader in view without changing any world coordinates in the physics loop.
        yaw = sim.owner[2]
        c, s = math.cos(yaw), math.sin(yaw)
        rot = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        offset = np.array([*sim.owner[:2], 0])
        self.leader.position = (0, 0, 0.30)
        # Gestures use FK on display copies. Never write them into BAM states.
        for i, ((m, d, _, _), view) in enumerate(zip(sim.pack, self.display)):
            view.qpos[:] = d.qpos
            bubble = bubbles[i]
            phase = math.sin(sim.time * 6)
            bend = (
                1.0
                if sim.plan.sitting
                else (0.5 + 0.5 * phase if "crouch" in bubble else 0.0)
            )
            if bubble:
                view.joint("head_pitch").qpos[0] += 0.18 * phase
            for side, sign in [("left", 1), ("right", -1)]:
                view.joint(side + "_hip_pitch").qpos[0] -= sign * 0.32 * bend
                view.joint(side + "_knee").qpos[0] -= sign * 0.64 * bend
                view.joint(side + "_ankle").qpos[0] -= sign * 0.32 * bend
                if "kick_" + side in bubble:
                    view.joint(side + "_hip_pitch").qpos[0] -= sign * 0.38 * abs(phase)
            view.qpos[2] -= 0.025 * bend
            mujoco.mj_forward(m, view)
        pos = (np.stack([v.xpos for v in self.display]) - offset) @ rot.T
        mat = rot @ np.stack([v.xmat.reshape(-1, 3, 3) for v in self.display])
        from scipy.spatial.transform import Rotation

        for i, (tag, pose, bubble) in enumerate(zip(self.labels, sim.poses(), bubbles)):
            body = sim.pack[i][0]
            jaw = body.body("mouth").id
            trunk = body.body("trunk_base").id
            flap = math.sin(sim.time * 16) if bubble and not sim.plan.locked else 0.0
            if bubble:
                mat[i, jaw] = (
                    mat[i, jaw]
                    @ Rotation.from_euler("y", 0.18 * (1 + flap)).as_matrix()
                )
            for wing, sign in zip(self.wings[i], [-1, 1]):
                orientation = (
                    mat[i, trunk]
                    @ Rotation.from_euler("x", sign * (0.65 * flap - 0.2)).as_matrix()
                )
                pivot = pos[i, trunk] + mat[i, trunk] @ np.array(
                    [0.0, sign * 0.054, 0.025]
                )
                wing.position = pivot + orientation @ np.array([0.0, sign * 0.032, 0.0])
                wing.wxyz = np.roll(Rotation.from_matrix(orientation).as_quat(), 1)
            tag.position = (*(rot @ (np.array([*pose[:2], 0]) - offset))[:2], 0.42)
            tag.text = f"{i + 1} 号 {bubble}"
        self.scene.update_from_arrays(pos, mat)


def demo(folder):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder.mkdir(parents=True, exist_ok=True)
    s = Simulation()
    fig, axes = plt.subplots(1, 5, figsize=(18, 5), layout="constrained")
    with (folder / "trace.jsonl").open("w") as log:
        for ax, (key, seconds) in zip(
            axes,
            [
                ("line", 8),
                ("abreast", 24),
                ("vee", 21),
                ("snake", 24),
                ("roll_call", 24),
            ],
        ):
            s.plan.select(key)
            points = []
            pending = cues(s.plan.show) if s.plan.show else []
            for k in range(seconds * 50):
                s.step()
                if s.fault:
                    raise RuntimeError(s.snapshot())
                if k % 5 == 0:
                    points.append(s.poses())
                    print(json.dumps(s.snapshot()), file=log)
                while pending and s.elapsed is not None and pending[0].at <= s.elapsed:
                    print(
                        json.dumps(
                            {"time": s.time, "event": vars(pending.pop(0))},
                            ensure_ascii=False,
                        ),
                        file=log,
                    )
            print(s.snapshot(), pending, flush=True)
            if pending or s.error > 0.2:
                raise RuntimeError("incomplete phase: " + key)
            for i, xy in enumerate(np.array(points).transpose(1, 0, 2)):
                ax.plot(*xy[:, :2].T, lw=1)
                ax.scatter(*xy[-1, :2], s=100)
                ax.annotate(str(i + 1), xy[-1, :2])
            ax.scatter(*s.owner[:2], marker="*", s=180, color="orange")
            ax.set_title(f"{key}  {s.time:.0f}s")
            ax.set_aspect("equal")
            ax.grid(alpha=0.2)
    fig.savefig(folder / "parade.png", dpi=150)
