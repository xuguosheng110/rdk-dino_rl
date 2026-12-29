"""Local-only hardware arming. Restart the observer to recover from emergency stop."""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import aiohttp

from mjlab_microduck.rdk_dino.parade.config import common
from mjlab_microduck.rdk_dino.parade.real_adapter import Fleet
from mjlab_microduck.rdk_dino.parade.showcase import Plan
from mjlab_microduck.rdk_dino.parade.vision import Cameras, calibration
from mjlab_microduck.rdk_dino.parade.voice import Speech
from mjlab_microduck.rdk_dino.parade.web_console import Console


async def main(args):
    if args.camera is not None and not args.calibration:
        raise ValueError("缺少四角标定")
    H = (
        calibration(**json.loads(args.calibration.read_text()))
        if args.calibration
        else None
    )
    cameras = Cameras(args.ips, args.fx, args.badge, args.camera, H)
    plan = Plan()
    plan.select("hold")
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=6)) as session:
        fleet = Fleet(
            session, ["http://" + host + ":8081" for host in args.ips], cameras, plan
        )
        console = Console(plan, Speech(args.models), fleet=fleet)
        await fleet.connect()
        jobs = [asyncio.create_task(j) for j in cameras.jobs(session)]
        runner = await console.serve(args)
        try:
            if args.unlock:
                if not sys.stdin.isatty():
                    raise RuntimeError("需要本地交互终端")
                confirm = await asyncio.to_thread(
                    input, "确认净空、四机、ToF、遥测及网页在线，输入 ARM FOUR 解锁："
                )
                if confirm == "ARM FOUR" and time.monotonic() - fleet.heartbeat < 1.0:
                    await fleet.arm_local()
                else:
                    raise RuntimeError("未确认或控制台离线")
            while True:
                start = time.monotonic()
                await fleet.tick()
                await asyncio.sleep(max(0.001, 0.04 - time.monotonic() + start))
        finally:
            console.shutdown()
            await fleet.close()
            for job in jobs:
                job.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)
            await runner.cleanup()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    local = common(p)
    p.add_argument("--ips", nargs=4, required=True, type=local)
    p.add_argument("--fx", type=float, required=True, help="相机水平焦距，像素")
    p.add_argument("--badge", action="store_true")
    p.add_argument("--camera", type=int)
    p.add_argument("--calibration", type=Path)
    p.add_argument("--unlock", action="store_true")
    asyncio.run(main(p.parse_args()))
