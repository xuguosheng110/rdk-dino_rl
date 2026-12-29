"""Interactive Viser rehearsal or headless event recording."""

import argparse
import asyncio
import time
from pathlib import Path

from mjlab_microduck.rdk_dino.parade.config import STEP, common
from mjlab_microduck.rdk_dino.parade.sim_parade import Simulation, Stage, demo
from mjlab_microduck.rdk_dino.parade.voice import Speech
from mjlab_microduck.rdk_dino.parade.web_console import Console


async def main(args):
    sim = Simulation()
    console = Console(sim.plan, Speech(args.models), sim=sim)
    stage = Stage(sim, args.host, args.viser)
    runner = await console.serve(args)
    frame = 0
    try:
        while True:
            start = time.monotonic()
            sim.step()
            if frame % 5 == 0:
                stage.draw(sim, console.bubbles())
            frame += 1
            await asyncio.sleep(max(0.001, STEP - time.monotonic() + start))
    finally:
        console.shutdown()
        stage.server.stop()
        await runner.cleanup()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    common(p)
    p.add_argument("--demo", type=Path)
    p.add_argument("--viser", type=int, default=8085)
    args = p.parse_args()
    if args.demo:
        demo(args.demo)
    else:
        asyncio.run(main(args))
