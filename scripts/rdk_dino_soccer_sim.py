import argparse
import threading
from datetime import datetime
from pathlib import Path

from mjlab_microduck.rdk_dino.soccer.sim_arena import run

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seconds", type=float, default=12)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8084)
    a = p.parse_args()
    if a.headless:
        run(a.out, a.seconds)
    else:
        import viser

        server = viser.ViserServer(host=a.host, port=a.port, label="RDK-Dino • 2v2")
        while True:
            again = threading.Event()
            run(
                a.out / datetime.now().strftime("%Y%m%d_%H%M%S"),
                a.seconds,
                False,
                a.host,
                a.port,
                server,
            )
            server.gui.add_button("Replay · 重开仿真").on_click(
                lambda _, again=again: again.set()
            )
            again.wait()
            server.scene.reset()
            server.gui.reset()
