import argparse
from pathlib import Path

from aiohttp import web

from mjlab_microduck.rdk_dino.soccer.web_console import application

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--sim", type=Path)
    source.add_argument("--camera")
    parser.add_argument(
        "--robots", nargs=4, help="explicit opt-in, IDs 0 to 3; local SIGUSR1 required"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8095)
    parser.add_argument("--timeout", type=float, default=14)
    parser.add_argument("--hz", type=float, default=6)
    parser.add_argument("--rotation", type=int, choices=[0, 90, 180, 270], default=0)
    parser.add_argument("--kick", action="store_true")
    args = parser.parse_args()
    web.run_app(application(args), host=args.host, port=args.port)
