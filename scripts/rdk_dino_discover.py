import argparse
import asyncio
import json

from mjlab_microduck.rdk_dino.soccer.real_adapter import discover

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("addresses", nargs="*")
    print(json.dumps(asyncio.run(discover(p.parse_args().addresses)), indent=2))
