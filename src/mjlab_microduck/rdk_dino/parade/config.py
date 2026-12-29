"""Coordinates in metres. X forward, Y left, positive yaw counterclockwise."""

FORMS = ("line", "abreast", "vee", "square", "circle")
SHOWS = ("roll_call", "wave", "snake", "spin_cheer")
ZERO = (0.0, 0.0, 0.0)
STEP = 0.02
SPACING = 0.55
LEAD = 0.85


def common(parser):
    import os
    from ipaddress import IPv4Address
    from pathlib import Path

    def local(value):
        ip = IPv4Address(value)
        if not ip.is_private or ip.is_unspecified or ip.is_link_local or ip.is_reserved:
            raise ValueError("需使用本地或比赛局域网地址")
        return str(ip)

    parser.add_argument("--host", type=local, default="127.0.0.1")
    parser.add_argument("--http", type=int, default=8096)
    parser.add_argument("--https", type=int, default=8446)
    parser.add_argument("--cert", type=Path)
    parser.add_argument("--key", type=Path)
    parser.add_argument("--models", type=Path, default=os.environ.get("PARADE_MODELS"))
    return local
