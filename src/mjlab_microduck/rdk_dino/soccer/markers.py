"""Generate A4 calibration sheets outside the repository."""

import argparse
from io import BytesIO
from pathlib import Path

import cv2
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

from .onboard_vision import DICT


def generate(out):
    path = Path(out)
    path.mkdir(parents=True, exist_ok=True)
    pdf = Canvas(str(path / "dino-a4.pdf"), pagesize=A4)

    def draw(i, x, y, size):
        data = cv2.imencode(".png", cv2.aruco.generateImageMarker(DICT, i, 960))[
            1
        ].tobytes()
        (path / f"id-{i}.png").write_bytes(data)
        pdf.drawImage(ImageReader(BytesIO(data)), x * mm, y * mm, size * mm, size * mm)

    for i, color in [(10, "red"), (11, "blue")]:
        pdf.setFillColor(color)
        pdf.rect(5 * mm, 38 * mm, 200 * mm, 220 * mm, fill=1, stroke=0)
        pdf.setFillColor("white")
        pdf.rect(13 * mm, 56 * mm, 184 * mm, 184 * mm, fill=1, stroke=0)
        draw(i, 25, 68, 160)
        pdf.setFillColor("black")
        pdf.setFont("Helvetica-Bold", 20)
        pdf.drawCentredString(105 * mm, 268 * mm, f"{color.upper()} GOAL   /   ID {i}")
        pdf.drawCentredString(105 * mm, 20 * mm, "160 mm    |    Print at 100%")
        pdf.showPage()
    for i in range(4):
        x, y = 28 + 96 * (i % 2), 185 - 110 * (i // 2)
        draw(i, x, y, 55)
        pdf.drawString(x * mm, (y - 12) * mm, f"Robot {i}   /   55 mm")
    pdf.drawString(
        28 * mm,
        32 * mm,
        "DICT_4X4_50    /    Leave 8 mm white borders    /    Actual size",
    )
    pdf.line(28 * mm, 20 * mm, 128 * mm, 20 * mm)
    pdf.drawString(28 * mm, 13 * mm, "100 mm")
    pdf.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    generate(parser.parse_args().out)
