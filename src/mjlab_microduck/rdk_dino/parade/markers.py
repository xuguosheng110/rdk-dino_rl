"""A4 at 100% scale. The black square is exactly 100 mm across."""

from io import BytesIO

import cv2
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

IDS = (20, 21, 22, 23, 0, 1, 2, 3)
BOOK = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def sheet(path):
    pdf = canvas.Canvas(str(path), pagesize=A4)
    for i in IDS:
        role = "LEADER" if i == 20 else f"BACK {i - 20}" if i > 20 else f"TOP {i + 1}"
        pdf.setFont("Helvetica-Bold", 24)
        pdf.drawCentredString(105 * mm, 245 * mm, f"DINO    /    {role}    /    ID {i}")
        pic = cv2.aruco.generateImageMarker(BOOK, i, 600)
        raw = cv2.imencode(".png", pic)[1].tobytes()
        pdf.drawImage(ImageReader(BytesIO(raw)), 55 * mm, 98 * mm, 100 * mm, 100 * mm)
        pdf.setFont("Helvetica", 13)
        pdf.drawCentredString(105 * mm, 218 * mm, "^  FORWARD (TOP)   /   UP (BACK)")
        pdf.drawCentredString(
            105 * mm, 74 * mm, "4x4_50   /   100 mm   /   PRINT AT ACTUAL SIZE"
        )
        pdf.showPage()
    pdf.save()


if __name__ == "__main__":
    import sys

    sheet(sys.argv[1])
