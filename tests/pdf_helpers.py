import io

from reportlab.pdfgen import canvas


def make_pdf(pages: list[list[str]], title: str = "") -> bytes:
    """Build a PDF in memory. Each page is a list of lines."""
    buf = io.BytesIO()
    pdf = canvas.Canvas(buf)
    pdf.setTitle(title)
    for lines in pages:
        for i, line in enumerate(lines):
            pdf.drawString(72, 720 - i * 20, line)
        pdf.showPage()
    pdf.save()
    return buf.getvalue()
