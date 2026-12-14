"""Draw print-size vector figures from the published CSV summaries."""

from math import log2

import polars as pl
from reportlab.pdfgen.canvas import Canvas

from simulate import OUT, K

BLUE, RED, GRAY = "#125775", "#AC4525", "#485159"
FIG = OUT / "figures"


def start_plot(name: str, title: str, ymax: float, step: float) -> Canvas:
    page = Canvas(str(FIG / f"{name}.pdf"), pagesize=(246, 139), invariant=1)
    page.setTitle(title)
    page.setFont("Helvetica-Bold", 8)
    page.drawString(23, 129, title)
    page.setFont("Helvetica", 8)
    page.setLineWidth(0.35)
    for i in range(round(ymax / step) + 1):
        y = 26 + 91 * i * step / ymax
        page.setStrokeColor("#BAC2C6")
        page.line(23, y, 233, y)
        page.drawRightString(19, y - 2.5, f"{i * step:g}")
    return page


def draw_series(
    page: Canvas, points: list[tuple[float, float]], color: str, *, dashed: bool = False
) -> None:
    page.setLineWidth(1.2)
    page.setStrokeColor(color)
    if dashed:
        page.setDash(3, 2)
    path = page.beginPath()
    path.moveTo(*points[0])
    for point in points[1:]:
        path.lineTo(*point)
    page.drawPath(path)
    page.setDash()


def draw_prices() -> None:
    data = pl.read_csv(OUT / "random_prices.csv")
    page = start_plot("prices", "Probability per tick (%)", 4, 1)
    for key, color in (("bid_mass", BLUE), ("ask_mass", RED)):
        points = [
            (23 + 210 * (x - 1) / (K - 1), 26 + 91 * y * 100 / 4)
            for x, y in data.select("tick", key).iter_rows()
        ]
        draw_series(page, points, color)
    y = 26 + 91 * 100 / (4 * K)
    draw_series(page, [(23, y), (233, y)], GRAY, dashed=True)
    for tick in (1, 21, 41, 61, 81, 101):
        page.drawCentredString(23 + 210 * (tick - 1) / (K - 1), 15, str(tick))
    page.drawCentredString(128, 3, "Price (ticks)")
    page.setFont("Helvetica-Bold", 8)
    for x, y, label, color in (
        (53, 108, "Best bid", BLUE),
        (166, 108, "Best ask", RED),
        (26, 52, "Input", GRAY),
    ):
        page.setFillColor(color)
        page.drawString(x, y, label)
    page.save()


def draw_horizons() -> None:
    data = pl.read_csv(OUT / "random_horizons.csv")
    means = data.group_by("horizon").mean().sort("horizon")
    page = start_plot("alignment", "Signed alignment (%)", 20, 5)
    for key, color in (("alignment", BLUE), ("control", RED)):
        points = [
            (23 + 21 * log2(h), 26 + 91 * y * 5)
            for h, y in means.select("horizon", key).iter_rows()
        ]
        draw_series(page, points, color, dashed=key == "control")
        if key == "alignment":
            page.setFillColor(color)
            for x, y in points:
                page.circle(x, y, 1.7, fill=1, stroke=0)
    page.setFillColor(GRAY)
    for j in range(0, 11, 2):
        page.drawCentredString(23 + 21 * j, 15, str(2**j))
    page.drawCentredString(128, 3, "Horizon (submissions, log scale)")
    page.setFont("Helvetica-Bold", 8)
    page.setFillColor(BLUE)
    page.drawString(54, 74, "Same path")
    page.setFillColor(RED)
    page.drawString(133, 119, "Independent endpoint")
    page.save()


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    draw_prices()
    draw_horizons()
