"""Read the marker positions of Fig. 8(b) (PDF page 25) and Fig. 9(a)-(c) (PDF page 26) from the
article PDF and write the transcription CSVs.

Needs PyMuPDF (`pip install pymupdf`) and the article PDF at sources/10.16910--jemr.17.5.3.pdf.
The figures are vector graphics (MATLAB-style scatter plots). Positions are in PDF page points;
each axis is calibrated from the plot's own tick marks (tick centres, in points):
  Fig. 8(b): x 0..10 at 320.5675..488.433 (ticks every 2); y -2..16 at 340.953..164.179 (every 2)
  Fig. 9(a): x 0..10 at 127.9625..288.0045 (every 2);      y 0..60 at 338.5735..182.5155 (every 10)
  Fig. 9(b): x 0..50 at 338.4905..498.5325 (every 10);     y 0..60 as in 9(a)
  Fig. 9(c): x 0..90 at 126.4475..497.018 (every 10);      y 30..100 at 512.8125..384.532 (every 10)
Each Fig. 9(c) group has one extra marker, the legend's sample, which is dropped.

Also written: fitlines.csv (the orange regression lines of Figs 8(b), 9(a), 9(b)), fig4_boxplots.csv (the
box-plot statistics of Fig. 4, page 19; y ticks -1..6 at 550.2125..389.8215 pt) and fig3a_heatmap.csv (the
14 x 14 cell values of the Fig. 3(a) heat map, read from the raster image through its colour bar;
needs Pillow and NumPy).

Run:  python extract_markers.py   (not needed for replay.py or checks.py: the CSVs are committed)
"""
import csv
from pathlib import Path

import fitz

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.16910--jemr.17.5.3.pdf"


def markers(page, rgb):
    """Centres (x, y) in page points of the filled round markers of this fill colour, in drawing order."""
    out = []
    for d in page.get_drawings():
        f = d["fill"]
        if f and d["items"][0][0] == "c" and all(abs(a - b) < 0.006 for a, b in zip(f, rgb)) and len(d["items"]) == 4:
            r = d["rect"]
            out.append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
    return out


def cal(p0, v0, p1, v1):
    return lambda p: v0 + (p - p0) * (v1 - v0) / (p1 - p0)


doc = fitz.open(PDF)
p25, p26 = doc[24], doc[25]
print("page sizes", p25.rect, p26.rect)

PANELS = [
    # name, page, fill colour, x calibration, y calibration, n kept
    ("fig8b", p25, (0.36, 0.89, 0.78), cal(320.5675, 0, 488.433, 10), cal(340.953, -2, 164.179, 16), 100),
    ("fig9a", p26, (0.47, 0.93, 0.90), cal(127.9625, 0, 288.0045, 10), cal(338.5735, 0, 182.5155, 60), 100),
    ("fig9b", p26, (0.36, 0.72, 0.32), cal(338.4905, 0, 498.5325, 50), cal(338.5735, 0, 182.5155, 60), 100),
    ("fig9c_positive", p26, (0.76, 0.18, 0.67), cal(126.4475, 0, 497.018, 90), cal(512.8125, 30, 384.532, 100), 30),
    ("fig9c_negative", p26, (0.88, 0.33, 0.24), cal(126.4475, 0, 497.018, 90), cal(512.8125, 30, 384.532, 100), 30),
    ("fig9c_neutral", p26, (0.18, 0.62, 0.73), cal(126.4475, 0, 497.018, 90), cal(512.8125, 30, 384.532, 100), 30),
]
for name, page, rgb, fx, fy, n in PANELS:
    pts = markers(page, rgb)
    print(f"{name}: {len(pts)} markers of this colour on the page; keeping the first {n}")
    assert len(pts) == n or (name.startswith("fig9c") and len(pts) == n + 1), (name, len(pts))
    rows = [{"marker": i + 1, "x": f"{fx(x):.4f}", "y": f"{fy(y):.4f}", "x_pt": f"{x:.4f}", "y_pt": f"{y:.4f}"}
            for i, (x, y) in enumerate(pts[:n])]
    with open(HERE / f"{name}_markers.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ---- regression lines (orange polylines): one vertex per marker, at the fitted value -------------------
def orange_lines(page):
    out = []
    for d in page.get_drawings():
        if d["type"] == "s" and d["color"] and abs(d["color"][0] - 0.85) < 0.01 and len(d["items"]) > 90:
            out.append([d["items"][0][1]] + [it[2] for it in d["items"]])
    return out


rows = []
for name, L, fx, fy in (("fig8b", orange_lines(p25)[0], PANELS[0][3], PANELS[0][4]),
                        ("fig9a", orange_lines(p26)[0], PANELS[1][3], PANELS[1][4]),
                        ("fig9b", orange_lines(p26)[1], PANELS[2][3], PANELS[2][4])):
    rows += [{"line": name, "vertex": i + 1, "x": f"{fx(p.x):.4f}", "y": f"{fy(p.y):.4f}"} for i, p in enumerate(L)]
with open(HERE / "fitlines.csv", "w", newline="") as f:
    w = csv.DictWriter(f, ["line", "vertex", "x", "y"])
    w.writeheader()
    w.writerows(rows)

# ---- Fig. 4 (page 19): notched box plots of "Perception Score" for High / Medium / Low complexity --------
p19 = doc[18]
Y4 = cal(550.2125, -1, 389.8215, 6)           # y ticks -1 .. 6, tick centres in points
stats = {}
for d in p19.get_drawings():
    if d["type"] != "s":
        continue
    c = tuple(round(v, 2) for v in d["color"])
    r = d["rect"]
    group = "High" if r.x0 < 260 else ("Medium" if r.x0 < 325 else "Low")
    if c == (0.0, 0.0, 1.0):                                   # the notched box: 10 segments
        ys = sorted({round(it[1].y, 3) for it in d["items"]})
        stats.setdefault(group, {})["q3"], stats[group]["q1"] = Y4(ys[0]), Y4(ys[-1])
        stats[group]["notch_hi"], stats[group]["notch_lo"] = Y4(ys[1]), Y4(ys[-2])
    elif c == (1.0, 0.0, 0.0) and len(d["items"]) == 1:        # the median
        stats.setdefault(group, {})["median"] = Y4(d["items"][0][1].y)
    elif c == (0.0, 0.0, 0.0) and len(d["items"]) == 1:        # whisker caps: first the upper, then the lower
        stats.setdefault(group, {}).setdefault("caps", []).append(Y4(d["items"][0][1].y))
    elif c == (1.0, 0.0, 0.0):                                 # a '+' outlier marker (two segments)
        stats.setdefault(group, {}).setdefault("outliers", []).append(Y4((r.y0 + r.y1) / 2))
rows = []
for g in ("High", "Medium", "Low"):
    s = stats[g]
    caps = sorted(s["caps"])
    rows += [{"group": g, "statistic": k, "value": f"{v:.4f}"} for k, v in
             (("whisker_low", caps[0]), ("q1", s["q1"]), ("median", s["median"]), ("q3", s["q3"]),
              ("whisker_high", caps[1]), ("notch_low", s["notch_lo"]), ("notch_high", s["notch_hi"]))]
    rows += [{"group": g, "statistic": "outlier", "value": f"{v:.4f}"} for v in sorted(s.get("outliers", []))]
with open(HERE / "fig4_boxplots.csv", "w", newline="") as f:
    w = csv.DictWriter(f, ["group", "statistic", "value"])
    w.writeheader()
    w.writerows(rows)

# ---- Fig. 3(a) (page 18): heat map of 14 x 14 cells, read from the raster image and its colour bar -------
import numpy as np
from PIL import Image
import io
p18 = doc[17]
imgs = {i["xref"]: i for i in p18.get_image_info(xrefs=True)}
xr = sorted(imgs)
def rgb(xref):
    pix = fitz.Pixmap(doc, xref)
    if pix.n > 3:
        pix = fitz.Pixmap(fitz.csRGB, pix)
    return np.array(Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")).astype(float)
H, C = rgb(xr[0]), rgb(xr[1])[:, 8, :]           # heat map (a) and its colour bar (18 at the top, 0 at the bottom)
h, w, _ = H.shape
cells = np.zeros((14, 14), int)
for i in range(14):
    for j in range(14):
        c = H[int((i + 0.5) * h / 14), int((j + 0.5) * w / 14)]
        cells[i, j] = round(18 * (1 - ((C - c) ** 2).sum(1).argmin() / (h - 1)))
with open(HERE / "fig3a_heatmap.csv", "w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["row_from_top"] + [f"col{j + 1}" for j in range(14)])
    for i in range(14):
        wr.writerow([i + 1] + cells[i].tolist())
print("Fig. 3(a): cells sum", cells.sum())
