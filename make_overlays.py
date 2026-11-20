"""Overlay the generated values on Figs 4, 8(b) and 9 of the article PDF.

For each figure: left, the figure as published; right, the same figure with
  - every plotted point that replay.py reproduces circled in red (a scatter-plot dot, a box-plot
    statistic or outlier),
  - the generated value drawn as a black cross at the point's own position on the other axis and the
    generated value's position on the matched axis (both axes for the dots whose x is also generated),
  - any extracted point that is not reproduced circled in grey (none at present),
  - each reproduced series labelled with its stream positions and constants.

Writes overlays/figure_4_overlay.png, figure_8b_overlay.png, figure_9_overlay.png and the close-up
overlays/figure_9_zoom_9a.png. (Fig. 5 is a raster image: no points to mark.)
Needs PyMuPDF, NumPy and matplotlib. Run replay.py first: it writes compare.csv.
"""
import csv
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.16910--jemr.17.5.3.pdf"
OUT = HERE / "overlays"
ZOOM = 6            # render scale (pixels per pt)
TOL_PT = 0.006      # as in replay.py: a position is reproduced within 0.006 pt of the generator's value
RING = 3.5          # ring radius (pt on the page); the dots are 4.76 pt across
RED, GREY = "#d62728", "0.55"
GEN = "MATLAB rng('default'); rand, randi, randn"

# Fig. 4 y axis (page 19): ticks -1..6 at these tick centres in points (extract_markers.py)
FIG4_Y = (550.2125, -1.0, 389.8215, 6.0)

# scatter-plot panels: name, markers CSV, compare.csv figure + quantity of x and y (None: x is not generated)
PANELS = {
    "fig8b": ("fig8b_markers.csv", "8(b)", "x: Visual Behavior Complexity", "y: Acceptance Score"),
    "fig9a": ("fig9a_markers.csv", "9(a)", "x: Visual Behavior Time (seconds)", "y: Quality Perception Score"),
    "fig9b": ("fig9b_markers.csv", "9(b)", "x: Visual Behavior Count", "y: Quality Perception Score"),
    "fig9c_positive": ("fig9c_positive_markers.csv", "9(c)", None, "y: Quality Perception Score, positive"),
    "fig9c_negative": ("fig9c_negative_markers.csv", "9(c)", None, "y: Quality Perception Score, negative"),
    "fig9c_neutral": ("fig9c_neutral_markers.csv", "9(c)", None, "y: Quality Perception Score, neutral"),
}


def read_compare():
    return {(r["figure"], r["quantity"], int(r["index"])): r for r in csv.DictReader(open(HERE / "compare.csv"))}


def panel_markers(name, cmp):
    """One dict per marker: page position (x, y), generated position (gx, gy), reproduced flag, group."""
    csv_name, fig, qx, qy = PANELS[name]
    rows = list(csv.DictReader(open(HERE / csv_name)))
    fit = {}
    for ax in "xy":      # page position (pt) as a straight line in the axis value, from the CSV's own columns
        v = [float(r[ax]) for r in rows]
        p = [float(r[ax + "_pt"]) for r in rows]
        fit[ax] = np.polyfit(v, p, 1)
    out = []
    for r in rows:
        i = int(r["marker"])
        m = {"panel": name, "fig": fig, "i": i, "x": float(r["x_pt"]), "y": float(r["y_pt"]), "ok": True}
        c = cmp[(fig, qy, i)]
        m["gy"] = np.polyval(fit["y"], float(c["generated"]))
        m["ok"] &= abs(float(c["diff"])) <= TOL_PT / abs(fit["y"][0])
        m["pos_y"] = int(c["stream_position"])
        if qx:
            c = cmp[(fig, qx, i)]
            m["gx"] = np.polyval(fit["x"], float(c["generated"]))
            m["ok"] &= abs(float(c["diff"])) <= TOL_PT / abs(fit["x"][0])
            m["pos_x"] = int(c["stream_position"])
        else:
            m["gx"] = m["x"]        # Fig. 9(c) x: participant number, not a generated value
        m["dev"] = max(abs(m["gy"] - m["y"]), abs(m["gx"] - m["x"]))
        out.append(m)
    return out


def render(page, clip):
    pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), clip=clip)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]


def draw(page, clip, marks, title, labels, name, footer, left_title, ring=RING, plus=None, wide=6.0, dpi=170,
         legend_note="generated value"):
    """Two panels of the same crop of the page; marks are dicts with x, y, gx, gy, ok."""
    img = render(page, clip)
    w_in = wide
    h_in = wide * clip.height / clip.width
    fig, axes = plt.subplots(1, 2, figsize=(2 * w_in + 0.2, h_in + 0.95), dpi=dpi)
    for ax in axes:
        ax.imshow(img, extent=[clip.x0, clip.x1, clip.y1, clip.y0], interpolation="lanczos")
        ax.set_xlim(clip.x0, clip.x1)
        ax.set_ylim(clip.y1, clip.y0)
        ax.axis("off")
    axes[0].set_title(left_title, fontsize=10)
    axes[1].set_title(title, fontsize=9.5)
    ax = axes[1]
    pt = w_in * 72 / clip.width                      # matplotlib points per page point
    ok = [m for m in marks if m["ok"]]
    bad = [m for m in marks if not m["ok"]]
    s_ring = (2 * ring * pt) ** 2
    s_plus = (2 * ring * 0.8 * pt) ** 2 if plus is None else plus
    if bad:
        ax.scatter([m["x"] for m in bad], [m["y"] for m in bad], s=s_ring, facecolors="none", edgecolors=GREY,
                   linewidths=0.8)
    ax.scatter([m["x"] for m in ok], [m["y"] for m in ok], s=s_ring, facecolors="none", edgecolors=RED, linewidths=0.9)
    ax.scatter([m["gx"] for m in ok], [m["gy"] for m in ok], s=s_plus, marker="+", color="black", linewidths=0.8)
    for (x, y, text) in labels:
        ax.text(x, y, text, ha="center", va="center", fontsize=5.2, color=RED, linespacing=1.15,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=RED, lw=0.4, alpha=0.92))
    handles = [Line2D([], [], ls="", marker="o", mfc="none", mec=RED, label="published point, reproduced"),
               Line2D([], [], ls="", marker="+", color="black", label=legend_note)]
    if bad:
        handles.append(Line2D([], [], ls="", marker="o", mfc="none", mec=GREY, label="extracted point, not reproduced"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8, frameon=False)
    fig.text(0.5, 0.048, footer, ha="center", fontsize=7.5, color="0.3")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.935, bottom=0.1, wspace=0.02)
    fig.savefig(OUT / name)
    plt.close(fig)


def clip_to(page, xs, ys, l, r, t, b):
    return fitz.Rect(max(min(xs) - l, 0), max(min(ys) - t, 0), min(max(xs) + r, page.rect.width),
                     min(max(ys) + b, page.rect.height))


def fig4_marks(doc, cmp):
    """Fig. 4 (page 19): box-plot statistics and outliers; ring at the published position, cross at the generated one."""
    page = doc[18]
    v0, a0, v1, a1 = FIG4_Y
    to_pt = lambda v: v0 + (v - a0) * (v1 - v0) / (a1 - a0)
    centre = {}                                        # box centre x per group, from the blue notched boxes
    for d in page.get_drawings():
        if d["type"] == "s" and tuple(round(c, 2) for c in d["color"]) == (0.0, 0.0, 1.0):
            r = d["rect"]
            centre["High" if r.x0 < 260 else ("Medium" if r.x0 < 325 else "Low")] = (r.x0 + r.x1) / 2
    pub = {}
    for r in csv.DictReader(open(HERE / "fig4_boxplots.csv")):
        pub.setdefault(r["group"], {}).setdefault(r["statistic"], []).append(float(r["value"]))
    marks = []
    for (fig, q, idx), c in cmp.items():
        if fig != "4":
            continue
        grp, stat = q.split(": ")
        published = sorted(pub[grp][stat])[idx - 1]
        gen = float(c["generated"])
        ok = abs(float(c["diff"])) <= TOL_PT / abs((v1 - v0) / (a1 - a0))
        marks.append({"fig": "4", "group": grp, "stat": stat, "x": centre[grp], "y": to_pt(published),
                      "gx": centre[grp], "gy": to_pt(gen), "ok": ok, "pos": int(c["stream_position"]),
                      "dev": abs(to_pt(gen) - to_pt(published))})
    return page, marks


def main():
    OUT.mkdir(exist_ok=True)
    cmp = read_compare()
    doc = fitz.open(PDF)
    page25, page26 = doc[24], doc[25]
    M = {n: panel_markers(n, cmp) for n in PANELS}

    # ------------------------------------------------------------------ Fig. 8(b), page 25
    f8 = M["fig8b"]
    clip = clip_to(page25, [m["x"] for m in f8], [m["y"] for m in f8], 33, 20, 40, 31)
    px, py = np.mean([m["x"] for m in f8]), clip.y0 + 9
    n_ok = sum(m["ok"] for m in f8)
    draw(page25, clip, f8,
         f"Figure 8(b): {n_ok} of {len(f8)} dots reproduced by {GEN}",
         [(px, py, f"x: draws {f8[0]['pos_x']}-{f8[-1]['pos_x']}, 10 u   |   "
                   f"y: randn from draw {f8[0]['pos_y']}, x + 2 z")],
         "figure_8b_overlay.png",
         f"max |published - generated| in this figure: {max(m['dev'] for m in f8):.4f} pt on the page "
         f"(x and y of {n_ok} dots)",
         "Figure 8(b) as published")

    # ------------------------------------------------------------------ Fig. 9, page 26
    f9 = [m for n in ("fig9a", "fig9b", "fig9c_positive", "fig9c_negative", "fig9c_neutral") for m in M[n]]
    clip = clip_to(page26, [m["x"] for m in f9], [m["y"] for m in f9], 34, 20, 22, 36)
    a, b = M["fig9a"], M["fig9b"]
    pos, neg, neu = M["fig9c_positive"], M["fig9c_negative"], M["fig9c_neutral"]
    cen = lambda L: np.mean([m["x"] for m in L])
    bot = lambda L: max(m["y"] for m in L)
    top = lambda L: min(m["y"] for m in L)
    labels = [
        (cen(a) + 25, bot(a) - 14, f"x: draws {a[0]['pos_x']}-{a[-1]['pos_x']}, 10 u\n"
                                   f"y: randn from draw {a[0]['pos_y']}\n3 x(a) + 0.5 count(b) + 2 z"),
        (max(m['x'] for m in b) - 33, bot(b) - 2, f"x: draws {b[0]['pos_x']}-{b[-1]['pos_x']}, randi 1-50\n"
                                   f"y: same as (a)"),
        (cen(pos), bot(pos) + 40, f"draws {pos[0]['pos_y']}-{pos[-1]['pos_y']}\nrandi 70-100"),
        (cen(neg), top(neg) - 28, f"draws {neg[0]['pos_y']}-{neg[-1]['pos_y']}\nrandi 30-60"),
        (cen(neu) + 10, bot(neu) + 24, f"draws {neu[0]['pos_y']}-{neu[-1]['pos_y']}\nrandi 50-80"),
    ]
    n_ok = sum(m["ok"] for m in f9)
    nrows = sum(1 for k in cmp if k[0] in ("9(a)", "9(b)", "9(c)"))
    draw(page26, clip, f9,
         f"Figure 9: {n_ok} of {len(f9)} dots reproduced by {GEN}",
         labels, "figure_9_overlay.png",
         f"max |published - generated| in this figure: {max(m['dev'] for m in f9):.4f} pt on the page "
         f"({nrows} values: 9(a) x, y; 9(b) x, y; 9(c) y)",
         "Figure 9 as published")

    # close-up of the crowded right part of Fig. 9(a), to show the crosses sit on the dots
    za = [m for m in a if m["x"] > cen(a) + 40 and m["y"] < top(a) + 90]
    zc = clip_to(page26, [m["x"] for m in za], [m["y"] for m in za], 9, 9, 9, 9)
    za = [m for m in a if zc.x0 + 5 < m["x"] < zc.x1 - 5 and zc.y0 + 5 < m["y"] < zc.y1 - 5]   # every dot in view
    draw(page26, zc, za,
         f"Figure 9(a), close-up: {sum(m['ok'] for m in za)} of {len(za)} dots reproduced",
         [], "figure_9_zoom_9a.png",
         f"max |published - generated| here: {max(m['dev'] for m in za):.4f} pt on the page",
         "Figure 9(a), close-up, as published", ring=3.3, wide=3.6, dpi=200)

    # ------------------------------------------------------------------ Fig. 4, page 19
    page19, f4 = fig4_marks(doc, cmp)
    clip = clip_to(page19, [m["x"] for m in f4], [m["y"] for m in f4], 85, 85, 21, 34)
    starts = {g: next(m["pos"] for m in f4 if m["group"] == g) for g in ("High", "Medium", "Low")}
    const = {"High": 5, "Medium": 3, "Low": 1}
    cx = {g: next(m["x"] for m in f4 if m["group"] == g) for g in starts}
    labels = [(cx[g], clip.y0 + 7, f"{g}: randn from draw {starts[g]}\n{const[g]} + z (30 values)") for g in starts]
    n_ok = sum(m["ok"] for m in f4)
    draw(page19, clip, f4,
         f"Figure 4: {n_ok} of {len(f4)} box-plot values reproduced by MATLAB rng('default'); randn",
         labels, "figure_4_overlay.png",
         f"max |published - generated| in this figure: {max(m['dev'] for m in f4):.4f} pt on the page "
         "(whiskers, quartiles, medians, outliers; notches are not compared)",
         "Figure 4 as published", ring=2.8)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
