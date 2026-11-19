"""Checks on Figs 3-9 of Yu, Xu & Pan (J Eye Movement Research 17(5):3, 2024; PMC11787909) that
need no more than NumPy and the stream rebuilt in replay.py.

1. What the figures hold: points per panel, the legend markers, shared values between panels.
2. Is the stream position unique? Every start position 0-19,999 for the three x series.
3. The constants of the two noisy relations, fitted freely (not forced to round numbers).
4. Fig. 4: notch heights give n; the free fit of mean and SD per group; outliers.
5. The regression lines drawn in the figures against a least-squares fit of the generated values.
6. The stream between the blocks: what is accounted for and what is not.
7. Fig. 3(a), the heat map: counts read from the raster image; a test against uniform draws.
8. The paper's own counts against each other (Figs 5, 6, 7, 8(a), 9(c)).

Run:  python checks.py      (numpy only)
"""

import csv
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

import replay as R

HERE = Path(__file__).resolve().parent
G, where, stream = R.program()


def col(name, c):
    return R.csv_col(name, c)


x9, y9, c9 = col("fig9a_markers.csv", "x"), col("fig9a_markers.csv", "y"), col("fig9b_markers.csv", "x")
y9b = col("fig9b_markers.csv", "y")
x8, y8 = col("fig8b_markers.csv", "x"), col("fig8b_markers.csv", "y")
c9x = np.concatenate([col(f"fig9c_{k}_markers.csv", "x") for k in ("positive", "negative", "neutral")])
c9y = {k: col(f"fig9c_{k}_markers.csv", "y") for k in ("positive", "negative", "neutral")}

print("1. What the figures hold")
print(f"   Fig. 9(a), 9(b), 8(b): {len(x9)}, {len(c9)}, {len(x8)} markers; Fig. 9(c): "
      f"{[len(v) for v in c9y.values()]} markers per group (the 31st marker of each colour is the legend sample)")
print(f"   Fig. 9(b)'s y values equal Fig. 9(a)'s y values: largest difference {np.abs(y9 - y9b).max():.4f}")
print(f"   Fig. 9(c) x values are 1..90 in order: {bool(np.array_equal(np.round(c9x), np.arange(1, 91)))}")
print(f"   Fig. 9(b) x values are whole numbers in 1..50: "
      f"{bool(np.abs(c9 - np.round(c9)).max() < 0.01 and c9.min() >= 1 and c9.max() <= 50)} "
      f"(min {c9.min():.0f}, max {c9.max():.0f}); Fig. 9(c) y values are whole numbers: "
      f"{bool(all(np.abs(v - np.round(v)).max() < 0.01 for v in c9y.values()))}")
print(f"   ranges of the 9(c) y values: " + ", ".join(f"{k} {v.min():.0f}-{v.max():.0f}" for k, v in c9y.items()))

print("\n2. Is the stream position unique? Number of the 100 x values within 0.006 pt of the draws at each start 0-19,999")
u = stream_u = np.random.RandomState(5489).random_sample(20100)
for name, series, scale, lo, hi, kind in (("Fig. 9(a) x", x9, (288.0045 - 127.9625) / 10, 0, 10, "rand"),
                                          ("Fig. 8(b) x", x8, (488.433 - 320.5675) / 10, 0, 10, "rand"),
                                          ("Fig. 9(b) x", c9, (498.5325 - 338.4905) / 50, 1, 50, "randi")):
    g = lo + (hi - lo) * u if kind == "rand" else 1 + np.floor(50 * u)
    W = sliding_window_view(g, 100)[:20000]
    m = (np.abs(W - series) <= R.TOL_PT / scale).sum(1)
    order = np.argsort(-m)
    print(f"   {name}: best start {order[0]} ({m[order[0]]} of 100), next best {m[order[1]]} of 100 (start {order[1]}); "
          f"median over all starts {np.median(m):.0f}")

print("\n3. The two noisy relations, fitted freely to the plotted values with the generated draws")
s = R.MatlabStream(); s.rand(1465); zz = s.randn(100)
A = np.c_[np.ones(100), x9, c9, zz]
co = np.linalg.lstsq(A, y9, rcond=None)[0]
print(f"   Fig. 9(a): y = {co[0]:.4f} + {co[1]:.4f}*x + {co[2]:.4f}*count + {co[3]:.4f}*z   (randn from draw 1465); "
      f"largest residual {np.abs(y9 - A @ co).max():.4f}")
s = R.MatlabStream(); s.rand(5893); zz = s.randn(100)
A = np.c_[np.ones(100), x8, zz]
co = np.linalg.lstsq(A, y8, rcond=None)[0]
print(f"   Fig. 8(b): y = {co[0]:.4f} + {co[1]:.4f}*x + {co[2]:.4f}*z   (randn from draw 5893); "
      f"largest residual {np.abs(y8 - A @ co).max():.4f}")
print("   the fitted constants are 0, 3, 0.5, 2 and 0, 1, 2 to within the PDF's precision")

print("\n4. Fig. 4 box plots")
fig4 = {}
for r in csv.DictReader(open(HERE / "fig4_boxplots.csv")):
    fig4.setdefault(r["group"], {}).setdefault(r["statistic"], []).append(float(r["value"]))
for grp, key, mu in (("High", "high", 5), ("Medium", "medium", 3), ("Low", "low", 1)):
    f = fig4[grp]
    iqr = f["q3"][0] - f["q1"][0]
    n = (1.57 * iqr / (f["notch_high"][0] - f["median"][0])) ** 2
    st, out = R.boxplot_stats(G[key])
    z_stats = np.array([st[k] for k in ("q1", "median", "q3", "whisker_low", "whisker_high")])
    pub = np.array([f[k][0] for k in ("q1", "median", "q3", "whisker_low", "whisker_high")])
    co = np.polyfit(z_stats, pub, 1)
    print(f"   {grp:6s} notch half-height 1.57*IQR/sqrt(n) gives n = {n:.1f}; free fit of the plotted statistics on the "
          f"draws: mean {co[1]:.4f}, SD {co[0]:.4f} (constants used {mu}, 1); plotted outliers {f.get('outlier', [])}; "
          f"generated outliers {np.round(out, 2).tolist()}")

print("\n5. Regression lines drawn in the figures (orange) against least squares on the generated values")
fl = {}
for r in csv.DictReader(open(HERE / "fitlines.csv")):
    fl.setdefault(r["line"], []).append((float(r["x"]), float(r["y"])))
for name, x, y in (("fig8b", G["x8"], G["y8"]), ("fig9a", G["x9"], G["y9"]), ("fig9b", G["count"], G["y9"])):
    L = np.array(fl[name])
    drawn = np.polyfit(L[:, 0], L[:, 1], 1)
    mine = np.polyfit(x, y, 1)
    r_ = np.corrcoef(x, y)[0, 1]
    print(f"   {name}: drawn line slope {drawn[0]:.4f}, intercept {drawn[1]:.4f}; least squares on the generated values "
          f"slope {mine[0]:.4f}, intercept {mine[1]:.4f}; Pearson r = {r_:.3f} (n = {len(x)})")

print("\n6. The stream between the blocks (draw = one double = two 32-bit words)")
used = [("x9", 1265, 1365), ("count", 1365, 1465), ("randn for y9", 1465, 1566), ("pos/neg/neu", 1566, 1656),
        ("Fig. 5 intensities", 5400, 5500), ("Fig. 4 groups (randn)", 5500, 5591), ("x8", 5793, 5893),
        ("randn for y8", 5893, 5995)]
print("   blocks found: " + "; ".join(f"{n} {a}-{b - 1}" for n, a, b in used))
print("   not identified: draws 0-1264 (1265 draws), 1656-5399 (3744), 5591-5792 (202), and everything after 5994")
s = R.MatlabStream(); s.rand(1465); s.randn(100)
print(f"   randn(100,1) from draw 1465 uses {s.pos - 2930} words and ends at draw {s.draws_used} (next block starts at 1566)")
s = R.MatlabStream(); s.rand(5500); [s.randn(30) for _ in range(3)]
print(f"   three randn(30,1) calls from draw 5500 end at draw {s.draws_used} (words {s.pos}); x8 starts at 5793")

print("\n7. Fig. 3(a), the heat map (14 x 14 cells read from the raster image through its colour bar)")
H = np.array([[int(v) for v in r[1:]] for r in list(csv.reader(open(HERE / "fig3a_heatmap.csv")))[1:]])
print(f"   cell values {H.min()}-{H.max()}, sum {H.sum()}; column sums {H.sum(0).tolist()}; row sums {H.sum(1).tolist()}")
cols_, rows_ = H.sum(0), H.sum(1)[1:-1]


def uniform_marginal(v, c):
    """Do the values fall into len(c) equal bins with the counts c, the first and last bin partly filled?"""
    s = np.sort(v)
    n = len(s)
    k0, k1 = c[0], n - c[-1]
    for f1 in (0.1, 0.5, 0.9):
        e1 = s[k0 - 1] + f1 * (s[k0] - s[k0 - 1])
        for f2 in (0.1, 0.5, 0.9):
            e2 = s[k1 - 1] + f2 * (s[k1] - s[k1 - 1])
            edges = e1 + (e2 - e1) / (len(c) - 2) * np.arange(len(c) - 1)
            if (np.diff(np.searchsorted(s, edges)) == c[1:-1]).all():
                return True
    return False


hits = 0
for p in range(0, 9000):
    for x_, y_ in ((u[p:p + 1000], u[p + 1000:p + 2000]), (u[p:p + 2000:2], u[p + 1:p + 2000:2])):
        hits += uniform_marginal(x_, cols_) or uniform_marginal(y_, rows_) or uniform_marginal(x_, rows_) or uniform_marginal(y_, cols_)
print(f"   1,000 uniform draws (rand(1000,1) pairs, consecutive or interleaved) at starts 0-8,999 that fill the 14 columns "
      f"or 12 inner rows with these counts: {hits} starts")

print("\n8. The paper's own counts against each other (read from the printed bar labels and axes)")
fig5a = {"Positive": 64, "Negative": 23, "Neutral": 13}
fig6 = {"Beautiful": 47, "Unique": 34, "Mediocre": 12, "Complex": 5, "Simple": 2}
fig7 = {"Positive": {"Beautiful": 30, "Unique": 20, "Mediocre": 10, "Complex": 3, "Simple": 1},
        "Negative": {"Beautiful": 3, "Unique": 5, "Mediocre": 10, "Complex": 3, "Simple": 2},
        "Neutral": {"Beautiful": 4, "Unique": 3, "Mediocre": 2, "Complex": 2, "Simple": 2}}
fig8a = {"Positive": {"Low": 5, "Medium": 20, "High": 39}, "Negative": {"Low": 7, "Medium": 10, "High": 6},
         "Neutral": {"Low": 8, "Medium": 3, "High": 2}}
print(f"   Fig. 5(a) bars {fig5a} (sum {sum(fig5a.values())}); Fig. 7 sums per sentiment "
      f"{ {k: sum(v.values()) for k, v in fig7.items()} }; Fig. 8(a) sums per sentiment "
      f"{ {k: sum(v.values()) for k, v in fig8a.items()} }")
tot7 = {a: sum(fig7[s_][a] for s_ in fig7) for a in fig6}
print(f"   Fig. 6 frequencies {fig6} (sum {sum(fig6.values())}); the same categories summed over Fig. 7: {tot7} "
      f"(sum {sum(tot7.values())})")
print(f"   Fig. 9(c) shows {[len(v) for v in c9y.values()]} participants per sentiment group (90 in all); "
      f"Fig. 5(a) has {list(fig5a.values())} (100 in all); Fig. 9(a), 9(b), 8(b) have 100 markers each")
