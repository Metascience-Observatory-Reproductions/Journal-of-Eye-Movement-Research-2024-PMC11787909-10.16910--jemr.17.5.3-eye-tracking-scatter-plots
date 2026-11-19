"""Regenerate the plotted values of Figs 4, 5, 8(b) and 9 of Yu, Xu & Pan, "Understanding consumer
perception and acceptance of AI art through eye tracking and Bidirectional Encoder Representations
from Transformers-based sentiment analysis", Journal of Eye Movement Research 17(5):3 (2024),
DOI 10.16910/jemr.17.5.3 (Europe PMC PMC11787909), from MATLAB's default random stream.

What is compared. The paper prints no numbers for these figures, only the plots. Figs 8(b) and 9 are
vector scatter plots; Fig. 4 is a vector box plot; Fig. 5 is a raster image of four bar charts. The CSVs
hold what can be read from the PDF: marker positions converted to data units with the plot's own tick
marks (extract_markers.py), box-plot statistics, and histogram counts read from the figure.
PDF coordinates carry about 0.003 pt of scatter, so "reproduced" for a position means "within
TOL_PT = 0.006 pt of the generator's value, converted to the axis' data units". Counts must be equal.

The generator. MATLAB's default stream (a fresh session, or rng('default')) is the Mersenne Twister
seeded with 5489. rand takes two 32-bit outputs per double; randi(imax) is floor(imax*rand) + 1;
randn is the Marsaglia-Tsang ziggurat on the same 32-bit outputs (two per try, more on the rare
wedge/tail tries). All three are rebuilt below from NumPy's raw MT19937 outputs; no other library is
used. The program (MATLAB notation) is in the README, "Finding"; PROGRAM below is the same in Python.

Run:  python replay.py      (needs only numpy; exits non-zero unless every claimed value reproduces)
Writes compare.csv.
"""

import csv
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOL_PT = 0.006          # page points: the scatter of PDF coordinates

# ---------------------------------------------------------------- MATLAB's random stream
R_TAIL = 3.6541528853610088        # start of the ziggurat tail (Marsaglia & Tsang, 256 layers)


def _ziggurat_tables():
    M = 2.0 ** 52
    v = R_TAIL * math.exp(-R_TAIL ** 2 / 2) + math.sqrt(math.pi / 2) * math.erfc(R_TAIL / math.sqrt(2))
    w, k, f = [0.0] * 256, [0.0] * 256, [0.0] * 256
    x1 = R_TAIL
    w[255], f[255] = x1 / M, math.exp(-0.5 * x1 * x1)
    k[0], w[0], f[0] = int(x1 * f[255] / v * M), v / f[255] / M, 1.0
    for i in range(254, 0, -1):
        x = math.sqrt(-2 * math.log(v / x1 + f[i + 1]))
        k[i + 1], w[i], f[i] = int(x / x1 * M), x / M, math.exp(-0.5 * x * x)
        x1 = x
    k[1] = 0.0
    return w, k, f


class MatlabStream:
    """rand, randi and randn after rng('default'), read in order from one stream of 32-bit words."""

    def __init__(self, seed=5489, n_words=12400):
        self.words = np.random.RandomState(seed).randint(0, 2 ** 32, size=n_words, dtype=np.uint32)
        self.pos = 0                       # in 32-bit words; a double is two words
        self.tables = _ziggurat_tables()

    @property
    def draws_used(self):                  # stream position in doubles (what the README calls "draw k")
        assert self.pos % 2 == 0
        return self.pos // 2

    def rand(self, n):
        w = self.words[self.pos:self.pos + 2 * n].astype(np.uint64)
        self.pos += 2 * n
        return ((w[0::2] >> np.uint64(5)).astype(float) * 67108864.0 + (w[1::2] >> np.uint64(6)).astype(float)) \
            / 9007199254740992.0

    def randi(self, lo, hi, n):
        return lo + np.floor((hi - lo + 1) * self.rand(n))

    def randn(self, n):
        w, k, f = self.tables
        words = [int(x) for x in self.words[self.pos:self.pos + 3 * n + 400]]
        p = 0

        def nxt():
            nonlocal p
            p += 1
            return words[p - 1]

        def u53():
            a, b = nxt() >> 5, nxt() >> 6
            return (a * 67108864.0 + b) / 9007199254740992.0

        out = np.empty(n)
        for j in range(n):
            while True:
                a, b = nxt(), nxt()
                layer = ((b >> 24) + 1) & 255
                q = (((a >> 3) << 24) | (b & 0xFFFFFF)) - 2 ** 52
                x = q * w[layer]
                if abs(q) < k[layer]:
                    break
                if layer == 0:                                           # tail
                    while True:
                        xx, yy = -math.log(u53()) / R_TAIL, -math.log(u53())
                        if yy + yy >= xx * xx:
                            break
                    x = (R_TAIL + xx) if q > 0 else -(R_TAIL + xx)
                    break
                if f[layer] + u53() * (f[layer - 1] - f[layer]) < math.exp(-0.5 * x * x):
                    break
            out[j] = x
        self.pos += p
        return out


# ---------------------------------------------------------------- the program that draws the plotted values
def program():
    s = MatlabStream()
    G, where = {}, {}

    def note(name, n=None):                 # record where in the stream a value series starts
        where[name] = s.draws_used

    s.rand(1265)                                                  # draws 0-1264: not identified
    note("x9"); G["x9"] = 10 * s.rand(100)                        # Fig. 9(a) x, Visual Behavior Time (seconds)
    note("count"); G["count"] = s.randi(1, 50, 100)               # Fig. 9(b) x, Visual Behavior Count
    note("noise9"); z = s.randn(100)                              # randn(100,1), starts at word 2930
    G["y9"] = 3 * G["x9"] + 0.5 * G["count"] + 2 * z              # Quality Perception Score (9a and 9b)
    note("pos"); G["pos"] = s.randi(70, 100, 30)                  # Fig. 9(c) Positive, Quality Perception Score
    note("neg"); G["neg"] = s.randi(30, 60, 30)                   # Fig. 9(c) Negative
    note("neu"); G["neu"] = s.randi(50, 80, 30)                   # Fig. 9(c) Neutral
    s.rand(5400 - s.draws_used)                                   # draws 1656-5399: not identified
    note("pos_int"); G["pos_int"] = 0.5 + 0.5 * s.rand(64)        # Fig. 5(b) positive sentiment intensity
    note("neg_int"); G["neg_int"] = 0.5 * s.rand(23)              # Fig. 5(c) negative sentiment intensity
    note("neu_int"); G["neu_int"] = 0.4 + 0.2 * s.rand(13)        # Fig. 5(d) neutral sentiment intensity
    note("high"); G["high"] = 5 + s.randn(30)                     # Fig. 4 Perception Score, High complexity
    note("medium"); G["medium"] = 3 + s.randn(30)                 # Medium complexity
    note("low"); G["low"] = 1 + s.randn(30)                       # Low complexity
    s.rand(5793 - s.draws_used)                                   # draws 5591-5792: not identified
    note("x8"); G["x8"] = 10 * s.rand(100)                        # Fig. 8(b) x, Visual Behavior Complexity
    note("noise8"); z = s.randn(100)
    G["y8"] = G["x8"] + 2 * z                                     # Fig. 8(b) y, Acceptance Score
    return G, where, s


def csv_col(name, col):
    return np.array([float(r[col]) for r in csv.DictReader(open(HERE / name))])


def prctile(v, p):
    """MATLAB's prctile / boxplot quartiles: the (i - 0.5)/n rule with linear interpolation."""
    s = np.sort(v)
    return np.interp(p, (np.arange(len(s)) + 0.5) / len(s), s)


def boxplot_stats(v):
    q1, med, q3 = prctile(v, [0.25, 0.5, 0.75])
    iqr = q3 - q1
    s = np.sort(v)
    lo, hi = s[s >= q1 - 1.5 * iqr].min(), s[s <= q3 + 1.5 * iqr].max()
    outliers = s[(s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)]
    return {"whisker_low": lo, "q1": q1, "median": med, "q3": q3, "whisker_high": hi}, outliers


def main():
    G, where, stream = program()
    u_check = np.random.RandomState(5489).random_sample(1365)       # NumPy's own doubles agree with ours
    assert np.array_equal(MatlabStream().rand(1365), u_check)

    # points per axis unit on the page, from the tick marks (extract_markers.py)
    pt = {"fig8b_x": (488.433 - 320.5675) / 10, "fig8b_y": (340.953 - 164.179) / 18,
          "fig9a_x": (288.0045 - 127.9625) / 10, "fig9_y": (338.5735 - 182.5155) / 60,
          "fig9b_x": (498.5325 - 338.4905) / 50, "fig9c_y": (512.8125 - 384.532) / 70,
          "fig4_y": (550.2125 - 389.8215) / 7}
    out, n_ok, n_all, worst = [], 0, 0, {}

    def add(fig, quantity, index, stream_pos, published, generated, tol, scale_key=None):
        nonlocal n_ok, n_all
        d = published - generated
        ok = abs(d) <= tol
        n_ok += ok
        n_all += 1
        if scale_key:
            worst[scale_key] = max(worst.get(scale_key, 0.0), abs(d) * pt[scale_key])
        out.append({"figure": fig, "quantity": quantity, "index": index, "stream_position": stream_pos,
                    "published": repr(float(published)), "generated": repr(float(generated)),
                    "diff": "0" if d == 0 else f"{d:.2e}"})
        return ok

    def positions(fig, quantity, csv_name, col, scale_key, gen, start, per_draw=True):
        # stream_position: the draw (double) that gives the value; for a randn series (per_draw False)
        # the draw at which the randn call starts, as a randn value takes about two 32-bit words
        for i, (p, g) in enumerate(zip(csv_col(csv_name, col), gen)):
            add(fig, quantity, i + 1, start + i if per_draw else start, p, g, TOL_PT / pt[scale_key], scale_key)

    # --- Fig. 9: scatter plots (page 26)
    positions("9(a)", "x: Visual Behavior Time (seconds)", "fig9a_markers.csv", "x", "fig9a_x", G["x9"], where["x9"])
    positions("9(a)", "y: Quality Perception Score", "fig9a_markers.csv", "y", "fig9_y", G["y9"], where["noise9"], per_draw=False)
    positions("9(b)", "x: Visual Behavior Count", "fig9b_markers.csv", "x", "fig9b_x", G["count"], where["count"])
    positions("9(b)", "y: Quality Perception Score", "fig9b_markers.csv", "y", "fig9_y", G["y9"], where["noise9"], per_draw=False)
    for grp, key in (("positive", "pos"), ("negative", "neg"), ("neutral", "neu")):
        positions("9(c)", f"y: Quality Perception Score, {grp}", f"fig9c_{grp}_markers.csv", "y", "fig9c_y", G[key], where[key])
    # --- Fig. 8(b): scatter plot (page 25)
    positions("8(b)", "x: Visual Behavior Complexity", "fig8b_markers.csv", "x", "fig8b_x", G["x8"], where["x8"])
    positions("8(b)", "y: Acceptance Score", "fig8b_markers.csv", "y", "fig8b_y", G["y8"], where["noise8"], per_draw=False)

    # --- Fig. 4: box plots (page 19), 30 values per group
    fig4 = {}
    for r in csv.DictReader(open(HERE / "fig4_boxplots.csv")):
        fig4.setdefault(r["group"], {}).setdefault(r["statistic"], []).append(float(r["value"]))
    for grp, key in (("High", "high"), ("Medium", "medium"), ("Low", "low")):
        st, outl = boxplot_stats(G[key])
        for name, val in st.items():
            add("4", f"{grp}: {name}", 1, where[key], fig4[grp][name][0], val, TOL_PT / pt["fig4_y"], "fig4_y")
        pub_out = sorted(fig4[grp].get("outlier", []))
        assert len(pub_out) == len(outl), f"{grp}: {len(pub_out)} plotted outliers, {len(outl)} generated"
        for i, (p, g) in enumerate(zip(pub_out, outl)):
            add("4", f"{grp}: outlier", i + 1, where[key], p, g, TOL_PT / pt["fig4_y"], "fig4_y")

    # --- Fig. 5: histograms (page 21); counts read from the figure must equal the generated counts
    rows5 = list(csv.DictReader(open(HERE / "fig5_histograms.csv")))
    n_draws = {"Positive": len(G["pos_int"]), "Negative": len(G["neg_int"]), "Neutral": len(G["neu_int"])}
    for i, r in enumerate([r for r in rows5 if r["panel"] == "5(a)"]):
        add("5(a)", f"bar: {r['bin']}", i + 1, "", float(r["count"]), float(n_draws[r["bin"]]), 0.0)
    for panel, key, lo, hi in (("5(b) positive sentiment intensity", "pos_int", 0.5, 1.0),
                               ("5(c) negative sentiment intensity", "neg_int", 0.0, 0.5),
                               ("5(d) neutral sentiment intensity", "neu_int", 0.4, 0.6)):
        counts = np.histogram(G[key], bins=4, range=(lo, hi))[0]
        for r in [r for r in rows5 if r["panel"] == panel]:
            b = int(r["bin"]) - 1
            add(panel[:4], f"bin {r['bin']} [{r['bin_low']}, {r['bin_high']})", b + 1, where[key], float(r["count"]), float(counts[b]), 0.0)

    with open(HERE / "compare.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)

    print("stream: MATLAB default (Mersenne Twister, seed 5489); series start at draw", {k: v for k, v in where.items()})
    print("largest difference in page points, per axis:")
    for k, v in worst.items():
        print(f"  {k:8s} {v:.4f} pt (tolerance {TOL_PT} pt)")
    by_fig = {}
    for r in out:
        by_fig[r["figure"]] = by_fig.get(r["figure"], 0) + 1
    print("values compared per figure:", by_fig)
    print(f"\n{n_ok} of {n_all} claimed values reproduced (positions within {TOL_PT} pt, counts exactly).")
    return 0 if n_ok == n_all else 1


if __name__ == "__main__":
    sys.exit(main())
