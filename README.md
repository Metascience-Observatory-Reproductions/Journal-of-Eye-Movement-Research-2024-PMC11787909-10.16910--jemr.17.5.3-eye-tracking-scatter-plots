# Reproducing data in "Understanding consumer perception and acceptance of AI art through eye tracking and Bidirectional Encoder Representations from Transformers-based sentiment analysis" with a random number generator

**Summary**

- The plotted values of four figures equal the output of MATLAB's default random stream (Mersenne Twister, seed 5489): the scatter plots Fig. 8(b) (page 25) and Fig. 9(a)-(c) (page 26), the box plots of Fig. 4 (page 19) and the histogram counts of Fig. 5 (page 21). **722 values** reproduce: 690 marker positions, 17 box-plot statistics and outliers, 15 counts.
- The recipe is a short program of `rand`, `randi` and `randn` calls (given below); its blocks follow one another in the stream.
- The paper presents these figures as results of an eye-tracking experiment with 100 participants and does not say the values were simulated or generated.
- The paper prints no numbers for these figures, so the comparison is between plots and generator: positions agree within the PDF's coordinate precision (largest difference 0.0058 pt on the page), counts are equal. The screen itself flagged only 29 of Fig. 8(b)'s 100 x values and Fig. 9(a)'s x values.

## Paper

Yu T., Xu J., Pan Y. "Understanding consumer perception and acceptance of AI art through eye tracking and Bidirectional Encoder Representations from Transformers-based sentiment analysis." *Journal of Eye Movement Research* 2024; 17(5): 3. [doi:10.16910/jemr.17.5.3](https://doi.org/10.16910/jemr.17.5.3) · [Europe PMC](https://europepmc.org/article/PMC/PMC11787909).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Figures

The values are plots, not tables. Figs 4, 8(b) and 9 are vector graphics, so every marker, box and whisker position can be read from the PDF (`extract_markers.py`) and converted to data units with the plot's own tick marks; Fig. 5 is a raster image whose bar heights were read off the figure.

- Methods, Experimental ideas: "One hundred participants, aged 18 to 35, were recruited using an online platform to guarantee a varied sample."
- Fig. 9 caption: "Outcome effects of visual behavior and emotional responses on perceived artistic quality". Analysis of perceived artistic quality: "Scatterplot and regression analyses indicate a significant positive correlation between gaze duration and the perception of art quality; specifically, increased gaze duration corresponds to higher ratings of perceived artwork quality by participants."
- Fig. 8 caption: "Relationship of acceptance with emotional type and visual behavior". Consumer acceptance: "Figure 8 (b) illustrates the correlation between consumer acceptance and visual behavior."
- Fig. 4 caption: "Comparison of the effects of different visual behavior patterns on perception". Fig. 5 caption: "Emotional categorization and corresponding intensity distribution".
- Disclosure: none found. There is no data availability statement, no software is named, and "simulated", "synthetic" and "seed" do not occur. The only randomness mentioned is that "participants were randomly assigned to different presentation orders to minimize order effects" (Sample characteristics).

## Finding

The figures are in the style of MATLAB's default plots (the paper does not name its software) and the stream is MATLAB's default one, so the program is given in MATLAB:

```matlab
rng('default');                                 % MATLAB's default stream: Mersenne Twister, seed 5489
rand(1265, 1);                                  % draws 0-1264: not identified
% Fig. 9 (page 26), 100 participants
x9    = 10 * rand(100, 1);                      % (a) Visual Behavior Time (seconds), draws 1265-1364
count = randi([1 50], 100, 1);                  % (b) Visual Behavior Count, draws 1365-1464
y9    = 3 * x9 + 0.5 * count + 2 * randn(100, 1);   % (a), (b) Quality Perception Score; randn from draw 1465
pos   = randi([70 100], 30, 1);                 % (c) Positive, participants 1-30, draws 1566-1595
neg   = randi([30 60], 30, 1);                  % (c) Negative, participants 31-60, draws 1596-1625
neu   = randi([50 80], 30, 1);                  % (c) Neutral, participants 61-90, draws 1626-1655
rand(3744, 1);                                  % draws 1656-5399: not identified
% Fig. 5 (page 21), sentiment intensities
pint  = 0.5 + 0.5 * rand(64, 1);                % (b) positive, draws 5400-5463
nint  = 0.5 * rand(23, 1);                      % (c) negative, draws 5464-5486
tint  = 0.4 + 0.2 * rand(13, 1);                % (d) neutral, draws 5487-5499
% Fig. 4 (page 19), Perception Score, 30 per group; randn from draw 5500
high  = 5 + randn(30, 1);
med   = 3 + randn(30, 1);
low   = 1 + randn(30, 1);
rand(202, 1);                                   % draws 5591-5792: not identified
% Fig. 8(b) (page 25), 100 participants
x8    = 10 * rand(100, 1);                      % Visual Behavior Complexity, draws 5793-5892
y8    = x8 + 2 * randn(100, 1);                 % Acceptance Score; randn from draw 5893
```

- **Ranges.** Fig. 9(a) and 8(b) x are uniform on 0-10; Fig. 9(b) x are whole numbers 1-50; Fig. 9(c) y are whole numbers (30 participants per group) against participant number 1-90. Figs 9(a) and 9(b) share their y values.
- **y values** are linear in earlier draws plus `randn` noise; a free fit gives constants 0.0003, 3.0000, 0.5000, 1.9999 (Fig. 9) and -0.0000, 1.0000, 2.0000 (Fig. 8(b)).
- **Box plots and histograms.** Fig. 4 has 30 values per group (the notch heights give n = 30); its statistics and both outliers equal the generated ones. The Fig. 5 histograms are four equal bins over each range.
- **Stream positions** (0-based draws): 1265-1655, 5400-5590, 5793-5994. Draws 0-1264, 1656-5399 and 5591-5792 are not identified.

Run `python replay.py` (NumPy only; it rebuilds `rand`, `randi` and `randn` from raw Mersenne Twister output). It writes `compare.csv`, exits non-zero on any mismatch and prints:

    722 of 722 claimed values reproduced (positions within 0.006 pt, counts exactly).

## Published vs generated values

"Published" is the value read from the figure (data units from the tick marks); `compare.csv` has all 722, including the Fig. 5 counts.

<table>
<tr><th rowspan="2">marker</th><th colspan="2">9(a) x, time (s)</th><th colspan="2">9(a) y, quality score</th><th colspan="2">9(b) x, count</th><th colspan="2">8(b) x, complexity</th><th colspan="2">8(b) y, acceptance</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>1</td><td>3.625</td><td>3.625</td><td>35.893</td><td>35.894</td><td>42.0</td><td>42.0</td><td>4.350</td><td>4.350</td><td>2.683</td><td>2.683</td></tr>
<tr><td>2</td><td>7.881</td><td>7.881</td><td>29.977</td><td>29.977</td><td>7.0</td><td>7.0</td><td>5.579</td><td>5.579</td><td>3.831</td><td>3.831</td></tr>
<tr><td>3</td><td>7.803</td><td>7.803</td><td>25.432</td><td>25.432</td><td>4.0</td><td>4.0</td><td>6.388</td><td>6.388</td><td>3.188</td><td>3.187</td></tr>
<tr><td>98</td><td>9.509</td><td>9.509</td><td>27.779</td><td>27.778</td><td>1.0</td><td>1.0</td><td>7.084</td><td>7.084</td><td>5.871</td><td>5.871</td></tr>
<tr><td>99</td><td>7.223</td><td>7.223</td><td>39.302</td><td>39.303</td><td>39.0</td><td>39.0</td><td>0.432</td><td>0.432</td><td>-0.116</td><td>-0.115</td></tr>
<tr><td>100</td><td>4.001</td><td>4.001</td><td>32.945</td><td>32.945</td><td>43.0</td><td>43.0</td><td>1.459</td><td>1.459</td><td>3.811</td><td>3.811</td></tr>
</table>

Fig. 9(c), whole-number scores (first and last participant of each group):

<table>
<tr><th rowspan="2">participant</th><th rowspan="2">group</th><th colspan="2">9(c) y, quality score</th></tr>
<tr><th>published</th><th>generated</th></tr>
<tr><td>1</td><td>positive</td><td>82.0</td><td>82.0</td></tr>
<tr><td>30</td><td>positive</td><td>85.0</td><td>85.0</td></tr>
<tr><td>31</td><td>negative</td><td>40.0</td><td>40.0</td></tr>
<tr><td>60</td><td>negative</td><td>60.0</td><td>60.0</td></tr>
<tr><td>61</td><td>neutral</td><td>58.0</td><td>58.0</td></tr>
<tr><td>90</td><td>neutral</td><td>65.0</td><td>65.0</td></tr>
</table>

Fig. 4, box-plot statistics (30 values per group):

<table>
<tr><th rowspan="2">Fig. 4 group</th><th colspan="2">Q1</th><th colspan="2">median</th><th colspan="2">Q3</th><th colspan="2">lower whisker</th><th colspan="2">upper whisker</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>High</td><td>4.241</td><td>4.241</td><td>4.806</td><td>4.806</td><td>5.226</td><td>5.227</td><td>3.396</td><td>3.396</td><td>6.328</td><td>6.329</td></tr>
<tr><td>Medium</td><td>2.185</td><td>2.185</td><td>2.834</td><td>2.834</td><td>3.513</td><td>3.513</td><td>0.957</td><td>0.957</td><td>4.543</td><td>4.543</td></tr>
<tr><td>Low</td><td>0.677</td><td>0.677</td><td>1.530</td><td>1.530</td><td>2.067</td><td>2.067</td><td>-0.914</td><td>-0.914</td><td>2.726</td><td>2.726</td></tr>
</table>

## Figure overlays

Red ring: a plotted point the generator reproduces (a dot, a box-plot statistic or an outlier). Black `+`: the generated value, at the point's own position on the other axis (`python make_overlays.py`). Fig. 5 is a raster image and has no overlay.

![Figure 4: 17 of 17 box-plot values reproduced](overlays/figure_4_overlay.png)

Figure 4 of Yu et al. 2024 (CC BY 4.0), with markers added.

![Figure 8(b): 100 of 100 points reproduced](overlays/figure_8b_overlay.png)

Figure 8(b) of Yu et al. 2024 (CC BY 4.0), with markers added.

![Figure 9: 290 of 290 points reproduced](overlays/figure_9_overlay.png)

Figure 9 of Yu et al. 2024 (CC BY 4.0), with markers added.

![Figure 9(a), close-up: 25 of 25 points reproduced](overlays/figure_9_zoom_9a.png)

Close-up of Figure 9(a) of Yu et al. 2024 (CC BY 4.0), with markers added.

## Supporting observations (`python checks.py`)

1. **Unique position.** Over every start 0-19,999, Fig. 9(a)'s x matches 100 of 100 values only at draw 1265 (next best 1), Fig. 8(b)'s only at 5793 (next best 2), Fig. 9(b)'s only at 1365 (next best 12).
2. **Round constants.** The free fits leave residuals of at most 0.0016 (Fig. 9) and 0.0004 (Fig. 8(b)); the Fig. 4 groups fit means 5, 3, 1 and SD 1 to four decimals.
3. **Blocks in sequence.** `randn(100,1)` from draw 1465 uses 202 words and ends where the next `randi` block starts (1566); three `randn(30,1)` calls from draw 5500 end at 5591.
4. **Regression lines.** The orange lines in Figs 9(a), 9(b) and 8(b) have the slope and intercept of a least-squares fit of the generated values (3.437 and 9.744; 0.578 and 15.236; 0.883 and 0.278); r = 0.769, 0.713, 0.791. The paper reports no coefficients.
5. **Counts that disagree** (printed labels): Fig. 9(c) has 30 participants per sentiment group (90 in all), Fig. 5(a) has 64, 23 and 13 (100). Fig. 6 gives 47, 34, 12, 5 and 2 for the aesthetic categories; summing Fig. 7 over sentiment gives 37, 28, 22, 8 and 5.

## Not explained

- **Draws 0-1264, 1656-5399, 5591-5792 and after 5994.** Fig. 3 (heat maps) and Figs 6, 7 and 8(a) may use some. Fig. 3(a)'s 14 x 14 cells (read from the raster) sum to exactly 1,000 with zeros around the border; pairs of 1,000 uniform draws at starts 0-8,999 do not fill its row and column totals (check 7). Other generators and layouts were not tried, and Figs 6, 7 and 8(a) were not tested.
- **Fig. 9(c) x** are participant numbers 1-90, not stream values; the 31st marker of each colour is the legend sample.
- **Order and origin.** Why the draws are not in figure order, and what drew the first 1,265.
- **Precision.** PDF coordinates scatter by about 0.003 pt; equality at printed digits is not available.

## Open checks

- Earlier versions (thesis, preprint, conference paper) were not searched; this run had no web access.
- Fig. 2 and Fig. 3(b) were not examined; Fig. 5(a)'s counts are compared only with the numbers of draws.

## Technical notes

- Stream positions are 0-based doubles. MATLAB's `rand` takes two 32-bit outputs per double, as NumPy's `random_sample` does; `randi(imax)` equals `floor(imax*rand)+1`; `randn` is the Marsaglia-Tsang ziggurat on the same 32-bit outputs, starting at word 2 x its draw position and using a little over 2 words per value.
- Octave has no MATLAB-equivalent `rng('default')` and a different `randn`; `replay.m` loads `mt19937_seed5489_state.txt` and `randn_at.m` rebuilds MATLAB's `randn` there. Axis calibrations are in `extract_markers.py`.

## Status

- Found with `rngdetect` version 0.1.0 (PDF figure screen, 2026-11-19).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- This repository documents a reproducible numerical match. It does not establish how or why the values entered the figures.

## About this reproduction

This repository documents one paper. A short script reproduces values that the paper
presents as data or results exactly from a standard random-number generator with a
well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
authors probably used that language), so you do not need to trust any detection tool: run
them and compare the output with the published values.

The match was replayed independently and reviewed against the paper's text. The scripts and
this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
cell it reports as reproduced equals the published value, and any published cell that does
not reproduce is listed under "Not explained".

**Reading it.** A reproduced column shows that the published numbers equal a generator's
output. It does not show how they got there. There can be innocent explanations, such as a
placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
anonymisation. The sections above state what the paper says about the values and what is
still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC11787909.1/PMC11787909.1.pdf [page 25], x 'p25-fam0' | `np.random.seed(5489)`, then `320.5680978199997 + 167.86432977087983 * np.random.random_sample(5869)` | `rng('default')`, then `320.5680978199997 + 167.86432977087983 * rand(5869, 1)` | 5858–5868 | 0 of 9 |
| F1B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC11787909.1/PMC11787909.1.pdf [page 25], x 'p25-fam0' | `np.random.seed(5489)`, then `320.56537753625673 + 167.8676384139671 * np.random.random_sample(5811)` | `rng('default')`, then `320.56537753625673 + 167.8676384139671 * rand(5811, 1)` | 5802–5810 | 0 of 8 |
| F1B3 | https://pmc-oa-opendata.s3.amazonaws.com/PMC11787909.1/PMC11787909.1.pdf [page 25], x 'p25-fam0' | `np.random.seed(5489)`, then `320.56627743910843 + 167.86624221969063 * np.random.random_sample(5843)` | `rng('default')`, then `320.56627743910843 + 167.86624221969063 * rand(5843, 1)` | 5834–5842 | 0 of 7 |
| F2B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC11787909.1/PMC11787909.1.pdf [page 26], x 'p26-fam0' | `np.random.seed(5489)`, then `127.9622411772109 + 160.04224219214797 * np.random.random_sample(1365)` | `rng('default')`, then `127.9622411772109 + 160.04224219214797 * rand(1365, 1)` | 1265–1364 | 0 of 99 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **MATLAB.** `rng(seed); rand` gives the same stream as NumPy's `RandomState(seed).random_sample`;
  `rng('default')` is seed 5489. `replay.m` runs in MATLAB and in GNU Octave (Octave loads the
  MT19937 state file).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `fig*_markers.csv`, `fig4_boxplots.csv`, `fitlines.csv` | scatter-plot markers, Fig. 4 statistics and regression lines, read from the PDF |
| `fig5_histograms.csv`, `fig3a_heatmap.csv` | Fig. 5 counts (read off the figure) and the Fig. 3(a) cells (from the raster image) |
| `extract_markers.py` | reads the above from the article PDF in `sources/` (needs PyMuPDF, Pillow) |
| `replay.py` | regenerates every value with NumPy and compares it; exits non-zero on any mismatch |
| `replay.m`, `randn_at.m`, `zig_randn_from_state.m`, `mt19937_seed5489_state.txt` | the same recipe in MATLAB/Octave |
| `checks.py` | consistency checks that need no generator beyond the stream |
| `make_overlays.py`, `overlays/` | draws the reproduced points and generated values on Figs 4, 8(b) and 9 of the article PDF (needs PyMuPDF, matplotlib; run `replay.py` first) |
| `compare.csv` | published, generated (exact) and difference, written by `replay.py` |
| `sources/` | the article PDF; not committed |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, `replay.m` (MATLAB/Octave), and the `compare.csv` they write |

## Run

    pip install -r requirements.txt
    python replay.py
    python checks.py
    python make_overlays.py
    octave --no-gui --quiet replay.m
    cd rngdetect_replay_kit && python replay.py && octave --no-gui --quiet replay.m

**Funding stated.** None in the article.
