% Regenerate the plotted values of Figs 4, 5, 8(b) and 9 of Yu, Xu & Pan, "Understanding consumer
% perception and acceptance of AI art through eye tracking and Bidirectional Encoder Representations
% from Transformers-based sentiment analysis", J Eye Mov Res 17(5):3 (2024), PMC11787909.
% Runs in MATLAB and in GNU Octave.
%
% MATLAB's default generator (a fresh session, or rng('default')) is the Mersenne Twister seeded with
% 5489. Octave has no rng('default'), so the same Mersenne Twister state is loaded from
% mt19937_seed5489_state.txt (624 state words plus the position word, as Octave expects); the first
% two draws are then 0.8147 and 0.9058, MATLAB's well-known first values. Octave's randn is a different
% algorithm, so randn_at.m rebuilds MATLAB's from the state file there (zig_randn_from_state.m).
%
% The CSVs hold what can be read from the PDF (extract_markers.py): marker positions in data units,
% box-plot statistics, histogram counts. PDF coordinates scatter by about 0.003 pt, so a position
% "reproduces" when it is within 0.006 pt of the generated value, in the axis' data units; counts
% must be equal. Same recipe and the same tolerance as replay.py.

if exist('OCTAVE_VERSION', 'builtin')
  rand('state', load('mt19937_seed5489_state.txt'));
else
  rng('default');
end
u = rand(5900, 1);                                   % draw k of the stream is u(k + 1)
tolpt = 0.006;                                       % page points
nok = 0; nall = 0; fig = zeros(1, 4);

% ---- the program: generated values (draw positions are 0-based) -------------------------------------
x9    = 10 * u(1266:1365);                           % draws 1265-1364: Fig. 9(a) Visual Behavior Time
count = 1 + floor(50 * u(1366:1465));                % draws 1365-1464: Fig. 9(b) Visual Behavior Count
y9    = 3 * x9 + 0.5 * count + 2 * randn_at(1465, 100);   % randn from draw 1465: Quality Perception Score
pos   = 70 + floor(31 * u(1567:1596));               % draws 1566-1595: Fig. 9(c) Positive
neg   = 30 + floor(31 * u(1597:1626));               % draws 1596-1625: Negative
neu   = 50 + floor(31 * u(1627:1656));               % draws 1626-1655: Neutral
pint  = 0.5 + 0.5 * u(5401:5464);                    % draws 5400-5463: Fig. 5(b) positive intensity
nint  = 0.5 * u(5465:5487);                          % draws 5464-5486: Fig. 5(c) negative intensity
tint  = 0.4 + 0.2 * u(5488:5500);                    % draws 5487-5499: Fig. 5(d) neutral intensity
high  = 5 + randn_at(5500, 30);                      % Fig. 4 High complexity
med   = 3 + randn_at(5530, 30);                      % Medium
low   = 1 + randn_at(5561, 30);                      % Low
x8    = 10 * u(5794:5893);                           % draws 5793-5892: Fig. 8(b) Visual Behavior Complexity
y8    = x8 + 2 * randn_at(5893, 100);                % Acceptance Score

% ---- compare with the scatter plots (page points per axis unit from the tick marks) ----------------
ptx8 = (488.433 - 320.5675) / 10;  pty8 = (340.953 - 164.179) / 18;
ptx9 = (288.0045 - 127.9625) / 10; pty9 = (338.5735 - 182.5155) / 60;
ptx9b = (498.5325 - 338.4905) / 50; pty9c = (512.8125 - 384.532) / 70;
a = dlmread('fig9a_markers.csv', ',', 1, 0);  b = dlmread('fig9b_markers.csv', ',', 1, 0);
c1 = dlmread('fig9c_positive_markers.csv', ',', 1, 0); c2 = dlmread('fig9c_negative_markers.csv', ',', 1, 0);
c3 = dlmread('fig9c_neutral_markers.csv', ',', 1, 0);  e = dlmread('fig8b_markers.csv', ',', 1, 0);
tests = {abs(a(:,2) - x9) * ptx9, abs(a(:,3) - y9) * pty9, abs(b(:,2) - count) * ptx9b, abs(b(:,3) - y9) * pty9, ...
         abs(c1(:,3) - pos) * pty9c, abs(c2(:,3) - neg) * pty9c, abs(c3(:,3) - neu) * pty9c, ...
         abs(e(:,2) - x8) * ptx8, abs(e(:,3) - y8) * pty8};
for t = 1:numel(tests)
  nok = nok + nnz(tests{t} <= tolpt); nall = nall + numel(tests{t});
end
worst = max(cellfun(@max, tests));

% ---- Fig. 4: box-plot statistics of the three groups (quartiles by the (i - 0.5)/n rule) -------------
pty4 = (550.2125 - 389.8215) / 7;
lines = strsplit(strtrim(fileread('fig4_boxplots.csv')), char(10));
groups = {'High', 'Medium', 'Low'}; data = {high, med, low};
for g = 1:3
  s = sort(data{g}); n = numel(s);
  q = interp1(((1:n)' - 0.5) / n, s, [0.25; 0.5; 0.75]);
  iqr = q(3) - q(1);
  stat.whisker_low = min(s(s >= q(1) - 1.5 * iqr)); stat.q1 = q(1); stat.median = q(2); stat.q3 = q(3);
  stat.whisker_high = max(s(s <= q(3) + 1.5 * iqr));
  outl = s(s < q(1) - 1.5 * iqr | s > q(3) + 1.5 * iqr);
  pubout = [];
  for l = 2:numel(lines)
    f = strsplit(lines{l}, ',', 'CollapseDelimiters', false);
    if ~strcmp(f{1}, groups{g}), continue; end
    v = str2double(f{3});
    if strcmp(f{2}, 'outlier')
      pubout(end+1) = v;
    elseif isfield(stat, f{2})
      nall = nall + 1; nok = nok + (abs(v - stat.(f{2})) * pty4 <= tolpt);
    end
  end
  nall = nall + numel(pubout);
  if numel(pubout) == numel(outl), nok = nok + nnz(abs(sort(pubout(:)) - outl(:)) * pty4 <= tolpt); end
end

% ---- Fig. 5: histogram counts (4 equal bins over the generator's range) and bar heights ---------------
lines = strsplit(strtrim(fileread('fig5_histograms.csv')), char(10));
panels = {'5(b) positive sentiment intensity', pint, 0.5, 1.0; '5(c) negative sentiment intensity', nint, 0, 0.5; ...
          '5(d) neutral sentiment intensity', tint, 0.4, 0.6};
for l = 2:numel(lines)
  f = strsplit(lines{l}, ',', 'CollapseDelimiters', false);
  if strcmp(f{1}, '5(a)')
    n = struct('Positive', numel(pint), 'Negative', numel(nint), 'Neutral', numel(tint));
    nall = nall + 1; nok = nok + (str2double(f{5}) == n.(f{2}));
  else
    for p = 1:3
      if strcmp(f{1}, panels{p, 1})
        w = (panels{p, 4} - panels{p, 3}) / 4;
        cnt = accumarray(min(floor((panels{p, 2} - panels{p, 3}) / w) + 1, 4), 1, [4 1]);
        nall = nall + 1; nok = nok + (str2double(f{5}) == cnt(str2double(f{2})));
      end
    end
  end
end

fprintf('first draws: %.4f %.4f\n', u(1), u(2));
fprintf('largest scatter-plot difference %.4f pt (tolerance %.3f pt)\n', worst, tolpt);
fprintf('%d of %d claimed values reproduced (positions within %.3f pt, counts exactly).\n', nok, nall, tolpt);
