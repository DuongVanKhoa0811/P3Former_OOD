"""Figures and summary.md of the center/boundary analysis (Part B).

It reads the outputs that ``center_boundary.py`` left in ``CB_DIR``
(``hist.npz``, ``splits.tsv``, ``metrics.tsv``, ``bootstrap.tsv``,
``verdict.tsv``, ``checks.md`` and ``meta.json``) and changes nothing of them.
It writes, for each of the three sets (Test, Cetran, and Test + Cetran), as
PNG (150 dpi) and PDF, under ``CB_DIR/plots/``:

* ``plots/<set>/<NN>_<score>``: one figure per score, NN being its 2-digit
  position in score order (00 flat-msp, 01 flat-energy, 02... the splits). Two
  panels, center and boundary points, share their x range. Each draws the ID
  density (blue) and the OOD density (red) of the score, and its title gives J,
  both KL divergences, AUROC, AP and FPR@95 of that panel, as ``metrics.tsv``
  has them. The x axis is log10 g or log10 u for a split or the flat MSP, and
  Energy for the flat Energy;
* ``plots/<set>/summary``: one row per score, the references first. A dumbbell
  of the center value (filled) against the boundary value (open) for AUROC and
  for J, each with the 95% interval of the difference (center minus boundary)
  as text, and the verdict on the set at the far right (C center, B boundary,
  a dot for unclear);
* ``plots/<set>/profile``: AUROC against the distance to the nearest point of
  another label. A thin grey line per split, the flat MSP bold and black, the
  flat Energy bold and dashed, and a dashed vertical line at the 0.5 m cut
  between boundary and center.

It also writes ``summary.md``: the checks, the verdict counts, one table per
set, the distance profile (the AUROC and the J of every score in every band of
the distance) and some templated facts. The facts are counts taken from the
tables. The reading of them is written by hand in the experiment record, so
that a re-run of this tool never overwrites it.

The figures draw the fine histograms of ``hist.npz`` in coarser display bins.
g and u keep one display bin per tenth of a decade of log10 below 0.01 and
about ten per decade above it, Energy keeps bins of 0.1. The fine bin
[0, 1e-40) of g and u is not drawn: its ID and OOD shares are written in the
corner of the panel. Every curve is a density per unit of x, divided by the
point count of its own region and label, so the area under it is 1 minus that
share.

``hist.npz`` and the tables must come from one run: the tool refuses a folder
whose score list differs between files, or whose ``metrics.tsv`` counts other
points than ``hist.npz`` holds. A figure that an earlier run left in
``plots/<set>/`` is removed before the new ones are drawn; other files there
are left alone.

Run from the repo root:
    python tools/center_boundary/plot_center_boundary.py [CB_DIR]
CB_DIR defaults to work_dirs/p3former_2xb1_3x_dso_ood_dump/center_boundary.
"""
import argparse
import csv
import functools
import json
import os
import os.path as osp
import sys
import textwrap
import time
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

_HERE = osp.dirname(osp.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, osp.dirname(_HERE))
sys.path.insert(0, osp.dirname(osp.dirname(_HERE)))

import center_boundary as CB  # noqa: E402
import center_boundary_stats as S  # noqa: E402

DEFAULT_CB_DIR = 'work_dirs/p3former_2xb1_3x_dso_ood_dump/center_boundary'
# The files of a finished analysis; meta.json is the last one it writes.
REQUIRED_FILES = ('hist.npz', 'splits.tsv', 'metrics.tsv', 'bootstrap.tsv',
                  'verdict.tsv', 'checks.md', 'meta.json')
SET_NAMES = {'test': 'Test', 'cetran': 'Cetran',
             'test_cetran': 'Test + Cetran'}
REGIONS = ('center', 'boundary')
REFERENCES = ('flat-msp', 'flat-energy')
DESCRIPTIONS = {'flat-msp': 'flat MSP, u = 1 − max p',
                'flat-energy': 'flat Energy, −logsumexp(z)'}
X_LABELS = {'g': 'log10 g,  g = min(P_A, P_B)  (higher = more OOD)',
            'u': 'log10 u,  u = 1 − max p  (higher = more OOD)',
            'energy': 'Energy = −logsumexp(z)  (higher = more OOD)'}
VERDICT_LETTERS = {'center': 'C', 'boundary': 'B', 'unclear': '·'}
CHECKS_TITLE = '# Center/boundary checks'
SWEEP_HEADING = '## Against the sweep logs'
CLOSING = 'The interpretation is in the experiment record.'

DPI = 150
ID_COLOUR, OOD_COLOUR = 'tab:blue', 'tab:red'
INK = '0.15'  # text and the marks of the summary figure
MUTED = '0.45'
GRID = '0.9'
TAIL = 1e-4  # the x range of a score figure leaves out this share at each end
SUPTITLE_WIDTH = 130  # characters per line of a figure title
STYLE = {'font.size': 9, 'axes.labelsize': 9, 'axes.edgecolor': '0.35',
         'axes.labelcolor': INK, 'text.color': INK, 'xtick.color': '0.3',
         'ytick.color': '0.3', 'axes.titlesize': 9, 'legend.fontsize': 9}


# ------------------------------------------------------------ display bins
@functools.lru_cache(maxsize=None)
def _display_cuts(kind: str) -> np.ndarray:
    """The cuts, as fine bin indices, of the display bins of a score kind.

    They run from 0 to the number of fine bins, strictly increasing, and are
    read-only (the result is cached).

    * ``'energy'``: every 20 fine bins, so bins of 0.1.
    * ``'g'`` and ``'u'``: cut 0 and cut 1 close the bin [0, 1e-40), which the
      curve leaves out. Then every 10 fine log bins up to 0.01, which is a
      tenth of a decade each, and above 0.01 the fine edge nearest to
      10^(-2 + k/10) for k = 1, 2, ... until the top of the axis (0.5 for g,
      1.0 for u) is reached, where the last bin ends.
    """
    edges = S.fine_edges(kind)
    n_bins = len(edges) - 1
    if kind == 'energy':
        cuts = np.arange(0, n_bins + 1, 20)
    else:
        knee = int(np.searchsorted(edges, 0.01))  # the fine edge 0.01
        n_steps = int(np.ceil(10 * (np.log10(edges[-1]) + 2)))
        targets = 10.0 ** (-2 + np.arange(1, n_steps + 1) / 10)
        above = np.clip(np.searchsorted(edges, targets), knee + 1, n_bins)
        below = above - 1
        nearest = np.where(targets - edges[below] < edges[above] - targets,
                           below, above)
        cuts = np.unique(np.concatenate([
            [0], np.arange(1, knee + 1, 10), nearest, [knee, n_bins]]))
    cuts = cuts.astype(np.int64)
    cuts.flags.writeable = False
    return cuts


def display_density(hist: np.ndarray,
                    kind: str) -> Tuple[np.ndarray, np.ndarray, float]:
    """The density of a fine histogram in display bins: ``(x, y, bottom)``.

    ``hist`` holds the counts of the fine bins of ``kind`` (``'g'``, ``'u'``
    or ``'energy'``, see ``center_boundary_stats.fine_edges``). With n display
    bins:

    * ``x`` has the n + 1 display edges, in log10 for g and u and as they are
      for Energy;
    * ``y`` has the n densities per unit of x, each the bin's count divided by
      the total count of ``hist`` (the bottom bin included) and by the bin's
      width, so ``sum(y * diff(x)) == 1 - bottom``;
    * ``bottom`` is the share of the points in the fine bin [0, 1e-40), which
      the curve leaves out. Energy has no such bin, so its share is 0.

    A histogram without points has no density: ``y`` and ``bottom`` are NaN.
    A ``hist`` that does not have the fine bins of ``kind`` raises
    ``ValueError``, and so does an unknown kind.
    """
    edges = S.fine_edges(kind)
    hist = np.asarray(hist)
    if hist.shape != (len(edges) - 1,):
        raise ValueError(f'a {kind} histogram has {len(edges) - 1} fine bins, '
                         f'got an array of shape {hist.shape}')
    cuts = _display_cuts(kind)
    merged = S.merge_bins(hist, cuts)
    total = float(merged.sum())
    if kind == 'energy':
        x, counts, bottom = edges[cuts], merged, 0.0
    else:
        x, counts = np.log10(edges[cuts[1:]]), merged[1:]
        bottom = float(merged[0]) / total if total else float('nan')
    if total == 0:
        return x, np.full(len(counts), np.nan), float('nan')
    return x, counts / total / np.diff(x), bottom


# ------------------------------------------------------------------ inputs
def _read_table(path: str, columns: Sequence[str]) -> List[Dict[str, str]]:
    """The rows of a tab-separated table as dicts of strings.

    The header must be ``columns``, or ``ValueError`` says which file is not
    the table it should be.
    """
    with open(path) as fh:
        reader = csv.DictReader(fh, delimiter='\t')
        rows = list(reader)
        header = reader.fieldnames
    if header != list(columns):
        raise ValueError(f'{path} is not the table of this tool: its header '
                         f'is {header}, expected {list(columns)}')
    return rows


def _same_scores(file_a: str, names_a: Sequence[str], file_b: str,
                 names_b: Sequence[str]) -> None:
    """``ValueError`` if two files list different scores.

    The folder then mixes two runs. The message says where the lists differ.
    """
    if list(names_a) == list(names_b):
        return
    first = next((i for i, (a, b) in enumerate(zip(names_a, names_b))
                  if a != b), min(len(names_a), len(names_b)))
    raise ValueError(
        f'{file_a} lists {len(names_a)} scores and {file_b} lists '
        f'{len(names_b)}, and they differ from the score at position {first} '
        'on: the folder mixes two runs')


def load_tables(cb_dir: str) -> Dict:
    """Read every small input of ``cb_dir`` (all but ``hist.npz``).

    Returns a dict with

    * ``cb_dir``; ``splits`` (from ``read_splits_tsv``); ``names``, ``kinds``
      and ``offsets``, the score axis of those splits (``score_axis``);
    * ``metrics``: ``{(set, score, subset): row}``, a row having the ints
      ``n_id`` and ``n_ood`` and the floats of ``metrics.tsv`` (AUROC, AP and
      FPR@95 in percent, the KLs and J in nats; NaN for an empty subset);
    * ``bootstrap``: ``{(set, score): row}``, the floats of ``bootstrap.tsv``
      and the string ``set_verdict``;
    * ``verdicts``: the rows of ``verdict.tsv`` as dicts of strings;
    * ``checks``: the text of ``checks.md``; ``meta``: ``meta.json``.

    A missing file raises ``FileNotFoundError`` naming all of them. A table
    that has another header, or does not hold exactly one row for each of its
    sets, scores and subsets, and a ``splits.tsv`` whose scores are not those
    of ``meta.json``, raise ``ValueError``: the folder then mixes two runs.
    """
    missing = [name for name in REQUIRED_FILES
               if not osp.isfile(osp.join(cb_dir, name))]
    if missing:
        raise FileNotFoundError(
            f'{cb_dir} lacks {", ".join(missing)}: run '
            'tools/center_boundary/center_boundary.py first (meta.json is the '
            'last file of a finished run)')
    splits = CB.read_splits_tsv(osp.join(cb_dir, 'splits.tsv'))
    axis = S.score_axis([split['name'] for split in splits])
    names = axis['names']
    with open(osp.join(cb_dir, 'meta.json')) as fh:
        meta = json.load(fh)
    _same_scores('splits.tsv', names, 'meta.json', meta['score_names'])

    metrics = {}
    floats = [column for column in CB.METRICS_COLUMNS
              if column not in ('set', 'score', 'subset', 'n_id', 'n_ood')]
    for row in _read_table(osp.join(cb_dir, 'metrics.tsv'),
                           CB.METRICS_COLUMNS):
        values = {column: float(row[column]) for column in floats}
        values.update(n_id=int(row['n_id']), n_ood=int(row['n_ood']))
        metrics[row['set'], row['score'], row['subset']] = values
    wanted = {(key, name, subset) for key in CB.SET_KEYS for name in names
              for subset in CB.SUBSETS}
    if set(metrics) != wanted:
        raise ValueError(
            f'metrics.tsv has {len(metrics)} distinct rows but the '
            f'{len(CB.SET_KEYS)} sets, {len(names)} scores and '
            f'{len(CB.SUBSETS)} subsets of this run need {len(wanted)}')

    boot = {}
    floats = [column for column in CB.BOOTSTRAP_COLUMNS
              if column not in ('set', 'score', 'set_verdict')]
    for row in _read_table(osp.join(cb_dir, 'bootstrap.tsv'),
                           CB.BOOTSTRAP_COLUMNS):
        values = {column: float(row[column]) for column in floats}
        values['set_verdict'] = row['set_verdict']
        boot[row['set'], row['score']] = values
    if set(boot) != {(key, name) for key in CB.SET_KEYS for name in names}:
        raise ValueError(f'bootstrap.tsv does not hold one row for each set '
                         f'and each of the {len(names)} scores')
    verdicts = _read_table(osp.join(cb_dir, 'verdict.tsv'),
                           CB.VERDICT_COLUMNS)
    if [row['score'] for row in verdicts] != names:
        raise ValueError('verdict.tsv does not list the scores of splits.tsv '
                         'in score order')
    with open(osp.join(cb_dir, 'checks.md')) as fh:
        checks = fh.read()
    return dict(cb_dir=cb_dir, splits=splits, names=names,
                kinds=axis['kinds'], offsets=axis['offsets'], metrics=metrics,
                bootstrap=boot, verdicts=verdicts, checks=checks, meta=meta)


def load_hists(tables: Mapping) -> Dict[str, np.ndarray]:
    """The histograms of each set by label and region, from ``hist.npz``.

    ``tables`` is the result of ``load_tables``. The result maps each set of
    ``SET_KEYS`` to an int64 array [2 (ID, OOD), 2 (center, boundary), B] over
    the concatenated fine bins of all scores. ``ValueError`` if ``hist.npz``
    was made for other scores than ``splits.tsv`` gives, or if a point count
    of ``metrics.tsv`` is not the count of its histogram: the files then come
    from two runs.
    """
    acc = CB.load_hist(osp.join(tables['cb_dir'], 'hist.npz'))
    names, offsets = tables['names'], tables['offsets']
    _same_scores('splits.tsv', names, 'hist.npz',
                 [str(name) for name in acc['score_names']])
    if acc['block_hist'].shape[-1] != offsets[-1]:
        raise ValueError(f"hist.npz has {acc['block_hist'].shape[-1]} fine "
                         f'bins, the scores of splits.tsv have {offsets[-1]}')
    hists = {key: parts['region'] for key, parts in CB.set_hists(acc).items()}
    for key in CB.SET_KEYS:
        for k, name in enumerate(names):
            counts = hists[key][:, :, offsets[k]:offsets[k + 1]].sum(axis=2)
            for r, region in enumerate(REGIONS):
                row = tables['metrics'][key, name, region]
                if (row['n_id'], row['n_ood']) != (counts[S.ID, r],
                                                   counts[S.OOD, r]):
                    raise ValueError(
                        f'metrics.tsv counts {row["n_id"]} ID / {row["n_ood"]}'
                        f' OOD {region} points for {name} on {key} but '
                        f'hist.npz holds {counts[S.ID, r]} / '
                        f'{counts[S.OOD, r]}: the files come from two runs')
    return hists


# ----------------------------------------------------------------- titles
def _is_nan(value: float) -> bool:
    return value != value


def panel_title(region: str, row: Mapping[str, float]) -> str:
    """The title of a score figure's panel, from a ``metrics.tsv`` row.

    ``center · J 1.23 (KL ID‖OOD 0.61, OOD‖ID 0.62) · AUROC 93.10 · AP 40.12 ·
    FPR@95 25.30``. A subset without metrics (no ID or no OOD point) gets
    ``<region> · n/a (<n> ID, <m> OOD points)``.
    """
    if _is_nan(row['j']):
        return (f"{region} · n/a ({row['n_id']:,} ID, {row['n_ood']:,} OOD "
                'points)')
    return (f"{region} · J {row['j']:.2f} (KL ID‖OOD {row['kl_id_ood']:.2f}, "
            f"OOD‖ID {row['kl_ood_id']:.2f}) · AUROC {row['auroc']:.2f} · "
            f"AP {row['ap']:.2f} · FPR@95 {row['fpr95']:.2f}")


def suptitle(set_key: str, name: str,
             side_a: Optional[Sequence[str]]) -> str:
    """``<set> · <score> — side A: <names>`` for a split.

    ``side_a`` holds the class names of the split's side A. A reference has no
    side A (``None``), so its title says what the score is instead.
    """
    if side_a is None:
        return f'{SET_NAMES[set_key]} · {name} — {DESCRIPTIONS[name]}'
    return f"{SET_NAMES[set_key]} · {name} — side A: {', '.join(side_a)}"


def _share(value: float) -> str:
    """A share as a percentage: ``0%``, ``<0.01%`` or two decimals."""
    if _is_nan(value):
        return 'n/a'
    if value == 0:
        return '0%'
    return '<0.01%' if value < 1e-4 else f'{100 * value:.2f}%'


# ------------------------------------------------------------------ figures
def _save(fig, stem: str) -> None:
    """Write ``stem.png`` (150 dpi) and ``stem.pdf``, then close the figure."""
    try:
        fig.savefig(stem + '.png', dpi=DPI)
        fig.savefig(stem + '.pdf')
    finally:
        plt.close(fig)


def _drawn(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The bin centers and densities of the part of a curve worth drawing.

    That is from one bin before its first non-zero bin to one after its last,
    so that long runs of empty bins do not draw a line along the baseline. A
    curve without any mass gives two empty arrays.
    """
    nonzero = np.flatnonzero(np.nan_to_num(y) > 0)
    if len(nonzero) == 0:
        return np.empty(0), np.empty(0)
    low, high = max(nonzero[0] - 1, 0), min(nonzero[-1] + 2, len(y))
    centres = 0.5 * (x[:-1] + x[1:])
    return centres[low:high], y[low:high]


def _x_range(curves: Sequence[Tuple[np.ndarray, np.ndarray]]
             ) -> Tuple[float, float]:
    """The x range that holds all but ``TAIL`` of the mass of every curve.

    ``curves`` are ``(x, y)`` pairs of ``display_density``. The range is
    padded by 4% at both ends. With no curve that has mass it is the range of
    the first one's axis.
    """
    lows, highs = [], []
    for x, y in curves:
        mass = np.nan_to_num(y) * np.diff(x)
        if not mass.sum() > 0:
            continue
        cumulative = np.cumsum(mass) / mass.sum()
        low = int(np.searchsorted(cumulative, TAIL, side='left'))
        high = int(np.searchsorted(cumulative, 1 - TAIL, side='left'))
        lows.append(x[low])
        highs.append(x[min(high, len(y) - 1) + 1])
    if not lows:
        return float(curves[0][0][0]), float(curves[0][0][-1])
    low, high = min(lows), max(highs)
    pad = 0.04 * (high - low)
    return low - pad, high + pad


def plot_score(set_key: str, name: str, kind: str,
               side_a: Optional[Sequence[str]],
               hists: Mapping[str, np.ndarray],
               rows: Mapping[str, Mapping[str, float]], stem: str) -> None:
    """Draw the figure of one score on one set and save it as ``stem``.png/pdf.

    ``hists[region]`` is the int64 [2 (ID, OOD), n] fine histogram of the
    score on that region and ``rows[region]`` its row of ``metrics.tsv``. The
    two panels, center and boundary, share their x and y axes. A curve whose
    region has no point of that label is left out and says so in the legend.
    """
    curves = {(region, label): display_density(hists[region][label], kind)
              for region in REGIONS for label in (S.ID, S.OOD)}
    x_low, x_high = _x_range([(x, y) for x, y, _ in curves.values()])
    peak = max([np.nanmax(y) for _, y, _ in curves.values()
                if np.isfinite(y).any()], default=1.0)
    # break_on_hyphens=False: a line break falls at a space, never inside a
    # class name such as overhead-bridge.
    title = textwrap.fill(suptitle(set_key, name, side_a), SUPTITLE_WIDTH,
                          break_on_hyphens=False)
    n_lines = title.count('\n') + 1
    height = 4.2 + 0.22 * n_lines
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(13.0, height), sharex=True,
                                 sharey=True)
        fig.subplots_adjust(left=0.025, right=0.99, wspace=0.05,
                            bottom=0.8 / height,
                            top=1 - (0.12 + 0.22 * n_lines + 0.42) / height)
        fig.suptitle(title, x=0.025, y=1 - 0.12 / height, ha='left',
                     va='top', fontsize=11)
        for ax, region in zip(axes, REGIONS):
            handles = []
            for label, colour, tag in ((S.ID, ID_COLOUR, 'ID'),
                                       (S.OOD, OOD_COLOUR, 'OOD')):
                x, y, _ = curves[region, label]
                n_points = int(hists[region][label].sum())
                text = (f'{tag}  n = {n_points:,}' if n_points
                        else f'{tag}  no points')
                handles.append(Line2D([], [], color=colour, lw=1.3,
                                      label=text))
                centres, density = _drawn(x, y)
                if len(centres):
                    ax.fill_between(centres, density, color=colour,
                                    alpha=0.3, lw=0)
                    ax.plot(centres, density, color=colour, lw=1.3)
            ax.set_title(panel_title(region, rows[region]), loc='left',
                         fontsize=9)
            ax.legend(handles=handles, loc='upper right', frameon=False)
            if kind != 'energy':
                shares = ', '.join(
                    f'{tag} {_share(curves[region, label][2])}'
                    for label, tag in ((S.ID, 'ID'), (S.OOD, 'OOD')))
                ax.text(0.01, 0.97, f'in [0, 1e-40): {shares}',
                        transform=ax.transAxes, ha='left', va='top',
                        fontsize=8, color=MUTED)
            ax.set_xlim(x_low, x_high)
            ax.set_ylim(0, 1.3 * peak)
            ax.set_yticks([])
            ax.set_xlabel(X_LABELS[kind])
            ax.grid(axis='x', color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for spine in ('top', 'right', 'left'):
                ax.spines[spine].set_visible(False)
        axes[0].set_ylabel('density per unit of x')
        notes = ['Each curve is a density, divided by the point count of its '
                 'own region and label (bins of 0.1 in x). The x range leaves '
                 'out the outer 0.01% of each curve.']
        if kind != 'energy':
            notes.append('The share in the bin [0, 1e-40) is not drawn; it is '
                         'written in the corner.')
        fig.text(0.025, 0.012, '\n'.join(notes), fontsize=7.5, color=MUTED,
                 va='bottom')
        _save(fig, stem)


# Geometry of the summary figure, in inches: the score names, the AUROC panel,
# its text column, the J panel, and its text column with the verdict letter.
_NAMES, _PANEL, _TEXT_AUROC, _TEXT_J, _RIGHT = 2.2, 3.1, 1.85, 2.45, 0.2
_ROW, _TOP, _BOTTOM = 0.27, 1.3, 0.8
# The two panels: the metric each draws, the key of its difference in the
# bootstrap table (``delta``), the decimals of its text, and where its left
# edge lies. ``cap`` is the largest value its axis may show.
_PANELS = (
    dict(key='auroc', delta='dauroc', digits=2, title='AUROC (%)',
         header='ΔAUROC, pp  [95% CI]', left=_NAMES, cap=100.0),
    dict(key='j', delta='dj', digits=3, title='J (nats)',
         header='ΔJ, nats  [95% CI]', left=_NAMES + _PANEL + _TEXT_AUROC,
         cap=None))


def _ci_text(row: Mapping[str, float], delta: str, digits: int) -> str:
    """``+0.43 [+0.36, +0.51]``: a difference and its interval.

    The text is ``n/a`` if the difference is NaN, and ``+0.43 [n/a]`` if only
    its interval is.
    """
    value, low, high = row[delta], row[delta + '_lo'], row[delta + '_hi']
    if _is_nan(value):
        return 'n/a'
    interval = ('n/a' if _is_nan(low) or _is_nan(high)
                else f'{low:+.{digits}f}, {high:+.{digits}f}')
    return f'{value:+.{digits}f} [{interval}]'


def _excludes_zero(row: Mapping[str, float], delta: str) -> bool:
    """True if the interval of a difference lies wholly above or below 0."""
    low, high = row[delta + '_lo'], row[delta + '_hi']
    return bool(low > 0 or high < 0)  # False for a NaN bound


def _summary_panel(fig, tables: Mapping, set_key: str,
                   panel: Mapping[str, object], first: bool) -> None:
    """One panel of the summary figure: its dumbbells and its text column."""
    names, metrics = tables['names'], tables['metrics']
    boot = tables['bootstrap']
    n_rows = len(names)
    width = fig.get_figwidth()
    height = fig.get_figheight()
    ax = fig.add_axes([panel['left'] / width, _BOTTOM / height,
                       _PANEL / width, n_rows * _ROW / height])
    rows = np.arange(n_rows)
    values = np.array([[metrics[set_key, name, region][panel['key']]
                        for region in REGIONS] for name in names])
    has_center, has_boundary = ~np.isnan(values[:, 0]), ~np.isnan(values[:, 1])
    both = has_center & has_boundary
    ax.hlines(rows[both], values[both].min(axis=1), values[both].max(axis=1),
              color='0.7', lw=1.4, zorder=2)
    # the ring is larger and has no face, so that a filled dot at the same
    # place still shows through it
    ax.scatter(values[has_center, 0], rows[has_center], s=26, color=INK,
               zorder=3, linewidths=0)
    ax.scatter(values[has_boundary, 1], rows[has_boundary], s=68,
               facecolors='none', edgecolors=INK, linewidths=1.3, zorder=4)
    finite = values[~np.isnan(values)]
    if finite.size:
        pad = 0.06 * max(finite.max() - finite.min(), 1e-9)
        low, high = max(finite.min() - pad, 0.0), finite.max() + pad
        ax.set_xlim(low, high if panel['cap'] is None
                    else min(high, panel['cap']))
    ax.set_ylim(n_rows - 0.5, -0.5)
    ax.set_yticks(rows)
    if first:
        ax.set_yticklabels(names, fontsize=8.5)
        for label in ax.get_yticklabels()[:len(REFERENCES)]:
            label.set_fontweight('bold')
    else:
        ax.tick_params(left=False, labelleft=False)
    ax.tick_params(axis='x', labelsize=8)
    ax.axhline(len(REFERENCES) - 0.5, color='0.55', lw=0.8)
    ax.grid(color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for spine in ('top', 'right', 'left'):
        ax.spines[spine].set_visible(False)
    ax.set_title(panel['title'], fontsize=10, pad=24)
    # the difference and its interval, in bold when the interval excludes 0
    text_x = 1 + 0.12 / _PANEL
    for row, name in enumerate(names):
        weight = ('bold' if _excludes_zero(boot[set_key, name],
                                           panel['delta']) else 'normal')
        ax.text(text_x, row, _ci_text(boot[set_key, name], panel['delta'],
                                      panel['digits']),
                transform=ax.get_yaxis_transform(), va='center', ha='left',
                fontsize=7.5, family='monospace', fontweight=weight)
    ax.text(text_x, 1.012, panel['header'], transform=ax.transAxes,
            ha='left', va='bottom', fontsize=8, color=MUTED)
    if not first:  # the verdict on the set stands at the far right
        letter_x = 1 + (_TEXT_J - 0.35) / _PANEL
        for row, name in enumerate(names):
            letter = VERDICT_LETTERS[boot[set_key, name]['set_verdict']]
            ax.text(letter_x, row, letter, transform=ax.get_yaxis_transform(),
                    va='center', ha='center', fontweight='bold',
                    fontsize=14 if letter == '·' else 9.5)
        ax.text(letter_x, 1.012, 'set\nverdict', transform=ax.transAxes,
                ha='center', va='bottom', fontsize=8, color=MUTED)


def plot_summary(tables: Mapping, set_key: str, stem: str) -> None:
    """Draw the summary figure of one set and save it as ``stem``.png/pdf.

    One row per score, the two references first and set apart by a line. The
    AUROC panel and the J panel each draw a dumbbell of the center value
    (filled) against the boundary value (open). The text beside a panel is the
    difference, center minus boundary, with its 95% interval from
    ``bootstrap.tsv``, in bold when the interval excludes 0. At the far right
    stands the verdict on the set: C (center), B (boundary) or a dot (unclear).
    A value that is NaN has no mark, and its text says ``n/a``.
    """
    width = 2 * _PANEL + _NAMES + _TEXT_AUROC + _TEXT_J + _RIGHT
    height = len(tables['names']) * _ROW + _TOP + _BOTTOM
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(width, height))
        for index, panel in enumerate(_PANELS):
            _summary_panel(fig, tables, set_key, panel, first=index == 0)
        fig.text(0.01, 1 - 0.18 / height,
                 f'{SET_NAMES[set_key]} · center against boundary',
                 fontsize=12, va='top', ha='left')
        fig.text(0.01, 1 - 0.48 / height,
                 'Filled = center, open = boundary. Δ = center − boundary, '
                 'with the 95% block-bootstrap interval; bold when it '
                 'excludes 0.',
                 fontsize=8.5, va='top', ha='left', color=MUTED)
        verdicts = ('Set verdict: C = the ΔJ and ΔAUROC intervals both lie '
                    'above 0, B = both lie below 0, · = unclear.')
        if set_key == 'test_cetran':
            verdicts += ' Test + Cetran does not vote.'
        fig.text(0.01, 1 - 0.68 / height, verdicts, fontsize=8.5, va='top',
                 ha='left', color=MUTED)
        handles = [
            Line2D([], [], marker='o', ls='', color=INK, ms=6, label='center'),
            Line2D([], [], marker='o', ls='', mfc='none', mec=INK, mew=1.3,
                   ms=8, label='boundary')]
        fig.legend(handles=handles, loc='lower left',
                   bbox_to_anchor=(_NAMES / width, 0.1 / height), ncol=2,
                   frameon=False)
        _save(fig, stem)


def plot_profile(tables: Mapping, set_key: str, stem: str) -> None:
    """Draw the distance profile of one set and save it as ``stem``.png/pdf.

    AUROC against the band of the distance to the nearest point of another
    label. A thin grey line per split, the flat MSP bold and black, the flat
    Energy bold and dashed, and a dashed vertical line at the 0.5 m cut, which
    lies between the second and the third band. A band without metrics (NaN)
    breaks its lines.
    """
    names, metrics = tables['names'], tables['metrics']
    bands = np.arange(len(CB.BAND_NAMES))

    def line(name: str) -> List[float]:
        return [metrics[set_key, name, band]['auroc']
                for band in CB.BAND_NAMES]

    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(9.0, 5.2))
        for name in names[len(REFERENCES):]:
            ax.plot(bands, line(name), color='0.62', lw=0.8, marker='.',
                    ms=4, alpha=0.9, zorder=2)
        ax.plot(bands, line('flat-msp'), color='black', lw=2.4, marker='o',
                ms=4.5, zorder=4)
        ax.plot(bands, line('flat-energy'), color='black', lw=2.4, ls='--',
                marker='o', ms=4.5, zorder=4)
        cut = CB.BAND_NAMES.index('0.5-1') - 0.5
        ax.axvline(cut, color='0.35', ls='--', lw=1.0, zorder=3)
        above_axes = ax.get_xaxis_transform()  # x in data, y in axes units
        ax.text(cut - 0.06, 1.012, 'boundary', transform=above_axes,
                ha='right', va='bottom', fontsize=8.5, color=MUTED)
        ax.text(cut + 0.06, 1.012, 'center', transform=above_axes,
                ha='left', va='bottom', fontsize=8.5, color=MUTED)
        ax.set_xticks(bands)
        ax.set_xticklabels(CB.BAND_NAMES)
        ax.set_xlim(-0.25, len(bands) - 0.75)
        ax.set_xlabel('distance to the nearest point with another label (m)')
        ax.set_ylabel('AUROC (%)')
        ax.grid(color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        for spine in ('top', 'right'):
            ax.spines[spine].set_visible(False)
        handles = [
            Line2D([], [], color='black', lw=2.4, label='flat MSP'),
            Line2D([], [], color='black', lw=2.4, ls='--',
                   label='flat Energy'),
            Line2D([], [], color='0.62', lw=0.8,
                   label=f'{len(names) - len(REFERENCES)} splits'),
            Line2D([], [], color='0.35', lw=1.0, ls='--', label='0.5 m cut')]
        ax.legend(handles=handles, loc='upper left',
                  bbox_to_anchor=(1.02, 1.0), frameon=False)
        ax.set_title(f'{SET_NAMES[set_key]} · AUROC by distance to another '
                     'label', fontsize=11, loc='left', pad=22)
        fig.tight_layout()
        _save(fig, stem)


def plot_set(tables: Mapping, hists: Mapping[str, np.ndarray],
             set_key: str) -> List[str]:
    """Draw all the figures of one set into ``<cb_dir>/plots/<set>/``.

    ``tables`` is the result of ``load_tables`` and ``hists`` that of
    ``load_hists``. The figures are one per score, ``<NN>_<score>`` with NN the
    2-digit position in score order, then ``summary`` and ``profile``, each as
    PNG and PDF. The PNG and PDF files that an earlier run left in the folder
    are removed first; other files stay. Returns the stems, in that order.
    """
    folder = osp.join(tables['cb_dir'], 'plots', set_key)
    os.makedirs(folder, exist_ok=True)
    for name in os.listdir(folder):
        path = osp.join(folder, name)
        if name.endswith(('.png', '.pdf')) and osp.isfile(path):
            os.remove(path)
    offsets = tables['offsets']
    stems = []
    for k, name in enumerate(tables['names']):
        stem = f'{k:02d}_{name}'
        side_a = None if k < len(REFERENCES) else tables['splits'][
            k - len(REFERENCES)]['names']
        score_hists = {region: hists[set_key][:, r, offsets[k]:offsets[k + 1]]
                       for r, region in enumerate(REGIONS)}
        rows = {region: tables['metrics'][set_key, name, region]
                for region in REGIONS}
        plot_score(set_key, name, tables['kinds'][k], side_a, score_hists,
                   rows, osp.join(folder, stem))
        stems.append(stem)
    plot_summary(tables, set_key, osp.join(folder, 'summary'))
    plot_profile(tables, set_key, osp.join(folder, 'profile'))
    return stems + ['summary', 'profile']


# ------------------------------------------------------------- summary.md
def _num(value: float, spec: str) -> str:
    return 'n/a' if _is_nan(value) else format(value, spec)


def _table(header: Sequence[str], rows: Sequence[Sequence[str]],
           right: Sequence[int] = ()) -> List[str]:
    """A Markdown table; the columns listed in ``right`` align right."""
    align = ['---:' if i in right else '---' for i in range(len(header))]
    lines = ['| ' + ' | '.join(header) + ' |', '| ' + ' | '.join(align) + ' |']
    lines += ['| ' + ' | '.join(row) + ' |' for row in rows]
    return lines


def _row_status(line: str) -> str:
    """The status, which is the last cell, of a row of a Markdown table."""
    return line.strip().strip('|').split('|')[-1].strip()


def _checks_lines(tables: Mapping) -> List[str]:
    """The ``## Checks`` section: the lines of ``checks.md`` and a note.

    The status and every check item of ``checks.md`` come over word for word.
    Its table against the sweep logs is long, so it stays there, except that
    every row that FAILs is repeated here: a FAIL is never left out.
    """
    lines = tables['checks'].splitlines()
    if not lines or lines[0] != CHECKS_TITLE:
        raise ValueError(f"checks.md does not start with '{CHECKS_TITLE}'")
    sweep_at = lines.index(SWEEP_HEADING) if SWEEP_HEADING in lines else None
    first_section = next((i for i, line in enumerate(lines)
                          if i > 0 and line.startswith('## ')), len(lines))
    items = lines[1:first_section]
    while items and not items[0].strip():
        items.pop(0)
    while items and not items[-1].strip():
        items.pop()
    out = ['## Checks', ''] + items + ['']
    limit = tables['meta']['limit']
    if limit is not None:
        out += [f'This is a smoke run (`--limit {limit}`): it covers the '
                f'first {limit // 2} frames of Test and of Cetran only, so '
                'nothing below is a result for the whole sets.', '']
    if sweep_at is None:
        out += ['There is no comparison with the sweep logs in `checks.md` '
                'for this run.']
    else:
        table = [line for line in lines[sweep_at:] if line.startswith('|')]
        header, rows = table[:2], table[2:]
        statuses = [_row_status(line) for line in rows]
        tally = ', '.join(f'{statuses.count(name)} {name}'
                          for name in ('PASS', 'EXEMPT', 'FAIL'))
        out += [f'The comparison with the sweep logs has {len(rows)} rows '
                f'({tally}); the whole table is in `checks.md`.']
        failing = [line for line, status in zip(rows, statuses)
                   if status == 'FAIL']
        if failing:
            out += ['', 'The rows that FAIL:', ''] + header + failing
    return out + ['']


def _verdict_lines(tables: Mapping) -> List[str]:
    """The ``## Verdict`` section: the rule, the counts and the references."""
    verdicts = tables['verdicts']
    splits = verdicts[len(REFERENCES):]
    out = [
        '## Verdict', '',
        'The rule was fixed before any score was looked at. On each of Test '
        'and Cetran, a score is `center` when the 95% block-bootstrap '
        'intervals of ΔJ and ΔAUROC (center minus boundary) both lie above 0, '
        '`boundary` when both lie below 0, and `unclear` otherwise. The score '
        '`supports` the hypothesis (the center separates ID from OOD better) '
        'when it is `center` on both Test and Cetran, `contradicts` it when '
        'it is `boundary` on both, and is `mixed` otherwise. Test + Cetran '
        'is shown but does not vote, and AP and FPR@95 never vote.', '',
        f'The {len(splits)} splits, by verdict (the mixed ones are in '
        '`verdict.tsv`):', '']
    rows = []
    for verdict in ('supports', 'contradicts', 'mixed'):
        named = [row['score'] for row in splits if row['verdict'] == verdict]
        rows.append([verdict, str(len(named)),
                     ', '.join(named) if verdict != 'mixed' else ''])
    out += _table(['verdict', 'splits', 'which'], rows, right=(1,))
    out += ['', 'The two flat references:', '']
    out += _table(
        ['score', 'Test', 'Cetran', 'Test + Cetran', 'verdict'],
        [[row['score'], row['test'], row['cetran'], row['test_cetran'],
          row['verdict']] for row in verdicts[:len(REFERENCES)]])
    return out + ['']


def _set_lines(tables: Mapping, set_key: str) -> List[str]:
    """The ``## <set>`` section: one row per score."""
    metrics, boot = tables['metrics'], tables['bootstrap']
    meta = tables['meta']
    intro = (
        'AUROC in %, J in nats; c is the center, b the boundary. Δ is center '
        'minus boundary, ΔAUROC in percentage points, and [CI] the 95% '
        f"percentile interval of {meta['n_resamples']} block-bootstrap "
        f"resamples (seed {meta['seed']}). The set verdict is `center` when "
        'both intervals lie above 0, `boundary` when both lie below 0, '
        '`unclear` otherwise.')
    if set_key == 'test_cetran':
        intro += ' Test + Cetran does not vote.'
    rows = []
    for name in tables['names']:
        c = metrics[set_key, name, 'center']
        b = metrics[set_key, name, 'boundary']
        d = boot[set_key, name]
        rows.append([
            name, _num(c['auroc'], '.2f'), _num(b['auroc'], '.2f'),
            _ci_text(d, 'dauroc', 2), _num(c['j'], '.3f'),
            _num(b['j'], '.3f'), _ci_text(d, 'dj', 3), d['set_verdict']])
    return ([f'## {SET_NAMES[set_key]}', '', intro, ''] + _table(
        ['score', 'AUROC c', 'AUROC b', 'ΔAUROC [CI]', 'J c', 'J b',
         'ΔJ [CI]', 'set verdict'], rows, right=range(1, 7)) + [''])


def _profile_lines(tables: Mapping) -> List[str]:
    """The ``## Distance profile`` section: AUROC and J per band, every score.

    Each set has the points of each band, then one table of the AUROC in % and
    one of J in nats (``%.3f``), each with a row per score and a column per
    band. A band without ID or OOD points has no value: ``n/a``.
    """
    metrics = tables['metrics']
    out = ['## Distance profile', '',
           'AUROC in % and J in nats of each score within each band of the '
           'distance to the nearest point of another label, in metres. '
           'Descriptive only: no verdict is drawn from it. The point counts '
           'of a band are the same for every score.', '']
    for key in CB.SET_KEYS:
        counts = [[band, f"{metrics[key, REFERENCES[0], band]['n_id']:,}",
                   f"{metrics[key, REFERENCES[0], band]['n_ood']:,}"]
                  for band in CB.BAND_NAMES]
        out += [f'### {SET_NAMES[key]}', '']
        out += _table(['band (m)', 'ID points', 'OOD points'], counts,
                      right=(1, 2))
        for caption, metric, spec in (('AUROC in %:', 'auroc', '.2f'),
                                      ('J in nats:', 'j', '.3f')):
            rows = [[name] + [_num(metrics[key, name, band][metric], spec)
                              for band in CB.BAND_NAMES]
                    for name in tables['names']]
            out += ['', caption, ''] + _table(
                ['score', *CB.BAND_NAMES], rows,
                right=range(1, len(CB.BAND_NAMES) + 1))
        out.append('')
    return out


def _reading_lines(tables: Mapping) -> List[str]:
    """The ``## Reading`` section: counts from the tables, no interpretation.

    The count of splits under each verdict, the verdicts of the references,
    and for each set how many of its scores have a difference (center minus
    boundary) above 0, below 0 or undefined, how many 95% intervals lie
    above 0 or below 0, and how many scores have each set verdict. It ends
    with the pointer to the experiment record.
    """
    verdicts, boot = tables['verdicts'], tables['bootstrap']
    splits = verdicts[len(REFERENCES):]
    count = {verdict: sum(row['verdict'] == verdict for row in splits)
             for verdict in ('supports', 'contradicts', 'mixed')}
    references = '; '.join(
        f"{row['score']} {row['verdict']} (Test {row['test']}, Cetran "
        f"{row['cetran']}, Test + Cetran {row['test_cetran']})"
        for row in verdicts[:len(REFERENCES)])
    signs, set_verdicts = [], []
    for key in CB.SET_KEYS:
        rows = [boot[key, name] for name in tables['names']]
        for label, delta in (('ΔAUROC', 'dauroc'), ('ΔJ', 'dj')):
            values = [row[delta] for row in rows]
            signs.append([
                SET_NAMES[key], label, str(sum(v > 0 for v in values)),
                str(sum(v < 0 for v in values)),
                str(sum(bool(row[delta + '_lo'] > 0) for row in rows)),
                str(sum(bool(row[delta + '_hi'] < 0) for row in rows)),
                str(sum(_is_nan(v) for v in values))])
        set_verdicts.append([SET_NAMES[key]] + [
            str(sum(row['set_verdict'] == name for row in rows))
            for name in ('center', 'boundary', 'unclear')])
    out = ['## Reading', '',
           'Counts taken from the tables above, with no interpretation.', '',
           f"- Splits: {len(splits)} analysed; {count['supports']} support, "
           f"{count['contradicts']} contradict, {count['mixed']} are mixed.",
           f'- Flat references: {references}.', '',
           f"The scores of each set ({len(tables['names'])}, the references "
           'included) by the sign of the difference, center minus boundary, '
           'and by where its 95% interval lies:', '']
    out += _table(['set', 'measure', 'above 0', 'below 0', 'interval above 0',
                   'interval below 0', 'no value'], signs, right=range(2, 7))
    out += ['', 'The same scores by their verdict on the set:', '']
    out += _table(['set', 'center', 'boundary', 'unclear'], set_verdicts,
                  right=range(1, 4))
    return out + ['', CLOSING]


def _intro_lines(tables: Mapping) -> List[str]:
    """The title, what wrote this file and the size of each set."""
    sets = tables['meta']['sets']
    rows = [[SET_NAMES[key], f"{sets[key]['frames']:,}",
             f"{sets[key]['n_id']:,}", f"{sets[key]['n_ood']:,}",
             f"{100 * sets[key]['boundary_share_id']:.2f}%",
             f"{100 * sets[key]['boundary_share_ood']:.2f}%"]
            for key in CB.SET_KEYS]
    return (['# Center or boundary: summary', '',
             'Written by `tools/center_boundary/plot_center_boundary.py` from '
             'the files in this folder; a re-run overwrites it. The figures '
             'are in `plots/<set>/`, as PNG and PDF: `NN_<score>` (the ID and '
             'OOD densities, center against boundary), `summary` and '
             '`profile`. A point is on the boundary when a point of another '
             f'label lies within {CB.REGION_CUT:g} m.', ''] + _table(
                 ['set', 'frames', 'ID points', 'OOD points',
                  'boundary share of ID', 'boundary share of OOD'], rows,
                 right=range(1, 6)) + [''])


def write_summary_md(cb_dir: str) -> str:
    """Write ``<cb_dir>/summary.md`` and return its text.

    The sections, in order: ``## Checks`` (the lines of ``checks.md``),
    ``## Verdict`` (the counts of splits under each verdict and the two
    references), one ``## <set>`` table for each of Test, Cetran and Test +
    Cetran, ``## Distance profile`` (the AUROC and the J of every score in
    every band, for each set) and ``## Reading`` (counts only, ending with the
    pointer to the experiment record). It reads the tables, not
    ``hist.npz``, and its text depends on them alone, so a re-run into the
    same folder writes the same file. The file is written under a temporary
    name and moved into place.
    """
    tables = load_tables(cb_dir)
    lines = _intro_lines(tables) + _checks_lines(tables)
    lines += _verdict_lines(tables)
    for key in CB.SET_KEYS:
        lines += _set_lines(tables, key)
    lines += _profile_lines(tables) + _reading_lines(tables)
    text = '\n'.join(lines) + '\n'
    path = osp.join(cb_dir, 'summary.md')
    temporary = path + '.tmp'
    with open(temporary, 'w') as fh:
        fh.write(text)
    os.replace(temporary, path)
    return text


# ----------------------------------------------------------- command line
def _parse_args(argv: Optional[List[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Draw the figures of the center/boundary analysis and '
                    'write summary.md, from the outputs of '
                    'center_boundary.py.')
    parser.add_argument('cb_dir', nargs='?', default=DEFAULT_CB_DIR,
                        help='the output folder of center_boundary.py '
                             '(default: %(default)s)')
    return parser.parse_args(argv)


def _ensure_outside_data(cb_dir: str) -> None:
    """``ensure_outside_data`` of the analysis, for the folder written to."""
    try:
        CB.ensure_outside_data(cb_dir, CB.DATA_ROOT)
    except ValueError as error:
        raise ValueError(
            f'{cb_dir} is inside the data folder: this tool writes plots/ '
            'and summary.md there, and never writes under the data') from error


def main(argv: Optional[List[str]] = None) -> int:
    """The command line: the figures of each set, then ``summary.md``.

    It refuses a folder under the repo's ``data/`` (``ensure_outside_data``)
    before anything else, then reads the tables and ``hist.npz`` (see
    ``load_tables`` and ``load_hists``), draws the figures of Test, Cetran and
    Test + Cetran (``plot_set``), and writes ``summary.md`` last. It prints a
    line per step, then the status line of ``checks.md``, and returns 0.
    """
    args = _parse_args(argv)
    _ensure_outside_data(args.cb_dir)
    start = time.perf_counter()

    def log(line: str) -> None:
        print(f'{line}, {time.perf_counter() - start:.0f} s', flush=True)

    tables = load_tables(args.cb_dir)
    hists = load_hists(tables)
    log(f"read {len(tables['names'])} scores")
    for key in CB.SET_KEYS:
        stems = plot_set(tables, hists, key)
        log(f'{SET_NAMES[key]}: {len(stems)} figures, as png and pdf')
    write_summary_md(args.cb_dir)
    log('summary.md written')
    # a FAIL of the analysis is not hidden by the figures
    print(next(line for line in tables['checks'].splitlines()
               if line.startswith('Status:')), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
