"""Tests for tools/center_boundary/plot_center_boundary.py, Part B of the center/boundary analysis: the display bins
and densities of a score histogram (display_density), the figures of every set (the ID and OOD densities of each
score for center and boundary points, the summary and the distance profile) and summary.md.

Run from the repo root:
    /home/khoadv/miniconda3/envs/p3former/bin/python tests/test_plot_center_boundary.py
or with pytest:
    /home/khoadv/miniconda3/envs/p3former/bin/python -m pytest -q tests/test_plot_center_boundary.py
"""
import json
import os
import re
import shutil
import sys
import tempfile
from unittest import mock

import numpy as np
import pytest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.join(_REPO_ROOT, 'tools'), os.path.join(_REPO_ROOT, 'tools', 'center_boundary'),
           os.path.join(_REPO_ROOT, 'tests')):
    sys.path.insert(0, _p)
import center_boundary as CB  # noqa: E402
import center_boundary_fixtures as fx  # noqa: E402
import center_boundary_stats as S  # noqa: E402
import plot_center_boundary as PB  # noqa: E402


def test_display_density_area():
    edges = S.fine_edges('g')
    h = np.zeros(len(edges) - 1, np.int64)
    h[0], h[3000], h[5000] = 10, 30, 60                      # 10% in [0, 1e-40)
    x, y, bottom = PB.display_density(h, 'g')
    assert bottom == pytest.approx(0.1)
    assert np.sum(y * np.diff(x)) == pytest.approx(0.9)       # x holds the display edges in log10
    # --- beyond the brief: the display bins of every kind, where a count lands, empty and wrong input, the titles ---
    _check_display_bins()
    _check_titles()
    print('test_display_density_area passed')


def test_plots_and_summary():
    ds = fx.plotted_dataset()
    cb = ds['cb_dir']
    names = ['flat-msp', 'flat-energy'] + [s['name'] for s in CB.read_splits_tsv(os.path.join(cb, 'splits.tsv'))]
    for key in CB.SET_KEYS:
        stems = [f'{i:02d}_{name}' for i, name in enumerate(names)] + ['summary', 'profile']
        for stem in stems:
            for ext in ('png', 'pdf'):
                assert os.path.getsize(os.path.join(cb, 'plots', key, f'{stem}.{ext}')) > 0
    with open(os.path.join(cb, 'summary.md')) as fh:
        text = fh.read()
    for part in ('## Checks', 'Status:', '## Verdict', 'supports', '## Distance profile', '## Reading'):
        assert part in text
    assert ds['plot_stdout'].splitlines()[-1].startswith('Status: 3 FAIL')   # the printed lines end with the status of checks.md
    # --- beyond the brief: the files and what the figures draw, summary.md against the tables, empty subsets, stale files and refusals ---
    _check_figure_files(cb, names)
    _check_figure_contents(cb, names)
    _check_summary_md(cb, names)
    _check_damaged_copy(cb)
    _check_refusals(cb)
    print('test_plots_and_summary passed')


# ------------------------------------------------------------------ display bins and titles
def _check_display_bins():
    rng = np.random.RandomState(0)
    # g and u keep 0.1 decade per bin below 0.01 and 10 bins per decade above, Energy has bins of 0.1
    for kind, n_display, last in (('g', 397, np.log10(0.5)), ('u', 400, 0.0), ('energy', 2500, 50.0)):
        edges = S.fine_edges(kind)
        h = rng.poisson(3.0, len(edges) - 1)
        before = h.copy()
        x, y, bottom = PB.display_density(h, kind)
        assert np.array_equal(h, before)                                      # the input is not changed
        assert x.shape == (n_display + 1,) and y.shape == (n_display,) and np.all(np.diff(x) > 0), kind
        assert x[-1] == pytest.approx(last)
        assert np.all(y >= 0) and np.isfinite(y).all()
        assert bottom == pytest.approx(0.0 if kind == 'energy' else h[0] / h.sum())
        assert np.sum(y * np.diff(x)) == pytest.approx(1 - bottom)           # the curve holds what the bottom bin leaves
    for kind in ('g', 'u'):
        x, _, _ = PB.display_density(np.ones(len(S.fine_edges(kind)) - 1, np.int64), kind)
        assert x[0] == pytest.approx(-40)                                     # the curve starts at 1e-40
        log_part = x[x <= -2 + 1e-9]
        assert len(log_part) == 381 and np.allclose(np.diff(log_part), 0.1, atol=1e-9)
        upper = x[x > -2 + 1e-9][:-1]                                         # the last edge is the end of the axis
        steps = np.rint((upper + 2) * 10).astype(int)
        assert steps.tolist() == list(range(1, len(upper) + 1))
        assert np.all(np.abs(10 ** upper - 10 ** (-2 + steps / 10)) <= 5e-5 + 1e-12)   # the fine edge nearest to 10^(-2 + k/10)
    edge = S.fine_edges('energy')
    x, _, _ = PB.display_density(np.ones(len(edge) - 1, np.int64), 'energy')
    assert x[0] == -200 and np.allclose(np.diff(x), 0.1)
    # a count lands in the display bin that holds its fine bin: in the log part, in the linear part and in the last bin
    for kind, indices in (('g', (1234, 3801, 5000, 8700)), ('u', (1, 3799, 13000, 13700)), ('energy', (0, 25003, 49999))):
        edges = S.fine_edges(kind)
        for index in indices:
            h = np.zeros(len(edges) - 1, np.int64)
            h[index] = 7
            x, y, bottom = PB.display_density(h, kind)
            where = np.flatnonzero(y)
            value = edges[index] if kind == 'energy' else np.log10(edges[index])
            assert bottom == 0 and len(where) == 1, (kind, index)
            assert x[where[0]] <= value < x[where[0] + 1], (kind, index)
    # a histogram with no points has no density; the wrong length and the wrong kind are refused
    for kind in ('g', 'u', 'energy'):
        x, y, bottom = PB.display_density(np.zeros(len(S.fine_edges(kind)) - 1, np.int64), kind)
        assert np.isnan(y).all() and np.isnan(bottom) and len(x) == len(y) + 1
    with pytest.raises(ValueError):
        PB.display_density(np.ones(10), 'g')
    with pytest.raises(ValueError):
        PB.display_density(np.ones(len(S.fine_edges('g')) - 1), 'h')
    _check_x_range()


def _check_x_range():
    """The x range holds every curve, with 4% padding, and leaves out a tail of under 1e-4 of the mass."""
    edges = S.fine_edges('g')
    far, near = np.zeros(len(edges) - 1, np.int64), np.zeros(len(edges) - 1, np.int64)
    far[1234], near[5000] = 10 ** 6, 10 ** 6                                  # log10 g in [-27.7, -27.6) and in [-0.9, -0.8)
    curves = lambda: [PB.display_density(far, 'g')[:2], PB.display_density(near, 'g')[:2]]  # noqa: E731
    low, high = PB._x_range(curves())
    span = 27.7 - 0.8                                                         # from -27.7 to -0.8
    assert low == pytest.approx(-27.7 - 0.04 * span, abs=0.01) and high == pytest.approx(-0.8 + 0.04 * span, abs=0.01)
    assert PB._x_range(curves()[::-1]) == (low, high)                         # the order of the curves does not matter
    far[10] = 1                                                               # one point in 10^6, at log10 g = -39: a tail
    assert PB._x_range(curves()) == (low, high)
    far[10] = 10 ** 3                                                         # 1e-3 of the mass: no longer a tail
    assert PB._x_range(curves())[0] < -38
    empty = PB.display_density(np.zeros(len(edges) - 1, np.int64), 'g')[:2]   # a curve without mass does not count
    assert PB._x_range([empty, PB.display_density(near, 'g')[:2]])[0] > -1.1
    # the part of a curve that is drawn: from one zero bin before its first non-zero bin to one after its last
    x, y = np.arange(11.0), np.array([0, 0, 0, 5, 6, 0, 0, 0, 0, 0.0])
    centres, density = PB._drawn(x, y)
    assert centres.tolist() == [2.5, 3.5, 4.5, 5.5] and density.tolist() == [0, 5, 6, 0]
    centres, density = PB._drawn(x, np.array([4, 0, 0, 0, 0, 0, 0, 0, 0, 3.0]))   # at the ends there is no bin to add
    assert centres.tolist() == (np.arange(10) + 0.5).tolist() and density.tolist() == [4, 0, 0, 0, 0, 0, 0, 0, 0, 3]
    assert PB._drawn(x, np.zeros(10))[0].size == 0 and PB._drawn(x, np.full(10, np.nan))[0].size == 0


def _check_titles():
    assert PB.VERDICT_LETTERS == {'center': 'C', 'boundary': 'B', 'unclear': '·'}
    row = dict(n_id=5, n_ood=3, auroc=93.10, ap=40.12, fpr95=25.30, kl_id_ood=0.61, kl_ood_id=0.62, j=1.23)
    assert PB.panel_title('center', row) == (
        'center · J 1.23 (KL ID‖OOD 0.61, OOD‖ID 0.62) · AUROC 93.10 · AP 40.12 · FPR@95 25.30')
    nan = float('nan')
    empty = dict(n_id=5, n_ood=0, auroc=nan, ap=nan, fpr95=nan, kl_id_ood=nan, kl_ood_id=nan, j=nan)
    assert PB.panel_title('boundary', empty) == 'boundary · n/a (5 ID, 0 OOD points)'
    assert PB.suptitle('cetran', 's16', ['overhead-bridge']) == 'Cetran · s16 — side A: overhead-bridge'
    assert PB.suptitle('test_cetran', 's0.1', ['car', 'bicycle']) == 'Test + Cetran · s0.1 — side A: car, bicycle'
    assert PB.suptitle('test', 'flat-msp', None) == 'Test · flat-msp — flat MSP, u = 1 − max p'       # a reference has no side A
    assert PB.suptitle('test', 'flat-energy', None) == 'Test · flat-energy — flat Energy, −logsumexp(z)'


# ------------------------------------------------------------------ the figure files
def _png_size_and_dpi(path):
    from PIL import Image
    with Image.open(path) as image:
        return image.size, image.info.get('dpi')


def _check_figure_files(cb, names):
    import matplotlib.pyplot as plt
    for key in CB.SET_KEYS:
        folder = os.path.join(cb, 'plots', key)
        stems = [f'{i:02d}_{name}' for i, name in enumerate(names)] + ['summary', 'profile']
        assert sorted(os.listdir(folder)) == sorted(f'{stem}.{ext}' for stem in stems for ext in ('png', 'pdf'))   # nothing else
        sizes = set()
        for stem in stems:
            size, dpi = _png_size_and_dpi(os.path.join(folder, stem + '.png'))
            assert dpi is not None and all(abs(d - 150) < 0.5 for d in dpi), (key, stem, dpi)      # 150 dpi
            if stem[:2].isdigit():
                sizes.add(size)
            with open(os.path.join(folder, stem + '.pdf'), 'rb') as fh:
                assert fh.read(5) == b'%PDF-', (key, stem)
        assert len(sizes) == 1, sizes                                         # every score figure has the same size
    assert plt.get_fignums() == []                                            # every figure was closed


def _captured_figures(tables, hists, key, draw):
    """Run ``draw(tables, hists, key)`` with the saving replaced by a capture: ``{stem: figure}``, nothing written."""
    figures = {}

    def capture(fig, stem):
        figures[os.path.basename(stem)] = fig

    with tempfile.TemporaryDirectory() as tmp:
        with mock.patch.object(PB, '_save', capture):
            draw(dict(tables, cb_dir=tmp), hists, key)
        assert not any(files for _, _, files in os.walk(tmp))              # the folder only had its stale files removed
    return figures


def _check_long_suptitle(tables, hists):
    """A long side A is wrapped at a space, never inside a hyphenated class name such as overhead-bridge.

    The side A is that of the real split s0.1.2.3.4.6.7.10.16.17.18; the figure is drawn from the data of s16 (the
    title is what matters). On Test, the default wrapping of 130 characters would end the first line in 'overhead-'.
    """
    import matplotlib.pyplot as plt
    side_a = ['car', 'bicycle', 'motorcycle', 'truck', 'bus', 'rider', 'traffic-sign', 'unpaved-road', 'overhead-bridge', 'gate',
              'pole-like-object']
    name, offsets = 's0.1.2.3.4.6.7.10.16.17.18', tables['offsets']

    def draw(tables_, hists_, key):
        score_hists = {region: hists_[key][:, r, offsets[2]:offsets[3]] for r, region in enumerate(PB.REGIONS)}
        rows = {region: tables_['metrics'][key, 's16', region] for region in PB.REGIONS}
        PB.plot_score(key, name, 'g', side_a, score_hists, rows, os.path.join(tables_['cb_dir'], 'long'))

    for key in CB.SET_KEYS:                                                  # three titles of different lengths
        fig = _captured_figures(tables, hists, key, draw)['long']
        lines = fig.texts[0].get_text().split('\n')
        assert not any(line.endswith('-') for line in lines), (key, lines)
        assert len(lines) == 2 and ' '.join(lines) == PB.suptitle(key, name, side_a), (key, lines)
        assert all(len(line) <= PB.SUPTITLE_WIDTH for line in lines)
        plt.close(fig)


def _check_figure_contents(cb, names):
    """What the figures draw, read back from their artists: colours, curves, titles, rows and letters."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import PathCollection
    tables = PB.load_tables(cb)
    hists = PB.load_hists(tables)
    _check_long_suptitle(tables, hists)
    metrics, boot = tables['metrics'], tables['bootstrap']
    for key in CB.SET_KEYS:
        figures = _captured_figures(tables, hists, key, PB.plot_set)
        assert list(figures) == [f'{i:02d}_{name}' for i, name in enumerate(names)] + ['summary', 'profile']
        offsets = tables['offsets']
        for k, name in enumerate(names):
            fig = figures[f'{k:02d}_{name}']
            left, right = fig.axes
            assert left.get_xlim() == right.get_xlim() and left.get_ylim() == right.get_ylim()    # shared axes
            assert left.get_yticks().size == 0 and not left.spines['top'].get_visible() and not left.spines['left'].get_visible()
            side_a = tables['splits'][k - 2]['names'] if k >= 2 else None
            assert fig.texts[0].get_text().replace('\n', ' ') == PB.suptitle(key, name, side_a)
            for r, (ax, region) in enumerate(((left, 'center'), (right, 'boundary'))):
                assert ax.get_title(loc='left') == PB.panel_title(region, metrics[key, name, region])
                assert [line.get_color() for line in ax.lines] == ['tab:blue', 'tab:red']          # ID, OOD
                assert len(ax.collections) == 2 and all(abs(c.get_alpha() - 0.3) < 1e-9 for c in ax.collections)
                legend = [t.get_text() for t in ax.get_legend().get_texts()]
                counts = hists[key][:, r, offsets[k]:offsets[k + 1]].sum(axis=1)
                assert legend == [f'ID  n = {counts[0]:,}', f'OOD  n = {counts[1]:,}']
                kind = tables['kinds'][k]
                for label, line in ((S.ID, ax.lines[0]), (S.OOD, ax.lines[1])):
                    x, y, bottom = PB.display_density(hists[key][label, r, offsets[k]:offsets[k + 1]], kind)
                    drawn_x, drawn_y = line.get_data()
                    assert np.all(np.isin(drawn_y, y)) and np.all(np.diff(drawn_x) > 0)
                    assert drawn_y.sum() * 0.1 == pytest.approx(1 - bottom, abs=0.02)          # the curve keeps the mass
                    inside = (drawn_x >= ax.get_xlim()[0]) & (drawn_x <= ax.get_xlim()[1])
                    assert drawn_y[inside].sum() * 0.1 >= 1 - bottom - 0.02                    # and the x range holds it
                notes = [t.get_text() for t in ax.texts]
                assert bool(notes) == (kind != 'energy') and all(t.startswith('in [0, 1e-40): ID ') for t in notes)
            plt.close(fig)
        # the summary: a row per score, the center and boundary values, the differences and the verdict letters
        fig = figures['summary']
        auroc_ax, j_ax = fig.axes
        assert fig.texts[0].get_text() == f'{PB.SET_NAMES[key]} · center against boundary'
        assert [t.get_text() for t in auroc_ax.get_yticklabels()] == names
        assert [t.get_fontweight() for t in auroc_ax.get_yticklabels()] == ['bold'] * 2 + ['normal'] * (len(names) - 2)
        assert auroc_ax.get_ylim() == (len(names) - 0.5, -0.5)                                   # the first score on top
        for ax, value, delta, digits in ((auroc_ax, 'auroc', 'dauroc', 2), (j_ax, 'j', 'dj', 3)):
            texts = [t for t in ax.texts if t.get_position()[0] > 1 and t.get_text()[:1] in '+-n']
            assert [t.get_text() for t in texts] == [PB._ci_text(boot[key, name], delta, digits) for name in names]
            for t, name in zip(texts, names):
                row = boot[key, name]
                assert (t.get_fontweight() == 'bold') == bool(row[delta + '_lo'] > 0 or row[delta + '_hi'] < 0)
            filled, ring = (c for c in ax.collections if isinstance(c, PathCollection))
            assert len(ring.get_facecolor()) == 0 and ring.get_sizes()[0] > filled.get_sizes()[0]    # a filled dot shows through
            assert any(list(line.get_ydata()) == [1.5, 1.5] for line in ax.lines)                   # the line under the references
            for collection, region in ((filled, 'center'), (ring, 'boundary')):
                assert np.allclose(collection.get_offsets()[:, 0], [metrics[key, n, region][value] for n in names])
        letters = [t.get_text() for t in j_ax.texts if t.get_text() in ('C', 'B', '·')]
        assert letters == [{'center': 'C', 'boundary': 'B', 'unclear': '·'}[boot[key, name]['set_verdict']] for name in names]
        plt.close(fig)
        # the profile: a thin line per split, the references bold, the 0.5 m cut between the second and third band
        fig = figures['profile']
        (ax,) = fig.axes
        assert len(ax.lines) == len(names) + 1
        flat_msp, flat_energy, cut = ax.lines[-3], ax.lines[-2], ax.lines[-1]
        for line, name in ((flat_msp, 'flat-msp'), (flat_energy, 'flat-energy')):
            assert line.get_linewidth() > 2 and line.get_color() == 'black'
            assert np.allclose(line.get_ydata(), [metrics[key, name, band]['auroc'] for band in CB.BAND_NAMES])
        assert flat_msp.get_linestyle() == '-' and flat_energy.get_linestyle() == '--'
        assert all(line.get_linewidth() < 1 for line in ax.lines[:len(names) - 2])
        assert [line.get_color() for line in ax.lines[:len(names) - 2]] == ['0.62'] * (len(names) - 2)
        assert list(cut.get_xdata()) == [1.5, 1.5] and cut.get_linestyle() == '--'
        assert [t.get_text() for t in ax.get_xticklabels()] == list(CB.BAND_NAMES)
        plt.close(fig)
    assert plt.get_fignums() == []


# ------------------------------------------------------------------ summary.md against the tables
def _read_tsv(path):
    with open(path) as fh:
        lines = fh.read().splitlines()
    header = lines[0].split('\t')
    return [dict(zip(header, line.split('\t'))) for line in lines[1:]]


def _section(text, heading, level='##'):
    match = re.search(r'^' + level + ' ' + re.escape(heading) + r'$(.*?)(?=^#{1,%d} |\Z)' % len(level), text, re.M | re.S)
    assert match, heading
    return match.group(1)


def _tables(section):
    """The Markdown tables of a section, as lists of rows of cells; the separator line is left out."""
    tables, current = [], []
    for line in section.splitlines() + ['']:
        if line.startswith('|'):
            current.append([cell.strip() for cell in line.strip().strip('|').split('|')])
        elif current:
            tables.append(current[:1] + current[2:])
            current = []
    return tables


def _check_summary_md(cb, names):
    with open(os.path.join(cb, 'summary.md')) as fh:
        text = fh.read()
    lines = text.splitlines()
    assert re.findall(r'^## .*$', text, re.M) == [
        '## Checks', '## Verdict', '## Test', '## Cetran', '## Test + Cetran', '## Distance profile', '## Reading']
    # the checks: the status and every item of checks.md, word for word
    with open(os.path.join(cb, 'checks.md')) as fh:
        checks = fh.read().splitlines()
    items = [line for line in checks if re.match(r'(Status: |- (PASS|FAIL|EXEMPT|NOT RUN) )', line)]
    assert len(items) == 8 and items[0].startswith('Status: ') and 'FAIL' in items[0]
    assert all(item in _section(text, 'Checks').splitlines() for item in items)
    verdicts = _read_tsv(os.path.join(cb, 'verdict.tsv'))
    assert [row['score'] for row in verdicts] == names
    _check_verdict_counts(text, verdicts)
    _check_intro_and_sweep_note(cb, text)
    # the per-set tables: the numbers of metrics.tsv and bootstrap.tsv, in score order
    metrics = {(r['set'], r['score'], r['subset']): r for r in _read_tsv(os.path.join(cb, 'metrics.tsv'))}
    boot = {(r['set'], r['score']): r for r in _read_tsv(os.path.join(cb, 'bootstrap.tsv'))}
    for key, title in (('test', 'Test'), ('cetran', 'Cetran'), ('test_cetran', 'Test + Cetran')):
        (table,) = _tables(_section(text, title))
        assert table[0] == ['score', 'AUROC c', 'AUROC b', 'ΔAUROC [CI]', 'J c', 'J b', 'ΔJ [CI]', 'set verdict']
        assert [row[0] for row in table[1:]] == names
        for row in table[1:]:
            c, b, d = metrics[key, row[0], 'center'], metrics[key, row[0], 'boundary'], boot[key, row[0]]
            assert row[1:] == [
                f"{float(c['auroc']):.2f}", f"{float(b['auroc']):.2f}",
                f"{float(d['dauroc']):+.2f} [{float(d['dauroc_lo']):+.2f}, {float(d['dauroc_hi']):+.2f}]",
                f"{float(c['j']):.3f}", f"{float(b['j']):.3f}",
                f"{float(d['dj']):+.3f} [{float(d['dj_lo']):+.3f}, {float(d['dj_hi']):+.3f}]", d['set_verdict']], (key, row[0])
    # the distance profile: points per band, then the AUROC and the J of every score in every band
    profile = _section(text, 'Distance profile')
    for key, title in (('test', 'Test'), ('cetran', 'Cetran'), ('test_cetran', 'Test + Cetran')):
        section = _section(profile, title, level='###')
        points, aurocs, js = _tables(section)
        assert points[1:] == [[band, f"{int(metrics[key, 'flat-msp', band]['n_id']):,}",
                               f"{int(metrics[key, 'flat-msp', band]['n_ood']):,}"] for band in CB.BAND_NAMES]
        assert aurocs[0] == ['score', *CB.BAND_NAMES] and [row[0] for row in aurocs[1:]] == names
        for row in aurocs[1:]:
            assert row[1:] == [f"{float(metrics[key, row[0], band]['auroc']):.2f}" for band in CB.BAND_NAMES]
        # J in nats, after the AUROC table and in the same layout (spec A5: "AUROC and J per distance band"), 3 decimals
        assert js[0] == ['score', *CB.BAND_NAMES] and [row[0] for row in js[1:]] == names
        for row in js[1:]:
            assert row[1:] == [f"{float(metrics[key, row[0], band]['j']):.3f}" for band in CB.BAND_NAMES], (key, row[0])
        assert js[1][1] == f"{float(metrics[key, 'flat-msp', CB.BAND_NAMES[0]]['j']):.3f}"      # one cell, recomputed by hand
        captions = section.splitlines()                                          # each table has its caption
        assert captions.index('AUROC in %:') < captions.index('J in nats:')
        assert captions[captions.index('AUROC in %:') + 2].startswith('| score |')
        assert captions[captions.index('J in nats:') + 2].startswith('| score |')
    # the reading holds counts only, and ends with the pointer to the experiment record
    signs, set_verdicts = _tables(_section(text, 'Reading'))
    assert signs[0] == ['set', 'measure', 'above 0', 'below 0', 'interval above 0', 'interval below 0', 'no value']
    want_signs, want_verdicts = [], []
    for key, title in (('test', 'Test'), ('cetran', 'Cetran'), ('test_cetran', 'Test + Cetran')):
        rows = [boot[key, name] for name in names]
        for measure, delta in (('ΔAUROC', 'dauroc'), ('ΔJ', 'dj')):
            want_signs.append([title, measure, str(sum(float(r[delta]) > 0 for r in rows)), str(sum(float(r[delta]) < 0 for r in rows)),
                               str(sum(float(r[delta + '_lo']) > 0 for r in rows)), str(sum(float(r[delta + '_hi']) < 0 for r in rows)), '0'])
        want_verdicts.append([title] + [str(sum(r['set_verdict'] == v for r in rows)) for v in ('center', 'boundary', 'unclear')])
    assert signs[1:] == want_signs
    assert set_verdicts[0] == ['set', 'center', 'boundary', 'unclear'] and set_verdicts[1:] == want_verdicts
    assert lines[-1] == 'The interpretation is in the experiment record.'
    assert not re.search(r'\bnan\b', text, re.I)


def _check_verdict_counts(text, verdicts):
    """The counts of splits under each verdict and the two references, as verdict.tsv has them."""
    counts, references = _tables(_section(text, 'Verdict'))
    assert counts[0][:2] == ['verdict', 'splits']
    assert [row[0] for row in counts[1:]] == ['supports', 'contradicts', 'mixed']
    for row in counts[1:]:
        named = [v['score'] for v in verdicts[2:] if v['verdict'] == row[0]]
        assert int(row[1]) == len(named), row
        assert row[2] == (', '.join(named) if row[0] != 'mixed' else ''), row     # the mixed ones are not listed
    assert references[0] == ['score', 'Test', 'Cetran', 'Test + Cetran', 'verdict']
    assert references[1:] == [[v['score'], v['test'], v['cetran'], v['test_cetran'], v['verdict']] for v in verdicts[:2]]
    reading = _section(text, 'Reading')                                       # the reading counts them again, and the references
    tally = {v: sum(row['verdict'] == v for row in verdicts[2:]) for v in ('supports', 'contradicts', 'mixed')}
    assert (f"- Splits: {len(verdicts) - 2} analysed; {tally['supports']} support, {tally['contradicts']} contradict, "
            f"{tally['mixed']} are mixed.") in reading
    for row in verdicts[:2]:
        assert (f"{row['score']} {row['verdict']} (Test {row['test']}, Cetran {row['cetran']}, "
                f"Test + Cetran {row['test_cetran']})") in reading


def _check_intro_and_sweep_note(cb, text):
    """The table of the sets above the checks, and what the checks section says about the sweep table."""
    with open(os.path.join(cb, 'meta.json')) as fh:
        meta = json.load(fh)
    (sets,) = _tables(text.split('## Checks')[0])
    assert sets[0] == ['set', 'frames', 'ID points', 'OOD points', 'boundary share of ID', 'boundary share of OOD']
    assert [row[0] for row in sets[1:]] == ['Test', 'Cetran', 'Test + Cetran']
    for row, key in zip(sets[1:], CB.SET_KEYS):
        info = meta['sets'][key]
        assert row[1:] == [f"{info['frames']:,}", f"{info['n_id']:,}", f"{info['n_ood']:,}",
                           f"{100 * info['boundary_share_id']:.2f}%", f"{100 * info['boundary_share_ood']:.2f}%"]
    with open(os.path.join(cb, 'checks.md')) as fh:
        sweep = [line for line in fh.read().splitlines() if line.startswith('|')][2:]
    status = lambda line: line.strip().strip('|').split('|')[-1].strip()      # noqa: E731
    tally = {name: sum(status(line) == name for line in sweep) for name in ('PASS', 'EXEMPT', 'FAIL')}
    section = _section(text, 'Checks').splitlines()
    assert (f"The comparison with the sweep logs has {len(sweep)} rows ({tally['PASS']} PASS, {tally['EXEMPT']} EXEMPT, "
            f"{tally['FAIL']} FAIL); the whole table is in `checks.md`.") in section
    assert tally['FAIL'] > 0
    assert all((line in section) == (status(line) == 'FAIL') for line in sweep)     # a FAIL row is never left out


# ------------------------------------------------------------------ empty subsets, stale files, refusals
def _check_damaged_copy(cb):
    """Test loses its boundary OOD points and gets points in the bottom bin: nothing may crash, and the reading follows."""
    import matplotlib.pyplot as plt
    with tempfile.TemporaryDirectory() as tmp:
        copy = os.path.join(tmp, 'center_boundary')
        shutil.copytree(cb, copy)
        splits = CB.read_splits_tsv(os.path.join(copy, 'splits.tsv'))
        bottom_bin = int(S.score_axis([split['name'] for split in splits])['offsets'][2])          # the bin [0, 1e-40) of s16
        acc = CB.load_hist(os.path.join(copy, 'hist.npz'))
        in_test = np.flatnonzero(acc['block_set'] == CB.SETS.index('test'))
        acc['block_hist'][in_test, S.OOD, S.BOUNDARY, :] = 0
        acc['block_hist'][in_test[0], S.ID, S.CENTER, bottom_bin] += 2000
        acc['block_hist'][in_test[0], S.OOD, S.CENTER, bottom_bin] += 300
        acc['band_hist'][CB.SETS.index('test'), S.OOD, CB.BAND_NAMES.index('2+'), :] = 0   # no OOD point 2 m or more away on Test
        CB.save_hist(os.path.join(copy, 'hist.npz'), acc)
        CB.summarise(acc, splits, copy, n_resamples=20, workers=1)
        rows = {(r['set'], r['score'], r['subset']): r for r in _read_tsv(os.path.join(copy, 'metrics.tsv'))}
        assert rows['test', 's16', 'boundary']['auroc'] == 'nan' and rows['cetran', 's16', 'boundary']['auroc'] != 'nan'
        stale, note = (os.path.join(copy, 'plots', 'test', name) for name in ('99_old.png', 'notes.txt'))
        for path in (stale, note):
            with open(path, 'wb'):
                pass
        tables = PB.load_tables(copy)
        hists = PB.load_hists(tables)
        PB.plot_set(tables, hists, 'test')
        assert not os.path.exists(stale) and os.path.exists(note)             # a stale figure goes, other files stay
        assert os.path.getsize(os.path.join(copy, 'plots', 'test', '02_s16.png')) > 0
        assert plt.get_fignums() == []
        # the share in the bottom bin is written in the corner; a panel without OOD points says so
        figures = _captured_figures(tables, hists, 'test', PB.plot_set)
        fig, offsets = figures['02_s16'], tables['offsets']
        n_id, n_ood = hists['test'][:, S.CENTER, offsets[2]:offsets[3]].sum(axis=1)
        assert fig.axes[0].texts[0].get_text() == f'in [0, 1e-40): ID {100 * 2000 / n_id:.2f}%, OOD {100 * 300 / n_ood:.2f}%'
        assert fig.axes[1].texts[0].get_text() == 'in [0, 1e-40): ID 0%, OOD n/a'
        assert [t.get_text() for t in fig.axes[1].get_legend().get_texts()][1] == 'OOD  no points'
        hlines, filled, ring = figures['summary'].axes[0].collections           # no boundary values: no ring and no dumbbell line
        assert len(hlines.get_segments()) == 0 and len(filled.get_offsets()) == 5 and len(ring.get_offsets()) == 0
        for figure in figures.values():
            plt.close(figure)
        # summary.md: n/a for what has no value, the mixed splits counted, and a --limit run says what it covers
        with open(os.path.join(copy, 'meta.json')) as fh:
            meta = json.load(fh)
        meta['limit'] = 20
        with open(os.path.join(copy, 'meta.json'), 'w') as fh:
            json.dump(meta, fh)
        with open(os.path.join(copy, 'checks.md')) as fh:
            kept = fh.read().split('## Against the sweep logs')[0]            # a --limit run has no table against the sweep logs
        with open(os.path.join(copy, 'checks.md'), 'w') as fh:
            fh.write(kept)
        text = PB.write_summary_md(copy)
        assert 'n/a' in _section(text, 'Test') and 'n/a' not in _section(text, 'Cetran')
        assert not re.search(r'\bnan\b', text, re.I)
        _, aurocs, js = _tables(_section(_section(text, 'Distance profile'), 'Test', level='###'))
        for table in (aurocs, js):                                              # a band without OOD points has no AUROC and no J
            assert table[0][-1] == '2+' and {row[-1] for row in table[1:]} == {'n/a'}
            assert all('n/a' not in row[1:-1] for row in table[1:])             # and the other bands are not affected
        verdicts = _read_tsv(os.path.join(copy, 'verdict.tsv'))
        assert any(v['verdict'] == 'mixed' for v in verdicts)                   # Test has no boundary OOD points: unclear
        _check_verdict_counts(text, verdicts)
        assert 'This is a smoke run (`--limit 20`): it covers the first 10 frames of Test and of Cetran only' in text
        assert 'There is no comparison with the sweep logs' in text and 'The rows that FAIL' not in text
        with open(os.path.join(copy, 'summary.md')) as fh:
            assert fh.read() == text == PB.write_summary_md(copy)                # what is returned is what is written
        assert sorted(os.listdir(copy)) == sorted(os.listdir(cb))                  # no temporary file is left


def _check_refusals(cb):
    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(FileNotFoundError, match='meta.json'):
            PB.main([tmp])                                                    # nothing to plot in an empty folder
        copy = os.path.join(tmp, 'center_boundary')
        shutil.copytree(cb, copy)
        path = os.path.join(copy, 'metrics.tsv')                              # one point count that hist.npz does not have
        with open(path) as fh:
            lines = fh.read().splitlines()
        cells = lines[2].split('\t')
        assert cells[2] == 'center'
        cells[4] = str(int(cells[4]) + 1)
        lines[2] = '\t'.join(cells)
        with open(path, 'w') as fh:
            fh.write('\n'.join(lines) + '\n')
        tables = PB.load_tables(copy)
        with pytest.raises(ValueError, match='metrics.tsv'):
            PB.load_hists(tables)
        shutil.copy(os.path.join(cb, 'metrics.tsv'), path)
        with open(os.path.join(copy, 'splits.tsv')) as fh:                    # a split list that hist.npz was not made for
            kept = fh.read().splitlines()[:-1]
        with open(os.path.join(copy, 'splits.tsv'), 'w') as fh:
            fh.write('\n'.join(kept) + '\n')
        with pytest.raises(ValueError, match='splits.tsv'):
            PB.load_tables(copy)
    # the folder of figures is never inside data/: nothing is created there
    inside = os.path.join(CB._REPO_ROOT, 'data', 'center_boundary_plots_must_not_exist')
    with pytest.raises(ValueError, match='data'):
        PB.main([inside])
    assert not os.path.exists(inside)
    assert PB._parse_args([]).cb_dir == 'work_dirs/p3former_2xb1_3x_dso_ood_dump/center_boundary'


if __name__ == '__main__':
    test_display_density_area()
    test_plots_and_summary()
    print('ALL TESTS PASSED')
