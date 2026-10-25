"""Tests for tools/center_boundary/center_boundary_stats.py, the pure histogram
statistics of the center/boundary analysis.

Run from the repo root:
    /home/khoadv/miniconda3/envs/p3former/bin/python tests/test_center_boundary_stats.py
or with pytest:
    /home/khoadv/miniconda3/envs/p3former/bin/python -m pytest -q tests/test_center_boundary_stats.py
"""
import os
import sys

import numpy as np
import pytest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.join(_REPO_ROOT, 'tools'), os.path.join(_REPO_ROOT, 'tools', 'center_boundary'),
           os.path.join(_REPO_ROOT, 'tests')):
    sys.path.insert(0, _p)
import center_boundary_stats as S  # noqa: E402
from evaluation.functional.ood_eval import binary_ood_metrics  # noqa: E402


def test_fine_edges():
    g, u, e = S.fine_edges('g'), S.fine_edges('u'), S.fine_edges('energy')
    assert (len(g) - 1, len(u) - 1, len(e) - 1) == (8701, 13701, 50000)
    for edges in (g, u, e):
        assert np.all(np.diff(edges) > 0)
    assert g[0] == 0.0 and g[1] == 1e-40 and g[-1] == 0.5 and u[-1] == 1.0
    assert np.array_equal(g, u[:len(g)])
    edge_set = set(g.tolist())
    for p in range(-40, 0):                       # 1e-7 and 1e-5 included
        assert float(f'1e{p}') in edge_set
    assert ((g >= 1e-7) & (g < 1e-6)).sum() == 100
    assert np.allclose(np.diff(g[g >= 0.01]), 1e-4, rtol=0, atol=1e-12)
    assert e[0] == -200.0 and e[-1] == 50.0 and np.allclose(np.diff(e), 0.005)
    print('test_fine_edges passed')


def test_bin_index():
    g = S.fine_edges('g')
    b = S.bin_index(np.array([0.0, 5e-41, 1e-40, 1e-7, np.nextafter(1e-7, 0), 0.5, 0.7]), g)
    assert b[0] == b[1] == 0 and b[2] == 1
    assert g[b[3]] == 1e-7 and g[b[4] + 1] == 1e-7          # an edge opens its own bin
    assert b[5] == b[6] == len(g) - 2                        # top bin closed, overflow clipped
    print('test_bin_index passed')


def test_score_axis():
    ax = S.score_axis(['s0.1', 's16'])
    assert ax['names'] == ['flat-msp', 'flat-energy', 's0.1', 's16']
    assert ax['kinds'] == ['u', 'energy', 'g', 'g']
    assert list(ax['offsets']) == [0, 13701, 63701, 72402, 81103]
    print('test_score_axis passed')


def test_assign_blocks():
    assert S.assign_blocks(['a'] * 1486 + ['b'] * 681 + ['c'] * 458).max() + 1 == 53
    assert S.assign_blocks(['d'] * 401 + ['e'] * 202 + ['f'] * 377).max() + 1 == 20
    assert np.bincount(S.assign_blocks(['x'] * 74)).tolist() == [74]
    assert np.bincount(S.assign_blocks(['x'] * 75)).tolist() == [50, 25]
    assert np.bincount(S.assign_blocks(['x'] * 20)).tolist() == [20]
    assert np.bincount(S.assign_blocks(['x'] * 60 + ['y'] * 10)).tolist() == [60, 10]
    with pytest.raises(ValueError):
        S.assign_blocks(['x', 'y', 'x'])                     # a sequence must be contiguous
    print('test_assign_blocks passed')


def test_coarse_cuts():
    rng = np.random.RandomState(0)
    h_id, h_ood = rng.poisson(50, 2000), rng.poisson(5, 2000)
    cuts = S.coarse_cuts(h_id, h_ood)
    assert cuts[0] == 0 and cuts[-1] == 2000 and np.all(np.diff(cuts) > 0) and len(cuts) <= 101
    w = 0.5 * h_id / h_id.sum() + 0.5 * h_ood / h_ood.sum()
    assert S.merge_bins(w, cuts).max() <= 0.01 + w.max() + 1e-12
    h_id[700] = 10 * h_id.sum()                              # one fine bin holds ~45% of the mixture
    cuts = S.coarse_cuts(h_id, h_ood)
    assert 701 in cuts and len(cuts) < 101                   # coinciding cuts dropped
    print('test_coarse_cuts passed')


def test_kl_divergences():
    a, b, j = S.kl_divergences(np.array([3, 1]), np.array([1, 3]))
    assert np.isclose(a, 0.4 * np.log(7 / 3)) and np.isclose(b, a) and np.isclose(j, 0.8 * np.log(7 / 3))
    assert S.kl_divergences(np.array([4, 2, 9]), np.array([4, 2, 9]))[2] == 0.0
    a, _, j = S.kl_divergences(np.array([5, 0]), np.array([0, 5]))   # +0.5 keeps empty bins finite
    assert np.isclose(a, 5 / 6 * np.log(11)) and np.isclose(j, 5 / 3 * np.log(11))
    print('test_kl_divergences passed')


def test_tau95_and_measures():
    assert S.tau95_index(np.array([3, 2, 5, 90])) == 2
    assert S.tau95_index(np.array([10, 0, 5, 85])) == 0
    rng = np.random.RandomState(1)
    h_id, h_ood = rng.poisson(30, 500), rng.poisson(3, 500)
    j = S.tau95_index(h_ood)
    tail = np.cumsum(h_ood[::-1])[::-1]
    assert tail[j] / h_ood.sum() >= 0.95 and tail[j + 1] / h_ood.sum() < 0.95
    assert np.isclose(S.ood_metrics(h_id, h_ood)['fpr95'], h_id[j:].sum() / h_id.sum())
    m = S.measures(h_id, h_ood, S.coarse_cuts(h_id, h_ood))
    assert (m['n_id'], m['n_ood']) == (h_id.sum(), h_ood.sum()) and m['j'] > 0
    print('test_tau95_and_measures passed')


def test_metrics_match_binary_ood_metrics():
    rng = np.random.RandomState(2)
    s = np.array([1e-9, 3e-6, 2e-3, 0.02, 0.3])[rng.randint(0, 5, 4000)]
    ood = rng.rand(4000) < 0.1 + 0.15 * (s > 1e-3)
    n = len(S.fine_edges('g')) - 1
    b = S.bin_index(s, S.fine_edges('g'))
    m = S.ood_metrics(np.bincount(b[~ood], minlength=n), np.bincount(b[ood], minlength=n))
    ref = binary_ood_metrics([s], [ood], num_bins=2**20)
    assert all(abs(m[k] - ref[k]) < 1e-9 for k in ('auroc', 'ap', 'fpr95'))
    print('test_metrics_match_binary_ood_metrics passed')


def test_merge_below():
    g = S.fine_edges('g')
    h = np.arange(len(g) - 1)
    merged, edges = S.merge_below(h, g, 1e-7)
    j = int(np.flatnonzero(g == 1e-7)[0])
    assert merged[0] == h[:j].sum() and np.array_equal(merged[1:], h[j:]) and merged.sum() == h.sum()
    assert edges[0] == 0.0 and edges[1] == 1e-7 and len(edges) == len(merged) + 1
    with pytest.raises(ValueError):
        S.merge_below(h, g, 1.5e-7)
    print('test_merge_below passed')


def test_bootstrap_weights():
    seq = ['a'] * 5 + ['b'] * 3
    w = S.bootstrap_weights(seq, n_resamples=200, seed=0)
    assert w.shape == (200, 8) and w.dtype == np.int32
    assert np.array_equal(w, S.bootstrap_weights(seq, n_resamples=200, seed=0))
    assert not np.array_equal(w, S.bootstrap_weights(seq, n_resamples=200, seed=1))
    assert np.all(w[:, :5].sum(1) == 5) and np.all(w[:, 5:].sum(1) == 3)   # within each sequence
    assert w[:, :5].max() > 1                                              # with replacement
    print('test_bootstrap_weights passed')


def _known_blocks(rng, nb):
    h = np.zeros((nb, 2, 2, 3), np.int32)
    n = rng.randint(50, 500, nb)
    h[:, S.ID, S.CENTER, 0] = n                                     # center: perfectly separated
    h[:, S.OOD, S.CENTER, 2] = n // 10 + 1
    h[:, S.ID, S.BOUNDARY] = h[:, S.OOD, S.BOUNDARY] = rng.randint(1, 50, (nb, 3))   # boundary: identical
    return h


def test_bootstrap_ci_covers_known_difference():
    rng = np.random.RandomState(0)
    h = _known_blocks(rng, 12)
    axis = {'names': ['x'], 'kinds': ['g'], 'offsets': np.array([0, 3])}
    w = S.bootstrap_weights(['a'] * 7 + ['b'] * 5, n_resamples=300)
    d = S.bootstrap_deltas(h, w, axis, [np.array([0, 1, 2, 3])])
    assert d.shape == (300, 1, 2)
    assert np.allclose(d[:, 0, 1], 0.5)                             # ΔAUROC = 1.0 - 0.5 in every resample
    assert np.all(d[:, 0, 0] > 0)                                   # J(boundary) = 0
    noisy = h.copy()
    noisy[:, S.OOD, S.CENTER, 0] = rng.randint(0, 40, 12)           # center now varies by block
    d = S.bootstrap_deltas(noisy, w, axis, [np.array([0, 1, 2, 3])])
    full = noisy.sum(0)
    m_c = S.measures(full[S.ID, S.CENTER], full[S.OOD, S.CENTER], np.array([0, 1, 2, 3]))
    m_b = S.measures(full[S.ID, S.BOUNDARY], full[S.OOD, S.BOUNDARY], np.array([0, 1, 2, 3]))
    lo, hi = S.percentile_ci(d[:, 0, 1])
    assert lo <= m_c['auroc'] - m_b['auroc'] <= hi
    print('test_bootstrap_ci_covers_known_difference passed')


def test_bootstrap_deltas_scores_and_rows():
    # three scores of 3, 5 and 2 bins on one axis: each one reads its own bins and its own cuts
    rng = np.random.RandomState(5)
    h = np.zeros((12, 2, 2, 10), np.int32)
    h[:] = rng.randint(1, 50, (12, 1, 1, 10))                       # ID and OOD identical in both regions ...
    h[:, S.ID, S.CENTER, 0:3] = [20, 0, 0]                          # ... except a: center separated
    h[:, S.OOD, S.CENTER, 0:3] = [0, 0, 5]
    h[:, S.ID, S.BOUNDARY, 3:8] = [20, 0, 0, 0, 0]                  # and b: boundary separated
    h[:, S.OOD, S.BOUNDARY, 3:8] = [0, 0, 0, 0, 5]
    axis ={'names': ['a', 'b', 'c'], 'kinds': ['g', 'g', 'g'], 'offsets': np.array([0, 3, 8, 10])}
    cuts = [np.array([0, 1, 2, 3]), np.array([0, 1, 3, 5]), np.array([0, 1, 2])]
    w = S.bootstrap_weights(['x'] * 7 + ['y'] * 5, n_resamples=40)
    d = S.bootstrap_deltas(h, w, axis, cuts)
    assert d.shape == (40, 3, 2)
    assert np.allclose(d[:, :, 1], [0.5, -0.5, 0.0])                # ΔAUROC of a, b and c, in score order
    assert np.all(d[:, 0, 0] > 0) and np.all(d[:, 1, 0] < 0) and np.all(d[:, 2, 0] == 0)    # and the sign of ΔJ
    noisy = rng.randint(0, 50, h.shape).astype(np.int32)            # every resample now differs
    full = S.bootstrap_deltas(noisy, w, axis, cuts)
    assert not np.allclose(full[0], full[1])
    for rows in (slice(10, 25), slice(3, 4), slice(0, 0)):          # any rows of the weights give the same rows
        assert np.array_equal(S.bootstrap_deltas(noisy, w[rows], axis, cuts), full[rows])
    for r in (0, 17, 39):                                           # a resample is the weighted sum of the blocks
        counts = np.tensordot(w[r].astype(np.int64), noisy.astype(np.int64), axes=(0, 0))
        for k in range(3):
            bins = slice(axis['offsets'][k], axis['offsets'][k + 1])
            m_c = S.measures(counts[S.ID, S.CENTER, bins], counts[S.OOD, S.CENTER, bins], cuts[k])
            m_b = S.measures(counts[S.ID, S.BOUNDARY, bins], counts[S.OOD, S.BOUNDARY, bins], cuts[k])
            assert np.allclose(full[r, k], [m_c['j'] - m_b['j'], m_c['auroc'] - m_b['auroc']], rtol=0, atol=1e-12)
    print('test_bootstrap_deltas_scores_and_rows passed')


def test_verdict_rules():
    assert S.set_verdict((0.1, 0.3), (0.2, 0.5)) == 'center'
    assert S.set_verdict((-0.3, -0.1), (-0.5, -0.2)) == 'boundary'
    assert S.set_verdict((0.1, 0.3), (-0.1, 0.2)) == 'unclear'
    assert S.set_verdict((0.0, 0.3), (0.1, 0.2)) == 'unclear'      # a bound at 0 is not above 0
    assert S.set_verdict((-0.3, 0.0), (-0.2, -0.1)) == 'unclear'
    assert S.set_verdict((0.1, 0.3), (-0.5, -0.2)) == 'unclear'
    table = {('center', 'center'): 'supports', ('boundary', 'boundary'): 'contradicts'}
    for t in ('center', 'boundary', 'unclear'):
        for c in ('center', 'boundary', 'unclear'):
            assert S.score_verdict(t, c) == table.get((t, c), 'mixed')
    print('test_verdict_rules passed')


def test_empty_subsets_give_nan():
    cuts = np.array([0, 1, 2, 3])
    nan_keys = ('auroc', 'ap', 'fpr95', 'kl_id_ood', 'kl_ood_id', 'j')
    h, zero = np.array([4, 0, 6]), np.zeros(3, np.int64)
    full = S.measures(h, np.array([1, 2, 3]), cuts)
    assert not any(np.isnan(full[k]) for k in nan_keys)
    for h_id, h_ood in ((h, zero), (zero, h), (zero, zero)):         # no OOD, no ID, no point
        m = S.measures(h_id, h_ood, cuts)
        assert (m['n_id'], m['n_ood']) == (h_id.sum(), h_ood.sum())  # the counts are kept
        assert all(np.isnan(m[k]) for k in nan_keys)
        assert list(m) == list(full)                                 # same keys, same order
    lo, hi = S.percentile_ci(np.array([0.1, np.nan, 0.3]))
    assert np.isnan(lo) and np.isnan(hi)
    lo, hi = S.percentile_ci(np.arange(101) / 100)                   # without NaN: the 2.5th and 97.5th percentiles
    assert np.isclose(lo, 0.025) and np.isclose(hi, 0.975)
    assert S.set_verdict((np.nan, np.nan), (0.1, 0.2)) == 'unclear'
    assert S.set_verdict((0.1, 0.2), (np.nan, np.nan)) == 'unclear'
    assert S.set_verdict((0.1, np.nan), (0.2, 0.5)) == 'unclear'     # one NaN bound is enough, whichever side
    assert S.set_verdict((np.nan, -0.1), (-0.5, -0.2)) == 'unclear'
    # a resample that leaves out the only block with OOD boundary points has an empty subset: NaN, no error
    blocks = np.zeros((3, 2, 2, 3), np.int32)
    blocks[:, S.ID] = 5
    blocks[:, S.OOD, S.CENTER] = [4, 1, 0]
    blocks[0, S.OOD, S.BOUNDARY] = [2, 2, 2]
    axis = {'names': ['x'], 'kinds': ['g'], 'offsets': np.array([0, 3])}
    weights = np.array([[1, 1, 1], [0, 2, 1], [1, 0, 2]], np.int32)  # only resample 1 leaves out block 0
    d = S.bootstrap_deltas(blocks, weights, axis, [cuts])
    assert np.isfinite(d[[0, 2]]).all() and np.isnan(d[1]).all()
    ci_dj, ci_dauroc = S.percentile_ci(d[:, 0, 0]), S.percentile_ci(d[:, 0, 1])
    assert np.isnan(ci_dj).all() and np.isnan(ci_dauroc).all()
    assert S.set_verdict(ci_dj, ci_dauroc) == 'unclear'
    print('test_empty_subsets_give_nan passed')


def test_kl_and_measures_orientation():
    a, b, j = S.kl_divergences(np.array([3, 1]), np.array([1, 1]))   # ID is (.7, .3), OOD is (.5, .5)
    assert np.isclose(a, 0.7 * np.log(0.7 / 0.5) + 0.3 * np.log(0.3 / 0.5))       # KL(ID||OOD)
    assert np.isclose(b, 0.5 * np.log(0.5 / 0.7) + 0.5 * np.log(0.5 / 0.3))       # KL(OOD||ID)
    assert not np.isclose(a, b) and np.isclose(j, a + b)
    rng = np.random.RandomState(3)
    ramp = np.linspace(0, 1, 400)
    h_id = rng.poisson(30 * (1 - ramp) + 1)                          # many ID points, at low scores
    h_ood = rng.poisson(4 * ramp ** 2 + 0.2)                         # fewer OOD points, at high scores
    cuts = S.coarse_cuts(h_id, h_ood)
    m = S.measures(h_id, h_ood, cuts)
    assert set(m) == {'n_id', 'n_ood', 'auroc', 'ap', 'fpr95', 'kl_id_ood', 'kl_ood_id', 'j'}
    assert (m['n_id'], m['n_ood']) == (h_id.sum(), h_ood.sum()) and m['n_id'] != m['n_ood']
    assert m['auroc'] > 0.5 > S.ood_metrics(h_ood, h_id)['auroc']    # OOD is the positive class
    ref = S.ood_metrics(h_id, h_ood)
    assert all(m[k] == ref[k] for k in ('auroc', 'ap', 'fpr95'))
    kl = S.kl_divergences(S.merge_bins(h_id, cuts), S.merge_bins(h_ood, cuts))
    assert (m['kl_id_ood'], m['kl_ood_id'], m['j']) == kl
    assert not np.isclose(m['kl_id_ood'], m['kl_ood_id'])            # the pair is not symmetric
    for bad_id, bad_ood in ((np.array([3, 1]), np.array([[1, 1], [1, 1]])),    # broadcasts to a wrong KL
                            (np.array([3, 1, 2]), np.array([1, 1])),
                            (np.ones((2, 2)), np.ones((2, 2))),                # same shape but not 1-D
                            (np.float64(3), np.float64(1))):
        with pytest.raises(ValueError):
            S.kl_divergences(bad_id, bad_ood)
    print('test_kl_and_measures_orientation passed')


if __name__ == '__main__':
    test_fine_edges()
    test_bin_index()
    test_score_axis()
    test_assign_blocks()
    test_coarse_cuts()
    test_kl_divergences()
    test_tau95_and_measures()
    test_metrics_match_binary_ood_metrics()
    test_merge_below()
    test_bootstrap_weights()
    test_bootstrap_ci_covers_known_difference()
    test_bootstrap_deltas_scores_and_rows()
    test_verdict_rules()
    test_empty_subsets_give_nan()
    test_kl_and_measures_orientation()
    print('ALL TESTS PASSED')
