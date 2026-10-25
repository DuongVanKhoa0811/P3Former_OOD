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
    print('ALL TESTS PASSED')
