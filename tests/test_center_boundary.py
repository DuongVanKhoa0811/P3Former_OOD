"""Tests for tools/center_boundary/center_boundary.py, the per-frame primitives of
the center/boundary analysis: the alignment check of a logit dump with its PLY,
the evaluation labels, the edge distance, the region and band of a point, and
the 35 float64 scores; and the list of the robust splits read from the sweep logs.

Run from the repo root:
    /home/khoadv/miniconda3/envs/p3former/bin/python tests/test_center_boundary.py
or with pytest:
    /home/khoadv/miniconda3/envs/p3former/bin/python -m pytest -q tests/test_center_boundary.py
"""
import glob
import math
import os
import sys
import tempfile

import numpy as np
import pytest
import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.join(_REPO_ROOT, 'tools'), os.path.join(_REPO_ROOT, 'tools', 'center_boundary'),
           os.path.join(_REPO_ROOT, 'tests')):
    sys.path.insert(0, _p)
import center_boundary as CB  # noqa: E402
import center_boundary_fixtures as fx  # noqa: E402
import summarize_hierarchy_ablation as sha  # noqa: E402
from p3former.utils.ood_scores import compute_ood_scores  # noqa: E402


def test_excluded_analyses_not_used():
    folder = os.path.join(_REPO_ROOT, 'tools', 'center_boundary')
    paths = glob.glob(os.path.join(folder, '*.py')) + glob.glob(os.path.join(folder, 'site', '*'))
    assert os.path.join(folder, 'center_boundary.py') in paths
    for path in paths:
        with open(path) as fh:
            text = fh.read()
        for word in ('divided_mass', 'resemblance'):
            assert word not in text, f'{path} mentions {word}'
    print('test_excluded_analyses_not_used passed')


def test_slug_and_label_lut():
    assert CB.slug('(2024-04-29) One-North Route 2 Day') == '2024-04-29-One-North-Route-2-Day'
    lut = CB.label_lut()
    assert lut.shape == (256,) and lut[3] == 0 and lut[15] == 16 and lut[27] == 23
    assert all(lut[r] == 24 for r in (0, 17, 25, 26, 28, 29, 30, 255))
    here = os.getcwd()
    with tempfile.TemporaryDirectory() as elsewhere:
        try:
            os.chdir(elsewhere)                                 # the map does not depend on the working directory
            assert np.array_equal(CB.label_lut(), lut)
        finally:
            os.chdir(here)
    print('test_slug_and_label_lut passed')


def _aligned_frame(n=200):
    rng = np.random.RandomState(0)
    rec = np.zeros(n, fx.PLY_DTYPE)
    rec['x'], rec['y'], rec['z'] = rng.uniform(-5, 5, (3, n))
    rec['semantic'] = rng.choice([0, 3, 8, 15, 17, 22, 24, 28], n)
    lut = CB.label_lut()
    return fx.aligned_dump(rec, lut, 'x/a.ply'), rec, lut


def test_check_alignment_raises_on_each_mismatch():
    dump, ply, lut = _aligned_frame()
    CB.check_alignment(dump, ply, lut, 'x/a.ply', 'seq/00000001')
    # the real dumps store lidar_path as a 0-d string array, and its spelling may differ from the pkl's
    CB.check_alignment(dict(dump, lidar_path=np.array('./x//a.ply')), ply, lut, 'x/a.ply', 'seq/00000001')
    mutations = (
        ('points', lambda d: d.update(logits=d['logits'][1:], mapped=d['mapped'][1:])),
        ('logits', lambda d: d['logits'].__setitem__((0, 0), np.nan)),
        ('mapped', lambda d: d['mapped'].__setitem__(0, (d['mapped'][0] + 1) % 24)),
        ('ood', lambda d: d['ood'].__setitem__(0, not d['ood'][0])),
        ('valid', lambda d: d['valid'].__setitem__(0, not d['valid'][0])),
        ('lidar_path', lambda d: d.update(lidar_path='y/a.ply')))
    for check, mutate in mutations:
        bad = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in dump.items()}
        mutate(bad)
        with pytest.raises(CB.AlignmentError, match=check):
            CB.check_alignment(bad, ply, lut, 'x/a.ply', 'seq/00000001')
    print('test_check_alignment_raises_on_each_mismatch passed')


def test_eval_labels():
    mapped = np.array([0, 23, 24, 24, 5], np.int16)
    ood = np.array([0, 0, 1, 0, 0], bool)
    assert CB.eval_labels(mapped, ood).tolist() == [0, 23, 24, 25, 5]
    print('test_eval_labels passed')


def test_edge_distance_brute_force():
    rng = np.random.RandomState(0)
    xyz = rng.uniform(0, 6, (400, 3)).astype(np.float32)
    labels = rng.choice(np.array([0, 3, 24, 25], np.uint8), 400)
    xyz = np.concatenate([xyz, xyz[:10]])                       # duplicates: 5 same label, 5 another
    labels = np.concatenate([labels, labels[:5], (labels[5:10] + 1) % 26]).astype(np.uint8)
    d = CB.edge_distance(xyz, labels)
    full = np.linalg.norm(xyz[:, None].astype(np.float64) - xyz[None], axis=-1)
    full[labels[:, None] == labels[None]] = np.inf             # same label never counts; ignored (25) does
    assert d.dtype == np.float32 and np.allclose(d, np.minimum(full.min(1), 3.0), atol=1e-5)
    assert np.all(d[[5, 6, 7, 8, 9, 405, 406, 407, 408, 409]] == 0)
    assert np.all(CB.edge_distance(xyz, np.zeros(len(xyz), np.uint8)) == 3.0)
    far = np.array([[0, 0, 0], [4, 0, 0]], np.float32)
    assert CB.edge_distance(far, np.array([1, 2], np.uint8)).tolist() == [3.0, 3.0]   # the cap
    print('test_edge_distance_brute_force passed')


def test_regions_and_bands():
    d = np.array([0, 0.2499, 0.25, 0.4999, 0.5, 0.9999, 1.0, 1.9999, 2.0, 3.0], np.float32)
    region, band = CB.regions_and_bands(d)
    assert region.tolist() == [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]   # d = 0.5 is center
    assert band.tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    print('test_regions_and_bands passed')


def test_frame_scores_brute_force():
    rng = np.random.RandomState(0)
    z = (2 * rng.randn(30, 24)).astype(np.float16)
    z[:20, 5] = 30                                              # confident: u and g near 1e-13
    masks = np.zeros((3, 24), bool)
    masks[0, 5] = True; masks[1, [0, 1, 2]] = True; masks[2, 12:] = True
    s = CB.frame_scores(z, masks)
    chunk = CB._CHUNK
    # chunks of 7, 7, 7, 7 and 2 points, as real frames have several. A 7-row and a 30-row matrix product may
    # round differently, depending on the BLAS build, so the two results agree to rounding, not bit for bit:
    # two orders of summing 24 non-negative terms differ by less than 6e-15 relative, far under the tolerance.
    CB._CHUNK = 7
    try:
        np.testing.assert_allclose(CB.frame_scores(z, masks), s, rtol=1e-13, atol=0)
    finally:
        CB._CHUNK = chunk
    assert s.shape == (5, 30) and s.dtype == np.float64
    for i in range(30):
        zi = [float(v) for v in z[i]]
        m = max(zi)
        lse = m + math.log(math.fsum(math.exp(v - m) for v in zi))
        p = [math.exp(v - lse) for v in zi]
        top = max(range(24), key=lambda c: p[c])
        u = math.fsum(p[c] for c in range(24) if c != top)
        assert abs(s[0, i] - u) <= 1e-12 * u and abs(s[1, i] + lse) <= 1e-9
        for k in range(3):
            g = min(math.fsum(p[c] for c in range(24) if masks[k, c]),
                    math.fsum(p[c] for c in range(24) if not masks[k, c]))
            assert abs(s[2 + k, i] - g) <= 1e-12 * g
    ref = compute_ood_scores(torch.from_numpy(z.astype(np.float32)))['energy'].numpy()
    assert np.allclose(s[1], ref, atol=1e-4)
    print('test_frame_scores_brute_force passed')


def test_robust_splits_from_sweep_logs():
    imp = {'cetran': {'s16': 5.0, 's0.1': 2.0, 's3.4': 2.0, 's7': 4.0},
           'test': {'s16': 9.0, 's0.1': 3.0, 's3.4': 6.0, 's7': -1.0},
           'test_cetran': {'s16': 7.0, 's0.1': 2.5, 's3.4': 4.0, 's7': 1.0}}
    single = {k: {'s16': -50.0, 's7': 10.0} for k in imp}       # the random sweep's rows must win
    with tempfile.TemporaryDirectory() as root:
        fx.write_sweep_logs(root, imp, singletons=single)
        splits = CB.robust_splits(root)
        assert [s['name'] for s in splits] == ['s16', 's0.1', 's3.4']   # s7 fails on test; tie by name
        assert splits[0]['ids'] == (16,) and splits[0]['names'] == ('overhead-bridge',)
        assert splits[0]['improvement'] == pytest.approx({'cetran': 5.0, 'test': 9.0, 'test_cetran': 7.0})
        assert splits[0]['worst'] == pytest.approx(5.0)
        assert CB.split_masks(splits)[1].nonzero()[0].tolist() == [0, 1]
        path = os.path.join(root, 'splits.tsv')
        CB.write_splits_tsv(path, splits)
        back = CB.read_splits_tsv(path)
        assert [(s['name'], s['ids']) for s in back] == [(s['name'], s['ids']) for s in splits]
    with tempfile.TemporaryDirectory() as root:
        fx.write_sweep_logs(root, {k: {'s5.3': 1.0} for k in imp})   # not a canonical name
        with pytest.raises(ValueError):
            CB.robust_splits(root)

    # the log paths and the fixture's layout, which is the real one
    with tempfile.TemporaryDirectory() as root:
        fx.write_sweep_logs(root, imp, singletons=single, counts={'test': (2000, 50)})
        for set_key, sfx in (('cetran', ''), ('test', '_test'), ('test_cetran', '_test_cetran')):
            assert CB.sweep_logs(root, set_key) == [os.path.join(root, 'singletons' + sfx, 'bipartitions.log'),
                                                    os.path.join(root, 'bipartitions' + sfx, 'bipartitions.log')]
        with pytest.raises(ValueError):
            CB.sweep_logs(root, 'train')
        with open(CB.sweep_logs(root, 'test')[1]) as fh:
            lines = fh.read().splitlines()
        assert lines[0] == "work_dir = '%s'" % os.path.join(root, 'bipartitions_test')
        assert lines[1].startswith('# offline bipartition sweep: ')
        assert lines[2] == 'Point-level OOD evaluation: 2000 ID points, 50 OOD points (2.4390% OOD)'
        assert lines[3] == '    method |    AUROC |       AP |   FPR@95' and lines[4] == '-' * 43
        assert lines[5] == '       msp |    90.00 |    30.00 |    30.00'
        assert 's0.1_group_msp |    93.00 |    30.00 |    30.00' in lines    # the flat msp row, AUROC + 3
        assert 's16_group_odin |    92.00 |    32.00 |    28.00' in lines     # equal to the flat odin row
        with open(CB.sweep_logs(root, 'cetran')[0]) as fh:
            assert fh.read().splitlines()[2] == 'Point-level OOD evaluation: 1000 ID points, 100 OOD points (9.0909% OOD)'

        # splits.tsv: a header, then one row per split with 1-based ranks
        splits = CB.robust_splits(root)
        path = os.path.join(root, 'splits.tsv')
        CB.write_splits_tsv(path, splits)
        with open(path) as fh:
            tsv = fh.read().splitlines()
        assert tsv[0] == 'rank\tname\tids_A\tnames_A\timprovement_cetran\timprovement_test\timprovement_test_cetran\tworst'
        assert tsv[1] == '1\ts16\t16\toverhead-bridge\t5.0000\t9.0000\t7.0000\t5.0000'
        assert tsv[2] == '2\ts0.1\t0.1\tcar, bicycle\t2.0000\t3.0000\t2.5000\t2.0000'
        back = CB.read_splits_tsv(path)
        assert [s['names'] for s in back] == [s['names'] for s in splits]
        assert back[1]['improvement'] == pytest.approx({'cetran': 2.0, 'test': 3.0, 'test_cetran': 2.5})
        assert back[1]['worst'] == pytest.approx(2.0)
        for old, new in (('car, bicycle', 'car, truck'), ('\t0.1\t', '\t0.2\t')):   # classes or ids that are not the name's
            with open(path, 'w') as fh:
                fh.write('\n'.join(tsv).replace(old, new) + '\n')
            with pytest.raises(ValueError):
                CB.read_splits_tsv(path)
        with open(path, 'w') as fh:                              # rows out of rank order: the file's order is the score order
            fh.write('\n'.join([tsv[0], tsv[2], tsv[1]] + tsv[3:]) + '\n')
        with pytest.raises(ValueError, match='rank'):
            CB.read_splits_tsv(path)
        with open(path, 'w') as fh:                              # a file that is not a splits.tsv
            fh.write('name\tids_A\n')
        with pytest.raises(ValueError):
            CB.read_splits_tsv(path)

        # a log with a missing row, or a missing file, stops the run
        log = CB.sweep_logs(root, 'test')[1]
        rows = sha.parse_logs([log])
        del rows['s3.4_group_entropy']                           # s3.4 is in the random sweep only
        fx.write_sweep_log(log, rows, 2000, 50)
        with pytest.raises(ValueError, match=r's3\.4'):
            CB.robust_splits(root)
        os.remove(log)
        for call in (lambda: CB.sweep_logs(root, 'test'), lambda: CB.robust_splits(root)):
            with pytest.raises(FileNotFoundError) as err:
                call()
            assert log in str(err.value)                         # the message names the missing log
    # the order is by the worst improvement, then by name, whatever the order in the logs
    with tempfile.TemporaryDirectory() as root:
        fx.write_sweep_logs(root, {k: {'s3.4': 2.0, 's0.1': 2.0, 's16': 5.0} for k in imp})
        assert [s['name'] for s in CB.robust_splits(root)] == ['s16', 's0.1', 's3.4']
    # a split must be above 0 (not at 0) on each set, and be in the logs of all three
    with tempfile.TemporaryDirectory() as root:
        fx.write_sweep_logs(root, {'cetran': {'s5': 0.0, 's6': 3.0, 's8': 3.0, 's9': 3.0},
                                   'test': {'s5': 4.0, 's6': 3.0, 's8': 3.0},
                                   'test_cetran': {'s5': 4.0, 's6': 3.0, 's9': 3.0}})
        assert [s['name'] for s in CB.robust_splits(root)] == ['s6']
    for bad in ('s03', 's30', 'x16', 's'):                       # not the name of a split of the 24 classes
        with tempfile.TemporaryDirectory() as root:
            fx.write_sweep_logs(root, {k: {bad: 1.0} for k in imp})
            with pytest.raises(ValueError):
                CB.robust_splits(root)
    print('test_robust_splits_from_sweep_logs passed')


if __name__ == '__main__':
    test_excluded_analyses_not_used()
    test_slug_and_label_lut()
    test_check_alignment_raises_on_each_mismatch()
    test_eval_labels()
    test_edge_distance_brute_force()
    test_regions_and_bands()
    test_frame_scores_brute_force()
    test_robust_splits_from_sweep_logs()
    print('ALL TESTS PASSED')
