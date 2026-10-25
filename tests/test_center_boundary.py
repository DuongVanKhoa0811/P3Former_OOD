"""Tests for tools/center_boundary/center_boundary.py, the per-frame primitives of
the center/boundary analysis: the alignment check of a logit dump with its PLY,
the evaluation labels, the edge distance, the region and band of a point, and
the 35 float64 scores; the list of the robust splits read from the sweep logs;
and the pass over both dumps that adds every frame to the per-block histograms
(list_frames, accumulate, save_hist and load_hist).

Run from the repo root:
    /home/khoadv/miniconda3/envs/p3former/bin/python tests/test_center_boundary.py
or with pytest:
    /home/khoadv/miniconda3/envs/p3former/bin/python -m pytest -q tests/test_center_boundary.py
"""
import contextlib
import glob
import math
import os
import shutil
import sys
import tempfile
import zipfile

import numpy as np
import pytest
import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.join(_REPO_ROOT, 'tools'), os.path.join(_REPO_ROOT, 'tools', 'center_boundary'),
           os.path.join(_REPO_ROOT, 'tests')):
    sys.path.insert(0, _p)
import center_boundary as CB  # noqa: E402
import center_boundary_fixtures as fx  # noqa: E402
import center_boundary_stats as S  # noqa: E402
import summarize_hierarchy_ablation as sha  # noqa: E402
from datasets.transforms.dso_loading import read_dso_ply  # noqa: E402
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


def _same_acc(a, b):
    """Two accumulate() results agree in every field but the timings, in value and dtype."""
    assert a.keys() == b.keys()
    for key in a:
        if key != 'frame_seconds':
            assert np.array_equal(a[key], b[key]), key
            assert np.asarray(a[key]).dtype == np.asarray(b[key]).dtype, key


class _Recorder:
    """A stdout that keeps what is written and counts the flushes."""

    def __init__(self):
        self.text, self.flushed = '', 0

    def write(self, text):
        self.text += text
        return len(text)

    def flush(self):
        self.flushed += 1


def test_list_frames_and_blocks():
    ds = fx.accumulated_dataset()
    frames = CB.list_frames(ds['dump_root'], ds['data_root'])
    assert len(frames) == 196 and {f['set'] for f in frames[:110]} == {'test'}
    assert np.bincount([f['block'] for f in frames]).tolist() == [50, 30, 30, 60, 26]
    assert frames[0]['sample_id'] == '(2024-01-01) Seq A/00000000'
    limited = CB.list_frames(ds['dump_root'], ds['data_root'], limit=20)
    assert [f['set'] for f in limited] == ['test'] * 10 + ['cetran'] * 10

    # --- beyond the brief: the keys, the order, the paths and the block numbers ---
    assert CB.SETS == ('test', 'cetran')
    assert CB.SET_SOURCES == {'test': ('logits_test', 'dso_infos_test.pkl'), 'cetran': ('logits', 'dso_infos_cetran.pkl')}
    keys = {'set', 'index', 'npz', 'ply', 'sample_id', 'sequence', 'frame_id', 'block'}
    assert all(set(f) == keys for f in frames)
    assert [f['index'] for f in frames] == list(range(110)) + list(range(86))      # within the set, in pkl order
    assert [f['block'] for f in frames] == [0] * 50 + [1] * 30 + [2] * 30 + [3] * 60 + [4] * 26   # Test's blocks first
    assert [f['sequence'] for f in frames[78:82]] == ['(2024-01-01) Seq A'] * 2 + ['(2024-01-01) Seq B'] * 2
    first, last = frames[110], frames[-1]
    assert (first['set'], first['index'], first['sequence'], first['frame_id']) == ('cetran', 0, '(2026-01-01) Seq C', '00000000')
    assert first['npz'] == os.path.join(ds['dump_root'], 'logits', 'r0_000000.npz')
    assert frames[0]['npz'] == os.path.join(ds['dump_root'], 'logits_test', 'r0_000000.npz')
    assert first['ply'] == os.path.join(ds['data_root'], 'annotations', '(2026-01-01) Seq C', '00000000.ply')
    assert (last['set'], last['index'], last['sample_id']) == ('cetran', 85, '(2026-01-01) Seq D/00000025')
    assert last['npz'] == os.path.join(ds['dump_root'], 'logits', 'r0_000085.npz')
    assert last['ply'] == os.path.join(ds['data_root'], 'annotations', '(2026-01-01) Seq D', '00000025.ply')
    assert all(os.path.isfile(f['ply']) and os.path.isfile(f['npz']) for f in frames)
    # a limit keeps the first limit // 2 frames of each set, and numbers the blocks of the frames it keeps
    assert [f['npz'] for f in limited] == [f['npz'] for f in frames[:10] + frames[110:120]]
    assert [f['block'] for f in limited] == [0] * 10 + [1] * 10
    assert len(CB.list_frames(ds['dump_root'], ds['data_root'], limit=21)) == 20
    for bad in (0, 1, 1000):          # no frame at all, or more frames than a set has
        with pytest.raises(ValueError, match='limit'):
            CB.list_frames(ds['dump_root'], ds['data_root'], limit=bad)
    print('test_list_frames_and_blocks passed')


def test_block_sums_equal_direct_histograms():
    ds = fx.accumulated_dataset()
    acc, splits = ds['acc'], ds['splits']
    axis = S.score_axis([s['name'] for s in splits])
    masks, direct = CB.split_masks(splits), np.zeros((2, 2, 5, axis['offsets'][-1]), np.int64)
    for f in ds['frames']:
        with np.load(f['npz']) as z:
            logits, mapped, ood = z['logits'], z['mapped'], z['ood']
        ply = read_dso_ply(f['ply'])
        labels = CB.eval_labels(mapped, ood)
        _, band = CB.regions_and_bands(CB.edge_distance(np.stack([ply['x'], ply['y'], ply['z']], 1), labels))
        scores, valid = CB.frame_scores(logits, masks), labels != CB.IGNORED_LABEL
        for k, kind in enumerate(axis['kinds']):
            b = S.bin_index(scores[k, valid], S.fine_edges(kind)) + axis['offsets'][k]
            np.add.at(direct[CB.SETS.index(f['set'])], (ood[valid].astype(int), band[valid], b), 1)
    assert np.array_equal(acc['band_hist'], direct)
    for s in (0, 1):
        summed = acc['block_hist'][acc['block_set'] == s].sum(0, dtype=np.int64)
        assert np.array_equal(summed[:, S.BOUNDARY], direct[s][:, :2].sum(1))
        assert np.array_equal(summed[:, S.CENTER], direct[s][:, 2:].sum(1))
    assert acc['frame_n_ood'].sum() == direct[:, S.OOD].sum() // len(axis['kinds'])

    # --- beyond the brief: the layout, the blocks, the frames, the pool against in-process, the Energy range ---
    n_bins, offsets = int(axis['offsets'][-1]), axis['offsets']
    assert acc['limit'] == -1 and list(acc['score_names']) == axis['names'] == ['flat-msp', 'flat-energy', 's16', 's0.1.2.3.4', 's9.10']
    assert acc['block_hist'].dtype == np.int32 and acc['block_hist'].shape == (5, 2, 2, n_bins)
    assert acc['band_hist'].dtype == np.int64 and acc['band_hist'].shape == (2, 2, 5, n_bins)
    assert acc['energy_out'].dtype == np.int64 and acc['energy_out'].tolist() == [0, 0]
    assert acc['block_set'].dtype == np.int8 and acc['block_set'].tolist() == [0, 0, 0, 1, 1]
    assert list(acc['block_sequence']) == ['(2024-01-01) Seq A'] * 2 + ['(2024-01-01) Seq B', '(2026-01-01) Seq C', '(2026-01-01) Seq D']
    assert acc['block_first'].tolist() == [0, 50, 80, 0, 60] and acc['block_last'].tolist() == [49, 79, 109, 59, 85]
    assert acc['frame_set'].dtype == np.int8 and acc['frame_set'].tolist() == [0] * 110 + [1] * 86
    assert acc['frame_index'].tolist() == [f['index'] for f in ds['frames']]
    assert acc['frame_block'].tolist() == [f['block'] for f in ds['frames']]
    assert list(acc['frame_sample_id']) == [f['sample_id'] for f in ds['frames']]
    assert acc['frame_seconds'].dtype == np.float64 and (acc['frame_seconds'] > 0).all()
    n_valid = int(acc['frame_n_id'].sum() + acc['frame_n_ood'].sum())
    for k in range(len(axis['kinds'])):              # every valid point is counted once in each score
        assert acc['band_hist'][:, :, :, offsets[k]:offsets[k + 1]].sum() == n_valid
        assert acc['block_hist'][:, :, :, offsets[k]:offsets[k + 1]].sum() == n_valid
    # the frame counts, recomputed on their own, and their agreement with the histograms
    counts = []
    for f in ds['frames']:
        with np.load(f['npz']) as z:
            ood, valid, mapped = z['ood'], z['valid'], z['mapped']
        ply = read_dso_ply(f['ply'])
        d = CB.edge_distance(np.stack([ply['x'], ply['y'], ply['z']], 1), CB.eval_labels(mapped, ood))
        boundary = d < 0.5
        counts.append([len(valid), (valid & ~ood).sum(), ood.sum(), (~valid).sum(),
                       (boundary & valid & ~ood).sum(), (boundary & ood).sum()])
    keys = ['frame_n_points', 'frame_n_id', 'frame_n_ood', 'frame_n_ignored', 'frame_n_boundary_id', 'frame_n_boundary_ood']
    assert np.array_equal(np.array([acc[k] for k in keys]).T, np.array(counts))
    assert all(acc[k].dtype == np.int64 for k in keys)
    msp = slice(offsets[0], offsets[1])
    assert acc['block_hist'][:, S.ID, S.BOUNDARY, msp].sum() == acc['frame_n_boundary_id'].sum() > 0
    assert acc['block_hist'][:, S.OOD, S.BOUNDARY, msp].sum() == acc['frame_n_boundary_ood'].sum() > 0
    assert (acc['frame_n_points'] == 3000).all() and (acc['frame_n_ignored'] == 100).all()      # the fixture's frames
    for f in ds['frames'][::37]:                          # 20 building points per frame lie outside +-45 m, in x or y
        ply = read_dso_ply(f['ply'])
        far = np.maximum(np.abs(ply['x']), np.abs(ply['y'])) > 45
        assert far.sum() == 20 and (ply['semantic'][far] == 11).all()
    assert acc['frame_n_ood'].tolist() == [(i * 97) % 1600 for i in list(range(110)) + list(range(86))]
    # the pool and the in-process run give the same counts
    limited = CB.list_frames(ds['dump_root'], ds['data_root'], limit=20)
    recorder = _Recorder()
    with contextlib.redirect_stdout(recorder):                     # the default progress prints one line per block
        pooled = CB.accumulate(limited, splits, workers=2, limit=20)
    assert len(recorder.text.splitlines()) == 2 and all(line.startswith('block ') for line in recorder.text.splitlines())
    recorder = _Recorder()
    with contextlib.redirect_stdout(recorder):                     # and flushes, so that a log file follows the run
        CB.print_progress('block 1/1')                             # (not counted through the pool: forking flushes stdout too)
    assert recorder.text == 'block 1/1\n' and recorder.flushed == 1
    _same_acc(pooled, CB.accumulate(limited, splits, workers=1, limit=20, progress=None))
    assert pooled['limit'] == 20 and pooled['block_hist'].shape[0] == 2 and len(pooled['frame_set']) == 20
    # a count that block_hist (int32) cannot hold is an error, not a silent wrap-around
    int32_limit = CB._INT32_LIMIT
    CB._INT32_LIMIT = 50
    try:
        with pytest.raises(OverflowError, match='int32'):
            CB.accumulate(limited, splits, workers=1, limit=20, progress=None)
    finally:
        CB._INT32_LIMIT = int32_limit
    # the progress lines come from the parent, one per block, the largest block first
    mixed = [dict(f, block=0) for f in ds['frames'][:6]] + [dict(f, block=1) for f in ds['frames'][110:120]]
    lines = []
    CB.accumulate(mixed, splits, workers=1, progress=lines.append)
    assert len(lines) == 2
    assert lines[0].startswith('block 1/2 (cetran, (2026-01-01) Seq C, 10 frames) done: 10/16 frames, ')
    assert lines[1].startswith('block 2/2 (test, (2024-01-01) Seq A, 6 frames) done: 16/16 frames, ')
    assert all(line.endswith(' s') and line.split(', ')[-1][:-2].isdigit() for line in lines)
    # Energy values outside the fine bins are counted before bin_index clips them; ignored points are left out
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(ds['dump_root'], os.path.join(tmp, 'dump'))
        npz = sorted(glob.glob(os.path.join(tmp, 'dump', 'logits', '*.npz')))[3]        # Cetran frame 3
        with np.load(npz) as z:
            data = {k: z[k] for k in z.files}
        ok, bad = np.flatnonzero(data['valid']), np.flatnonzero(~data['valid'])
        data['logits'][ok[0]] = -100.0                                   # Energy +96.8, above 50
        data['logits'][ok[1]] = 0.0
        data['logits'][ok[1], 5] = 250.0                                 # Energy -250, below -200
        data['logits'][bad[0]] = 250.0                                   # ignored: not counted
        np.savez(npz, **data)
        edited = CB.accumulate(CB.list_frames(os.path.join(tmp, 'dump'), ds['data_root'], limit=20),
                               splits, workers=1, limit=20, progress=None)
        assert edited['energy_out'].tolist() == [0, 2]
        energy = edited['band_hist'][1, :, :, offsets[1]:offsets[2]]
        assert energy.sum() == edited['frame_n_id'][10:].sum() + edited['frame_n_ood'][10:].sum()   # all clipped in
        assert energy[:, :, 0].sum() >= 1 and energy[:, :, -1].sum() >= 1                           # the end bins
    print('test_block_sums_equal_direct_histograms passed')


def test_alignment_failure_is_fatal():
    ds = fx.accumulated_dataset()
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(ds['dump_root'], os.path.join(tmp, 'dump'))
        npz = sorted(glob.glob(os.path.join(tmp, 'dump', 'logits', '*.npz')))[3]
        with np.load(npz) as z:
            data = {k: z[k] for k in z.files}
        data['mapped'][0] = (data['mapped'][0] + 1) % 24
        np.savez(npz, **data)
        frames = CB.list_frames(os.path.join(tmp, 'dump'), ds['data_root'])
        with pytest.raises(CB.AlignmentError, match='Seq C/00000003'):
            CB.accumulate(frames, ds['splits'], workers=2)

        # --- beyond the brief: in-process too, and a dump that lost a frame ---
        with pytest.raises(CB.AlignmentError, match='Seq C/00000003'):
            CB.accumulate(frames, ds['splits'], workers=1, progress=None)
        os.remove(sorted(glob.glob(os.path.join(tmp, 'dump', 'logits_test', '*.npz')))[-1])
        with pytest.raises(ValueError, match='logits_test'):
            CB.list_frames(os.path.join(tmp, 'dump'), ds['data_root'])
        assert len(CB.list_frames(os.path.join(tmp, 'dump'), ds['data_root'], limit=20)) == 20   # a limit reads only the first
        with pytest.raises(FileNotFoundError):
            CB.list_frames(os.path.join(tmp, 'nowhere'), ds['data_root'])
    # input that cannot be accumulated is refused before any frame is read
    frames, splits = ds['frames'], ds['splits']
    refused = (('workers', dict(frames=frames, workers=0)),
               ('no frames', dict(frames=[], workers=1)),
               ('limit', dict(frames=frames, workers=1, limit=20)),             # all 196 frames cannot come from a limit of 20
               ('numbered 0 to', dict(frames=[dict(f, block=2) for f in frames[:3]], workers=1)),
               ('one sequence of one set', dict(frames=[dict(f, block=0) for f in frames[:1] + frames[110:111]], workers=1)),
               ('one sequence of one set', dict(frames=[dict(f, block=0) for f in frames[79:81]], workers=1)))   # Seq A and Seq B
    for message, kwargs in refused:
        with pytest.raises(ValueError, match=message):
            CB.accumulate(splits=splits, progress=None, **kwargs)
    print('test_alignment_failure_is_fatal passed')


def test_hist_roundtrip():
    acc = fx.accumulated_dataset()['acc']
    with tempfile.TemporaryDirectory() as tmp:
        CB.save_hist(os.path.join(tmp, 'hist.npz'), acc)
        back = CB.load_hist(os.path.join(tmp, 'hist.npz'))
        assert list(back['score_names']) == list(acc['score_names'])
        assert np.array_equal(back['block_hist'], acc['block_hist'])
        assert np.array_equal(back['band_hist'], acc['band_hist'])

        # --- beyond the brief: every key and dtype, plain lists, no compression, no temporary file ---
        path = os.path.join(tmp, 'hist.npz')
        assert sorted(back) == sorted(acc)
        for key, value in acc.items():
            assert np.array_equal(back[key], value) and np.asarray(back[key]).dtype == np.asarray(value).dtype, key
        assert type(back['limit']) is int and back['limit'] == -1
        assert acc['score_names'].dtype.kind == 'U' and back['block_sequence'].dtype.kind == 'U'
        with zipfile.ZipFile(path) as z:                                   # np.savez, not np.savez_compressed
            assert {info.compress_type for info in z.infolist()} == {zipfile.ZIP_STORED}
        assert os.listdir(tmp) == ['hist.npz']
        listy = dict(acc, score_names=[str(x) for x in acc['score_names']],
                     frame_sample_id=[str(x) for x in acc['frame_sample_id']], limit=20)
        CB.save_hist(os.path.join(tmp, 'listy.npz'), listy)
        again = CB.load_hist(os.path.join(tmp, 'listy.npz'))
        assert again['limit'] == 20 and list(again['score_names']) == list(acc['score_names'])
        assert list(again['frame_sample_id']) == list(acc['frame_sample_id'])
        np.savez(os.path.join(tmp, 'short.npz'), block_hist=acc['block_hist'])         # a file with keys missing
        with pytest.raises(ValueError, match='band_hist'):
            CB.load_hist(os.path.join(tmp, 'short.npz'))
        with pytest.raises(ValueError, match='mixed'):                                  # not a number or string array
            CB.save_hist(os.path.join(tmp, 'object.npz'), dict(acc, mixed=np.array([None, 1], dtype=object)))
        assert tuple(acc) == CB.HIST_KEYS and sorted(os.listdir(tmp)) == ['hist.npz', 'listy.npz', 'short.npz']
    print('test_hist_roundtrip passed')


if __name__ == '__main__':
    test_excluded_analyses_not_used()
    test_slug_and_label_lut()
    test_check_alignment_raises_on_each_mismatch()
    test_eval_labels()
    test_edge_distance_brute_force()
    test_regions_and_bands()
    test_frame_scores_brute_force()
    test_robust_splits_from_sweep_logs()
    test_list_frames_and_blocks()
    test_block_sums_equal_direct_histograms()
    test_alignment_failure_is_fatal()
    test_hist_roundtrip()
    print('ALL TESTS PASSED')
