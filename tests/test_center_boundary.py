"""Tests for tools/center_boundary/center_boundary.py, the per-frame primitives of
the center/boundary analysis: the alignment check of a logit dump with its PLY,
the evaluation labels, the edge distance, the region and band of a point, and
the 35 float64 scores; the list of the robust splits read from the sweep logs;
the pass over both dumps that adds every frame to the per-block histograms
(list_frames, accumulate, save_hist and load_hist); the three tables that
come out of those histograms (set_hists and summarise: metrics, bootstrap
intervals and verdicts); and the sample frames, chosen from the labels alone,
with the sidecar of each (select_samples, largest_ood_object, closeup_window,
outcome_codes and write_sidecars).

Run from the repo root:
    /home/khoadv/miniconda3/envs/p3former/bin/python tests/test_center_boundary.py
or with pytest:
    /home/khoadv/miniconda3/envs/p3former/bin/python -m pytest -q tests/test_center_boundary.py
"""
import contextlib
import csv
import glob
import math
import multiprocessing.process as mp_process
import os
import re
import shutil
import signal
import sys
import tempfile
import time
import zipfile
from concurrent.futures.process import BrokenProcessPool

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
    # the files are compared by real path, not by spelling: an absolute --data-root works against a dump that stores
    # the relative path (and the other way round), and a symlink names the same file as its target
    absolute = os.path.abspath('x/a.ply')
    CB.check_alignment(dump, ply, lut, absolute, 'seq/00000001')
    CB.check_alignment(dict(dump, lidar_path=np.array(absolute)), ply, lut, 'x/a.ply', 'seq/00000001')
    with tempfile.TemporaryDirectory() as tmp:
        os.mkdir(os.path.join(tmp, 'real'))
        os.symlink(os.path.join(tmp, 'real'), os.path.join(tmp, 'link'))
        CB.check_alignment(dict(dump, lidar_path=os.path.join(tmp, 'link', 'a.ply')), ply, lut,
                           os.path.join(tmp, 'real', 'a.ply'), 'seq/00000001')
        with pytest.raises(CB.AlignmentError, match='lidar_path'):         # another file in the same folder still differs
            CB.check_alignment(dict(dump, lidar_path=os.path.join(tmp, 'link', 'b.ply')), ply, lut,
                               os.path.join(tmp, 'real', 'a.ply'), 'seq/00000001')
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
    # where each block's histogram lands: block b holds the counts of the frames of block b. Two Test blocks of
    # different sequences swapped would still pass every sum above, but the bootstrap resamples blocks within sequences.
    def per_block(key):
        return np.bincount(acc['frame_block'], weights=acc[key])
    assert np.array_equal(acc['block_hist'][:, S.ID, :, msp].sum((1, 2)), per_block('frame_n_id'))
    assert np.array_equal(acc['block_hist'][:, S.OOD, :, msp].sum((1, 2)), per_block('frame_n_ood'))
    assert np.array_equal(acc['block_hist'][:, S.ID, S.BOUNDARY, msp].sum(1), per_block('frame_n_boundary_id'))
    assert np.array_equal(acc['block_hist'][:, S.OOD, S.BOUNDARY, msp].sum(1), per_block('frame_n_boundary_ood'))
    assert len({tuple(row) for row in np.stack([per_block('frame_n_ood'), per_block('frame_n_boundary_id')], 1)}) == 5   # blocks differ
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
        recorder = _Recorder()
        with contextlib.redirect_stdout(recorder):                 # the default progress prints the error line too
            with pytest.raises(CB.AlignmentError, match='Seq C/00000003'):
                CB.accumulate(frames, ds['splits'], workers=2)
        assert recorder.text.splitlines()[-1].startswith('error: ') and recorder.flushed >= 1

        # The error is named through progress at once, while the other blocks still run, not after the parent has waited for
        # them. Test's frame 5 stays in its block until the parent has printed the error line: if the line came only after
        # the wait, the frame would time out (leaving a marker) instead of being released by it.
        lines, release, timed_out = [], os.path.join(tmp, 'release'), os.path.join(tmp, 'timed_out')
        real_analyse_frame = CB.analyse_frame

        def hold_frame_5(frame, lut, masks):                       # the forked workers inherit the patched function
            if frame['sample_id'] == '(2024-01-01) Seq A/00000005':
                for _ in range(1000):                              # up to 20 s, only a failing run waits that long
                    if os.path.exists(release):
                        break
                    time.sleep(0.02)
                else:
                    open(timed_out, 'w').close()
            return real_analyse_frame(frame, lut, masks)

        def release_on_error(line):
            lines.append(line)
            if line.startswith('error'):
                open(release, 'w').close()
        CB.analyse_frame = hold_frame_5
        try:
            with pytest.raises(CB.AlignmentError, match='Seq C/00000003') as error:
                CB.accumulate(frames, ds['splits'], workers=2, progress=release_on_error)
        finally:
            CB.analyse_frame = real_analyse_frame
        assert os.path.exists(release) and not os.path.exists(timed_out)
        errors = [line for line in lines if line.startswith('error')]
        assert errors == [lines[-1]] and 'Seq C/00000003' in errors[0] and errors[0].endswith('; waiting for the running blocks')
        assert errors[0] == 'error: ' + str(error.value) + '; waiting for the running blocks'    # the exception is unchanged

        # --- beyond the brief: in-process too, and a dump that lost a frame ---
        lines = []
        with pytest.raises(CB.AlignmentError, match='Seq C/00000003'):
            CB.accumulate(frames, ds['splits'], workers=1, progress=lines.append)
        assert not any(line.startswith('error') for line in lines)         # in this process nothing runs on, so nothing is waited for
        # any other error of a frame names the frame and its file, in the pool and in process (a damaged file's own message names neither)
        with open(npz, 'rb') as fh:
            whole = fh.read()
        with open(npz, 'wb') as fh:
            fh.write(whole[:len(whole) // 2])
        # A truncated npz leaves no file open: numpy 1.24 hands its own handle to NpzFile before zipfile rejects the file, so
        # np.load(path) leaks it, for as long as the error and its traceback (the frames of np.load) live, as a worker's does.
        if os.path.isdir('/proc/self/fd'):
            lut, masks = CB.label_lut(), CB.split_masks(ds['splits'])
            damaged = next(f for f in frames if f['sample_id'] == '(2026-01-01) Seq C/00000003')
            before = len(os.listdir('/proc/self/fd'))
            with pytest.raises(zipfile.BadZipFile) as error:
                CB.analyse_frame(damaged, lut, masks)
            assert len(os.listdir('/proc/self/fd')) == before, f'analyse_frame left the npz open: {error.value}'
        # An error stops no worker: one killed halfway through sending its result would leave the executor, which still
        # reads results, waiting for the rest of the message for ever. The running blocks are left to finish.
        terminated, real_terminate = [], mp_process.BaseProcess.terminate
        mp_process.BaseProcess.terminate = lambda self: (terminated.append(self.pid), real_terminate(self))[1]
        try:
            for workers in (1, 2):
                with pytest.raises(RuntimeError, match=r'^\(2026-01-01\) Seq C/00000003 \(.*r0_000003\.npz\): ') as error:
                    CB.accumulate(frames, ds['splits'], workers=workers, progress=None)
                assert not isinstance(error.value, CB.AlignmentError)
        finally:
            mp_process.BaseProcess.terminate = real_terminate
        assert terminated == []
        # every pool is forked, whatever the platform's default start method: the workers use the parent's imports and arrays
        with CB._pool(1, lambda: None, ()) as pool:
            assert pool._mp_context.get_start_method() == 'fork'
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

    # a worker that dies (the kernel kills it for lack of memory, say) makes the parent raise at once, not wait for ever
    def alarm(signum, stack):
        raise TimeoutError('accumulate did not notice that a worker had died')
    real_analyse_frame, old_handler = CB.analyse_frame, signal.signal(signal.SIGALRM, alarm)

    def die_on_frame_5(frame, lut, masks):                       # the forked workers inherit the patched function
        if frame['sample_id'] == '(2024-01-01) Seq A/00000005':
            os.kill(os.getpid(), signal.SIGKILL)
        return real_analyse_frame(frame, lut, masks)
    CB.analyse_frame = die_on_frame_5
    signal.alarm(60)                                             # a hang ends as a failure here, not as a stuck suite
    try:
        with pytest.raises(BrokenProcessPool):
            CB.accumulate(frames, splits, workers=2, progress=None)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)
        CB.analyse_frame = real_analyse_frame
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


def _read_table(path):
    with open(path) as fh:
        return list(csv.DictReader(fh, delimiter='\t'))


# The points of one block in one region, as tenths of its size n = 10 * (2 + block): {bin: tenths} for the ID points and
# for the OOD points, where bin is the offset from the first bin of the score. 'separated' has AUROC 1, 'tied' AUROC 0.5
# and J 0, 'disjoint' AUROC 0.5 but a large J, and 'partial' AUROC 0.8.
_SHAPES = {'separated': ({10: 10}, {20: 10}), 'tied': ({15: 10}, {15: 10}),
           'disjoint': ({10: 5, 30: 5}, {20: 10}), 'partial': ({10: 10}, {10: 4, 20: 6})}


def _planted(acc, shapes):
    """acc with histograms that plant the truth: shapes[set][k] is the (center, boundary) pair of _SHAPES of score k.

    The bands hold the same points: the center ones in the band 1-2 m and the boundary ones in the band 0-0.25 m.
    """
    offsets = S.score_axis(list(acc['score_names'][2:]))['offsets']
    block_hist = np.zeros_like(acc['block_hist'])
    for b, s in enumerate(acc['block_set']):
        for k in range(len(offsets) - 1):
            for region, shape in zip((S.CENTER, S.BOUNDARY), shapes[CB.SETS[s]][k]):
                for label, counts in zip((S.ID, S.OOD), _SHAPES[shape]):
                    for offset, tenths in counts.items():
                        block_hist[b, label, region, offsets[k] + offset] = 10 * (2 + b) * tenths // 10
    band_hist = np.zeros_like(acc['band_hist'])
    for s in (0, 1):
        total = block_hist[acc['block_set'] == s].sum(0, dtype=np.int64)
        band_hist[s, :, 3], band_hist[s, :, 0] = total[:, S.CENTER], total[:, S.BOUNDARY]
    return dict(acc, block_hist=block_hist, band_hist=band_hist)


def _random_blocks(acc):
    """An acc of 18 blocks in four sequences with random counts: Test has A (6 blocks) and B (4), Cetran C (5) and D (3).

    The counts of every score sit in the bins 10-21 from its first bin: many ID points at the low scores, fewer OOD
    points at the high ones, and the boundary more mixed than the center. The bands are left empty.
    """
    offsets = S.score_axis(list(acc['score_names'][2:]))['offsets']
    rng, ramp = np.random.RandomState(7), np.linspace(0, 1, 12)
    rates = {(S.ID, S.CENTER): 60 * (1 - ramp) + 2, (S.OOD, S.CENTER): 8 * ramp + 1,
             (S.ID, S.BOUNDARY): 12 * (1 - ramp) + 2, (S.OOD, S.BOUNDARY): 6 * ramp + 3}
    block_hist = np.zeros((18,) + acc['block_hist'].shape[1:], np.int32)
    for k in range(len(offsets) - 1):
        for (label, region), rate in rates.items():
            block_hist[:, label, region, offsets[k] + 10:offsets[k] + 22] = rng.poisson(rate, (18, 12))
    return dict(acc, block_hist=block_hist, band_hist=np.zeros_like(acc['band_hist']),
                block_set=np.array([0] * 10 + [1] * 8, np.int8),
                block_sequence=np.array(['A'] * 6 + ['B'] * 4 + ['C'] * 5 + ['D'] * 3))


def test_summarise_tables():
    ds = fx.accumulated_dataset()
    acc, splits = ds['acc'], ds['splits']
    names = ['flat-msp', 'flat-energy'] + [s['name'] for s in splits]
    with tempfile.TemporaryDirectory() as tmp:
        out = CB.summarise(acc, splits, tmp, n_resamples=50)
        rows = list(csv.DictReader(open(os.path.join(tmp, 'metrics.tsv')), delimiter='\t'))
        assert len(rows) == 3 * len(names) * 8
        by = {(r['set'], r['score'], r['subset']): r for r in rows}
        for key in CB.SET_KEYS:
            for name in names:
                a, c, b = (by[(key, name, x)] for x in ('all', 'center', 'boundary'))
                assert int(a['n_ood']) == int(c['n_ood']) + int(b['n_ood'])
                assert int(a['n_id']) == sum(int(by[(key, name, x)]['n_id']) for x in CB.BAND_NAMES)
                assert float(c['j']) >= 0 and float(b['j']) >= 0
        h = CB.set_hists(acc)['test']['region'].sum(1)
        sl = slice(0, S.score_axis(names[2:])['offsets'][1])        # flat-msp
        assert abs(float(by[('test', 'flat-msp', 'all')]['auroc'])
                   - 100 * S.ood_metrics(h[S.ID, sl], h[S.OOD, sl])['auroc']) < 1e-3
        j = out['tau_index']['test'][0]
        assert abs(float(by[('test', 'flat-msp', 'all')]['fpr95'])
                   - 100 * h[S.ID, sl][j:].sum() / h[S.ID, sl].sum()) < 1e-3
        verdict = list(csv.DictReader(open(os.path.join(tmp, 'verdict.tsv')), delimiter='\t'))
        assert [r['score'] for r in verdict] == names
        assert {r['verdict'] for r in verdict} <= {'supports', 'contradicts', 'mixed'}
        assert sum(out['headline'][k] for k in ('supports', 'contradicts', 'mixed')) == len(splits)
        boot = list(csv.DictReader(open(os.path.join(tmp, 'bootstrap.tsv')), delimiter='\t'))
        assert len(boot) == 3 * len(names)
        assert all(float(r['dauroc_lo']) <= float(r['dauroc_hi']) for r in boot)

        # --- beyond the brief: the files, then every number recomputed from the raw histograms, then a planted truth ---
        for table, header in (('metrics.tsv', 'set\tscore\tsubset\tn_id\tn_ood\tauroc\tap\tfpr95\tkl_id_ood\tkl_ood_id\tj'),
                              ('bootstrap.tsv', 'set\tscore\tdj\tdj_lo\tdj_hi\tdauroc\tdauroc_lo\tdauroc_hi\tset_verdict'),
                              ('verdict.tsv', 'score\ttest\tcetran\ttest_cetran\tverdict')):
            with open(os.path.join(tmp, table)) as fh:
                assert fh.readline() == header + '\n'
        assert sorted(os.listdir(tmp)) == ['bootstrap.tsv', 'metrics.tsv', 'verdict.tsv']      # no temporary file is left
        assert CB.SET_KEYS == ('test', 'cetran', 'test_cetran')
        assert CB.SUBSETS == ('all', 'center', 'boundary', '0-0.25', '0.25-0.5', '0.5-1', '1-2', '2+')
        assert [(r['set'], r['score'], r['subset']) for r in rows] == [(k, n, s) for k in CB.SET_KEYS for n in names for s in CB.SUBSETS]
        for r in rows:                                          # percent with 4 decimals, nats with 6
            assert all(re.fullmatch(r'\d{1,3}\.\d{4}', r[c]) for c in ('auroc', 'ap', 'fpr95')), r
            assert all(re.fullmatch(r'-?\d+\.\d{6}', r[c]) for c in ('kl_id_ood', 'kl_ood_id', 'j')), r

        # the sets and the subsets, from the arrays of the blocks (0-2 are Test's, 3-4 Cetran's) and of the bands
        axis, blocks_of, sets_of = S.score_axis(names[2:]), {'test': [0, 1, 2], 'cetran': [3, 4], 'test_cetran': [0, 1, 2, 3, 4]}, \
            {'test': [0], 'cetran': [1], 'test_cetran': [0, 1]}
        assert acc['block_set'].tolist() == [0, 0, 0, 1, 1]
        hists = CB.set_hists(acc)
        for key in CB.SET_KEYS:
            region = acc['block_hist'][blocks_of[key]].sum(0, dtype=np.int64)                  # [label, region, bin]
            band = acc['band_hist'][sets_of[key]].sum(0)                                      # [label, band, bin]
            assert hists[key]['region'].dtype == hists[key]['band'].dtype == np.int64
            assert np.array_equal(hists[key]['region'], region) and np.array_equal(hists[key]['band'], band)
            assert np.array_equal(region.sum(1), band.sum(1))                                 # two views of the same points
            assert np.array_equal(region[:, S.BOUNDARY], band[:, :2].sum(1))                  # boundary: d < 0.5 m, two bands
            assert np.array_equal(region[:, S.CENTER], band[:, 2:].sum(1))
            assert out['tau_index'][key].dtype == np.int64 and out['tau'][key].dtype == np.float64
            assert out['tau_index'][key].shape == out['tau'][key].shape == (len(names),) and len(out['cuts'][key]) == len(names)
            for k, name in enumerate(names):
                bins = slice(axis['offsets'][k], axis['offsets'][k + 1])
                pooled = region[:, :, bins].sum(1)                                            # regions pooled: all points
                cut = S.coarse_cuts(pooled[S.ID], pooled[S.OOD])
                subsets = {'all': pooled, 'center': region[:, S.CENTER, bins], 'boundary': region[:, S.BOUNDARY, bins]}
                subsets.update({b: band[:, i, bins] for i, b in enumerate(CB.BAND_NAMES)})
                for subset, h in subsets.items():
                    m, r = S.measures(h[S.ID], h[S.OOD], cut), by[key, name, subset]          # the cuts of the pooled points
                    assert (int(r['n_id']), int(r['n_ood'])) == (m['n_id'], m['n_ood'])
                    for column in ('auroc', 'ap', 'fpr95'):
                        assert float(r[column]) == pytest.approx(100 * m[column], abs=6e-5), (key, name, subset, column)
                    for column in ('kl_id_ood', 'kl_ood_id', 'j'):
                        assert float(r[column]) == pytest.approx(m[column], abs=6e-7), (key, name, subset, column)
                # tau95 of this score, in score order: flat-msp, flat-energy, then the splits
                index = out['tau_index'][key][k]
                assert np.array_equal(out['cuts'][key][k], cut) and index == S.tau95_index(pooled[S.OOD])
                assert out['tau'][key][k] == S.fine_edges(axis['kinds'][k])[index]
                assert pooled[S.OOD][index:].sum() / pooled[S.OOD].sum() >= 0.95 > pooled[S.OOD][index + 1:].sum() / pooled[S.OOD].sum()
                assert float(by[key, name, 'all']['fpr95']) == pytest.approx(100 * pooled[S.ID][index:].sum() / pooled[S.ID].sum(), abs=6e-5)
        for part in ('region', 'band'):
            assert np.array_equal(hists['test_cetran'][part], hists['test'][part] + hists['cetran'][part])

        # the differences and their intervals: the estimate from the whole set, the interval from the resamples of its blocks
        boots, sequences = {(r['set'], r['score']): r for r in boot}, ['A', 'A', 'B', 'C', 'D']       # the sequences of the blocks
        for key in CB.SET_KEYS:
            weights = S.bootstrap_weights([sequences[b] for b in blocks_of[key]], 50, 0)
            deltas = S.bootstrap_deltas(acc['block_hist'][blocks_of[key]], weights, axis, out['cuts'][key])
            for k, name in enumerate(names):
                r, c, b = boots[key, name], by[key, name, 'center'], by[key, name, 'boundary']
                assert float(r['dj']) == pytest.approx(float(c['j']) - float(b['j']), abs=2e-6)
                assert float(r['dauroc']) == pytest.approx(float(c['auroc']) - float(b['auroc']), abs=2e-4)   # percentage points
                ci_j, ci_a = S.percentile_ci(deltas[:, k, 0]), S.percentile_ci(deltas[:, k, 1])
                assert (float(r['dj_lo']), float(r['dj_hi'])) == pytest.approx(ci_j, abs=2e-6)
                assert (float(r['dauroc_lo']), float(r['dauroc_hi'])) == pytest.approx((100 * ci_a[0], 100 * ci_a[1]), abs=2e-4)
                assert r['set_verdict'] == S.set_verdict(ci_j, ci_a)

        # the verdicts: Test and Cetran vote, Test + Cetran only shows; the headline counts the splits, not the flat scores
        assert [(r['score'], r['test'], r['cetran'], r['test_cetran']) for r in verdict] == [
            (n, boots['test', n]['set_verdict'], boots['cetran', n]['set_verdict'], boots['test_cetran', n]['set_verdict']) for n in names]
        assert all(r['verdict'] == S.score_verdict(r['test'], r['cetran']) for r in verdict)
        assert out['verdicts'] == verdict
        counts = {v: sum(r['verdict'] == v for r in verdict[2:]) for v in ('supports', 'contradicts', 'mixed')}
        assert counts == dict(supports=2, contradicts=1, mixed=0)                              # s9.10 has the boundary better
        assert out['headline'] == dict(counts, **{'flat-msp': verdict[0]['verdict'], 'flat-energy': verdict[1]['verdict']})

        # The same files with the resamples shared among two processes. The parent converts the blocks to float64 once, before
        # the fork: each worker reads those pages, and S.bootstrap_deltas has nothing to convert, since its argument is the very
        # array that np.ascontiguousarray(..., dtype=float64) returns (the forked workers inherit the patched function).
        real_bootstrap_deltas = S.bootstrap_deltas

        def float64_bootstrap_deltas(block_hist, *args):
            assert block_hist.dtype == np.float64 and np.ascontiguousarray(block_hist, dtype=np.float64) is block_hist
            return real_bootstrap_deltas(block_hist, *args)
        with tempfile.TemporaryDirectory() as shared:
            S.bootstrap_deltas = float64_bootstrap_deltas
            try:
                shared_out = CB.summarise(acc, splits, shared, n_resamples=50, workers=2)
            finally:
                S.bootstrap_deltas = real_bootstrap_deltas
            for table in ('metrics.tsv', 'bootstrap.tsv', 'verdict.tsv'):
                with open(os.path.join(tmp, table), 'rb') as f1, open(os.path.join(shared, table), 'rb') as f2:
                    assert f1.read() == f2.read(), table
            assert shared_out['headline'] == out['headline'] and shared_out['verdicts'] == out['verdicts']

        # input that cannot give a table is refused, and nothing is written
        bare = dict(acc, block_hist=acc['block_hist'].copy(), band_hist=acc['band_hist'].copy())
        bare['block_hist'][3:, S.OOD], bare['band_hist'][1, S.OOD] = 0, 0                       # Cetran without OOD points
        with tempfile.TemporaryDirectory() as empty:
            for message, kwargs in (('set cetran has .* 0 OOD', dict(acc=bare, splits=splits)),
                                    ('scores', dict(acc=acc, splits=splits[:2])),                  # made for other splits
                                    # made with other fine bins: the last axis is one bin short, and the slices would be wrong
                                    ('block_hist has .* bins', dict(acc=dict(acc, block_hist=acc['block_hist'][..., :-1]), splits=splits)),
                                    ('band_hist has .* bins', dict(acc=dict(acc, band_hist=acc['band_hist'][..., :-1]), splits=splits)),
                                    ('n_resamples', dict(acc=acc, splits=splits, n_resamples=0)),
                                    ('workers', dict(acc=acc, splits=splits, workers=0))):
                with pytest.raises(ValueError, match=message):
                    CB.summarise(**{'n_resamples': 5, 'out_dir': empty, **kwargs})
            assert os.listdir(empty) == []
        real_set_hists, CB.set_hists = CB.set_hists, lambda acc: 1 / 0
        try:                                                    # a folder that is not there is found before anything is computed
            with pytest.raises(FileNotFoundError):
                CB.summarise(acc, splits, os.path.join(tmp, 'nowhere'), n_resamples=5)
        finally:
            CB.set_hists = real_set_hists

    # a planted truth: the shapes of each score at the center and at the boundary, and what each should give
    expected = {  # kind: (center shape, boundary shape, dAUROC in pp, sign of dJ, set verdict)
        'center': ('separated', 'tied', 50, 1, 'center'),
        'boundary': ('tied', 'separated', -50, -1, 'boundary'),
        'same': ('tied', 'tied', 0, 0, 'unclear'),
        'j_only': ('disjoint', 'tied', 0, 1, 'unclear'),            # more J at the center, the same AUROC
        'auroc_only': ('partial', 'disjoint', 30, -1, 'unclear')}   # a higher AUROC at the center, less J
    kinds = {'test': ['center', 'boundary', 'j_only', 'center', 'center'],
             'cetran': ['center', 'center', 'auroc_only', 'center', 'same']}
    with tempfile.TemporaryDirectory() as tmp:
        out = CB.summarise(_planted(acc, {s: [expected[kind][:2] for kind in kinds[s]] for s in kinds}), splits, tmp, n_resamples=50)
        planted = {(r['set'], r['score'], r['subset']): r for r in _read_table(os.path.join(tmp, 'metrics.tsv'))}
        planted_boot = {(r['set'], r['score']): r for r in _read_table(os.path.join(tmp, 'bootstrap.tsv'))}
        auroc = {'separated': 100, 'tied': 50, 'disjoint': 50, 'partial': 80}
        for key in ('test', 'cetran'):
            for k, name in enumerate(names):
                center_shape, boundary_shape, d_auroc, d_j, set_verdict = expected[kinds[key][k]]
                r = planted_boot[key, name]
                assert float(planted[key, name, 'center']['auroc']) == pytest.approx(auroc[center_shape])
                assert float(planted[key, name, 'boundary']['auroc']) == pytest.approx(auroc[boundary_shape])
                assert [float(r[c]) for c in ('dauroc', 'dauroc_lo', 'dauroc_hi')] == pytest.approx([d_auroc] * 3)
                assert [np.sign(float(r[c])) for c in ('dj', 'dj_lo', 'dj_hi')] == [d_j] * 3
                assert r['set_verdict'] == set_verdict
                # the bands hold the same points: the center ones in 1-2 m, the boundary ones in 0-0.25 m, the rest are empty
                for band, region in (('1-2', 'center'), ('0-0.25', 'boundary')):
                    assert {c: planted[key, name, band][c] for c in ('n_id', 'n_ood', 'auroc', 'j')} == \
                        {c: planted[key, name, region][c] for c in ('n_id', 'n_ood', 'auroc', 'j')}
                for band in ('0.25-0.5', '0.5-1', '2+'):
                    assert [planted[key, name, band][c] for c in ('n_id', 'n_ood', 'auroc', 'ap', 'j')] == ['0', '0', 'nan', 'nan', 'nan']
        # the verdicts: Test and Cetran must both say center (supports) or both boundary (contradicts)
        assert [(r['test'], r['cetran'], r['verdict']) for r in out['verdicts']] == [
            ('center', 'center', 'supports'), ('boundary', 'center', 'mixed'), ('unclear', 'unclear', 'mixed'),
            ('center', 'center', 'supports'), ('center', 'unclear', 'mixed')]
        assert planted_boot['test_cetran', 's9.10']['set_verdict'] == 'center'             # it would have voted for supports
        assert out['verdicts'][4]['test_cetran'] == 'center'
        assert out['headline'] == {'supports': 1, 'contradicts': 0, 'mixed': 2, 'flat-msp': 'supports', 'flat-energy': 'mixed'}

    # random counts in 18 blocks: the seed, the number of resamples and the blocks of each sequence are honoured
    rich = _random_blocks(acc)
    blocks_of, sequences = {'test': range(10), 'cetran': range(10, 18), 'test_cetran': range(18)}, rich['block_sequence']
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as shared, tempfile.TemporaryDirectory() as other:
        out = CB.summarise(rich, splits, tmp, n_resamples=60, seed=3)
        CB.summarise(rich, splits, shared, n_resamples=60, seed=3, workers=3)             # 20 resamples in each process
        CB.summarise(rich, splits, other, n_resamples=60, seed=4)
        with open(os.path.join(tmp, 'bootstrap.tsv'), 'rb') as f1, open(os.path.join(shared, 'bootstrap.tsv'), 'rb') as f2, \
                open(os.path.join(other, 'bootstrap.tsv'), 'rb') as f3:
            text1, text2, text3 = f1.read(), f2.read(), f3.read()
        assert text1 == text2 and text1 != text3
        boots = {(r['set'], r['score']): r for r in _read_table(os.path.join(tmp, 'bootstrap.tsv'))}
        axis = S.score_axis(names[2:])
        for key, blocks in blocks_of.items():
            deltas = S.bootstrap_deltas(rich['block_hist'][list(blocks)], S.bootstrap_weights([sequences[b] for b in blocks], 60, 3),
                                        axis, out['cuts'][key])
            assert deltas.shape == (60, len(names), 2)
            for k, name in enumerate(names):
                r, ci_j, ci_a = boots[key, name], S.percentile_ci(deltas[:, k, 0]), S.percentile_ci(deltas[:, k, 1])
                assert (float(r['dj_lo']), float(r['dj_hi'])) == pytest.approx(ci_j, abs=2e-6) and ci_j[0] < ci_j[1]
                assert (float(r['dauroc_lo']), float(r['dauroc_hi'])) == pytest.approx((100 * ci_a[0], 100 * ci_a[1]), abs=2e-4)
                assert r['set_verdict'] == S.set_verdict(ci_j, ci_a)

    # a resample that leaves a subset without OOD points has no AUROC: the interval is nan and the verdict unclear
    holey = dict(acc, block_hist=acc['block_hist'].copy())
    holey['block_hist'][1:3, S.OOD, S.BOUNDARY] = 0               # Test: only its first block has OOD boundary points
    with tempfile.TemporaryDirectory() as tmp:
        out = CB.summarise(holey, splits, tmp, n_resamples=50)
        for r in _read_table(os.path.join(tmp, 'bootstrap.tsv')):
            if r['set'] == 'test':
                assert [r[c] for c in ('dj_lo', 'dj_hi', 'dauroc_lo', 'dauroc_hi')] == ['nan'] * 4 and r['set_verdict'] == 'unclear'
                assert np.isfinite([float(r['dj']), float(r['dauroc'])]).all()                # the estimate does not need resamples
            else:                                                 # Cetran's blocks are all there; so are the other sets' intervals
                assert np.isfinite([float(r[c]) for c in ('dj', 'dj_lo', 'dj_hi', 'dauroc', 'dauroc_lo', 'dauroc_hi')]).all()
        assert {r['verdict'] for r in out['verdicts']} == {'mixed'} and out['headline']['mixed'] == len(splits)
    print('test_summarise_tables passed')


def _rows(seq, counts, set_='test'):
    return [dict(set=set_, sequence=seq, frame_id=f'{i:08d}', sample_id=f'{seq}/{i:08d}', n_ood=c)
            for i, c in enumerate(counts)]


def test_select_samples():
    rows = (_rows('A', [500, 9000, 1200, 9000, 3000, 4000])      # most: tie -> 1; median of 5 eligible -> 4000
            + _rows('B', [10, 999, 20])                           # nothing >= 1000: most only
            + _rows('C', [0, 0])                                  # no OOD point: no pick
            + _rows('D', [2000, 50], 'cetran')                    # median is the most: one pick
            + _rows('E', [1000, 1000, 1500, 1000, 7000], 'cetran'))   # median 1000 at the lowest id
    picks = CB.select_samples(rows, previews=('A/00000004', 'E/00000004', 'Z/00000000'))
    assert [(p['rank'], p['sample_id'], p['pick']) for p in picks] == [
        (1, 'A/00000001', 'most'), (2, 'A/00000005', 'median'), (3, 'A/00000004', 'preview'),
        (4, 'B/00000001', 'most'), (5, 'D/00000000', 'most'),
        (6, 'E/00000004', 'most'), (7, 'E/00000000', 'median')]   # E/4 already picked; Z absent
    six = [r for k, seq in enumerate('UVWXYZ') for r in _rows(seq, [1500, 3000, 2000], 'test' if k < 3 else 'cetran')]
    assert len(CB.select_samples(six, previews=('U/00000000', 'Z/00000000'))) == 14   # the most there can be

    # --- beyond the brief: the rule's constants, the rows, the order, the ties, the median and the previews ---
    assert CB.PREVIEW_FRAMES == ('(2024-04-29) One-North Route 2 Day/00000570', '(2026-02-04) Cetran Run AM/00001441')
    assert (CB.MEDIAN_MIN_OOD, CB.OBJECT_RADIUS, CB.MIN_HALF, CB.HALF_PAD, CB.LOG_FLOOR) == (1000, 0.6, 8.0, 2.0, 1e-300)
    assert picks[0] == dict(rows[1], rank=1, pick='most')           # the row of the frame, plus its rank and pick
    assert all('rank' not in r and 'pick' not in r for r in rows)   # the rows given are left alone
    # the order is by set (Test first), then by first appearance of the sequence, whatever the order of the rows
    mixed = CB.select_samples(_rows('D', [2000, 50], 'cetran') + _rows('B', [10, 999, 20]) + _rows('A', [3000, 10]), previews=())
    assert [p['sample_id'] for p in mixed] == ['B/00000001', 'A/00000000', 'D/00000000']
    # a tie goes to the lower frame id, for the most and for the median, not to the row that comes first
    assert [p['sample_id'] for p in CB.select_samples(_rows('A', [7, 9, 9])[::-1], previews=())] == ['A/00000001']
    backwards = CB.select_samples(_rows('E', [1000, 1000, 1500, 1000, 7000])[::-1], previews=())
    assert [(p['sample_id'], p['pick']) for p in backwards] == [('E/00000004', 'most'), ('E/00000000', 'median')]
    # the median of an even number of eligible counts is the lower middle one
    even = CB.select_samples(_rows('F', [1000, 2000, 3000, 4000]), previews=())
    assert [(p['sample_id'], p['pick']) for p in even] == [('F/00000003', 'most'), ('F/00000001', 'median')]
    # a preview comes after the picks of its own sequence; one that is already picked is not added again
    both = CB.select_samples(_rows('G', [100, 5000, 2000, 1500]) + _rows('H', [3000]),
                             previews=('H/00000000', 'G/00000000', 'G/00000002', 'G/00000000'))
    assert [(p['sample_id'], p['pick']) for p in both] == [
        ('G/00000001', 'most'), ('G/00000002', 'median'), ('G/00000000', 'preview'), ('H/00000000', 'most')]
    # without the argument the two preview frames of the project are the previews
    one_north = '(2024-04-29) One-North Route 2 Day'
    default = CB.select_samples([dict(set='test', sequence=one_north, frame_id=f'{i:08d}', sample_id=f'{one_north}/{i:08d}', n_ood=c)
                                 for i, c in ((570, 5), (571, 50))])
    assert [(p['frame_id'], p['pick']) for p in default] == [('00000571', 'most'), ('00000570', 'preview')]
    assert CB.select_samples([]) == []
    with pytest.raises(ValueError, match='set'):                    # a set that is not Test or Cetran would be dropped silently
        CB.select_samples(_rows('A', [5], 'train'))
    print('test_select_samples passed')


def test_largest_object_and_window():
    grid = lambda nx, ny, nz: np.stack(np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz)), -1).reshape(-1, 3) * 0.3
    small = grid(10, 10, 1) + [20, 5, 0]
    big = grid(10, 10, 3) + [10, 5, 0]
    lone = np.arange(20)[:, None] * [2.0, 0, 0] + [40, 40, 0]
    idx = CB.largest_ood_object(np.concatenate([small, big, lone]).astype(np.float32))
    assert sorted(idx.tolist()) == list(range(100, 400))
    assert CB.closeup_window(np.array([[8, 4, 0], [12, 6, 2], [10, 5, 1]], np.float32)) == (10.0, 5.0, 8.0)
    assert CB.closeup_window(np.array([[0, 0, 0], [30, 6, 0]], np.float32)) == (15.0, 3.0, 17.0)

    # --- beyond the brief: ties, the radius, tiny inputs, and the half-size rule ---
    twin = np.concatenate([grid(10, 10, 1), grid(10, 10, 1) + [30, 0, 0]]).astype(np.float32)
    assert CB.largest_ood_object(twin).tolist() == list(range(100))                  # equal objects: the one with the first point
    assert CB.largest_ood_object(np.concatenate([twin[100:], twin[:100]])).tolist() == list(range(100))
    line = (np.arange(5)[:, None] * [0.3, 0, 0]).astype(np.float32)
    assert CB.largest_ood_object(line).tolist() == [0, 1, 2, 3, 4]
    assert CB.largest_ood_object(line, radius=0.2).tolist() == [0]                   # nothing joins: the first point alone
    gap = np.array([[0, 0, 0], [0.59, 0, 0], [1.3, 0, 0], [1.88, 0, 0], [2.4, 0, 0]], np.float32)   # gaps 0.59, 0.71, 0.58, 0.52
    assert CB.largest_ood_object(gap).tolist() == [2, 3, 4]                          # 0.6 m is the default: 0.71 splits the object
    pair = np.array([[0, 0, 0], [0.5, 0, 0]], np.float32)                            # exactly 0.5 m apart, in float32 and float64
    assert CB.largest_ood_object(pair, radius=0.5).tolist() == [0, 1]                # "at most" the radius: this pair is joined
    assert CB.largest_ood_object(pair, radius=0.49).tolist() == [0]
    assert CB.largest_ood_object(np.zeros((1, 3), np.float32)).tolist() == [0]
    with pytest.raises(ValueError, match='no points'):
        CB.largest_ood_object(np.zeros((0, 3), np.float32))
    window = CB.closeup_window(np.array([[0, 0, 0], [30, 6, 0]], np.float32))
    assert all(type(v) is float for v in window)
    assert CB.closeup_window(np.array([[1, 0, 0], [1, 12, 5]], np.float32)) == (1.0, 6.0, 8.0)   # 12 / 2 + 2 = 8: not above the minimum
    assert CB.closeup_window(np.array([[1, 0, 0], [1, 14, 5]], np.float32)) == (1.0, 7.0, 9.0)   # 14 / 2 + 2; the height does not count
    assert CB.closeup_window(np.array([[5, 5, 0]], np.float32)) == (5.0, 5.0, 8.0)               # one point
    assert CB.closeup_window(np.array([[0, 0, 0], [1, 0, 0], [10, 6, 0]], np.float32)) == (5.0, 3.0, 8.0)   # the midpoint, not the mean
    print('test_largest_object_and_window passed')


def test_outcome_codes():
    valid = np.array([0, 1, 1, 1, 1], bool)
    ood = np.array([0, 0, 1, 0, 1], bool)
    pred = np.array([1, 0, 1, 1, 0], bool)
    assert CB.outcome_codes(valid, ood, pred).tolist() == [CB.IGNORED, CB.TN, CB.TP, CB.FP, CB.FN]

    # --- beyond the brief: the codes, the dtype, every combination, the colours and the names of the views ---
    assert (CB.IGNORED, CB.TN, CB.TP, CB.FP, CB.FN) == (0, 1, 2, 3, 4)
    assert CB.outcome_codes(valid, ood, pred).dtype == np.uint8
    valid8 = np.array([0, 0, 0, 0, 1, 1, 1, 1], bool)
    ood8 = np.array([0, 0, 1, 1, 0, 0, 1, 1], bool)
    pred8 = np.array([0, 1, 0, 1, 0, 1, 0, 1], bool)
    assert CB.outcome_codes(valid8, ood8, pred8).tolist() == [0, 0, 0, 0, CB.TN, CB.FP, CB.FN, CB.TP]   # ignored whatever it says
    assert CB.COLOURS == {'id': '#2CA02C', 'ood': '#1A5FD0', 'ignored': '#BDBDBD', 'id_boundary': '#FF8C00',
                          'ood_boundary': '#D61AD6', 'fp': '#E41A1C', 'fn': '#E6AB02'}
    assert CB.prediction_views(['s1', 's2']) == ['flat-msp', 's1', 's2']
    assert CB.view_names(['s1', 's2']) == ['000_gt', '001_region', '002_flat-msp', '003_s1', '004_s2']
    assert CB.view_names([f's{i}' for i in range(33)])[-1] == '035_s32'
    print('test_outcome_codes passed')


def _frame_of(frames, sample):
    return next(f for f in frames if f['sample_id'] == sample['sample_id'])


def _check_every_sidecar(ds, out, samples, paths):
    """Every key, view and score of every sidecar against the primitives, and the metadata of the sample."""
    names = [s['name'] for s in ds['splits']]
    keys = {'xyz', 'label', 'd', 'region', 'outcome', 'scores', 'score_names', 'prediction_views', 'tau95', 'window',
            'rank', 'set', 'sequence', 'frame_id', 'sample_id', 'pick', 'lidar_path'}
    kinds, masks, n_views = ['u', 'energy'] + ['g'] * len(names), CB.split_masks(ds['splits']), 1 + len(names)
    with zipfile.ZipFile(paths[0]) as z:                          # np.savez_compressed
        assert {info.compress_type for info in z.infolist()} == {zipfile.ZIP_DEFLATED}
    for sample, path in zip(samples, paths):
        frame = _frame_of(ds['frames'], sample)
        tau = out['tau_index'][frame['set']]                       # Test's or Cetran's own threshold, per sample
        with np.load(path) as sc, np.load(frame['npz']) as z:
            n = len(z['ood'])
            assert set(sc.files) == keys
            assert {k: sc[k].dtype for k in ('xyz', 'label', 'd', 'region', 'outcome', 'scores', 'tau95', 'window')} == dict(
                xyz=np.float32, label=np.uint8, d=np.float32, region=np.uint8, outcome=np.uint8, scores=np.float32,
                tau95=np.float64, window=np.float64)
            assert sc['xyz'].shape == (n, 3) and sc['scores'].shape == (2 + len(names), n) and sc['outcome'].shape == (n_views, n)
            assert sc['tau95'].shape == (n_views,) and sc['window'].shape == (3,)
            assert list(sc['score_names']) == ['flat-msp', 'flat-energy'] + names     # the rows of scores
            assert list(sc['prediction_views']) == CB.prediction_views(names)         # the rows of outcome and tau95: 1 + S views,
            assert len(sc['prediction_views']) == n_views == len(CB.view_names(names)) - 2   # not the 2 + (1 + S) names of the PLY files
            assert (int(sc['rank']), str(sc['set']), str(sc['sequence']), str(sc['frame_id']), str(sc['sample_id']),
                    str(sc['pick']), str(sc['lidar_path'])) == (sample['rank'], frame['set'], frame['sequence'],
                                                                frame['frame_id'], frame['sample_id'], sample['pick'], frame['ply'])
            # the ground truth is the dump's own, and the geometry is the module's
            valid, ood = z['valid'], z['ood']
            assert np.array_equal(sc['label'] == CB.OOD_LABEL, ood) and np.array_equal(sc['label'] != CB.IGNORED_LABEL, valid)
            assert np.array_equal(sc['label'], CB.eval_labels(z['mapped'], ood))
            assert np.array_equal(sc['d'], CB.edge_distance(sc['xyz'], sc['label']))
            assert np.array_equal(sc['region'], CB.regions_and_bands(sc['d'])[0])
            # every score row: log10 of u and of each g, and Energy as it is; every view with the threshold of its own score
            scores = CB.frame_scores(z['logits'], masks)
            for row, kind in enumerate(kinds):
                expected = scores[row] if kind == 'energy' else np.log10(np.maximum(scores[row], 1e-300))
                assert np.allclose(sc['scores'][row], expected, atol=1e-5, rtol=1e-6), (sample['sample_id'], row)
            for view in range(n_views):
                row = 0 if view == 0 else 1 + view                  # flat-msp is score 0, split j is score 2 + j (view j + 1)
                edges = S.fine_edges(kinds[row])
                predicted = S.bin_index(scores[row], edges) >= tau[row]
                assert np.array_equal(sc['outcome'][view], CB.outcome_codes(valid, ood, predicted)), (sample['sample_id'], view)
                assert sc['tau95'][view] == edges[tau[row]] == out['tau'][frame['set']][row]
                assert np.array_equal(sc['outcome'][view] == CB.IGNORED, ~valid)
                assert (sc['outcome'][view] == CB.TP).sum() + (sc['outcome'][view] == CB.FN).sum() == ood.sum()
            assert len({sc['outcome'][view].tobytes() for view in range(n_views)}) > 1    # the views are not copies of one
            # the window: the largest OOD object of the frame (the fixture's 2 m blob at (12, -4)), within the minimum half-size
            obj = CB.largest_ood_object(sc['xyz'][ood])
            assert sc['window'].tolist() == list(CB.closeup_window(sc['xyz'][ood][obj]))
            assert abs(sc['window'][0] - 12) < 1 and abs(sc['window'][1] + 4) < 1 and sc['window'][2] == 8.0


def _check_sidecar_thresholds_floor_and_pool(ds, out, samples, paths, tmp):
    """A threshold above 0.5, scores of exactly 0, and the pool: the cases the fixture's own numbers do not reach."""
    masks, u_edges = CB.split_masks(ds['splits']), S.fine_edges('u')
    # flat MSP has bins up to 1, the g bins end at 0.5: a threshold at 0.6 is read from flat MSP's own bins
    high = int(S.bin_index(np.array([0.6]), u_edges)[0])
    assert high > len(S.fine_edges('g')) - 2
    custom = {key: np.concatenate([[high], tau[1:]]) for key, tau in out['tau_index'].items()}
    n_predicted = 0
    with tempfile.TemporaryDirectory() as other:
        for sample, path in zip(samples, CB.write_sidecars(samples, ds['frames'], ds['splits'], custom, other)):
            frame = _frame_of(ds['frames'], sample)
            with np.load(path) as sc, np.load(frame['npz']) as z:
                expected = CB.outcome_codes(z['valid'], z['ood'], S.bin_index(CB.frame_scores(z['logits'], masks)[0], u_edges) >= high)
                assert np.array_equal(sc['outcome'][0], expected) and sc['tau95'][0] == u_edges[high]
                n_predicted += int(((expected == CB.TP) | (expected == CB.FP)).sum())
    assert n_predicted > 0

    # the pool, not this process, does the work, and the files are the same as one process writes
    pids, real_analyse_frame = os.path.join(tmp, 'pids.txt'), CB.analyse_frame

    def traced(frame, lut, masks):                                 # the forked workers inherit the patched function
        with open(pids, 'a') as fh:
            fh.write(f'{os.getpid()}\n')
        return real_analyse_frame(frame, lut, masks)
    CB.analyse_frame = traced
    try:
        with tempfile.TemporaryDirectory() as pooled:
            pooled_paths = CB.write_sidecars(samples, ds['frames'], ds['splits'], out['tau_index'], pooled, workers=3)
            for one, other_path in zip(paths, pooled_paths):
                assert os.path.basename(one) == os.path.basename(other_path)
                with np.load(one) as a, np.load(other_path) as b:
                    assert set(a.files) == set(b.files)
                    assert all(np.array_equal(a[k], b[k]) and a[k].dtype == b[k].dtype for k in a.files)
    finally:
        CB.analyse_frame = real_analyse_frame
    with open(pids) as fh:
        analysed_by = fh.read().split()
    assert len(analysed_by) == len(samples) and str(os.getpid()) not in analysed_by   # one analyse_frame per sample, in the pool

    # u and g are exactly 0 when the top logit leads by more than 745 (float64 underflow): stored as -300, not -inf
    with tempfile.TemporaryDirectory() as damaged:
        shutil.copytree(ds['dump_root'], os.path.join(damaged, 'dump'))
        frames = CB.list_frames(os.path.join(damaged, 'dump'), ds['data_root'])
        npz = _frame_of(frames, samples[0])['npz']
        with np.load(npz) as z:
            data = {k: z[k] for k in z.files}
        data['logits'][:5] = 0
        data['logits'][:5, 5] = 30000
        np.savez(npz, **data)
        with np.load(CB.write_sidecars(samples[:1], frames, ds['splits'], out['tau_index'], damaged)[0]) as sc:
            assert np.isfinite(sc['scores']).all()
            assert (sc['scores'][[0] + list(range(2, len(sc['scores']))), :5] == -300).all()
            assert (sc['scores'][1, :5] == -30000).all()            # Energy is stored as it is, not as a log


def _check_sidecar_refusals_and_errors(ds, out, samples, tmp):
    """Input that cannot give a sidecar is refused, and the errors of a frame name it, in this process and in the pool."""
    pick = samples[0]
    no_ood = dict(set='test', sequence='(2024-01-01) Seq A', frame_id='00000000', sample_id='(2024-01-01) Seq A/00000000',
                  n_ood=0, rank=1, pick='most')                     # the first frame of a set has no OOD point
    assert issubclass(CB.AlignmentError, ValueError) and issubclass(CB.SampleError, ValueError)
    with tempfile.TemporaryDirectory() as empty:
        def sidecars(samples=(pick, ), tau=out['tau_index'], where=empty, **kwargs):
            return CB.write_sidecars(list(samples), ds['frames'], ds['splits'], tau, where, **kwargs)
        refused = (
            (r'Seq A/00000000.*no OOD', dict(samples=[no_ood])),                   # no object to centre the window on
            (r'n_ood', dict(samples=[dict(pick, n_ood=pick['n_ood'] + 1)])),        # the row comes from another run
            (r'nowhere/00000000', dict(samples=[dict(pick, sample_id='nowhere/00000000')])),
            (r'same sidecar', dict(samples=[pick, pick])),                          # two samples, one file
            (r"tau_index\['test'\]", dict(tau={k: v[:-1] for k, v in out['tau_index'].items()})),   # made for other splits
            (r'tau_index', dict(tau={'cetran': out['tau_index']['cetran']})),       # no threshold for the set of the sample
            (r'workers', dict(workers=0)))
        for message, kwargs in refused:
            with pytest.raises(ValueError, match=message):
                sidecars(**kwargs)
        assert not any(files for _, _, files in os.walk(empty))
        # a sample without OOD points is refused up front, so that the good sample before it is not written either, and
        # no samples/ folder is made (the stale-row refusals above come from the frame, after the folder exists)
        with tempfile.TemporaryDirectory() as fresh:
            for workers in (1, 2):
                with pytest.raises(CB.SampleError, match=r'Seq A/00000000.*no OOD'):
                    sidecars(samples=[pick, no_ood], where=fresh, workers=workers)
                assert os.listdir(fresh) == []
        with pytest.raises(FileNotFoundError):                                      # like summarise, before any work
            sidecars(where=os.path.join(tmp, 'nowhere'))
        assert sidecars(samples=[]) == []

    # a frame that does not line up, a frame without OOD points and a damaged file, next to a good frame
    with tempfile.TemporaryDirectory() as damaged:
        shutil.copytree(ds['dump_root'], os.path.join(damaged, 'dump'))
        frames = CB.list_frames(os.path.join(damaged, 'dump'), ds['data_root'])
        misaligned, truncated = samples[1], samples[2]
        npz = _frame_of(frames, misaligned)['npz']
        with np.load(npz) as z:
            data = {k: z[k] for k in z.files}
        data['mapped'][0] = (data['mapped'][0] + 1) % 24
        np.savez(npz, **data)
        npz = _frame_of(frames, truncated)['npz']
        with open(npz, 'rb') as fh:
            whole = fh.read()
        with open(npz, 'wb') as fh:
            fh.write(whole[:len(whole) // 2])
        for workers in (1, 2):
            def write(bad):
                return CB.write_sidecars([pick, bad], frames, ds['splits'], out['tau_index'], damaged, workers=workers)
            with pytest.raises(CB.AlignmentError, match=re.escape(misaligned['sample_id'])):
                write(misaligned)
            with pytest.raises(CB.SampleError, match=r'Seq A/00000000.*no OOD'):
                write(no_ood)
            with pytest.raises(RuntimeError, match=r'^' + re.escape(truncated['sample_id']) + r' \(.*\.npz\): '):
                write(truncated)                                    # a damaged file's own message names neither frame nor file


def test_sidecars():
    ds = fx.accumulated_dataset()
    with tempfile.TemporaryDirectory() as tmp:
        out = CB.summarise(ds['acc'], ds['splits'], tmp, n_resamples=20)
        samples = CB.select_samples(CB.frame_table(ds['acc']), previews=())
        paths = CB.write_sidecars(samples, ds['frames'], ds['splits'], out['tau_index'], tmp)
        assert len(paths) == len(samples) > 0
        assert os.path.basename(paths[0]) == CB.sidecar_name(samples[0]) + '.npz'
        frame = next(f for f in ds['frames'] if f['sample_id'] == samples[0]['sample_id'])
        ply = read_dso_ply(frame['ply'])
        with np.load(paths[0]) as sc, np.load(frame['npz']) as z:
            assert np.array_equal(sc['xyz'], np.stack([ply['x'], ply['y'], ply['z']], 1))
            u = CB.frame_scores(z['logits'], CB.split_masks(ds['splits']))[0]
            valid, ood = sc['label'] != CB.IGNORED_LABEL, sc['label'] == CB.OOD_LABEL
            pred = S.bin_index(u, S.fine_edges('u')) >= out['tau_index'][frame['set']][0]
            assert np.array_equal(sc['outcome'][0], CB.outcome_codes(valid, ood, pred))
            assert np.allclose(sc['scores'][0], np.log10(np.maximum(u, 1e-300)), atol=1e-5)
            assert sc['outcome'].shape == (1 + len(ds['splits']), len(u)) and sc['window'][2] >= 8.0
            # the last split's view reads that split's own threshold, tau_index[2 + k], and its own g score
            k = len(ds['splits']) - 1
            g = CB.frame_scores(z['logits'], CB.split_masks(ds['splits']))[2 + k]
            pred_k = S.bin_index(g, S.fine_edges('g')) >= out['tau_index'][frame['set']][2 + k]
            assert np.array_equal(sc['outcome'][len(ds['splits'])], CB.outcome_codes(valid, ood, pred_k))
            assert np.allclose(sc['scores'][2 + k], np.log10(np.maximum(g, 1e-300)), atol=1e-5)

        # --- beyond the brief: the frame table and the sample names, then every sidecar, the pool and the refusals ---
        table = CB.frame_table(ds['acc'])                          # labels only, one row per frame, in pkl order, Test first
        assert [(r['set'], r['sequence'], r['frame_id'], r['sample_id']) for r in table] == \
            [(f['set'], f['sequence'], f['frame_id'], f['sample_id']) for f in ds['frames']]
        assert [r['n_ood'] for r in table] == [(i * 97) % 1600 for i in list(range(110)) + list(range(86))]
        assert all(set(r) == {'set', 'sequence', 'frame_id', 'sample_id', 'n_ood'} for r in table)
        assert all(type(r['n_ood']) is int and type(r['sample_id']) is str and type(r['sequence']) is str for r in table)
        assert CB.sidecar_name(dict(rank=3, sequence='(2024-04-29) One-North Route 2 Day', frame_id='00000570')) == \
            '03_2024-04-29-One-North-Route-2-Day_00000570'
        assert [p['pick'] for p in samples] == ['most', 'median'] * 4 and [p['rank'] for p in samples] == list(range(1, 9))
        assert sorted(os.listdir(os.path.join(tmp, 'samples'))) == sorted(os.path.basename(p) for p in paths)   # no temporary file
        assert all(p == os.path.join(tmp, 'samples', CB.sidecar_name(s) + '.npz') for p, s in zip(paths, samples))
        _check_every_sidecar(ds, out, samples, paths)
        # The window is the largest OOD object's, not the union of them. Every fixture frame has a single OOD blob, so a
        # window over all the OOD points passes the checks above. Here the 300-point car near (6, 3) is made OOD too, a second
        # object 5.8 m from the blob at (12, -4) that has more points than the car: the window must stay on the blob.
        real_analyse_frame = CB.analyse_frame

        def car_is_ood(frame, lut, masks):
            data = real_analyse_frame(frame, lut, masks)
            car = data['labels'] == 0                              # the fixture's only train id 0
            assert car.sum() == 300
            data['labels'] = np.where(car, np.uint8(CB.OOD_LABEL), data['labels'])
            data['d'] = CB.edge_distance(data['xyz'], data['labels'])
            data['region'], data['band'] = CB.regions_and_bands(data['d'])
            return data
        CB.analyse_frame = car_is_ood
        try:
            with tempfile.TemporaryDirectory() as two:
                two_objects = dict(samples[0], n_ood=samples[0]['n_ood'] + 300)
                assert samples[0]['n_ood'] > 300
                path, = CB.write_sidecars([two_objects], ds['frames'], ds['splits'], out['tau_index'], two)
                with np.load(path) as sc:
                    ood = sc['label'] == CB.OOD_LABEL
                    assert ood.sum() == two_objects['n_ood']
                    cx, cy, h = sc['window']
                    union = CB.closeup_window(sc['xyz'][ood])
                    assert abs(cx - 12) < 0.5 and abs(cy + 4) < 0.5 and h == 8.0       # the blob ...
                    assert abs(union[0] - 12) > 2 and abs(union[1] + 4) > 2            # ... not the union, which is centred elsewhere
        finally:
            CB.analyse_frame = real_analyse_frame
        _check_sidecar_thresholds_floor_and_pool(ds, out, samples, paths, tmp)
        _check_sidecar_refusals_and_errors(ds, out, samples, tmp)
    print('test_sidecars passed')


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
    test_summarise_tables()
    test_select_samples()
    test_largest_object_and_window()
    test_outcome_codes()
    test_sidecars()
    print('ALL TESTS PASSED')
