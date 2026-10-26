"""Tests for tools/center_boundary/export_center_boundary.py, Part C of the center/boundary analysis: the PLY views of
the sample frames for the class-frame viewer (view_rgb, write_view_ply, export_ply and the ``ply`` command), their
bytes and colours, the folder and file names, views.tsv and folders.csv, and the refusals.

Run from the repo root:
    /home/khoadv/miniconda3/envs/p3former/bin/python tests/test_export_center_boundary.py
or with pytest:
    /home/khoadv/miniconda3/envs/p3former/bin/python -m pytest -q tests/test_export_center_boundary.py
"""
import contextlib
import csv
import io
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pytest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.join(_REPO_ROOT, 'tools'), os.path.join(_REPO_ROOT, 'tools', 'center_boundary'),
           os.path.join(_REPO_ROOT, 'tests')):
    sys.path.insert(0, _p)
import center_boundary as CB  # noqa: E402
import center_boundary_fixtures as fx  # noqa: E402
import export_center_boundary as EX  # noqa: E402
from datasets.transforms.dso_loading import read_dso_ply  # noqa: E402

# The folder rule, the file order and the CSV reader of view_class_frames.py, as of commit 1185b73 of
# origin/mac-visualization (that file is not on this branch).
_VIEWER_DIR_RE = re.compile(r'^(\d{1,3})_(.+)$')


def _viewer_rank_key(path):
    head = path.name.split('_', 1)[0]
    return (int(head), path.name) if head.isdigit() else (10 ** 9, path.name)


def _viewer_load_csv_meta(csv_path):           # verbatim logic of the viewer's load_csv_meta
    meta = {}
    with open(csv_path, newline='') as fh:
        for r in csv.DictReader(fh):
            cid = int(r['class_id'])
            if cid in meta:
                continue
            raw = (r.get('color') or '').strip()
            try:
                color = tuple(int(c) for c in raw.split(',')) if raw else None
            except ValueError:
                color = None
            meta[cid] = {'name': r['name'], 'color': color}
    return meta


def _exported():                                 # one export per process, on a copy of the analysed dataset
    ds = fx.exported_dataset()
    return ds, os.path.join(ds['cb_dir'], 'ply')


def _read(path):
    with open(path, 'rb') as fh:
        return fh.read()


def _meta(ds):
    with open(os.path.join(ds['cb_dir'], 'meta.json')) as fh:
        return json.load(fh)


def test_ply_bytes_and_colours():
    ds, ply = _exported()
    assert ds['ply'] == ply                                    # export_ply returns the ply/ folder
    meta = _meta(ds)
    first = meta['samples'][0]
    folder = os.path.join(ply, f"{first['rank']:02d}_{CB.slug(first['sequence'])}_{first['frame_id']}")
    sc = np.load(os.path.join(ds['cb_dir'], first['sidecar']))
    src = read_dso_ply(str(sc['lidar_path']))
    src_raw = _read(str(sc['lidar_path']))
    header = len(src_raw) - src.size * src.dtype.itemsize
    names = CB.view_names([s['name'] for s in CB.read_splits_tsv(os.path.join(ds['cb_dir'], 'splits.tsv'))])
    files = sorted(os.listdir(folder))
    # gt, region, flat MSP and one view per split: 36 files on the real data (33 splits), 6 on the fixture (3 splits)
    assert len(files) == len(names) == 3 + len(meta['splits'])
    for v, name in enumerate(files):
        path = os.path.join(folder, name)
        out = read_dso_ply(path)
        raw = _read(path)
        assert len(raw) == len(src_raw) and raw[:header] == src_raw[:header]
        for field in src.dtype.names:
            if field not in ('red', 'green', 'blue'):
                assert np.array_equal(out[field], src[field])
        assert np.array_equal(np.stack([out['red'], out['green'], out['blue']], 1), EX.view_rgb(v, sc))
    gt, rgb = EX.view_rgb(0, sc), lambda h: [int(h[i:i + 2], 16) for i in (1, 3, 5)]
    assert gt[sc['label'] == CB.OOD_LABEL].tolist()[0] == rgb('#1A5FD0')
    assert gt[sc['label'] == CB.IGNORED_LABEL].tolist()[0] == rgb('#BDBDBD')
    region = EX.view_rgb(1, sc)
    idb = (sc['label'] < 24) & (sc['region'] == 1)
    assert region[idb].tolist()[0] == rgb('#FF8C00')
    pred = EX.view_rgb(2, sc)
    for code, colour in ((CB.TN, '#2CA02C'), (CB.TP, '#1A5FD0'), (CB.FP, '#E41A1C'), (CB.FN, '#E6AB02')):
        hit = sc['outcome'][0] == code
        if hit.any():
            assert (pred[hit] == rgb(colour)).all()
    sc.close()
    # --- beyond the brief: every file of every frame, the colours of every view, and write_view_ply on its own ---
    _check_every_file(ds, ply)
    _check_view_colours(ds)
    _check_view_rgb_guards(ds)
    _check_write_view_ply(ds)
    print('test_ply_bytes_and_colours passed')


def test_viewer_layout_and_tables():
    ds, ply = _exported()
    meta = _meta(ds)
    folders = sorted(p for p in pathlib.Path(ply).iterdir() if p.is_dir())
    assert [int(_VIEWER_DIR_RE.match(p.name).group(1)) for p in folders] == [s['rank'] for s in meta['samples']]
    names = CB.view_names([s['name'] for s in CB.read_splits_tsv(os.path.join(ds['cb_dir'], 'splits.tsv'))])
    assert [p.stem for p in sorted(folders[0].glob('*.ply'), key=_viewer_rank_key)] == names
    csv_meta = _viewer_load_csv_meta(os.path.join(ply, 'folders.csv'))
    assert sorted(csv_meta) == [s['rank'] for s in meta['samples']]
    assert all(m['color'] is None and m['name'].startswith(('test | ', 'cetran | ')) for m in csv_meta.values())
    with open(os.path.join(ply, 'views.tsv')) as fh:
        rows = list(csv.DictReader(fh, delimiter='\t'))
    assert [r['view'] for r in rows] == names and rows[0]['score'] == '-'
    for s in meta['samples']:
        with np.load(os.path.join(ds['cb_dir'], s['sidecar'])) as sc:
            n_valid = int((sc['label'] != CB.IGNORED_LABEL).sum())
        r = s['rank']
        assert sum(int(rows[2][f'f{r:02d}_{k}']) for k in ('tp', 'fp', 'tn', 'fn')) == n_valid
    # --- beyond the brief: the listing of ply/, views.tsv cell by cell, folders.csv word for word ---
    _check_listing_and_names(ds, ply)
    _check_views_tsv(ds, ply)
    _check_folders_csv(ds, ply)
    print('test_viewer_layout_and_tables passed')


def test_refusals():
    ds, _ = _exported()
    with pytest.raises(FileExistsError):
        EX.export_ply(ds['cb_dir'], ds['data_root'])
    with pytest.raises(ValueError):
        EX.export_ply(os.path.join(ds['data_root'], 'cb'), ds['data_root'])
    # --- beyond the brief: the order of the checks, the data guard with links, folders that mix two runs, and the
    #     command line ---
    _check_ply_folder_rules(ds)
    _check_data_guard(ds)
    _check_mixed_runs(ds)
    _check_command_line(ds)
    print('test_refusals passed')


# ---------------------------------------------------------------- the spec's colours, spelled out here
HEX = {'id': '#2CA02C', 'ood': '#1A5FD0', 'ignored': '#BDBDBD', 'id_boundary': '#FF8C00',
       'ood_boundary': '#D61AD6', 'fp': '#E41A1C', 'fn': '#E6AB02'}
# What a prediction view says about a point: the codes of a sidecar's outcome, 0 ignored, 1 TN, 2 TP, 3 FP, 4 FN.
OUTCOME_KEYS = ('ignored', 'id', 'ood', 'fp', 'fn')
FIXTURE_VIEWS = ['000_gt', '001_region', '002_flat-msp', '003_s16', '004_s0.1.2.3.4', '005_s9.10']


def _rgb(colour):
    return [int(colour[i:i + 2], 16) for i in (1, 3, 5)]


def _pack(rgb):
    rgb = np.asarray(rgb, np.int64).reshape(-1, 3)
    return rgb[:, 0] * 65536 + rgb[:, 1] * 256 + rgb[:, 2]


def _sidecar(ds, sample):
    with open(os.path.join(ds['cb_dir'], sample['sidecar']), 'rb') as fh, np.load(fh) as npz:
        return {key: npz[key] for key in npz.files}


def _expected_rgb(view, sc):
    """The colours of a view, point by point, from the spec's table (not from the tool's lookup tables)."""
    label, region, outcome = sc['label'], sc['region'], sc['outcome']
    colours = []
    for i in range(len(label)):
        if label[i] == 25 and view < 2:
            key = 'ignored'
        elif view == 0:
            key = 'ood' if label[i] == 24 else 'id'
        elif view == 1:
            key = ('ood' if label[i] == 24 else 'id') + ('_boundary' if region[i] == 1 else '')
        else:
            key = OUTCOME_KEYS[outcome[view - 2][i]]
        colours.append(_rgb(HEX[key]))
    return np.array(colours, np.uint8)


def _check_every_file(ds, ply):
    meta = _meta(ds)
    assert [s['name'] for s in meta['splits']] == ['s16', 's0.1.2.3.4', 's9.10']
    assert len(meta['samples']) == 8
    for sample in meta['samples']:
        sc = _sidecar(ds, sample)
        lidar = str(sc['lidar_path'])
        src, src_raw = read_dso_ply(lidar), _read(lidar)
        header = len(src_raw) - src.size * src.dtype.itemsize
        folder = os.path.join(ply, f"{sample['rank']:02d}_{CB.slug(sample['sequence'])}_{sample['frame_id']}")
        assert sorted(os.listdir(folder)) == [name + '.ply' for name in FIXTURE_VIEWS]
        for view, name in enumerate(FIXTURE_VIEWS):
            path = os.path.join(folder, name + '.ply')
            raw = _read(path)
            assert len(raw) == len(src_raw) and raw[:header] == src_raw[:header], name   # the header, byte for byte
            out = read_dso_ply(path)
            assert out.dtype == src.dtype and len(out) == len(src)
            for field in src.dtype.names:
                if field not in ('red', 'green', 'blue'):
                    assert np.array_equal(out[field], src[field]), (name, field)
            colours = np.stack([out['red'], out['green'], out['blue']], 1)
            assert np.array_equal(colours, _expected_rgb(view, sc)), (sample['sample_id'], name)
            assert not np.array_equal(colours, np.stack([src['red'], src['green'], src['blue']], 1))


def _check_view_colours(ds):
    """Ignored points are grey in every view, and a correct prediction keeps its ground-truth colour."""
    present = set()                                              # what the fixture's frames actually contain
    for sample in _meta(ds)['samples']:
        sc = _sidecar(ds, sample)
        label = sc['label']
        n_views = 2 + len(sc['outcome'])
        assert n_views == len(FIXTURE_VIEWS) and (label == 25).any()
        views = [EX.view_rgb(v, sc) for v in range(n_views)]
        for v, rgb in enumerate(views):
            assert rgb.dtype == np.uint8 and rgb.shape == (len(label), 3)
            assert (_pack(rgb[label == 25]) == _pack([_rgb(HEX['ignored'])])[0]).all(), v
        # the region view: four colours, by label and by region
        for key, mask in (('id', (label < 24) & (sc['region'] == 0)),
                          ('id_boundary', (label < 24) & (sc['region'] == 1)),
                          ('ood', (label == 24) & (sc['region'] == 0)),
                          ('ood_boundary', (label == 24) & (sc['region'] == 1))):
            assert (_pack(views[1][mask]) == _pack([_rgb(HEX[key])])[0]).all(), key
            if mask.any():
                present.add(key)
        for v in range(2, n_views):
            outcome = sc['outcome'][v - 2]
            assert ((outcome == 0) == (label == 25)).all()
            # an OOD point is blue (found) or yellow (missed), an ID point green (right) or red (a false alarm)
            assert np.isin(_pack(views[v][label == 24]), _pack([_rgb(HEX['ood']), _rgb(HEX['fn'])])).all()
            assert np.isin(_pack(views[v][label < 24]), _pack([_rgb(HEX['id']), _rgb(HEX['fp'])])).all()
            right = (outcome == 1) | (outcome == 2)                  # TN, TP
            assert np.array_equal(views[v][right], views[0][right])
            for code, key in enumerate(OUTCOME_KEYS):
                hit = outcome == code
                assert (_pack(views[v][hit]) == _pack([_rgb(HEX[key])])[0]).all(), (v, key)
                if hit.any():
                    present.add(('view', key))
    # every colour of the spec's table was seen, so none of the checks above was vacuous
    assert present == {'id', 'id_boundary', 'ood', 'ood_boundary'} | {('view', key) for key in OUTCOME_KEYS}


def _check_view_rgb_guards(ds):
    sample = _meta(ds)['samples'][0]
    sc = _sidecar(ds, sample)
    n_views = 2 + len(sc['outcome'])
    EX.view_rgb(n_views - 1, sc)
    for bad in (-1, -2, n_views, n_views + 5):
        with pytest.raises(ValueError, match='view'):
            EX.view_rgb(bad, sc)                                    # no wrap-around onto another view's outcome
    # an outcome that calls an ignored point scored (or a scored point ignored) is a sidecar that is not consistent
    ignored = np.flatnonzero(sc['label'] == 25)[0]
    scored = np.flatnonzero(sc['label'] != 25)[0]
    for point, code in ((ignored, 1), (scored, 0)):
        outcome = sc['outcome'].copy()
        outcome[0, point] = code
        with pytest.raises(ValueError, match='ignored'):
            EX.view_rgb(2, dict(sc, outcome=outcome))
        EX.view_rgb(3, dict(sc, outcome=outcome))                   # the other views are still fine
        EX.view_rgb(0, dict(sc, outcome=outcome))
    # the counts of a view, in the order tp, fp, tn, fn
    outcome = np.array([0, 1, 1, 1, 2, 2, 3, 4, 4, 4, 4], np.uint8)
    assert EX.outcome_counts(outcome) == (2, 1, 3, 4)


def _check_write_view_ply(ds):
    sample = _meta(ds)['samples'][0]
    sc = _sidecar(ds, sample)
    src = str(sc['lidar_path'])
    before, stat = _read(src), os.stat(src)
    rgb = EX.view_rgb(0, sc)
    with tempfile.TemporaryDirectory() as tmp:
        dst = os.path.join(tmp, 'out.ply')
        EX.write_view_ply(src, dst, rgb)
        written = _read(dst)
        assert len(written) == len(before)
        out = read_dso_ply(dst)
        assert np.array_equal(np.stack([out['red'], out['green'], out['blue']], 1), rgb)
        assert (_read(src), os.stat(src).st_mtime_ns) == (before, stat.st_mtime_ns)    # the source is only read
        # it never overwrites: not a file of an earlier run, and above all not the source
        with pytest.raises(FileExistsError):
            EX.write_view_ply(src, dst, EX.view_rgb(1, sc))
        assert _read(dst) == written
        with pytest.raises(FileExistsError):
            EX.write_view_ply(src, src, rgb)
        assert (_read(src), os.stat(src).st_mtime_ns) == (before, stat.st_mtime_ns)
        # colours of another shape or type are refused, and nothing is written
        for bad in (rgb[:-1], rgb[:, :2], rgb.astype(np.int64), rgb.astype(np.float32), rgb.reshape(-1)):
            gone = os.path.join(tmp, 'bad.ply')
            with pytest.raises(ValueError, match='rgb'):
                EX.write_view_ply(src, gone, bad)
            assert not os.path.exists(gone)
        # a PLY that has no colour to replace
        plain = os.path.join(tmp, 'plain.ply')
        dtype = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', '<f4'), ('semantic', 'u1'),
                          ('instance', '<u2')])
        header = ('ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float x\nproperty float y\n'
                  'property float z\nproperty float intensity\nproperty uchar semantic\nproperty ushort instance\n'
                  'end_header\n')
        with open(plain, 'wb') as fh:
            fh.write(header.encode('ascii') + np.zeros(3, dtype).tobytes())
        gone = os.path.join(tmp, 'gone.ply')
        with pytest.raises(ValueError, match='property to replace'):
            EX.write_view_ply(plain, gone, np.zeros((3, 3), np.uint8))
        assert not os.path.exists(gone)
        # a file that is not a PLY
        text = os.path.join(tmp, 'text.ply')
        with open(text, 'w') as fh:
            fh.write('garbage\n')
        with pytest.raises(ValueError):
            EX.write_view_ply(text, gone, np.zeros((3, 3), np.uint8))
        assert not os.path.exists(gone)


def _check_listing_and_names(ds, ply):
    meta = _meta(ds)
    folders = [f"{s['rank']:02d}_{CB.slug(s['sequence'])}_{s['frame_id']}" for s in meta['samples']]
    assert [s['rank'] for s in meta['samples']] == list(range(1, len(folders) + 1))
    assert sorted(os.listdir(ply)) == sorted(folders + ['folders.csv', 'views.tsv'])        # nothing else is left
    assert folders[0].startswith('01_2024-01-01-Seq-A_') and folders[-1].startswith('08_2026-01-01-Seq-D_')
    for folder in folders:
        assert _VIEWER_DIR_RE.match(folder)
        assert sorted(os.listdir(os.path.join(ply, folder))) == [name + '.ply' for name in FIXTURE_VIEWS]
    # nothing is written but the PLYs, the two tables and their folders
    for root, dirs, files in os.walk(ply):
        assert not [f for f in files if not f.endswith(('.ply', '.tsv', '.csv'))], root


def _check_views_tsv(ds, ply):
    meta = _meta(ds)
    samples = meta['samples']
    splits = CB.read_splits_tsv(os.path.join(ds['cb_dir'], 'splits.tsv'))
    with open(os.path.join(ply, 'views.tsv'), newline='') as fh:           # newline='': no translation of '\r\n'
        text = fh.read()
    assert text.endswith('\n') and '\r' not in text and '\n\n' not in text
    lines = [line.split('\t') for line in text.splitlines()]
    header = ['view', 'score', 'ids_A', 'names_A', 'tau95_test', 'tau95_cetran']
    header += [f"f{s['rank']:02d}_{kind}" for s in samples for kind in ('tp', 'fp', 'tn', 'fn')]
    assert lines[0] == header
    rows = lines[1:]
    assert [row[0] for row in rows] == FIXTURE_VIEWS and all(len(row) == len(header) for row in rows)
    for row in rows[:2]:                                                   # gt and region: nothing to say but '-'
        assert row[1:] == ['-'] * (len(header) - 1)
    names = ['flat-msp'] + [s['name'] for s in splits]
    assert [row[1] for row in rows[2:]] == names == CB.prediction_views([s['name'] for s in splits])   # the score's name, not its kind u / g
    with open(os.path.join(ds['cb_dir'], 'metrics.tsv')) as fh:             # ... so that it joins to the other tables
        assert set(names) <= {line.split('\t')[1] for line in fh.read().splitlines()[1:]}
    assert rows[2][1:4] == ['flat-msp', '-', '-']                          # flat MSP has no side A
    for k, row in enumerate(rows[2:]):
        if k:
            split = splits[k - 1]
            assert row[1:4] == [split['name'], '.'.join(str(c) for c in split['ids']), ', '.join(split['names'])]
        assert '-' not in row[4:]                                           # a threshold and counts everywhere
        for set_key, cell in (('test', row[4]), ('cetran', row[5])):
            assert float(cell) == pytest.approx(meta['tau95'][set_key][names[k]], rel=1e-5), (names[k], set_key)
        for i, sample in enumerate(samples):
            sc = _sidecar(ds, sample)
            outcome, label = sc['outcome'][k], sc['label']
            tp, fp, tn, fn = (int((outcome == code).sum()) for code in (2, 3, 1, 4))
            assert [int(cell) for cell in row[6 + 4 * i:10 + 4 * i]] == [tp, fp, tn, fn], (names[k], sample['rank'])
            assert tp + fn == int((label == 24).sum()) and tn + fp == int((label < 24).sum())
            # the frame's own threshold is the one that its set has in the table
            column = 4 if sample['set'] == 'test' else 5
            assert float(row[column]) == pytest.approx(float(sc['tau95'][k]), rel=1e-5)
    assert len({row[6] for row in rows[2:]}) > 1                           # the views do not all say the same


def _check_folders_csv(ds, ply):
    samples = _meta(ds)['samples']
    with open(os.path.join(ply, 'folders.csv'), newline='') as fh:
        text = fh.read()
    lines = text.split('\n')
    assert lines[0] == 'class_id,name,color' and lines[-1] == '' and '\r' not in text
    assert lines[1:-1] == [f"{s['rank']},{s['set']} | {s['sequence']} | {s['frame_id']} | {s['pick']},"
                           for s in samples]
    assert {s['pick'] for s in samples} == {'most', 'median'} and {s['set'] for s in samples} == {'test', 'cetran'}
    # the viewer's own reader sees a name per frame and no colour (so it keeps the class colour of the points)
    csv_meta = _viewer_load_csv_meta(os.path.join(ply, 'folders.csv'))
    assert csv_meta[1] == {'name': 'test | (2024-01-01) Seq A | ' + samples[0]['frame_id'] + ' | most', 'color': None}


# ---------------------------------------------------------------- refusals and mixed runs
def _minimal_copy(ds, tmp, name='center_boundary'):
    """The files that the export reads (meta.json, splits.tsv and the sidecars) in a new folder of ``tmp``."""
    src, dst = ds['cb_dir'], os.path.join(tmp, name)
    os.mkdir(dst)
    for file in ('meta.json', 'splits.tsv'):
        shutil.copy(os.path.join(src, file), dst)
    shutil.copytree(os.path.join(src, 'samples'), os.path.join(dst, 'samples'))
    return dst


def _rewrite_sidecar(path, **changes):
    with open(path, 'rb') as fh, np.load(fh) as npz:
        arrays = {key: npz[key] for key in npz.files}
    arrays.update(changes)
    np.savez_compressed(path, **arrays)


def _rewrite_meta(path, change):
    with open(path) as fh:
        meta = json.load(fh)
    change(meta)
    with open(path, 'w') as fh:
        json.dump(meta, fh)


def _check_ply_folder_rules(ds):
    data_root = ds['data_root']
    with tempfile.TemporaryDirectory() as tmp:
        run = _minimal_copy(ds, tmp)
        ply = os.path.join(run, 'ply')
        # a non-empty ply/ is refused whatever is in it, and nothing is added to it
        os.mkdir(ply)
        with open(os.path.join(ply, 'notes.txt'), 'w') as fh:
            fh.write('an earlier run\n')
        with pytest.raises(FileExistsError, match='not empty'):
            EX.export_ply(run, data_root)
        assert os.listdir(ply) == ['notes.txt']
        # so is a file where the folder should be
        os.remove(os.path.join(ply, 'notes.txt'))
        os.rmdir(ply)
        with open(ply, 'w') as fh:
            fh.write('not a folder\n')
        with pytest.raises(FileExistsError, match='not a folder'):
            EX.export_ply(run, data_root)
        os.remove(ply)
        # an empty ply/ is fine, and the folder is made when it is missing
        os.mkdir(ply)
        assert EX.export_ply(run, data_root) == ply
        assert len(os.listdir(ply)) == 8 + 2
        with pytest.raises(FileExistsError):
            EX.export_ply(run, data_root)                                         # a second export is refused
        # the frame list is meta.json's, never a glob of samples/: a stray sidecar adds no folder
        other = _minimal_copy(ds, tmp, 'other')
        samples = os.path.join(other, 'samples')
        stray = os.path.join(samples, '99_stray_00000000.npz')
        shutil.copy(os.path.join(samples, sorted(os.listdir(samples))[0]), stray)
        EX.export_ply(other, data_root)
        assert sorted(os.listdir(os.path.join(other, 'ply'))) == sorted(os.listdir(ply))


def _check_data_guard(ds):
    data_root = ds['data_root']
    annotations = os.path.join(data_root, 'annotations')
    repo_data = os.path.join(CB._REPO_ROOT, 'data', 'cb_export_must_not_exist')
    listing = sorted(os.listdir(annotations))
    with tempfile.TemporaryDirectory() as tmp:
        link = os.path.join(tmp, 'link')
        os.symlink(annotations, link)                                             # a link into the annotation tree
        for path in (os.path.join(annotations, 'cb'), link, os.path.join(link, 'cb'), repo_data,
                     os.path.join(data_root, 'cb', 'center_boundary')):
            # refused before anything is read: these folders have no meta.json, which would be a FileNotFoundError
            with pytest.raises(ValueError, match='data') as info:
                EX.export_ply(path, data_root)
            assert str(info.value).startswith(path + ' is inside the data folder'), path     # named as it was given
        # a link in the output folder, where ply/ should go, that leads into the data
        run = _minimal_copy(ds, tmp)
        target = os.path.join(annotations, 'ply_must_not_exist')
        os.symlink(target, os.path.join(run, 'ply'))
        with pytest.raises(ValueError, match='data'):
            EX.export_ply(run, data_root)
        assert not os.path.exists(target)
        # the guard reads the data root that it is given
        os.remove(os.path.join(run, 'ply'))
        with pytest.raises(ValueError, match='data'):
            EX.export_ply(run, tmp)
    assert sorted(os.listdir(annotations)) == listing
    assert not os.path.exists(repo_data)
    # the order: with an output folder that is fine, a missing meta.json is what is reported
    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(FileNotFoundError, match='meta.json'):
            EX.export_ply(tmp, data_root)
        assert os.listdir(tmp) == []
        shutil.copy(os.path.join(ds['cb_dir'], 'meta.json'), tmp)
        with pytest.raises(FileNotFoundError, match='splits.tsv'):
            EX.export_ply(tmp, data_root)
        assert sorted(os.listdir(tmp)) == ['meta.json']


def _check_mixed_runs(ds):
    data_root = ds['data_root']
    cases = []

    def drop_split_row(run):                                  # a splits.tsv of another run
        path = os.path.join(run, 'splits.tsv')
        with open(path) as fh:
            lines = fh.read().splitlines()
        with open(path, 'w') as fh:
            fh.write('\n'.join(lines[:-1]) + '\n')
    cases.append(('splits.tsv', ValueError, drop_split_row))

    def other_sidecar(run):                                   # the sidecar of the second sample under the first's name
        samples = os.path.join(run, 'samples')
        first, second = sorted(os.listdir(samples))[:2]
        shutil.copy(os.path.join(samples, second), os.path.join(samples, first))
    cases.append(('sidecar', ValueError, other_sidecar))

    def other_views(run):                                     # a sidecar that was made for other splits
        path = os.path.join(run, 'samples', sorted(os.listdir(os.path.join(run, 'samples')))[3])
        with np.load(path) as npz:
            views = npz['prediction_views']
        _rewrite_sidecar(path, prediction_views=views[::-1].copy())
    cases.append(('views', ValueError, other_views))

    def missing_sidecar(run):
        os.remove(os.path.join(run, 'samples', sorted(os.listdir(os.path.join(run, 'samples')))[2]))
    cases.append(('sidecar', FileNotFoundError, missing_sidecar))

    def missing_ply(run):                                     # the path is relative to another folder
        path = os.path.join(run, 'samples', sorted(os.listdir(os.path.join(run, 'samples')))[4])
        _rewrite_sidecar(path, lidar_path=np.array('data/dso/annotations/no/such.ply'))
    cases.append(('repo root', FileNotFoundError, missing_ply))

    def no_samples(run):
        _rewrite_meta(os.path.join(run, 'meta.json'), lambda meta: meta.update(samples=[]))
    cases.append(('no sample', ValueError, no_samples))

    def other_meta(run):                                      # a meta.json that was made for fewer splits
        _rewrite_meta(os.path.join(run, 'meta.json'),
                      lambda meta: meta.update(score_names=meta['score_names'][:-1]))
    cases.append(('disagree', ValueError, other_meta))

    def same_rank(run):                                       # two frames with one rank, each sidecar agrees
        second = os.path.join(run, 'samples', sorted(os.listdir(os.path.join(run, 'samples')))[1])
        _rewrite_sidecar(second, rank=np.int64(1))

        def change(meta):
            assert meta['samples'][0]['rank'] == 1
            meta['samples'][1]['rank'] = 1
        _rewrite_meta(os.path.join(run, 'meta.json'), change)
    cases.append(('one rank', ValueError, same_rank))
    with tempfile.TemporaryDirectory() as tmp:
        for i, (word, error, damage) in enumerate(cases):
            run = _minimal_copy(ds, tmp, f'run{i}')
            damage(run)
            with pytest.raises(error, match=word):
                EX.export_ply(run, data_root)
            # refused before the first file was written
            assert not os.path.exists(os.path.join(run, 'ply')), word


def _check_command_line(ds):
    default = EX._parse_args(['ply'])
    assert (default.command, default.cb_dir, default.data_root) == (
        'ply', 'work_dirs/p3former_2xb1_3x_dso_ood_dump/center_boundary', 'data/dso')
    given = EX._parse_args(['ply', 'some/dir', '--data-root', 'elsewhere'])
    assert (given.cb_dir, given.data_root) == ('some/dir', 'elsewhere')
    with tempfile.TemporaryDirectory() as tmp:
        run = _minimal_copy(ds, tmp)
        progress = []
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            assert EX.main(['ply', run, '--data-root', ds['data_root']]) == 0
        lines = printed.getvalue().splitlines()
        ply = os.path.join(run, 'ply')
        assert len(os.listdir(ply)) == 8 + 2
        assert sum(line.startswith(f'{k}/8 ') for k in range(1, 9) for line in lines) == 8      # a line per frame
        viewer = [line.strip() for line in lines if 'view_class_frames.py' in line]
        assert viewer == [f'python3 view_class_frames.py 1 --frames-dir {ply} --csv {os.path.join(ply, "folders.csv")}']
        # export_ply is silent unless it is given a progress function
        other = _minimal_copy(ds, tmp, 'other')
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            EX.export_ply(other, ds['data_root'])
            EX.export_ply(_minimal_copy(ds, tmp, 'third'), ds['data_root'], progress.append)
        assert printed.getvalue() == '' and progress and progress[0].startswith('1/8 ')
        # as a script, from another folder than the repo root: the tool finds its own modules
        script = _minimal_copy(ds, tmp, 'script')
        proc = subprocess.run([sys.executable, EX.__file__, 'ply', script, '--data-root', ds['data_root']],
                              capture_output=True, text=True, cwd=tmp)
        assert proc.returncode == 0, proc.stderr
        assert len(os.listdir(os.path.join(script, 'ply'))) == 8 + 2 and 'view_class_frames.py 1' in proc.stdout


if __name__ == '__main__':
    test_ply_bytes_and_colours()
    test_viewer_layout_and_tables()
    test_refusals()
    print('ALL TESTS PASSED')
