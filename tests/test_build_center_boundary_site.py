"""Tests for tools/center_boundary/build_center_boundary_site.py, Part D of the center/boundary analysis: the frame
format of the website (prepare_frame, encode_frame and decode_frame) and its decoder in the browser,
tools/center_boundary/site/decode.js, which one test runs under node on a frame that the Python encoder wrote.

Run from the repo root:
    /home/khoadv/miniconda3/envs/p3former/bin/python tests/test_build_center_boundary_site.py
or with pytest:
    /home/khoadv/miniconda3/envs/p3former/bin/python -m pytest -q tests/test_build_center_boundary_site.py
"""
import json
import os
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
import build_center_boundary_site as SITE  # noqa: E402


def _fake_sidecar(n=5000, views=34, window=(10.0, 5.0, 8.0), seed=0):
    rng = np.random.RandomState(seed)
    xyz = rng.uniform(-60, 60, (n, 3)).astype(np.float32)
    label = rng.choice(np.array([0, 9, 24, 25], np.uint8), n)
    outcome = np.where(label == 25, 0, rng.randint(1, 5, (views, n))).astype(np.uint8)
    return dict(xyz=xyz, label=label, region=rng.randint(0, 2, n).astype(np.uint8),
                outcome=outcome, window=np.array(window))


def _kept(sc):
    x, y = sc['xyz'][:, 0], sc['xyz'][:, 1]
    cx, cy, h = sc['window']
    keep = ((np.abs(x) <= 45) & (np.abs(y) <= 45)) | ((np.abs(x - cx) <= h) & (np.abs(y - cy) <= h))
    idx = np.flatnonzero(keep)
    return idx[np.argsort(sc['xyz'][idx, 2], kind='stable')]


def test_encode_decode_roundtrip():
    sc = _fake_sidecar()
    xyz_cm, cls, out2 = SITE.prepare_frame(sc)
    back = SITE.decode_frame(SITE.encode_frame(xyz_cm, cls, out2))
    idx = _kept(sc)
    assert np.abs(back['xyz_cm'] / 100.0 - sc['xyz'][idx]).max() <= 0.01
    assert np.all(np.diff(back['xyz_cm'][:, 2]) >= 0)                       # z order
    ood, ign, bnd = sc['label'][idx] == 24, sc['label'][idx] == 25, sc['region'][idx] == 1
    expect_cls = np.where(ign, 0, np.where(ood, 3, 1) + bnd)
    assert np.array_equal(back['cls'], expect_cls)
    expect_out = np.where(sc['outcome'][:, idx] == 0, 0, sc['outcome'][:, idx] - 1)
    assert np.array_equal(back['out2'], expect_out)
    print('test_encode_decode_roundtrip passed')


def test_points_beyond_45m_dropped_but_window_kept():
    sc = _fake_sidecar(window=(44.0, 0.0, 8.0))
    xyz_cm, _, _ = SITE.prepare_frame(sc)
    x, y = xyz_cm[:, 0] / 100.0, xyz_cm[:, 1] / 100.0
    outside = (np.abs(x) > 45.01) | (np.abs(y) > 45.01)
    assert outside.any() and np.all((np.abs(x[outside] - 44) <= 8.01) & (np.abs(y[outside]) <= 8.01))
    assert len(xyz_cm) == len(_kept(sc))
    print('test_points_beyond_45m_dropped_but_window_kept passed')


def test_js_decoder_matches_python():
    node = shutil.which('node')
    if node is None:
        pytest.skip('node not installed')
    sc = _fake_sidecar(n=300)
    buf = SITE.encode_frame(*SITE.prepare_frame(sc))
    want = SITE.decode_frame(buf)
    js = os.path.join(_REPO_ROOT, 'tools', 'center_boundary', 'site', 'decode.js')
    script = ("const d=require(process.argv[1]);const b=require('fs').readFileSync(process.argv[2]);"
              "const f=d.decodeFrame(b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength));const out=[];"
              "for(let v=0;v<f.nViews;v++){const r=[];for(let i=0;i<f.n;i++)r.push(f.outcome(v,i));out.push(r);}"
              "console.log(JSON.stringify({x:Array.from(f.x),y:Array.from(f.y),z:Array.from(f.z),"
              "cls:Array.from(f.cls),out:out}));")
    with tempfile.NamedTemporaryFile(suffix='.bin') as fh:
        fh.write(buf)
        fh.flush()
        got = json.loads(subprocess.run([node, '-e', script, js, fh.name], capture_output=True,
                                        text=True, check=True).stdout)
    assert np.array_equal(np.stack([got['x'], got['y'], got['z']], 1), want['xyz_cm'])
    assert got['cls'] == want['cls'].tolist() and np.array_equal(np.array(got['out']), want['out2'])
    print('test_js_decoder_matches_python passed')


if __name__ == '__main__':
    test_encode_decode_roundtrip()
    test_points_beyond_45m_dropped_but_window_kept()
    try:
        test_js_decoder_matches_python()
    except pytest.skip.Exception:
        print('test_js_decoder_matches_python skipped')
    print('ALL TESTS PASSED')
