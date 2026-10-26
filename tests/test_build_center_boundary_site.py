"""Tests for tools/center_boundary/build_center_boundary_site.py, Part D of the center/boundary analysis.

* The frame format of the website: prepare_frame, encode_frame and decode_frame, a frame laid out byte for byte by
  hand, and the decoder in the browser, tools/center_boundary/site/decode.js, which one test runs under node on
  frames that the Python encoder wrote.
* The site build: build_site on the plotted synthetic dataset, its manifest.json, frame files, figures and page, and
  the folders it refuses.

Run from the repo root:
    /home/khoadv/miniconda3/envs/p3former/bin/python tests/test_build_center_boundary_site.py
or with pytest:
    /home/khoadv/miniconda3/envs/p3former/bin/python -m pytest -q tests/test_build_center_boundary_site.py
"""
import json
import os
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
import build_center_boundary_site as SITE  # noqa: E402
import center_boundary as CB  # noqa: E402
import center_boundary_fixtures as fx  # noqa: E402

_DECODE_JS = os.path.join(_REPO_ROOT, 'tools', 'center_boundary', 'site', 'decode.js')

# A frame of 3 points and 5 views, written out by hand from the layout in the module docstring. Each point has
# ceil(5 / 4) = 2 bytes of outcomes; the second holds view 4 in its bits 0-1, and its bits 2-7 are 0.
_GOLDEN = (b'CBF1' b'\x03\x00\x00\x00' b'\x05\x00\x00\x00' b'\x00\x00\x00\x00'  # magic, n = 3, V = 5, reserved
           b'\x00\x80\xff\x7f\x2c\x01'                                         # x: -32768, 32767, 300
           b'\x01\x00\xfe\xff\xd4\xfe'                                         # y: 1, -2, -300
           b'\xff\xff\x00\x00\x94\x11'                                         # z: -1, 0, 4500
           b'\x00\x02\x04'                                                     # ignored, ID boundary, OOD boundary
           b'\x00\x00' b'\x39\x03' b'\xff\x01')                                # views 0-3 | view 4, per point
_GOLDEN_XYZ = np.array([[-32768, 1, -1], [32767, -2, 0], [300, -300, 4500]], np.int16)
_GOLDEN_CLS = np.array([0, 2, 4], np.uint8)
_GOLDEN_OUT2 = np.array([[0, 1, 3], [0, 2, 3], [0, 3, 3], [0, 0, 3], [0, 3, 1]], np.uint8)  # [V, n]


# Keydown events and what the page's hotkey() makes of them: (the event's fields, the command or None). ``altGraph`` is
# getModifierState('AltGraph'), ``noState`` an event without getModifierState.
_KEY_EVENTS = [
    (dict(key='n', code='KeyN'), 'next-colouring'), (dict(key='N', code='KeyN', shiftKey=True), 'next-colouring'),
    (dict(key='p', code='KeyP'), 'previous-colouring'), (dict(key='P', code='KeyP', shiftKey=True), 'previous-colouring'),
    (dict(key=']', code='BracketRight'), 'next-frame'), (dict(key='[', code='BracketLeft'), 'previous-frame'),
    (dict(key='Escape', code='Escape'), 'close'),
    # where [ and ] need AltGr (Windows reports Ctrl+Alt; German layout: AltGr+9 and AltGr+8) or Option (macOS: Option+6, Option+5)
    (dict(key=']', code='Digit9', ctrlKey=True, altKey=True, altGraph=True), 'next-frame'),
    (dict(key='[', code='Digit8', ctrlKey=True, altKey=True, altGraph=True), 'previous-frame'),
    (dict(key=']', code='Digit6', altKey=True), 'next-frame'), (dict(key='[', code='Digit5', altKey=True), 'previous-frame'),
    # the key at the place of ] and [ of a US keyboard, whatever it types (German layout: + and ü)
    (dict(key='+', code='BracketRight'), 'next-frame'), (dict(key='ü', code='BracketLeft'), 'previous-frame'),
    # Ctrl and Cmd (Cmd+[ and Cmd+] are Back and Forward on a Mac) belong to the browser, and so does Ctrl+Alt that is no AltGr
    (dict(key='n', code='KeyN', ctrlKey=True), None), (dict(key=']', code='BracketRight', metaKey=True), None),
    (dict(key='[', code='BracketLeft', metaKey=True), None), (dict(key='[', code='BracketLeft', ctrlKey=True), None),
    (dict(key='[', code='Digit8', ctrlKey=True, altKey=True), None),
    (dict(key='[', code='Digit8', ctrlKey=True, altKey=True, noState=True), None),
    (dict(key='Escape', code='Escape', ctrlKey=True), None),
    (dict(key='x', code='KeyX'), None), (dict(key='Tab', code='Tab'), None), (dict(key='ArrowRight', code='ArrowRight'), None),
]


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
    assert np.abs(back['xyz_cm'] / 100.0 - sc['xyz'][idx]).max() <= 0.005 + 1e-6    # rounded, not truncated
    assert np.all(np.diff(back['xyz_cm'][:, 2]) >= 0)                       # z order
    ood, ign, bnd = sc['label'][idx] == 24, sc['label'][idx] == 25, sc['region'][idx] == 1
    expect_cls = np.where(ign, 0, np.where(ood, 3, 1) + bnd)
    assert np.array_equal(back['cls'], expect_cls)
    expect_out = np.where(sc['outcome'][:, idx] == 0, 0, sc['outcome'][:, idx] - 1)
    assert np.array_equal(back['out2'], expect_out)

    # z on a 5 m grid: many points share a z, and they keep the sidecar's order (a stable sort)
    sc = _fake_sidecar()
    sc['xyz'][:, 2] = np.round(sc['xyz'][:, 2] / 5) * 5
    xyz_cm, cls, out2 = SITE.prepare_frame(sc)
    idx = _kept(sc)
    assert len(np.unique(sc['xyz'][idx, 2])) < len(idx) // 50
    assert np.array_equal(xyz_cm, np.rint(sc['xyz'][idx].astype(np.float64) * 100).astype(np.int16))
    assert np.array_equal(out2, np.where(sc['outcome'][:, idx] == 0, 0, sc['outcome'][:, idx] - 1))

    # a kept point beyond what int16 centimetres hold raises, never wraps
    sc = _fake_sidecar(window=(400.0, 0.0, 8.0))
    sc['xyz'][0] = (400.0, 0.0, 0.0)
    with pytest.raises(ValueError, match='int16'):
        SITE.prepare_frame(sc)

    # the golden frame, byte for byte
    assert SITE.encode_frame(_GOLDEN_XYZ, _GOLDEN_CLS, _GOLDEN_OUT2) == _GOLDEN
    back = SITE.decode_frame(_GOLDEN)
    assert np.array_equal(back['xyz_cm'], _GOLDEN_XYZ) and np.array_equal(back['cls'], _GOLDEN_CLS)
    assert np.array_equal(back['out2'], _GOLDEN_OUT2)
    print('test_encode_decode_roundtrip passed')


def test_points_beyond_45m_dropped_but_window_kept():
    sc = _fake_sidecar(window=(44.0, 0.0, 8.0))
    xyz_cm, _, _ = SITE.prepare_frame(sc)
    x, y = xyz_cm[:, 0] / 100.0, xyz_cm[:, 1] / 100.0
    outside = (np.abs(x) > 45.01) | (np.abs(y) > 45.01)
    assert outside.any() and np.all((np.abs(x[outside] - 44) <= 8.01) & (np.abs(y[outside]) <= 8.01))
    assert len(xyz_cm) == len(_kept(sc))
    print('test_points_beyond_45m_dropped_but_window_kept passed')


def _node_decode(node, buf):
    """``buf`` decoded by decode.js under node: x, y, z, cls, every outcome, and the out-of-range calls.

    ``bad`` holds the name of what each of ``outcome(nViews, 0)``, ``outcome(0, n)`` and ``outcome(-1, 0)``
    threw, or null if it returned. A failure of node fails the test with node's own message.
    """
    script = ("const d=require(process.argv[1]);const b=require('fs').readFileSync(process.argv[2]);"
              "const f=d.decodeFrame(b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength));const out=[];"
              "for(let v=0;v<f.nViews;v++){const r=[];for(let i=0;i<f.n;i++)r.push(f.outcome(v,i));out.push(r);}"
              "const bad=[[f.nViews,0],[0,f.n],[-1,0]].map(([v,i])=>{try{f.outcome(v,i);return null;}"
              "catch(e){return e.name;}});"
              "console.log(JSON.stringify({x:Array.from(f.x),y:Array.from(f.y),z:Array.from(f.z),"
              "cls:Array.from(f.cls),out:out,bad:bad}));")
    with tempfile.NamedTemporaryFile(suffix='.bin') as fh:
        fh.write(buf)
        fh.flush()
        proc = subprocess.run([node, '-e', script, _DECODE_JS, fh.name], capture_output=True, text=True,
                              check=False)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_js_decoder_matches_python():
    node = shutil.which('node')
    if node is None:
        pytest.skip('node not installed')
    for views in (1, 4, 5, 33, 34):
        sc = _fake_sidecar(n=300, views=views, seed=views)
        buf = SITE.encode_frame(*SITE.prepare_frame(sc))
        want = SITE.decode_frame(buf)
        got = _node_decode(node, buf)
        assert np.array_equal(np.stack([got['x'], got['y'], got['z']], 1), want['xyz_cm'])
        assert got['cls'] == want['cls'].tolist() and np.array_equal(np.array(got['out']), want['out2'])
        assert len(got['out']) == views and got['bad'] == ['RangeError'] * 3
    got = _node_decode(node, _GOLDEN)
    assert np.array_equal(np.stack([got['x'], got['y'], got['z']], 1), _GOLDEN_XYZ)
    assert got['cls'] == _GOLDEN_CLS.tolist() and got['out'] == _GOLDEN_OUT2.tolist()
    assert got['bad'] == ['RangeError'] * 3
    print('test_js_decoder_matches_python passed')


def _built():
    """The dataset and its site folder; the site was built in a copy of the plotted dataset, not in place."""
    ds = fx.built_dataset()
    return ds, ds['site']


def test_manifest_and_files():
    ds, site = _built()
    m = json.load(open(os.path.join(site, 'manifest.json')))
    meta = json.load(open(os.path.join(ds['cb_dir'], 'meta.json')))
    assert {'checks', 'colours', 'class_codes', 'headline', 'sets', 'views', 'frames',
            'tables', 'profile', 'plots'} <= set(m)
    assert m['colours'] == CB.COLOURS and len(m['views']) == 2 + 1 + len(meta['splits'])
    assert [v['key'] for v in m['views'][:3]] == ['gt', 'region', 'flat-msp']
    assert [f['rank'] for f in m['frames']] == [s['rank'] for s in meta['samples']]
    for f in m['frames']:
        back = SITE.decode_frame(open(os.path.join(site, f['file']), 'rb').read())
        assert len(back['cls']) == f['n_points']
    paths = [v['plot'][k] for v in m['views'][2:] for k in v['plot']]
    paths += [p for kind in m['plots'].values() for p in kind.values()]
    assert all(os.path.isfile(os.path.join(site, p)) for p in paths)
    html = open(os.path.join(site, 'index.html')).read()
    assert '<script src="decode.js"></script>' in html and 'manifest.json' in html
    assert not re.search(r'<script[^>]+src="https?:', html)                 # no external scripts
    assert os.path.isfile(os.path.join(site, 'decode.js'))

    # prediction view j is row j of every sidecar's outcome, and of every frame file's outcomes
    assert m['prediction_views'] == CB.prediction_views([s['name'] for s in meta['splits']])
    assert [v['key'] for v in m['views'][2:]] == m['prediction_views']
    for f, sample in zip(m['frames'], meta['samples']):
        with np.load(os.path.join(ds['cb_dir'], sample['sidecar'])) as sidecar:
            outcome = sidecar['outcome']
        for row, key in zip(outcome, m['prediction_views']):
            counts = {name: int(np.count_nonzero(row == code))
                      for name, code in (('tp', CB.TP), ('fp', CB.FP), ('tn', CB.TN), ('fn', CB.FN))}
            assert f['counts'][key] == counts
        assert len(SITE.decode_frame(open(os.path.join(site, f['file']), 'rb').read())['out2']) == len(outcome)
    assert m['checks']['n_fail'] == meta['checks']['n_fail']
    assert sum(line.startswith('- FAIL ') for line in m['checks']['lines']) == m['checks']['n_fail']
    assert sorted(os.listdir(site)) == ['decode.js', 'frames', 'index.html', 'manifest.json', 'plots']
    assert not [name for root, _, names in os.walk(site) for name in names if name.endswith('.pdf')]

    # the page's own script parses, and its drawing functions, run under node, give every point of the first frame
    # the colour of its class, or of its outcome in the row of its view; and on a frame whose close-up window
    # crosses 45 m, the window's points beyond it are in the close-ups only, not in the whole-frame view
    node = shutil.which('node')
    if node is not None:
        window = (44.0, 3.0, 8.0)
        edge = SITE.encode_frame(*SITE.prepare_frame(_fake_sidecar(n=3000, window=window, seed=5)))
        with tempfile.TemporaryDirectory(prefix='center_boundary_page_') as tmp:
            page_js, edge_bin = os.path.join(tmp, 'page.js'), os.path.join(tmp, 'edge.bin')
            with open(page_js, 'w') as fh:
                fh.write(re.findall(r'<script>(.*?)</script>', html, re.S)[-1])
            with open(edge_bin, 'wb') as fh:
                fh.write(edge)
            proc = subprocess.run([node, '--check', page_js], capture_output=True, text=True, check=False)
            assert proc.returncode == 0, proc.stderr
            script = ("const P=require(process.argv[1]),D=require(process.argv[2]),fs=require('fs');"
                      "const read=p=>{const b=fs.readFileSync(p);"
                      "return D.decodeFrame(b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength));};"
                      "const m=JSON.parse(fs.readFileSync(process.argv[3]+'/manifest.json','utf8'));"
                      "const f=read(process.argv[3]+'/'+m.frames[0].file);"
                      "const t=P.colourTables(m),out={},name=c=>Array.from(c,k=>P.PALETTE_KEYS[k]);"
                      "out.gt=name(P.colourCodes(f,t,'gt',-1));out.region=name(P.colourCodes(f,t,'region',-1));"
                      "for(const key of m.prediction_views)"
                      "out[key]=name(P.colourCodes(f,t,'pred',P.outcomeRow(m,key)));"
                      "const g=P.frameGeometry(read(process.argv[4]),JSON.parse(process.argv[5]),m.half_extent);"
                      "out.whole=Array.from(g.whole.order);out.top=Array.from(g.top.order);"
                      "out.hotkeys=JSON.parse(process.argv[6]).map(e=>{const ev=Object.assign({},e);"
                      "if(!e.noState)ev.getModifierState=k=>k==='AltGraph'&&!!e.altGraph;return P.hotkey(ev);});"
                      "console.log(JSON.stringify(out));")
            proc = subprocess.run([node, '-e', script, page_js, _DECODE_JS, site, edge_bin,
                                   json.dumps(dict(zip(('cx', 'cy', 'h'), window))),
                                   json.dumps([event for event, _ in _KEY_EVENTS])],
                                  capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr
        got = json.loads(proc.stdout)
        assert got['hotkeys'] == [command for _, command in _KEY_EVENTS]          # what the page makes of each keydown
        back = SITE.decode_frame(open(os.path.join(site, m['frames'][0]['file']), 'rb').read())
        cls = back['cls']
        by_class = {name: np.flatnonzero(cls == code) for name, code in SITE.SITE_CLASS.items()}
        for mode, names in (('gt', ('ignored', 'id', 'id', 'ood', 'ood')),
                            ('region', ('ignored', 'id', 'id_boundary', 'ood', 'ood_boundary'))):
            for (name, idx), colour in zip(by_class.items(), names):
                assert {got[mode][i] for i in idx} <= {colour}, (mode, name)
        outcome_colour = {SITE.SITE_OUTCOME['tn']: 'id', SITE.SITE_OUTCOME['tp']: 'ood',
                          SITE.SITE_OUTCOME['fp']: 'fp', SITE.SITE_OUTCOME['fn']: 'fn'}
        for row, key in zip(back['out2'], m['prediction_views']):
            want = ['ignored' if c == SITE.SITE_CLASS['ignored'] else outcome_colour[o] for c, o in zip(cls, row)]
            assert got[key] == want, key
        x, y = SITE.decode_frame(edge)['xyz_cm'][:, :2].T.astype(np.int64)
        half = round(m['half_extent'] * 100)
        whole = np.flatnonzero((np.abs(x) <= half) & (np.abs(y) <= half))
        top = np.flatnonzero((np.abs(x - window[0] * 100) <= window[2] * 100)
                             & (np.abs(y - window[1] * 100) <= window[2] * 100))
        assert got['whole'] == whole.tolist() and got['top'] == top.tolist()
        assert len(np.setdiff1d(top, whole)) > 0                                 # beyond 45 m, in the close-ups only
    else:
        print('node not installed: the checks of the page script in test_manifest_and_files were not run')
    print('test_manifest_and_files passed')


def _damaged_copy(ds, tmp, name):
    """A copy of the built dataset's folder in ``tmp`` without its ``site/`` (the path of the copy)."""
    cb_dir = os.path.join(tmp, name)
    shutil.copytree(ds['cb_dir'], cb_dir, ignore=shutil.ignore_patterns('site'))
    return cb_dir


def _damage_last_sidecar(cb_dir, change):
    """Rewrite the last sample's sidecar with the arrays that ``change(arrays)`` returns in place of its own."""
    with open(os.path.join(cb_dir, 'meta.json')) as fh:
        path = os.path.join(cb_dir, json.load(fh)['samples'][-1]['sidecar'])
    with np.load(path) as sidecar:
        arrays = {key: sidecar[key] for key in sidecar.files}
    np.savez_compressed(path, **dict(arrays, **change(arrays)))


def _refused(cb_dir, error, match):
    """``build_site`` on a damaged copy raises ``error`` with ``match`` in its message, and writes nothing."""
    with pytest.raises(error, match=match):
        SITE.build_site(cb_dir)
    assert not os.path.exists(os.path.join(cb_dir, 'site'))


def _check_mixed_runs(ds):
    """A folder that mixes two runs is refused before anything is written: each file that the sidecars or checks.md
    must agree with meta.json on is damaged in a copy of its own."""
    with tempfile.TemporaryDirectory(prefix='center_boundary_site_') as tmp:
        # the identity of the sidecar: its rank, then its sample id
        for name, change in (('rank', lambda a: dict(rank=np.array(int(a['rank']) + 1))),
                             ('sample', lambda a: dict(sample_id=np.array('elsewhere/' + str(a['sample_id']))))):
            cb_dir = _damaged_copy(ds, tmp, name)
            _damage_last_sidecar(cb_dir, change)
            _refused(cb_dir, ValueError, 'is that of rank')
        # the thresholds that the sidecar was cut at, and its close-up window
        cb_dir = _damaged_copy(ds, tmp, 'tau')
        _damage_last_sidecar(cb_dir, lambda a: dict(tau95=a['tau95'] + 1.0))
        _refused(cb_dir, ValueError, 'other tau95 thresholds')
        cb_dir = _damaged_copy(ds, tmp, 'window')
        _damage_last_sidecar(cb_dir, lambda a: dict(window=a['window'] + np.array([1.0, 0.0, 0.0])))
        _refused(cb_dir, ValueError, 'has the window')
        # checks.md against meta.json's count of FAIL: one FAIL line less, then a Status line that says ALL PASS
        with open(os.path.join(ds['cb_dir'], 'checks.md')) as fh:
            text = fh.read()
        assert text.count('\n- FAIL ') == 3 and 'Status: 3 FAIL ' in text            # the synthetic run fails three checks
        for name, damaged in (('checks_line', text.replace('\n- FAIL ', '\n- PASS ', 1)),
                              ('checks_status', re.sub(r'Status: 3 FAIL [^\n]*', 'Status: ALL PASS', text))):
            cb_dir = _damaged_copy(ds, tmp, name)
            with open(os.path.join(cb_dir, 'checks.md'), 'w') as fh:
                fh.write(damaged)
            _refused(cb_dir, ValueError, 'mixes two runs')


def test_site_refusals():
    ds, _ = _built()
    assert 'site' not in os.listdir(fx.plotted_dataset()['cb_dir'])        # the site was built in a copy, not in the plotted folder
    with pytest.raises(FileExistsError):
        SITE.build_site(ds['cb_dir'])

    # on copies: no plots/, then a sidecar whose prediction views come in another order; nothing is written
    with tempfile.TemporaryDirectory(prefix='center_boundary_site_') as tmp:
        cb_dir = os.path.join(tmp, 'center_boundary')
        shutil.copytree(ds['cb_dir'], cb_dir, ignore=shutil.ignore_patterns('site', 'plots'))
        with pytest.raises(FileNotFoundError, match='plot_center_boundary.py'):
            SITE.build_site(cb_dir)
        assert not os.path.exists(os.path.join(cb_dir, 'site'))
        shutil.copytree(os.path.join(ds['cb_dir'], 'plots'), os.path.join(cb_dir, 'plots'))
        with open(os.path.join(cb_dir, 'meta.json')) as fh:
            path = os.path.join(cb_dir, json.load(fh)['samples'][-1]['sidecar'])
        with np.load(path) as sidecar:
            arrays = {key: sidecar[key] for key in sidecar.files}
        arrays['prediction_views'] = arrays['prediction_views'][::-1]
        np.savez_compressed(path, **arrays)
        with pytest.raises(ValueError, match='prediction views'):
            SITE.build_site(cb_dir)
        assert not os.path.exists(os.path.join(cb_dir, 'site'))
    # --- a folder that mixes two runs: a sidecar or checks.md that disagrees with meta.json ---
    _check_mixed_runs(ds)
    print('test_site_refusals passed')


if __name__ == '__main__':
    test_encode_decode_roundtrip()
    test_points_beyond_45m_dropped_but_window_kept()
    try:
        test_js_decoder_matches_python()
    except pytest.skip.Exception:
        print('test_js_decoder_matches_python skipped')
    test_manifest_and_files()
    test_site_refusals()
    print('ALL TESTS PASSED')
