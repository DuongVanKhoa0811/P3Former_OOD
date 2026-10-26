"""The private website (Part D): the site folder, its manifest and its frames.

The page of the website, ``site/index.html`` next to this module, shows the
results of the analysis and draws every sample frame itself, on canvases, from
one small file per frame: the base64 text of a compact binary (see "The frame
files"). This module builds the folder that the page reads:

* ``build_site(cb_dir)`` writes ``<cb_dir>/site/`` from the outputs of
  ``center_boundary.py`` (Part A) and ``plot_center_boundary.py`` (Part B);
* ``build_manifest(cb_dir)`` returns what goes into ``manifest.json``;
* ``prepare_frame``, ``encode_frame`` and ``decode_frame`` turn a sample's
  sidecar into the bytes of its frame and read the bytes back;
  ``read_frame_file`` reads a frame file of the site.

Run it from the repo root, after the analysis and the figures:

    python tools/center_boundary/build_center_boundary_site.py [CB_DIR]

CB_DIR defaults to ``work_dirs/p3former_2xb1_3x_dso_ood_dump/center_boundary``.

The site folder
---------------

``build_site`` writes, in this order, and ``manifest.json`` last, so that a
site whose build stopped half way has no manifest and the page says so:

* ``frames/<rank:02d>.txt``: one frame file per sample frame of ``meta.json``,
  in rank order: the base64 text of the frame's bytes (see "The frame files");
* ``plots/<set>/*.png``: the PNGs of Part B for Test, Cetran and Test +
  Cetran, one per score (``<NN>_<score>.png``) plus ``summary.png`` and
  ``profile.png``. The PDFs stay behind;
* ``index.html`` and ``decode.js``, copied from the ``site/`` folder next to
  this module, wherever the tool runs from;
* ``manifest.json``.

The page reads only these files, by relative path, so the folder is the whole
website: Claude publishes it as a private claude.ai artifact.

``build_site`` refuses a ``site/`` that holds anything (``FileExistsError``):
a build over the files of an earlier one would mix two runs. A folder without
``plots/`` raises ``FileNotFoundError`` (run ``plot_center_boundary.py``
first), and so does a missing figure or sidecar. Like the other tools, it
refuses to write anywhere under the data (``ensure_outside_data``). Every
input is read and checked before the first file is written: the tables (with
``load_tables`` of the plot tool), ``checks.md``, every figure, and every
sidecar, which must belong to its sample of ``meta.json`` and hold its
outcomes in the order of the manifest's ``prediction_views``.

The manifest
------------

``manifest.json`` holds everything the page shows except the frames and the
figures. NaN, which JSON cannot hold, is written as null. The keys:

* ``title`` and ``created`` (the time of the build);
* ``run``: ``limit`` (null, or the ``--limit`` of a smoke run),
  ``n_resamples`` and ``seed`` of the bootstrap;
* ``checks``: ``status`` (``ALL PASS`` or ``<n> FAIL (...)``, as
  ``checks.md`` has it), ``n_fail`` and ``lines``, the check lines of
  ``checks.md`` word for word (``- <STATUS> <name>: <detail>``);
* ``colours`` (``COLOURS`` of ``center_boundary.py``), ``class_codes``
  (``SITE_CLASS``) and ``outcome_codes`` (``SITE_OUTCOME``): what the page
  needs to colour a point from its class and its 2-bit outcome;
* ``half_extent``: ``HALF_EXTENT``, the half-size of the whole-frame view;
* ``headline``: the number of splits that ``supports``, ``contradicts`` or is
  ``mixed`` on the hypothesis, and the verdicts of ``flat-msp`` and
  ``flat-energy``;
* ``sets``: for each set, ``label``, ``frames``, ``points``, ``n_id``,
  ``n_ood``, ``boundary_share_id`` and ``boundary_share_ood``;
* ``prediction_views``: the keys of the prediction views, flat MSP and then
  the splits. Prediction view ``j`` is row ``j`` of every sidecar's
  ``outcome`` and view ``j`` of every frame file, so the page finds the row of
  a view by its position in this list;
* ``views``: the 3 + S views of a frame in the order of ``view_names`` (the
  PLY files of Part C): ``gt``, ``region``, then the prediction views. Each
  has ``index`` (its number), ``key`` and ``label``, such as
  ``003 s0.1.3.5.10.16 — car, bicycle, ...``. A prediction view also has
  ``kind`` (``u`` or ``g``), ``ids_A`` and ``names_A`` (null for flat MSP),
  ``tau95`` on Test and Cetran, ``metrics`` (for each set, ``all``,
  ``center`` and ``boundary``, each with ``auroc``, ``ap``, ``fpr95`` and
  ``j``), ``bootstrap`` (for each set, ``dauroc``, ``dauroc_lo``,
  ``dauroc_hi``, ``dj``, ``dj_lo``, ``dj_hi`` and ``set_verdict``),
  ``verdict`` and ``plot`` (for each set, its figure);
* ``frames``: for each sample, in rank order, ``rank``, ``set``,
  ``sequence``, ``frame_id``, ``pick``, ``file``, ``n_points`` (the points of
  its frame file), ``n_points_all`` (the points of the frame), ``window``
  (``cx``, ``cy``, ``h``) and ``counts``: for each prediction view, the
  ``tp``, ``fp``, ``tn`` and ``fn`` points of the whole frame, at tau95 of the
  frame's own set, as in ``views.tsv`` of Part C;
* ``tables``: for each set, one row per score in score order (flat MSP, flat
  Energy, then the splits), each with ``score``, ``index`` (its position, the
  ``NN`` of its figure), ``kind``, ``names_A``, ``metrics``, ``bootstrap``
  and ``plot`` of that set, as a view has them, and ``verdict``;
* ``bands`` (``BAND_NAMES``) and ``profile``: for each set and score, its
  AUROC in each band of the distance to another label;
* ``plots``: ``summary`` and ``profile``, the path of each figure per set.

AUROC, AP and FPR@95 are in percent, J in nats, ``dauroc`` in percentage
points. Paths are relative to the site folder.

The frame files
---------------

A frame file is text, not a binary: the standard base64 (the alphabet of RFC
4648, ``=`` padding, no line break, ASCII only) of the bytes that
``encode_frame`` returns and ``decode_frame`` reads, laid out below. The
artifact host that publishes the site serves only some types of file (pages,
styles, scripts, data such as ``.json`` and ``.txt``, images, fonts, media and
PDF) and refuses a binary file (``application/octet-stream``). Base64 is a
wrapper around the bytes: it changes neither the layout nor the two decoders,
and it costs a third more bytes. The page fetches the text, turns it back into
bytes with ``bytesFromBase64`` of ``site/decode.js`` and decodes them with
``decodeFrame``; ``read_frame_file`` does the same in Python.

``prepare_frame`` keeps the points of the whole-frame view, |x| <= 45 m and
|y| <= 45 m (``HALF_EXTENT``), and every point of the sidecar's close-up window
``(cx, cy, h)``, |x - cx| <= h and |y - cy| <= h, even beyond 45 m: a window
that reaches past the edge of the whole-frame view would be drawn half empty
otherwise. The points are sorted by their float32 z, ascending; the sort is
stable, so points of equal z keep the sidecar's order. The top views draw the
points in this order, so the higher points come last. It returns

* ``xyz_cm``, int16 [n, 3]: x, y and z in centimetres, rounded;
* ``cls``, uint8 [n]: the class of each point, one of ``SITE_CLASS``;
* ``out2``, uint8 [V, n]: for each of the V prediction views, what the view
  says about each point, one of ``SITE_OUTCOME``: TN 0, TP 1, FP 2, FN 3. An
  ignored point has 0 in every view; its class says that it is ignored.

A coordinate that int16 centimetres cannot hold (beyond about 327 m) raises
``ValueError``, never a wrapped value. So does a sidecar whose arrays do not
fit together, or hold a code that the format does not know.

The bytes are little-endian and have this layout:

    offset 0          b'CBF1'
    offset 4          uint32 n, the number of points
    offset 8          uint32 V, the number of prediction views
    offset 12         uint32 0, reserved
    offset 16         int16 x[n], then int16 y[n], then int16 z[n]
    offset 16 + 6n    uint8 cls[n]
    offset 16 + 7n    uint8 bits[n * ceil(V / 4)]

The bits are point-major, two bits for each view: view v of point i is in byte
i * ceil(V / 4) + v // 4, at bits 2 * (v % 4) and 2 * (v % 4) + 1 (the lower
bit is the lower bit of the code). The unused bits of a point's last byte are
0. ``decode_frame`` raises ``ValueError`` for a buffer with another magic, a
reserved word other than 0, or a length that the header does not give.

``decode_frame`` mirrors the page's decoder, ``site/decode.js``: the two must
read every bit alike, or the page would show the errors of another view and
nothing would look broken. The test of this module runs ``decode.js`` under
node on frames that ``encode_frame`` wrote, as bytes and as the base64 text of
a frame file.
"""
import argparse
import base64
import datetime
import json
import os
import os.path as osp
import re
import shutil
import struct
import sys
import zipfile
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np

_HERE = osp.dirname(osp.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, osp.dirname(_HERE))
sys.path.insert(0, osp.dirname(osp.dirname(_HERE)))

import center_boundary as CB  # noqa: E402
import center_boundary_stats as S  # noqa: E402
import export_center_boundary as EX  # noqa: E402
import plot_center_boundary as PB  # noqa: E402

# The whole-frame view shows the square of half-size HALF_EXTENT metres around
# the sensor, and the frame file keeps no point beyond it, except the points
# of the close-up window.
HALF_EXTENT = 45.0
SITE_CLASS = {'ignored': 0, 'id_center': 1, 'id_boundary': 2,
              'ood_center': 3, 'ood_boundary': 4}
# What a prediction view says about a point, as 2 bits.
SITE_OUTCOME = {'tn': 0, 'tp': 1, 'fp': 2, 'fn': 3}

MAGIC = b'CBF1'
HEADER = struct.Struct('<4sIII')  # magic, n, V, reserved (0)
HEADER_BYTES = HEADER.size  # 16: the arrays that follow start at an even byte


def _outcome_table() -> np.ndarray:
    """The 2-bit code (``SITE_OUTCOME``) of each outcome code of a sidecar.

    An ignored point reads 0, like a TN: the point's class says that it is
    ignored.
    """
    codes = {CB.IGNORED: 0, CB.TN: SITE_OUTCOME['tn'],
             CB.TP: SITE_OUTCOME['tp'], CB.FP: SITE_OUTCOME['fp'],
             CB.FN: SITE_OUTCOME['fn']}
    table = np.zeros(max(codes) + 1, dtype=np.uint8)
    for outcome, code in codes.items():
        table[outcome] = code
    return table


def _class_table() -> np.ndarray:
    """The ``SITE_CLASS`` of a point that is not ignored: [is OOD, region]."""
    table = np.empty((2, 2), dtype=np.uint8)
    table[0, S.CENTER] = SITE_CLASS['id_center']
    table[0, S.BOUNDARY] = SITE_CLASS['id_boundary']
    table[1, S.CENTER] = SITE_CLASS['ood_center']
    table[1, S.BOUNDARY] = SITE_CLASS['ood_boundary']
    return table


_OUT2_OF_OUTCOME = _outcome_table()
_CLASS_OF = _class_table()
_LAST_CLASS = max(SITE_CLASS.values())
_LAST_OUT2 = max(SITE_OUTCOME.values())


def _bytes_per_point(n_views: int) -> int:
    """ceil(V / 4): the bytes that hold the 2 bits of V views."""
    return (n_views + 3) // 4


# ------------------------------------------------------------ prepare_frame
def _check_codes(name: str, values: np.ndarray, last: int) -> None:
    """Raise ``ValueError`` unless ``values`` are integers 0 to ``last``."""
    if values.dtype.kind not in 'iu':
        raise ValueError(f'{name} must hold integer codes, got {values.dtype}')
    if np.any(values < 0) or np.any(values > last):
        raise ValueError(
            f'{name} must hold the codes 0 to {last}, got '
            f'{int(values.min())} to {int(values.max())}')


def _read_sidecar(sidecar: Mapping) -> Tuple[np.ndarray, ...]:
    """The arrays that ``prepare_frame`` uses, each read once and checked.

    An npz decompresses an array at every access, hence one read of each key.
    Returns ``xyz`` (float32 [N, 3]), ``label``, ``region`` (both [N]),
    ``outcome`` ([V, N]) and ``window`` (float64 [3]).
    """
    xyz = np.asarray(sidecar['xyz'], dtype=np.float32)
    label = np.asarray(sidecar['label'])
    region = np.asarray(sidecar['region'])
    outcome = np.asarray(sidecar['outcome'])
    window = np.asarray(sidecar['window'], dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f'xyz must have the shape [N, 3], got {xyz.shape}')
    n = len(xyz)
    if not np.all(np.isfinite(xyz)):
        raise ValueError('xyz holds a coordinate that is not finite')
    if (label.shape != (n,) or region.shape != (n,) or outcome.ndim != 2
            or outcome.shape[1] != n):
        raise ValueError(
            f'label, region and outcome must have one entry per point ({n}), '
            f'as [N], [N] and [V, N]; got {label.shape}, {region.shape} and '
            f'{outcome.shape}')
    _check_codes('label', label, CB.IGNORED_LABEL)
    _check_codes('region', region, S.BOUNDARY)
    _check_codes('outcome', outcome, len(_OUT2_OF_OUTCOME) - 1)
    # an ignored point is read as a TN, so a valid point must not be
    if np.any((outcome == CB.IGNORED) != (label == CB.IGNORED_LABEL)):
        raise ValueError(
            'outcome and label disagree on which points are ignored, so the '
            'sidecar is not consistent')
    if (window.shape != (3,) or not np.all(np.isfinite(window))
            or window[2] <= 0):
        raise ValueError(
            f'window must be finite (cx, cy, h) with h > 0, got {window}')
    return xyz, label, region, outcome, window


def _centimetres(xyz: np.ndarray) -> np.ndarray:
    """Coordinates in metres as rounded int16 centimetres, [n, 3].

    Raises ``ValueError`` for a coordinate that int16 cannot hold: it must
    never wrap.
    """
    centimetres = np.rint(xyz.astype(np.float64) * 100.0)
    limits = np.iinfo(np.int16)
    if np.any(centimetres < limits.min) or np.any(centimetres > limits.max):
        raise ValueError(
            'a kept point has a coordinate of '
            f'{np.abs(centimetres).max() / 100.0:.2f} m, but int16 '
            f'centimetres hold at most {limits.max / 100.0:.2f} m')
    return centimetres.astype(np.int16)


def prepare_frame(sidecar: Mapping
                  ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The points of a sample's sidecar as the page draws them.

    ``sidecar`` is the npz of ``write_sidecars``, or any mapping with its keys
    ``xyz`` (float32 [N, 3]), ``label`` (0-23 ID, 24 OOD, 25 ignored),
    ``region`` (0 center, 1 boundary), ``outcome`` (uint8 [V, N]: 0 ignored, 1
    TN, 2 TP, 3 FP, 4 FN, as in ``center_boundary.py``) and ``window``
    (``(cx, cy, h)`` in metres). Returns ``(xyz_cm, cls, out2)``, see the
    module docstring. Nothing in ``sidecar`` is changed.
    """
    xyz, label, region, outcome, window = _read_sidecar(sidecar)
    cx, cy, h = (float(value) for value in window)
    x, y = xyz[:, 0].astype(np.float64), xyz[:, 1].astype(np.float64)
    in_frame = (np.abs(x) <= HALF_EXTENT) & (np.abs(y) <= HALF_EXTENT)
    in_window = (np.abs(x - cx) <= h) & (np.abs(y - cy) <= h)
    kept = np.flatnonzero(in_frame | in_window)
    kept = kept[np.argsort(xyz[kept, 2], kind='stable')]

    label, region = label[kept], region[kept]
    cls = _CLASS_OF[(label == CB.OOD_LABEL).astype(np.intp), region]
    cls[label == CB.IGNORED_LABEL] = SITE_CLASS['ignored']
    return _centimetres(xyz[kept]), cls, _OUT2_OF_OUTCOME[outcome[:, kept]]


# ----------------------------- encode_frame, decode_frame, read_frame_file
def _check_frame(xyz_cm: np.ndarray, cls: np.ndarray,
                 out2: np.ndarray) -> None:
    """Raise ``ValueError`` unless the three arrays make one frame."""
    if xyz_cm.dtype != np.int16 or xyz_cm.ndim != 2 or xyz_cm.shape[1] != 3:
        raise ValueError(
            'xyz_cm must be an int16 array of shape [n, 3], got '
            f'{xyz_cm.dtype} {xyz_cm.shape}')
    n = len(xyz_cm)
    if cls.dtype != np.uint8 or cls.shape != (n,):
        raise ValueError(
            f'cls must be a uint8 array of shape [{n}], one class for each '
            f'point, got {cls.dtype} {cls.shape}')
    if out2.dtype != np.uint8 or out2.ndim != 2 or out2.shape[1] != n:
        raise ValueError(
            f'out2 must be a uint8 array of shape [V, {n}], got '
            f'{out2.dtype} {out2.shape}')
    # a code beyond its range would spill into the next view's bits
    if np.any(cls > _LAST_CLASS):
        raise ValueError(f'cls holds a class above {_LAST_CLASS}')
    if np.any(out2 > _LAST_OUT2):
        raise ValueError(f'out2 holds a code above {_LAST_OUT2}')


def encode_frame(xyz_cm: np.ndarray, cls: np.ndarray,
                 out2: np.ndarray) -> bytes:
    """Pack the result of ``prepare_frame`` into the bytes of a frame file."""
    _check_frame(xyz_cm, cls, out2)
    n, n_views = len(cls), len(out2)
    per_point = _bytes_per_point(n_views)
    # [n, per_point, 4]: the four views of each byte, zero-padded after V
    views = np.zeros((n, 4 * per_point), dtype=np.uint8)
    views[:, :n_views] = out2.T
    views = views.reshape(n, per_point, 4)
    bits = (views[..., 0] | (views[..., 1] << 2) | (views[..., 2] << 4)
            | (views[..., 3] << 6))
    return b''.join((
        HEADER.pack(MAGIC, n, n_views, 0),
        np.ascontiguousarray(xyz_cm.T, dtype='<i2').tobytes(),
        cls.tobytes(),
        np.ascontiguousarray(bits, dtype=np.uint8).tobytes()))


def decode_frame(buf: bytes) -> Dict[str, np.ndarray]:
    """The arrays of a frame file: ``xyz_cm``, ``cls`` and ``out2``.

    The inverse of ``encode_frame``, with the dtypes and shapes that
    ``prepare_frame`` returns. It is the Python mirror of ``site/decode.js``.
    """
    if len(buf) < HEADER_BYTES:
        raise ValueError(
            f'a frame file has at least {HEADER_BYTES} bytes, got {len(buf)}')
    magic, n, n_views, reserved = HEADER.unpack_from(buf, 0)
    if magic != MAGIC:
        raise ValueError(
            f'not a frame file: it starts with {magic!r}, not {MAGIC!r}')
    if reserved != 0:
        raise ValueError(f'the reserved word of the header is {reserved}, '
                         'not 0')
    per_point = _bytes_per_point(n_views)
    size = HEADER_BYTES + 7 * n + per_point * n
    if len(buf) != size:
        raise ValueError(
            f'{n} points and {n_views} views take {size} bytes, got '
            f'{len(buf)}')
    xyz = np.frombuffer(buf, dtype='<i2', count=3 * n, offset=HEADER_BYTES)
    cls = np.frombuffer(buf, dtype=np.uint8, count=n,
                        offset=HEADER_BYTES + 6 * n)
    bits = np.frombuffer(buf, dtype=np.uint8, count=per_point * n,
                         offset=HEADER_BYTES + 7 * n)
    # [n, per_point, 4]: the four views of each byte, lowest bits first
    views = (bits.reshape(n, per_point, 1)
             >> np.array([0, 2, 4, 6], dtype=np.uint8)) & 3
    out2 = views.reshape(n, 4 * per_point)[:, :n_views].T
    return dict(xyz_cm=np.ascontiguousarray(xyz.reshape(3, n).T,
                                            dtype=np.int16),
                cls=cls.copy(), out2=np.ascontiguousarray(out2))


# ASCII white space, which is ignored around the text of a frame file.
_TEXT_SPACE = b' \t\n\r\f'


def read_frame_file(path: str) -> Dict[str, np.ndarray]:
    """The arrays of a frame file of the site: ``xyz_cm``, ``cls``, ``out2``.

    The file holds the base64 text of a frame (see the module docstring); this
    does in Python what the page does with it: it decodes the text, then the
    bytes with ``decode_frame``. Like ``bytesFromBase64`` of ``site/decode.js``
    it ignores white space around the text and takes nothing else but the
    standard alphabet in whole groups of 4 characters, with at most two ``=``
    at the end (``b64decode`` alone takes a stray ``=`` after a whole group).
    A file that is not such text, or whose bytes are not a frame, raises
    ``ValueError`` naming it.
    """
    with open(path, 'rb') as fh:
        text = fh.read().strip(_TEXT_SPACE)
    try:
        buf = base64.b64decode(text, validate=True)
        if len(text) % 4:  # a stray "=" after a whole group gets through
            raise ValueError(f'{len(text)} characters are not whole groups '
                             'of 4')
    except ValueError as error:  # binascii.Error is one
        raise ValueError(
            f'the frame file {path} is not base64 text: {error}') from error
    try:
        return decode_frame(buf)
    except ValueError as error:
        raise ValueError(f'the frame file {path}: {error}') from error


# ----------------------------------------------------------------- the site
SITE_DIR = 'site'
PLOTS_DIR = 'plots'
FRAMES_DIR = 'frames'
MANIFEST = 'manifest.json'
# The files of the page, copied from the site/ folder next to this module.
PAGE_FILES = ('index.html', 'decode.js')
DEFAULT_CB_DIR = osp.join(CB.DUMP_ROOT, 'center_boundary')
TITLE = 'Center or Boundary'
# The views that the page colours from the class of a point, which come before
# the prediction views, and their labels.
CLASS_VIEWS = {'gt': 'ground truth', 'region': 'center / boundary'}
# What the manifest keeps of each score on each set: the metrics of three
# subsets, and the differences of the bootstrap with their intervals.
REGION_SUBSETS = ('all', 'center', 'boundary')
METRIC_KEYS = ('auroc', 'ap', 'fpr95', 'j')
BOOTSTRAP_KEYS = ('dauroc', 'dauroc_lo', 'dauroc_hi', 'dj', 'dj_lo', 'dj_hi')
SET_FIELDS = ('frames', 'points', 'n_id', 'n_ood', 'boundary_share_id',
              'boundary_share_ood')
VERDICTS = ('supports', 'contradicts', 'mixed')
# The arrays of a sidecar that the build reads; its scores are never read.
SIDECAR_KEYS = ('xyz', 'label', 'region', 'outcome', 'window', 'rank', 'set',
                'sample_id', 'prediction_views', 'tau95')
# A check line of checks.md: '- <STATUS> <name>: <detail>'.
_CHECK_LINE = re.compile(
    r'- (%s) ' % '|'.join(re.escape(s) for s in CB.CHECK_STATUSES))


def _number(value: float) -> Optional[float]:
    """A float for JSON, with NaN as None: JSON has no NaN."""
    value = float(value)
    return None if np.isnan(value) else value


def _figure(set_key: str, index: int, score: str) -> str:
    """The figure of a score, relative to the site folder (and to CB_DIR).

    ``index`` is the position of the score in score order, the ``NN`` of the
    file names of ``plot_center_boundary.py``: 00 for flat MSP, 01 for flat
    Energy and 2 + k for split k. It is not the number of the score's view.
    """
    return f'{PLOTS_DIR}/{set_key}/{index:02d}_{score}.png'


def _read_checks(text: str, n_fail: int) -> Dict:
    """``checks`` of the manifest, from the text of ``checks.md``.

    ``n_fail`` is the count of ``meta.json``. A text that is not laid out as
    ``write_checks`` writes it, or that counts another number of FAILs, raises
    ``ValueError``: the folder then mixes two runs, and a FAIL must never be
    lost on the way to the page.
    """
    lines = text.splitlines()
    if not lines or lines[0] != PB.CHECKS_TITLE:
        raise ValueError(f"checks.md does not start with '{PB.CHECKS_TITLE}'")
    status = [line[len('Status: '):] for line in lines
              if line.startswith('Status: ')]
    end = next((i for i, line in enumerate(lines)
                if i > 0 and line.startswith('## ')), len(lines))
    items = [line for line in lines[1:end] if line.startswith('- ')]
    unknown = [line for line in items if not _CHECK_LINE.match(line)]
    if len(status) != 1 or unknown:
        raise ValueError(
            f'checks.md should have one Status line and check lines that '
            f'start with one of {list(CB.CHECK_STATUSES)}; it has '
            f'{len(status)} Status lines and {len(unknown)} other lines')
    found = sum(line.startswith('- FAIL ') for line in items)
    agrees = (status[0] == 'ALL PASS' if n_fail == 0
              else status[0].startswith(f'{n_fail} FAIL '))
    if found != n_fail or not agrees:
        raise ValueError(
            f'checks.md has {found} FAIL lines and the status '
            f'{status[0]!r}, but meta.json counts {n_fail} FAIL: the folder '
            'mixes two runs')
    return dict(status=status[0], n_fail=n_fail, lines=items)


def _score_record(tables: Mapping, set_key: str, score: str) -> Dict:
    """``metrics`` and ``bootstrap`` of one score on one set."""
    metrics = {subset: {key: _number(tables['metrics'][set_key, score,
                                                       subset][key])
                        for key in METRIC_KEYS}
               for subset in REGION_SUBSETS}
    row = tables['bootstrap'][set_key, score]
    bootstrap = {key: _number(row[key]) for key in BOOTSTRAP_KEYS}
    bootstrap['set_verdict'] = row['set_verdict']
    return dict(metrics=metrics, bootstrap=bootstrap)


def _views(tables: Mapping) -> List[Dict]:
    """``views`` of the manifest: the 3 + S views of a frame, in order.

    The order and the numbers are those of ``CB.view_names``: ``gt``,
    ``region``, then the prediction views, which must be
    ``CB.prediction_views`` in order, or ``ValueError``.
    """
    names, kinds, meta = tables['names'], tables['kinds'], tables['meta']
    splits = {split['name']: split for split in tables['splits']}
    split_names = [split['name'] for split in tables['splits']]
    verdicts = {row['score']: row['verdict'] for row in tables['verdicts']}
    views = []
    for view_name in CB.view_names(split_names):
        number, key = view_name.split('_', 1)
        if key in CLASS_VIEWS:
            views.append(dict(index=int(number), key=key,
                              label=f'{number} {CLASS_VIEWS[key]}'))
            continue
        split = splits.get(key)  # None for flat MSP, which has no sides
        k = names.index(key)  # the position of the view's score
        side_a = (PB.DESCRIPTIONS[key] if split is None
                  else ', '.join(split['names']))
        view = dict(
            index=int(number), key=key, label=f'{number} {key} — {side_a}',
            kind=kinds[k],
            ids_A=None if split is None else [int(c) for c in split['ids']],
            names_A=None if split is None else list(split['names']),
            tau95={set_key: _number(meta['tau95'][set_key][key])
                   for set_key in CB.SETS},
            metrics={}, bootstrap={}, verdict=verdicts[key], plot={})
        for set_key in CB.SET_KEYS:
            record = _score_record(tables, set_key, key)
            view['metrics'][set_key] = record['metrics']
            view['bootstrap'][set_key] = record['bootstrap']
            view['plot'][set_key] = _figure(set_key, k, key)
        views.append(view)
    keys = [view['key'] for view in views]
    if keys != [*CLASS_VIEWS, *CB.prediction_views(split_names)]:
        raise ValueError(
            f'the views {keys} are not {list(CLASS_VIEWS)} and then the '
            'prediction views in order, which the page relies on')
    return views


def _tables(tables: Mapping) -> Dict[str, List[Dict]]:
    """``tables`` of the manifest: every score on every set, in score order."""
    splits = {split['name']: split for split in tables['splits']}
    verdicts = {row['score']: row['verdict'] for row in tables['verdicts']}
    out = {}
    for set_key in CB.SET_KEYS:
        rows = []
        for k, name in enumerate(tables['names']):
            split = splits.get(name)
            row = dict(score=name, index=k, kind=tables['kinds'][k],
                       names_A=None if split is None else list(split['names']))
            row.update(_score_record(tables, set_key, name))
            row.update(verdict=verdicts[name],
                       plot=_figure(set_key, k, name))
            rows.append(row)
        out[set_key] = rows
    return out


def _headline(verdict_rows: List[Mapping]) -> Dict:
    """The number of splits under each verdict, and the two references'."""
    splits = [row for row in verdict_rows if row['score'] not in PB.REFERENCES]
    headline = {verdict: sum(row['verdict'] == verdict for row in splits)
                for verdict in VERDICTS}
    headline.update({row['score']: row['verdict'] for row in verdict_rows
                     if row['score'] in PB.REFERENCES})
    return headline


def _read_sidecar_file(path: str) -> Dict[str, np.ndarray]:
    """The arrays ``SIDECAR_KEYS`` of a sidecar, each read once.

    A file that is not such a sidecar raises ``ValueError`` naming it.
    """
    try:
        with open(path, 'rb') as fh, np.load(fh) as sidecar:
            return {key: sidecar[key] for key in SIDECAR_KEYS}
    except (KeyError, ValueError, EOFError, zipfile.BadZipFile) as error:
        raise ValueError(
            f'the sidecar {path} cannot be read: {error}') from error


def _frame(cb_dir: str, sample: Mapping, predictions: List[str],
           tau95: Mapping[str, float]) -> Tuple[Dict, bytes]:
    """The manifest record and the frame file of one sample of ``meta.json``.

    The file's content is the base64 text of the frame's bytes (the bytes that
    ``encode_frame`` returns), as ASCII bytes. ``predictions`` are the
    manifest's prediction views and ``tau95`` the thresholds of ``meta.json``
    on the sample's set, by score. The sidecar must belong to the sample
    (rank, set and sample id), hold the outcomes of ``predictions`` in that
    order, and have the thresholds and the window of ``meta.json``; otherwise
    ``ValueError`` names it. So does any error of ``prepare_frame``.
    """
    path = osp.join(cb_dir, sample['sidecar'])
    if not osp.isfile(path):
        raise FileNotFoundError(f"the sidecar {path} of sample "
                                f"{sample['sample_id']} does not exist")
    sidecar = _read_sidecar_file(path)
    found = (int(sidecar['rank']), str(sidecar['set']),
             str(sidecar['sample_id']))
    if found != (sample['rank'], sample['set'], sample['sample_id']):
        raise ValueError(
            f'the sidecar {path} is that of rank {found[0]}, {found[1]} '
            f"{found[2]}, but meta.json lists rank {sample['rank']}, "
            f"{sample['set']} {sample['sample_id']} there: the folder mixes "
            'two runs')
    views = [str(view) for view in sidecar['prediction_views']]
    if views != predictions:
        raise ValueError(
            f'the sidecar {path} holds the outcomes of other prediction views '
            f'than the manifest ({len(views)} against {len(predictions)}, or '
            'in another order), so the page would colour a view with the '
            'errors of another: the folder mixes two runs')
    try:
        xyz_cm, cls, out2 = prepare_frame(sidecar)
    except ValueError as error:
        raise ValueError(f'the sidecar {path}: {error}') from error
    thresholds = np.array([tau95[view] for view in predictions],
                          dtype=np.float64)
    if not np.array_equal(sidecar['tau95'], thresholds):
        raise ValueError(
            f'the sidecar {path} was cut at other tau95 thresholds than '
            f"meta.json gives for {sample['set']}: the folder mixes two runs")
    window = dict(zip(('cx', 'cy', 'h'),
                      (float(value) for value in sidecar['window'])))
    if window != sample['window']:
        raise ValueError(
            f"the sidecar {path} has the window {window}, but meta.json has "
            f"{sample['window']}: the folder mixes two runs")
    counts = {view: dict(zip(EX.COUNT_CODES, EX.outcome_counts(row)))
              for view, row in zip(predictions, sidecar['outcome'])}
    rank = int(sample['rank'])
    record = dict(
        rank=rank, set=sample['set'], sequence=sample['sequence'],
        frame_id=sample['frame_id'], pick=sample['pick'],
        file=f'{FRAMES_DIR}/{rank:02d}.txt', n_points=int(len(cls)),
        n_points_all=int(len(sidecar['label'])), window=window,
        counts=counts)
    return record, base64.b64encode(encode_frame(xyz_cm, cls, out2))


def _figure_paths(manifest: Mapping) -> List[str]:
    """Every figure that the manifest names, once each, sorted."""
    paths = [row['plot'] for rows in manifest['tables'].values()
             for row in rows]
    paths += [path for view in manifest['views']
              for path in view.get('plot', {}).values()]
    paths += [path for kind in manifest['plots'].values()
              for path in kind.values()]
    return sorted(set(paths))


def _collect(cb_dir: str) -> Tuple[Dict, List[Tuple[str, bytes]]]:
    """The manifest and the frame files ``[(path, bytes)]`` of ``cb_dir``.

    The bytes of a frame file are its content: the ASCII base64 text of the
    frame. Everything is read and checked here, and nothing is written: the
    tables (``PB.load_tables``), ``checks.md``, every figure and every
    sidecar.
    """
    tables = PB.load_tables(cb_dir)
    meta = tables['meta']
    split_names = [split['name'] for split in tables['splits']]
    predictions = CB.prediction_views(split_names)
    names = tables['names']
    manifest = dict(
        title=TITLE,
        created=datetime.datetime.now().astimezone().isoformat(
            timespec='seconds'),
        run=dict(limit=meta['limit'], n_resamples=meta['n_resamples'],
                 seed=meta['seed']),
        checks=_read_checks(tables['checks'], meta['checks']['n_fail']),
        colours=dict(CB.COLOURS), class_codes=dict(SITE_CLASS),
        outcome_codes=dict(SITE_OUTCOME), half_extent=HALF_EXTENT,
        headline=_headline(tables['verdicts']),
        sets={key: dict(label=PB.SET_NAMES[key],
                        **{field: meta['sets'][key][field]
                           for field in SET_FIELDS})
              for key in CB.SET_KEYS},
        prediction_views=predictions, views=_views(tables), frames=[],
        tables=_tables(tables), bands=list(CB.BAND_NAMES),
        profile={key: {name: [_number(tables['metrics'][key, name,
                                                        band]['auroc'])
                              for band in CB.BAND_NAMES]
                       for name in names}
                 for key in CB.SET_KEYS},
        plots={kind: {key: f'{PLOTS_DIR}/{key}/{kind}.png'
                      for key in CB.SET_KEYS}
               for kind in ('summary', 'profile')})
    missing = [path for path in _figure_paths(manifest)
               if not osp.isfile(osp.join(cb_dir, *path.split('/')))]
    if missing:
        raise FileNotFoundError(
            f'{cb_dir} lacks {len(missing)} figures ({", ".join(missing[:3])}'
            f'{", ..." if len(missing) > 3 else ""}): run '
            'plot_center_boundary.py first')

    ranks = [sample['rank'] for sample in meta['samples']]
    if len(set(ranks)) != len(ranks):
        raise ValueError(f'meta.json gives one rank to two samples: {ranks}')
    files = []
    for sample in meta['samples']:
        record, data = _frame(cb_dir, sample, predictions,
                              meta['tau95'][sample['set']])
        manifest['frames'].append(record)
        files.append((record['file'], data))
    return manifest, files


def build_manifest(cb_dir: str) -> Dict:
    """The manifest of the site of ``cb_dir``; see the module docstring.

    It reads and checks every input of the site, the sidecars included, as
    ``build_site`` does, and writes nothing. The frames come from
    ``meta.json``'s ``samples``, in rank order, never from a glob of
    ``samples/``. A missing input raises ``FileNotFoundError`` and an input
    from another run ``ValueError``.
    """
    return _collect(cb_dir)[0]


def _ensure_free(site: str) -> None:
    """Raise ``FileExistsError`` unless ``site`` is missing or empty."""
    if osp.isdir(site):
        entries = os.listdir(site)
        if entries:
            raise FileExistsError(
                f'{site} is not empty ({len(entries)} entries): a build over '
                'the files of an earlier one would mix two runs; remove or '
                'rename it first')
    elif osp.lexists(site):
        raise FileExistsError(f'{site} exists and is not a folder')


def build_site(cb_dir: str) -> str:
    """Write ``<cb_dir>/site/``, the website, and return its path.

    ``cb_dir`` is the output folder of ``center_boundary.py`` after
    ``plot_center_boundary.py`` drew its figures. In this order:

    1. a ``cb_dir`` or a ``site/`` under the data raises ``ValueError``
       (``ensure_outside_data``, links followed), a missing ``cb_dir``
       ``FileNotFoundError``, and a ``site/`` that holds anything
       ``FileExistsError``;
    2. a ``cb_dir`` without ``plots/`` raises ``FileNotFoundError`` (run
       ``plot_center_boundary.py`` first);
    3. every input is read and checked (``build_manifest``), and a missing
       figure or sidecar raises ``FileNotFoundError``. Each sidecar's
       ``prediction_views`` must be the manifest's, in order;
    4. the frame files, the figures, ``index.html`` and ``decode.js`` are
       written, and ``manifest.json`` last.

    Nothing is written before step 4.
    """
    site = osp.join(cb_dir, SITE_DIR)
    CB.ensure_outside_data(cb_dir, CB.DATA_ROOT)
    CB.ensure_outside_data(site, CB.DATA_ROOT)
    if not osp.isdir(cb_dir):
        raise FileNotFoundError(f'the folder {cb_dir} does not exist')
    _ensure_free(site)
    if not osp.isdir(osp.join(cb_dir, PLOTS_DIR)):
        raise FileNotFoundError(
            f'{cb_dir} has no {PLOTS_DIR}/ folder: run '
            'plot_center_boundary.py first')
    sources = [osp.join(_HERE, SITE_DIR, name) for name in PAGE_FILES]
    missing = [path for path in sources if not osp.isfile(path)]
    if missing:
        raise FileNotFoundError(f'the page files {missing} do not exist')
    manifest, files = _collect(cb_dir)

    os.makedirs(osp.join(site, FRAMES_DIR), exist_ok=True)
    for path, data in files:
        with open(osp.join(site, *path.split('/')), 'xb') as fh:
            fh.write(data)
    for path in _figure_paths(manifest):
        target = osp.join(site, *path.split('/'))
        os.makedirs(osp.dirname(target), exist_ok=True)
        shutil.copyfile(osp.join(cb_dir, *path.split('/')), target)
    for source, name in zip(sources, PAGE_FILES):
        shutil.copyfile(source, osp.join(site, name))
    # last: a site without its manifest is one whose build did not finish
    with open(osp.join(site, MANIFEST), 'x') as fh:
        json.dump(manifest, fh, indent=1, allow_nan=False)
        fh.write('\n')
    return site


# ------------------------------------------------------------ command line
def _parse_args(argv: Optional[List[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build the private website of the center/boundary '
                    'analysis, CB_DIR/site/ (index.html, decode.js, '
                    'manifest.json, frames/ and plots/), from the outputs of '
                    'center_boundary.py and plot_center_boundary.py.')
    parser.add_argument('cb_dir', nargs='?', default=DEFAULT_CB_DIR,
                        help='the output folder of center_boundary.py '
                             '(default: %(default)s)')
    return parser.parse_args(argv)


def _folder_size(folder: str) -> Tuple[int, int]:
    """The number of files under ``folder`` and their bytes."""
    sizes = [osp.getsize(osp.join(root, name))
             for root, _, names in os.walk(folder) for name in names]
    return len(sizes), sum(sizes)


def main(argv: Optional[List[str]] = None) -> int:
    """The command line: ``build_site``, then a line on what it wrote.

    It prints the number and size of the frame files, of the figures and of
    the whole site, then the status line of ``checks.md``, and returns 0.
    """
    args = _parse_args(argv)
    site = build_site(args.cb_dir)
    with open(osp.join(site, MANIFEST)) as fh:
        manifest = json.load(fh)
    n_frames, frame_bytes = _folder_size(osp.join(site, FRAMES_DIR))
    n_figures, figure_bytes = _folder_size(osp.join(site, PLOTS_DIR))
    n_files, total = _folder_size(site)
    print(f'{site}: {n_files} files, {total / 1e6:.1f} MB; {n_frames} '
          f'frames, {frame_bytes / 1e6:.1f} MB; {n_figures} figures, '
          f'{figure_bytes / 1e6:.1f} MB', flush=True)
    print(f"checks: {manifest['checks']['status']}", flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
