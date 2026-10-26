"""The private website (Part D): the frame data that its page draws.

The page draws every sample frame itself, on canvases, from one small binary
per frame, ``frames/<rank>.bin`` of the site folder. This module packs a
frame into that binary and unpacks it again:

* ``prepare_frame(sidecar)`` takes a sample's sidecar (``write_sidecars`` of
  ``center_boundary.py``) and returns the points as the page needs them, in
  drawing order;
* ``encode_frame`` writes them as bytes, and ``decode_frame`` reads the bytes
  back. ``decode_frame`` mirrors the page's decoder, ``site/decode.js``: the
  two must read every bit alike, or the page would show the errors of another
  view and nothing would look broken. The test of this module runs
  ``decode.js`` under node on a frame that ``encode_frame`` wrote.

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

The file is little-endian and has this layout:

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
"""
import os.path as osp
import struct
import sys
from typing import Dict, Mapping, Tuple

import numpy as np

_HERE = osp.dirname(osp.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, osp.dirname(_HERE))
sys.path.insert(0, osp.dirname(osp.dirname(_HERE)))

import center_boundary as CB  # noqa: E402
import center_boundary_stats as S  # noqa: E402

# The whole-frame view shows the square of half-size HALF_EXTENT metres around
# the sensor, and the frame binary keeps no point beyond it, except the points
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


# ------------------------------------------------- encode_frame, decode_frame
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
