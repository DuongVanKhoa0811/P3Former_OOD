"""Synthetic inputs for the center/boundary tests.

This is a helper module, not a test file: pytest does not collect it, and the
test files import it as ``center_boundary_fixtures``. Nothing here touches the
real data.

* ``PLY_DTYPE`` and ``write_ply``: a PLY file in the DSO annotation format,
  which ``datasets.transforms.dso_loading.read_dso_ply`` reads.
* ``aligned_dump``: the contents of a logit dump that lines up with a set of
  PLY records, in the layout of ``_OODLogitsDumpMetric``.

The ground truth is derived here on its own, from the raw ids 17 and 28 and the
ignore index 24, so a test does not check the tool against the tool's own
constants.
"""
from typing import Dict, Optional

import numpy as np

# One 27-byte record of a DSO annotation PLY, as in
# datasets/transforms/dso_loading.py.
PLY_DTYPE = np.dtype([
    ('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', '<f4'),
    ('device_id', '<f4'), ('semantic', 'u1'), ('instance', '<u2'),
    ('isVisible', 'u1'), ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])

_PLY_TYPE_NAMES = {'f4': 'float', 'u1': 'uchar', 'u2': 'ushort'}
_OOD_RAW_IDS = (17, 28)  # Stop and Others
_IGNORE_INDEX = 24
_NUM_CLASSES = 24


def write_ply(path: str, records: np.ndarray) -> None:
    """Write ``records`` as a binary little-endian PLY.

    The header is the one of a real DSO file: ``ply``, the format line, the
    vertex count, one ``property`` line per field and ``end_header``, all with
    LF line endings. The records follow.
    """
    if records.dtype != PLY_DTYPE:
        raise ValueError(
            f'records must have dtype PLY_DTYPE, got {records.dtype}')
    lines = ['ply', 'format binary_little_endian 1.0',
             f'element vertex {len(records)}']
    for name in PLY_DTYPE.names:
        kind = PLY_DTYPE.fields[name][0].str[1:]  # 'f4', 'u1' or 'u2'
        lines.append(f'property {_PLY_TYPE_NAMES[kind]} {name}')
    lines.append('end_header')
    with open(path, 'wb') as fh:
        fh.write(('\n'.join(lines) + '\n').encode('ascii'))
        fh.write(np.ascontiguousarray(records).tobytes())


def aligned_dump(records: np.ndarray,
                 lut: np.ndarray,
                 ply_path: str,
                 logits: Optional[np.ndarray] = None,
                 seed: int = 0) -> Dict[str, object]:
    """The arrays of a logit dump that agrees with the PLY ``records``.

    Returns ``logits`` (float16 [N, 24]), ``ood`` and ``valid`` (bool),
    ``mapped`` (int16) and ``lidar_path``. ``logits`` is random, from ``seed``,
    unless given.
    """
    n = len(records)
    if logits is None:
        logits = 3 * np.random.RandomState(seed).randn(n, _NUM_CLASSES)
    mapped = lut[records['semantic']].astype(np.int16)
    ood = np.isin(records['semantic'], _OOD_RAW_IDS)
    return dict(
        logits=np.asarray(logits).astype(np.float16),
        ood=ood,
        valid=(mapped != _IGNORE_INDEX) | ood,
        mapped=mapped,
        lidar_path=ply_path)
