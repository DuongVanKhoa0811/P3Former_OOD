"""Synthetic inputs for the center/boundary tests.

This is a helper module, not a test file: pytest does not collect it, and the
test files import it as ``center_boundary_fixtures``. Nothing here touches the
real data.

* ``PLY_DTYPE`` and ``write_ply``: a PLY file in the DSO annotation format,
  which ``datasets.transforms.dso_loading.read_dso_ply`` reads.
* ``aligned_dump``: the contents of a logit dump that lines up with a set of
  PLY records, in the layout of ``_OODLogitsDumpMetric``.
* ``write_sweep_log`` and ``write_sweep_logs``: sweep logs in the layout that
  ``tools/sweep_bipartitions.py`` writes, one file or all six of a dump root.

The ground truth is derived here on its own, from the raw ids 17 and 28 and the
ignore index 24, and the sweep folders are named here on their own too, so a
test does not check the tool against the tool's own constants.
"""
import os
from typing import Dict, Optional, Tuple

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


# Folder suffix of each set's sweep logs under the dump root.
_SET_SUFFIX = {'cetran': '', 'test': '_test', 'test_cetran': '_test_cetran'}
# The flat rows of every synthetic log: AUROC / AP / FPR@95, in percent.
_FLAT_ROWS = {'msp': (90.0, 30.0, 30.0), 'maxlogit': (91.0, 31.0, 29.0),
              'odin': (92.0, 32.0, 28.0), 'energy': (93.0, 40.0, 26.0),
              'entropy': (92.0, 38.0, 31.0)}
_DEFAULT_COUNTS = (1000, 100)  # (ID, OOD) points printed in a log


def write_sweep_log(path: str,
                    rows: Dict[str, Tuple[float, float, float]],
                    n_id: int,
                    n_ood: int) -> None:
    """Write a sweep log in the layout of ``tools/sweep_bipartitions.py``.

    ``rows`` maps a method (``msp``, ``s16_group_msp``, ...) to its AUROC, AP
    and FPR@95 in percent. The file holds the ``work_dir = '...'`` line, the
    ``# offline bipartition sweep: ...`` marker line, the
    ``Point-level OOD evaluation: <n_id> ID points, <n_ood> OOD points (...)``
    line, the column header and one ``method | AUROC | AP | FPR@95`` row per
    method. ``summarize_hierarchy_ablation.parse_logs`` reads the rows. A
    negative value raises ``ValueError``: the summariser's row pattern has no
    minus sign and would skip the row without a word.
    """
    for method, values in rows.items():
        if min(values) < 0:
            raise ValueError(f'{method}: {values} has a negative value, which '
                             "the summariser's row pattern cannot read")
    header = f'{"method":>10} | {"AUROC":>8} | {"AP":>8} | {"FPR@95":>8}'
    share = n_ood / max(n_id + n_ood, 1)
    lines = [
        f"work_dir = '{os.path.dirname(path)}'",
        f'# offline bipartition sweep: synthetic two-group partitions of the '
        f'{_NUM_CLASSES} classes, written by the center/boundary tests',
        f'Point-level OOD evaluation: {n_id} ID points, {n_ood} OOD points '
        f'({share:.4%} OOD)',
        header,
        '-' * len(header)]
    for method, (auroc, ap, fpr95) in rows.items():
        lines.append(f'{method:>10} | {auroc:8.2f} | {ap:8.2f} | {fpr95:8.2f}')
    with open(path, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')


def _split_rows(name: str, improvement: float
                ) -> Dict[str, Tuple[float, float, float]]:
    """The Group rows of split ``name`` (``'s16'``) in a sweep log.

    ``_group_msp``, ``_group_energy`` and ``_group_entropy`` are the flat rows
    with the AUROC raised by ``improvement``, so the split's improvement, as
    ``summarize_hierarchy_ablation`` computes it, is exactly that number
    (the mean AUROC delta; the AP and FPR@95 deltas are zero). ``_group_odin``
    equals the flat odin row. The order is the one of the real logs.
    """
    rows = {}
    for key in ('msp', 'odin', 'energy', 'entropy'):
        auroc, ap, fpr95 = _FLAT_ROWS[key]
        if key != 'odin':
            auroc += improvement
        rows[f'{name}_group_{key}'] = (auroc, ap, fpr95)
    return rows


def write_sweep_logs(dump_root: str,
                     improvement: Dict[str, Dict[str, float]],
                     singletons: Optional[Dict[str, Dict[str, float]]] = None,
                     counts: Optional[Dict[str, Tuple[int, int]]] = None
                     ) -> None:
    """Write the six sweep logs of the three sets under ``dump_root``.

    ``<dump_root>/bipartitions<sfx>/bipartitions.log`` is the random sweep
    and ``<dump_root>/singletons<sfx>/bipartitions.log`` the single-class one,
    with ``<sfx>`` empty for ``'cetran'``, ``_test`` for ``'test'`` and
    ``_test_cetran`` for ``'test_cetran'``.

    ``improvement[set][name]`` is the improvement of the split ``name``
    (``'s16'``) in the random sweep's log of that set; ``singletons`` has the
    same layout for the single-class logs. A split that a set does not list
    is absent from its log. The flat rows are fixed: msp 90/30/30, maxlogit
    91/31/29, odin 92/32/28, energy 93/40/26 and entropy 92/38/31. Each split
    gets the rows of ``_split_rows``. ``counts[set]`` is the (ID, OOD) point
    count that the logs of that set print, (1000, 100) unless given.
    """
    given = dict(improvement=improvement, singletons=singletons or {},
                 counts=counts or {})
    for what, per_set in given.items():
        unknown = sorted(set(per_set) - set(_SET_SUFFIX))
        if unknown:
            raise ValueError(f'{what}: unknown sets {unknown}, expected '
                             f'{sorted(_SET_SUFFIX)}')
    for set_key, suffix in _SET_SUFFIX.items():
        n_id, n_ood = given['counts'].get(set_key, _DEFAULT_COUNTS)
        for folder, per_set in (('bipartitions', improvement),
                                ('singletons', given['singletons'])):
            rows = dict(_FLAT_ROWS)
            for name, value in per_set.get(set_key, {}).items():
                rows.update(_split_rows(name, value))
            out_dir = os.path.join(dump_root, folder + suffix)
            os.makedirs(out_dir, exist_ok=True)
            write_sweep_log(os.path.join(out_dir, 'bipartitions.log'), rows,
                            n_id, n_ood)
