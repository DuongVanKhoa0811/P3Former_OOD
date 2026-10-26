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
* ``make_dataset``: a whole synthetic dataset, PLYs, info pkls, dumps and sweep
  logs, in the layout of the real one.
* ``accumulated_dataset``: that dataset after the analysis pass, built once per
  process.
* ``analysed_dataset``: a dataset after the whole command line
  (``center_boundary.main``), built once per process.
* ``plotted_dataset``: a copy of that analysed dataset after the figures and
  ``summary.md`` were made (``plot_center_boundary.main``), built once per
  process.
* ``exported_dataset``: another copy of the analysed dataset, after the PLY
  views were exported (``export_center_boundary.export_ply``), built once per
  process.
* ``built_dataset``: a copy of the plotted dataset, after the website was built
  (``build_center_boundary_site.build_site``), built once per process.

The ground truth is derived here on its own, from the raw ids 17 and 28 and the
ignore index 24, and the sweep folders, the dump folders and the pkl names are
spelled out here on their own too, so a test does not check the tool against
the tool's own constants.
"""
import atexit
import contextlib
import io
import os
import pickle
import shutil
import tempfile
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


# ----------------------------------------------------------------- dataset
# Two sets of frames: Test has 110 frames in two sequences, Cetran has 86.
_SEQUENCES = {'test': (('(2024-01-01) Seq A', 80), ('(2024-01-01) Seq B', 30)),
              'cetran': (('(2026-01-01) Seq C', 60),
                         ('(2026-01-01) Seq D', 26))}
_DUMP_FOLDER = {'test': 'logits_test', 'cetran': 'logits'}  # under dump_root
_INFO_PKL = {'test': 'dso_infos_test.pkl',
             'cetran': 'dso_infos_cetran.pkl'}  # under data_root
_FRAME_POINTS = 3000
# The raw ids of the frames that train (car, paved road, building, vegetation)
# and their train ids. The other raw ids of the frames, noise (0), Stop (17)
# and Others (28), map to the ignore index like every raw id not listed.
_RAW_TO_TRAIN = {3: 0, 8: 9, 11: 12, 24: 22}
# The improvement of the splits that the sweep logs list on every set. The
# split s22 gets -1 on Test and +1 on the others, so it is not robust.
_ROBUST_IMPROVEMENT = {'s16': 6.0, 's0.1.2.3.4': 4.0, 's9.10': 2.0}


def _frame_records(rng: np.random.RandomState, i: int) -> np.ndarray:
    """The 3,000 points of frame ``i`` of its set, as PLY records.

    The points are, in a random order:

    * a car (raw 3), 300 points in a 4 x 2 x 1.5 m box near (6, 3);
    * vegetation (raw 24), 200 points near (-10, 8);
    * noise (raw 0), 100 points within 15 m of the sensor;
    * a building (raw 11), 20 points beyond 45 m: 46 to 60 m from the sensor
      in x or y, so outside a window of +-45 m as well as a circle of 45 m;
    * an OOD blob (raw 17 on even ``i``, 28 on odd) of 2 m at (12, -4) with
      ``(i * 97) % 1600`` points, so the first frame of a set has none;
    * paved road (raw 8) at z = 0 over +-40 m, for the rest.

    ``i`` is the index of the frame within its set, the number in the name of
    its dump file. Colours are random, so a test can tell that they were
    replaced.
    """
    n_ood = (i * 97) % 1600
    n_road = _FRAME_POINTS - (300 + 200 + 100 + 20 + n_ood)
    angle, reach = rng.uniform(0, 2 * np.pi, 20), rng.uniform(46, 60, 20)
    reach = reach / np.maximum(np.abs(np.cos(angle)), np.abs(np.sin(angle)))
    road = np.concatenate([rng.uniform(-40, 40, (n_road, 2)),
                           np.zeros((n_road, 1))], axis=1)
    groups = [
        (3, rng.uniform((4, 2, 0), (8, 4, 1.5), (300, 3))),
        (24, rng.uniform((-12, 6, 0), (-8, 10, 3), (200, 3))),
        (0, rng.uniform((-15, -15, 0), (15, 15, 2), (100, 3))),
        (11, np.stack([reach * np.cos(angle), reach * np.sin(angle),
                       rng.uniform(0, 5, 20)], axis=1)),
        (17 if i % 2 == 0 else 28,
         rng.uniform((11, -5, 0), (13, -3, 2), (n_ood, 3))),
        (8, road)]
    raw = np.concatenate([np.full(len(xyz), r, np.uint8) for r, xyz in groups])
    xyz = np.concatenate([xyz for _, xyz in groups])
    order = rng.permutation(len(raw))
    records = np.zeros(len(raw), PLY_DTYPE)
    records['x'], records['y'], records['z'] = xyz[order].T
    records['intensity'] = rng.randint(0, 256, len(raw))
    records['device_id'] = rng.randint(0, 2, len(raw))
    records['semantic'] = raw[order]
    records['instance'] = np.where(records['semantic'] == 3, 1, 0)
    records['isVisible'] = 1
    records['red'], records['green'], records['blue'] = rng.randint(
        0, 256, (3, len(raw)))
    return records


def _frame_logits(rng: np.random.RandomState, records: np.ndarray,
                  lut: np.ndarray) -> np.ndarray:
    """Float64 logits [N, 24] for the points of ``records``.

    They are 2 N(0, 1), plus 6 to 10 on the true class of an ID point, plus 20
    more on every 10th ID point, and plus 1.5 on a random class for an OOD
    point. An ignored point keeps the noise.
    """
    logits = 2.0 * rng.randn(len(records), _NUM_CLASSES)
    mapped = lut[records['semantic']]
    rows = np.flatnonzero(mapped != _IGNORE_INDEX)
    logits[rows, mapped[rows]] += rng.uniform(6, 10, len(rows))
    logits[rows[::10], mapped[rows[::10]]] += 20.0
    ood = np.flatnonzero(np.isin(records['semantic'], _OOD_RAW_IDS))
    logits[ood, rng.randint(0, _NUM_CLASSES, len(ood))] += 1.5
    return logits


def make_dataset(root: str, seed: int = 0) -> Dict[str, str]:
    """Write a synthetic dataset under ``root`` and return its paths.

    ``root`` must not hold a dataset yet. The result has ``root``,
    ``dump_root`` (``<root>/dump``) and ``data_root`` (``<root>/data/dso``),
    all absolute. It writes:

    * a PLY per frame at
      ``<data_root>/annotations/<sequence>/<frame:08d>.ply``
      (``_frame_records``), with the frames of a sequence numbered from 0;
    * ``dso_infos_test.pkl`` and ``dso_infos_cetran.pkl`` in ``data_root``,
      laid out like the real ones: ``metainfo`` and a ``data_list`` of
      ``lidar_points`` (a ``lidar_path`` relative to ``data_root``),
      ``pts_panoptic_mask_path`` and ``sample_id``;
    * a dump per frame, ``<dump_root>/logits_test/r0_<i:06d>.npz`` and
      ``<dump_root>/logits/r0_<i:06d>.npz`` with ``i`` the index within the
      set, written with ``aligned_dump`` (its ``lidar_path`` is the absolute
      PLY path);
    * the six sweep logs of ``write_sweep_logs`` under ``dump_root``, with the
      splits ``s16`` (improvement 6), ``s0.1.2.3.4`` (4) and ``s9.10`` (2) on
      every set, and ``s22`` (-1 on Test, +1 on the others), and with the true
      ID and OOD counts of each set. So the robust splits are the first three.

    The sequences are ``(2024-01-01) Seq A`` (80 frames) and ``Seq B`` (30)
    for Test, and ``(2026-01-01) Seq C`` (60) and ``Seq D`` (26) for Cetran.
    """
    root = os.path.abspath(root)
    data_root, dump_root = (os.path.join(root, 'data', 'dso'),
                            os.path.join(root, 'dump'))
    lut = np.full(256, _IGNORE_INDEX, dtype=np.int64)
    for raw_id, train_id in _RAW_TO_TRAIN.items():
        lut[raw_id] = train_id
    rng = np.random.RandomState(seed)
    counts = {}
    for set_key, sequences in _SEQUENCES.items():
        dump_dir = os.path.join(dump_root, _DUMP_FOLDER[set_key])
        os.makedirs(dump_dir)
        entries, n_id, n_ood = [], 0, 0
        for sequence, n_frames in sequences:
            os.makedirs(os.path.join(data_root, 'annotations', sequence))
            for frame in range(n_frames):
                i = len(entries)
                relative = f'annotations/{sequence}/{frame:08d}.ply'
                ply_path = os.path.join(data_root, relative)
                records = _frame_records(rng, i)
                write_ply(ply_path, records)
                dump = aligned_dump(records, lut, ply_path,
                                    logits=_frame_logits(rng, records, lut))
                np.savez(os.path.join(dump_dir, f'r0_{i:06d}.npz'), **dump)
                entries.append(dict(
                    lidar_points=dict(lidar_path=relative, num_pts_feats=4),
                    pts_panoptic_mask_path=relative,
                    sample_id=f'{sequence}/{frame:08d}'))
                n_ood += int(dump['ood'].sum())
                n_id += int((dump['valid'] & ~dump['ood']).sum())
        with open(os.path.join(data_root, _INFO_PKL[set_key]), 'wb') as fh:
            pickle.dump(dict(metainfo=dict(DATASET='DSO'), data_list=entries),
                        fh)
        counts[set_key] = (n_id, n_ood)
    counts['test_cetran'] = (counts['test'][0] + counts['cetran'][0],
                             counts['test'][1] + counts['cetran'][1])
    improvement = {key: dict(_ROBUST_IMPROVEMENT,
                             s22=-1.0 if key == 'test' else 1.0)
                   for key in _SET_SUFFIX}
    write_sweep_logs(dump_root, improvement, counts=counts)
    return dict(root=root, dump_root=dump_root, data_root=data_root)


_ACCUMULATED = {}


def accumulated_dataset() -> Dict[str, object]:
    """A dataset after the analysis pass, built once per process.

    The result has the paths of ``make_dataset`` and ``frames`` (from
    ``list_frames``), ``splits`` (from ``robust_splits``) and ``acc`` (from
    ``accumulate`` with two workers). The dataset lives in a temporary
    directory that is removed when the process exits. Tests must not change
    anything in it, and copy what they want to damage.

    It imports ``center_boundary`` when it is called, so a test file has to
    have ``tools/center_boundary`` on ``sys.path``.
    """
    if not _ACCUMULATED:
        import center_boundary as CB
        tmp = tempfile.TemporaryDirectory(prefix='center_boundary_fixture_')
        atexit.register(tmp.cleanup)
        paths = make_dataset(tmp.name)
        frames = CB.list_frames(paths['dump_root'], paths['data_root'])
        splits = CB.robust_splits(paths['dump_root'])
        acc = CB.accumulate(frames, splits, workers=2, progress=None)
        _ACCUMULATED.update(paths, frames=frames, splits=splits, acc=acc)
    return dict(_ACCUMULATED)


_ANALYSED = {}


def analysed_dataset() -> Dict[str, object]:
    """A dataset after the command line has run on it, built once per process.

    The result has the paths of ``make_dataset`` and ``cb_dir``, the output
    folder, where ``center_boundary.main`` ran with ``--workers 2 --resamples
    50``. The dataset and ``cb_dir`` live in a temporary directory that is
    removed when the process exits. It is a dataset of its own, not the one of
    ``accumulated_dataset``. The lines that ``main`` printed are kept in
    ``stdout``, so that a test run prints nothing. Tests must not change
    anything in it, and copy what they want to damage.

    It imports ``center_boundary`` when it is called, so a test file has to
    have ``tools/center_boundary`` on ``sys.path``.
    """
    if not _ANALYSED:
        import center_boundary as CB
        tmp = tempfile.TemporaryDirectory(prefix='center_boundary_analysed_')
        atexit.register(tmp.cleanup)
        paths = make_dataset(os.path.join(tmp.name, 'dataset'))
        cb_dir = os.path.join(tmp.name, 'center_boundary')
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            code = CB.main(['--dump-root', paths['dump_root'], '--data-root',
                            paths['data_root'], '--out-dir', cb_dir,
                            '--workers', '2', '--resamples', '50'])
        if code != 0:
            raise RuntimeError(f'center_boundary.main returned {code}')
        _ANALYSED.update(paths, cb_dir=cb_dir, stdout=printed.getvalue())
    return dict(_ANALYSED)


_PLOTTED = {}


def plotted_dataset() -> Dict[str, object]:
    """A dataset after the plots have been drawn, built once per process.

    It is ``analysed_dataset`` after ``plot_center_boundary.main`` ran once on
    its output folder, with one difference: ``main`` runs on a copy of that
    folder. The result has the paths of ``make_dataset`` and ``cb_dir``, the
    copy, which holds the analysis outputs plus ``plots/`` and ``summary.md``.
    The analysed folder itself stays as ``center_boundary.main`` left it,
    because a test of that command line lists its files, and a test file that
    runs earlier in the same process must not add ``plots/`` to them. The copy
    lives in a temporary directory that is removed when the process exits. The
    lines that ``main`` printed are kept in ``plot_stdout``, so that a test run
    prints nothing. Tests must not change anything in it, and copy what they
    want to damage.

    It imports ``plot_center_boundary`` when it is called, so a test file has
    to have ``tools/center_boundary`` on ``sys.path``.
    """
    if not _PLOTTED:
        import plot_center_boundary as PB
        analysed = analysed_dataset()
        tmp = tempfile.TemporaryDirectory(prefix='center_boundary_plotted_')
        atexit.register(tmp.cleanup)
        cb_dir = os.path.join(tmp.name, 'center_boundary')
        shutil.copytree(analysed['cb_dir'], cb_dir)
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            code = PB.main([cb_dir])
        if code != 0:
            raise RuntimeError(f'plot_center_boundary.main returned {code}')
        _PLOTTED.update(analysed, cb_dir=cb_dir, plot_stdout=printed.getvalue())
    return dict(_PLOTTED)


_EXPORTED = {}


def exported_dataset() -> Dict[str, object]:
    """A dataset after the PLY export, built once per process.

    It is ``analysed_dataset`` after ``export_center_boundary.export_ply`` ran
    once on its output folder, with one difference: ``export_ply`` runs on a
    copy of that folder. The result has the keys of ``analysed_dataset``, with
    ``cb_dir`` pointing at the copy (the analysis outputs plus ``ply/``), and
    ``ply``, the folder that ``export_ply`` returned. The analysed folder
    itself stays as ``center_boundary.main`` left it, because a test of that
    command line lists its files, and pytest's file order is not a contract:
    ``ply/`` must not appear in it, whichever test file runs first. The copy
    lives in a temporary directory that is removed when the process exits.
    Tests must not change anything in it, and copy what they want to damage.
    The sidecars in the copy still name the source PLYs of the analysed
    dataset, which the export only reads.

    It imports ``export_center_boundary`` when it is called, so a test file has
    to have ``tools/center_boundary`` on ``sys.path``.
    """
    if not _EXPORTED:
        import export_center_boundary as EX
        analysed = analysed_dataset()
        tmp = tempfile.TemporaryDirectory(prefix='center_boundary_exported_')
        atexit.register(tmp.cleanup)
        cb_dir = os.path.join(tmp.name, 'center_boundary')
        shutil.copytree(analysed['cb_dir'], cb_dir)
        ply = EX.export_ply(cb_dir, analysed['data_root'])
        _EXPORTED.update(analysed, cb_dir=cb_dir, ply=ply)
    return dict(_EXPORTED)


_BUILT = {}


def built_dataset() -> Dict[str, object]:
    """A dataset after the website build, built once per process.

    It is ``plotted_dataset`` after ``build_center_boundary_site.build_site``
    ran once on its output folder, with one difference: ``build_site`` runs on
    a copy of that folder. The result has the keys of ``plotted_dataset``, with
    ``cb_dir`` pointing at the copy (the analysis outputs plus ``plots/``,
    ``summary.md`` and ``site/``), and ``site``, the folder that ``build_site``
    returned. The plotted folder itself stays as ``plot_center_boundary.main``
    left it, so that no test of the plots or of the analysis sees a ``site/``
    that another test file built, whichever file pytest runs first (a
    ``site/`` that it might hold is not copied). The copy lives in a temporary
    directory that is removed when the process exits. Tests must not change
    anything in it, and copy what they want to damage.

    It imports ``build_center_boundary_site`` when it is called, so a test file
    has to have ``tools/center_boundary`` on ``sys.path``.
    """
    if not _BUILT:
        import build_center_boundary_site as SITE
        plotted = plotted_dataset()
        tmp = tempfile.TemporaryDirectory(prefix='center_boundary_built_')
        atexit.register(tmp.cleanup)
        cb_dir = os.path.join(tmp.name, 'center_boundary')
        shutil.copytree(plotted['cb_dir'], cb_dir,
                        ignore=shutil.ignore_patterns('site'))
        site = SITE.build_site(cb_dir)
        _BUILT.update(plotted, cb_dir=cb_dir, site=site)
    return dict(_BUILT)
