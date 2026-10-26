"""PLY views of the sample frames, for the class-frame viewer (Part C).

``ply`` reads what ``center_boundary.py`` left in CB_DIR (``meta.json``,
``splits.tsv`` and the sidecars of ``samples/``) and writes ``CB_DIR/ply/``:

* one folder per sample frame, in rank order, named after the frame's sidecar:
  ``<rank:02d>_<slug(sequence)>_<frame_id>/``. The folder holds one PLY per
  view, ``<NNN>_<view>.ply``, that is 3 + S files for S splits (36 for the 33
  robust splits). The number comes first, so the viewer steps through them in
  this order:

  * ``000_gt``: the ground truth, ID green and OOD blue;
  * ``001_region``: the same points by region, a point is boundary when a
    point with another label lies within 0.5 m;
  * ``002_flat-msp`` and ``003_<split>`` ...: one file for flat MSP and one for
    the Group MSP g of each split, in the order of ``splits.tsv``. The points
    are coloured by what the score says at tau95 of the frame's own set:
    TN, TP, FP or FN;

* ``views.tsv`` and ``folders.csv`` (below).

Every file is the frame's source PLY, byte for byte (the header and the
27-byte records), with only ``red``, ``green`` and ``blue`` replaced. The
source is only opened for reading, and no file is ever overwritten.

Colours (a point of the frame that is ignored is grey in every view, and a
correct prediction keeps the colour of its ground truth):

    ID, TN #2CA02C   OOD, TP #1A5FD0   ignored #BDBDBD   FP #E41A1C
    FN #E6AB02   ID boundary #FF8C00   OOD boundary #D61AD6

``views.tsv`` has one row per view, in the order of the files, and the columns
``view score ids_A names_A tau95_test tau95_cetran``, then ``f<rank:02d>_tp
f<rank:02d>_fp f<rank:02d>_tn f<rank:02d>_fn`` for each frame, in rank order.

* ``score`` is the name of the view's score, as in ``metrics.tsv``:
  ``flat-msp`` (u = 1 - max p) or the split's name, such as ``s16``
  (g = min(P_A, P_B)); the names of ``CB.prediction_views``;
* ``ids_A`` and ``names_A`` are the classes on side A of the split, as in
  ``splits.tsv``, and ``-`` for flat MSP;
* ``tau95_test`` and ``tau95_cetran`` are the thresholds of the view on the two
  sets, and the counts are those of the frame, at the threshold of its own set;
* ``000_gt`` and ``001_region`` have ``-`` in every column but the first.

``folders.csv`` is in the viewer's ``class_frames.csv`` format: the header
``class_id,name,color``, then one row per frame, ``<rank>,<set> | <sequence> |
<frame_id> | <pick>,`` with an empty colour. The rank is the class id of the
frame's folder, so the viewer shows these names instead of the DSO class names
that its own CSV gives to the ids 1-28.

The tool refuses to write anything under the data (``ensure_outside_data``, for
CB_DIR and for ``CB_DIR/ply``, links followed), and a ``CB_DIR/ply`` that holds
anything: an export over the files of an earlier run would mix two runs. It
checks ``meta.json``, ``splits.tsv`` and every sidecar, and that every source
PLY exists, before it writes the first file. The frames come from
``meta.json``, never from a glob of ``samples/``. A run that stops half way
leaves a ``ply/`` that has to be removed before the next one.

Run it from the repo root: a sidecar stores the path of its source PLY as the
analysis read it, relative to the folder the analysis ran from
(``data/dso/annotations/...``):

    python tools/center_boundary/export_center_boundary.py ply [CB_DIR]
        [--data-root data/dso]

CB_DIR defaults to ``work_dirs/p3former_2xb1_3x_dso_ood_dump/center_boundary``
and ``--data-root`` (only used to refuse an output folder under it) to
``data/dso``. A view file is about 10 MB on the real data (about 400,000
points), so the 14 frames of the full run take about 5 GB. The frames are
written one at a time. A frame needs the outcome codes of its 34 prediction
views (one byte per point and view) and, at any moment, the records and the
colours of one view.

To look at the frames, copy ``ply/`` to the Mac and run the viewer from a
checkout of ``origin/mac-visualization``:

    python3 view_class_frames.py 1 --frames-dir <ply> --csv <ply>/folders.csv

N / P step through the views of a frame and keep the camera, and ] / [ move to
the next / previous frame, which opens on ``000_gt``. Leave the viewer in its
first colour mode, ``semantic``, which shows the colours of the files: C also
offers intensity and height, and H highlights the DSO class whose id is the
frame's rank, which means nothing for these files. With ``--csv folders.csv``
the viewer's console breakdown of a frame lists its points by raw class id (the
``semantic`` field of the source PLY) and labels each id that is also a frame
rank with that frame's name from the CSV: read the ids of that table, not its
names.
"""
import argparse
import csv
import json
import os
import os.path as osp
import sys
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

_HERE = osp.dirname(osp.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, osp.dirname(_HERE))
sys.path.insert(0, osp.dirname(osp.dirname(_HERE)))

import center_boundary as CB  # noqa: E402
import center_boundary_stats as S  # noqa: E402
from datasets.transforms.dso_loading import read_dso_ply  # noqa: E402

PLY_DIR = 'ply'
DEFAULT_CB_DIR = osp.join(CB.DUMP_ROOT, 'center_boundary')
# what the export reads besides the sidecars
RUN_FILES = ('meta.json', 'splits.tsv')
NO_VALUE = '-'
# The views of a frame: 0 is the ground truth, 1 the regions, and view
# FIRST_PREDICTION + k is prediction view k (flat MSP, then the splits).
GT, REGION, FIRST_PREDICTION = 0, 1, 2
VIEWS_COLUMNS = (('view', 'score', 'ids_A', 'names_A')
                 + tuple(f'tau95_{key}' for key in CB.SETS))
# The outcome counts of views.tsv, with the outcome code that each counts.
COUNT_CODES = {'tp': CB.TP, 'fp': CB.FP, 'tn': CB.TN, 'fn': CB.FN}
FOLDERS_COLUMNS = ('class_id', 'name', 'color')
COLOUR_FIELDS = ('red', 'green', 'blue')


# ------------------------------------------------------------------ colours
def _hex_rgb(colour: str) -> Tuple[int, int, int]:
    """'#RRGGBB' as (red, green, blue)."""
    return tuple(int(colour[i:i + 2], 16) for i in (1, 3, 5))


def _lookup_tables() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The colour of an evaluation label, of a (region, label) pair and of an
    outcome code, each uint8 with the colour (red, green, blue) last.

    Every ignored point is grey, whatever its region.
    """
    colour = {key: _hex_rgb(value) for key, value in CB.COLOURS.items()}
    n_labels = CB.IGNORED_LABEL + 1
    gt = np.empty((n_labels, 3), dtype=np.uint8)
    gt[:CB.OOD_LABEL] = colour['id']
    gt[CB.OOD_LABEL] = colour['ood']
    gt[CB.IGNORED_LABEL] = colour['ignored']
    region = np.empty((2, n_labels, 3), dtype=np.uint8)
    for where, suffix in ((S.CENTER, ''), (S.BOUNDARY, '_boundary')):
        region[where, :CB.OOD_LABEL] = colour['id' + suffix]
        region[where, CB.OOD_LABEL] = colour['ood' + suffix]
        region[where, CB.IGNORED_LABEL] = colour['ignored']
    outcome = np.empty((CB.FN + 1, 3), dtype=np.uint8)
    for code, key in ((CB.IGNORED, 'ignored'), (CB.TN, 'id'), (CB.TP, 'ood'),
                      (CB.FP, 'fp'), (CB.FN, 'fn')):
        outcome[code] = colour[key]
    return gt, region, outcome


_GT_LUT, _REGION_LUT, _OUTCOME_LUT = _lookup_tables()


def view_rgb(view: int, sidecar: Mapping) -> np.ndarray:
    """The colour of every point in one view of a frame, uint8 [N, 3].

    ``sidecar`` is a frame's sidecar, or any mapping that holds its ``label``,
    ``region`` and ``outcome`` arrays. View 0 is the ground truth, view 1 the
    regions, and view v >= 2 is prediction view v - 2, the row v - 2 of
    ``outcome``: flat MSP, then the splits. A view that the sidecar does not
    have raises ``ValueError``, and so does a prediction view that disagrees
    with the labels on which points are ignored (the colours would not be grey
    there). A label or region outside the ranges of the sidecar raises
    ``IndexError``.
    """
    label = sidecar['label']
    if view == GT:
        return _GT_LUT[label]
    if view == REGION:
        return _REGION_LUT[sidecar['region'], label]
    outcome = sidecar['outcome']
    if not FIRST_PREDICTION <= view < FIRST_PREDICTION + len(outcome):
        raise ValueError(
            f'there is no view {view}: a frame has the views 0 (ground '
            f'truth), 1 (region) and {FIRST_PREDICTION} to '
            f'{FIRST_PREDICTION + len(outcome) - 1} (the prediction views)')
    row = outcome[view - FIRST_PREDICTION]
    if not np.array_equal(row == CB.IGNORED, label == CB.IGNORED_LABEL):
        raise ValueError(
            f'view {view}: the outcome and the labels disagree on which '
            'points are ignored, so the sidecar is not consistent')
    return _OUTCOME_LUT[row]


def outcome_counts(outcome: np.ndarray) -> Tuple[int, int, int, int]:
    """The (TP, FP, TN, FN) counts of one prediction view's outcome row.

    The order is that of ``COUNT_CODES``, the column order of ``views.tsv``.
    Ignored points are not counted.
    """
    counts = np.bincount(outcome, minlength=CB.FN + 1)
    return tuple(int(counts[code]) for code in COUNT_CODES.values())


# --------------------------------------------------------------------- PLYs
def _read_source(src: str) -> Tuple[bytes, np.ndarray]:
    """The header bytes and the records of a source PLY (opened read-only).

    ``read_dso_ply`` has checked that the file is exactly the header and
    ``N`` records, so the header is what comes before them.
    """
    data = read_dso_ply(src)
    missing = [field for field in COLOUR_FIELDS
               if field not in data.dtype.names]
    if missing:
        raise ValueError(
            f'{src}: the vertex element has no {", ".join(missing)} '
            'property to replace')
    size = osp.getsize(src) - data.size * data.dtype.itemsize
    with open(src, 'rb') as fh:
        return fh.read(size), data


def write_view_ply(src: str, dst: str, rgb: np.ndarray) -> None:
    """Write ``dst``: the PLY ``src`` with its red, green and blue replaced.

    ``rgb`` is uint8 [N, 3] for the N points of ``src``, in the order of the
    file. The header and every other field are copied unchanged. ``src`` is
    only read, and ``dst`` is created exclusively: an existing file, the
    source itself included, raises ``FileExistsError`` and is left as it was.
    Colours of another shape or type raise ``ValueError``, and so does a PLY
    without ``red``, ``green`` and ``blue``; nothing is written then.
    """
    header, data = _read_source(src)
    if rgb.dtype != np.uint8 or rgb.shape != (data.size, 3):
        raise ValueError(
            f'rgb must be a uint8 array of shape ({data.size}, 3), one colour '
            f'for each point of {src}, got {rgb.dtype} {rgb.shape}')
    out = data.copy()
    out['red'], out['green'], out['blue'] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    with open(dst, 'xb') as fh:
        fh.write(header)
        fh.write(out.tobytes())


# ------------------------------------------------------------------ the run
def _load_sidecar(path: str, keys: Sequence[str]) -> Dict[str, np.ndarray]:
    """The arrays ``keys`` of a sidecar, each read once.

    An npz decompresses an array at every access, so the arrays that are used
    again and again are kept in a dict. Arrays that are not asked for (the 35
    scores, for one) are never read.
    """
    with open(path, 'rb') as fh, np.load(fh) as sidecar:
        return {key: sidecar[key] for key in keys}


def _ensure_free(ply_dir: str) -> None:
    """Raise ``FileExistsError`` unless ``ply_dir`` is missing or empty."""
    if osp.isdir(ply_dir):
        entries = os.listdir(ply_dir)
        if entries:
            raise FileExistsError(
                f'{ply_dir} is not empty ({len(entries)} entries): an export '
                'over the files of an earlier run would mix two runs; remove '
                'or rename it first')
    elif osp.lexists(ply_dir):
        raise FileExistsError(f'{ply_dir} exists and is not a folder')


def _read_run(cb_dir: str) -> Dict[str, object]:
    """The splits, the samples and the source PLYs of a finished analysis.

    Everything the export depends on is checked here, before the first file is
    written; each problem names the file. Returns ``meta`` (``meta.json``),
    ``splits`` (``splits.tsv``) and ``sources``, the source PLY of every
    sample, in the order of ``meta['samples']``.

    * ``meta.json`` and ``splits.tsv`` exist, and name the same splits in the
      same order;
    * there is at least one sample, and no two of them share a rank;
    * the sidecar of every sample exists, belongs to that sample (rank and
      sample id), was made for these splits (its prediction views), and names
      a PLY that exists.
    """
    missing = [name for name in RUN_FILES
               if not osp.isfile(osp.join(cb_dir, name))]
    if missing:
        raise FileNotFoundError(
            f'{cb_dir} lacks {", ".join(missing)}: run '
            'tools/center_boundary/center_boundary.py first (meta.json is the '
            'last file of a finished run)')
    with open(osp.join(cb_dir, 'meta.json')) as fh:
        meta = json.load(fh)
    splits = CB.read_splits_tsv(osp.join(cb_dir, 'splits.tsv'))
    split_names = [split['name'] for split in splits]
    if meta['score_names'][2:] != split_names:
        raise ValueError(
            f'splits.tsv and meta.json disagree on the splits (the '
            f'{len(split_names)} of splits.tsv against the '
            f"{len(meta['score_names']) - 2} of meta.json, or in another "
            f'order): {cb_dir} mixes two runs')
    samples = meta['samples']
    if not samples:
        raise ValueError(
            'meta.json lists no sample frame, so there is nothing to export '
            '(a smoke run has none when its frames hold no OOD point)')
    ranks = [sample['rank'] for sample in samples]
    if len(set(ranks)) != len(ranks):
        raise ValueError(
            f'meta.json gives one rank to two sample frames: {ranks}')
    views = CB.prediction_views(split_names)
    sources = []
    for sample in samples:
        path = osp.join(cb_dir, sample['sidecar'])
        if not osp.isfile(path):
            raise FileNotFoundError(
                f"the sidecar {path} of sample {sample['sample_id']} does "
                'not exist')
        found = _load_sidecar(
            path, ('rank', 'sample_id', 'prediction_views', 'lidar_path'))
        if ((int(found['rank']), str(found['sample_id']))
                != (sample['rank'], sample['sample_id'])):
            raise ValueError(
                f"the sidecar {path} is that of sample {found['sample_id']} "
                f"(rank {int(found['rank'])}), but meta.json lists sample "
                f"{sample['sample_id']} (rank {sample['rank']}) there: "
                f'{cb_dir} mixes two runs')
        if [str(view) for view in found['prediction_views']] != views:
            raise ValueError(
                f'the sidecar {path} was made for other prediction views '
                f"({len(found['prediction_views'])} of them against the "
                f'{len(views)} of the splits in splits.tsv, or in another '
                f'order): {cb_dir} mixes two runs')
        source = str(found['lidar_path'])
        if not osp.isfile(source):
            raise FileNotFoundError(
                f"the PLY {source} of sample {sample['sample_id']} does not "
                'exist; a sidecar stores the path as the analysis read it, '
                'relative to the folder it ran from, so run this tool from '
                'the repo root')
        sources.append(source)
    return dict(meta=meta, splits=splits, sources=sources)


def _view_cells(meta: Mapping, splits: List[Dict]) -> List[List[str]]:
    """The cells of ``views.tsv`` that do not depend on the frame.

    One row per view, in the order of ``CB.view_names``:
    ``VIEWS_COLUMNS`` without the counts.
    """
    split_names = [split['name'] for split in splits]
    names = CB.view_names(split_names)
    rows = [[names[GT]] + [NO_VALUE] * (len(VIEWS_COLUMNS) - 1),
            [names[REGION]] + [NO_VALUE] * (len(VIEWS_COLUMNS) - 1)]
    for k, score in enumerate(CB.prediction_views(split_names)):
        if k == 0:
            ids, classes = NO_VALUE, NO_VALUE
        else:
            split = splits[k - 1]
            ids = '.'.join(str(c) for c in split['ids'])
            classes = ', '.join(split['names'])
        thresholds = [format(meta['tau95'][key][score], '.6g')
                      for key in CB.SETS]
        rows.append([names[FIRST_PREDICTION + k], score, ids, classes]
                    + thresholds)
    return rows


def _write_views_tsv(path: str, samples: Sequence[Mapping],
                     cells: List[List[str]],
                     counts: List[List[Tuple[int, ...]]]) -> None:
    """Write ``views.tsv``: ``cells`` and the counts of every frame.

    ``counts[i][k]`` holds the (TP, FP, TN, FN) counts of prediction view k in
    frame i. The two views without a prediction have ``-`` for counts.
    """
    header = list(VIEWS_COLUMNS) + [f"f{sample['rank']:02d}_{kind}"
                                    for sample in samples
                                    for kind in COUNT_CODES]
    lines = ['\t'.join(header)]
    for number, row in enumerate(cells):
        if number < FIRST_PREDICTION:
            tail = [NO_VALUE] * (len(COUNT_CODES) * len(samples))
        else:
            tail = [str(count) for frame in counts
                    for count in frame[number - FIRST_PREDICTION]]
        lines.append('\t'.join(row + tail))
    with open(path, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')


def _write_folders_csv(path: str, samples: Sequence[Mapping]) -> None:
    """Write ``folders.csv``, in the viewer's ``class_frames.csv`` format."""
    with open(path, 'w', newline='') as fh:
        writer = csv.writer(fh, lineterminator='\n')
        writer.writerow(FOLDERS_COLUMNS)
        for sample in samples:
            name = (f"{sample['set']} | {sample['sequence']} | "
                    f"{sample['frame_id']} | {sample['pick']}")
            writer.writerow([sample['rank'], name, ''])


def export_ply(cb_dir: str, data_root: str,
               progress: Optional[Callable[[str], None]] = None) -> str:
    """Write the PLY views of every sample frame; returns ``<cb_dir>/ply``.

    ``cb_dir`` is the output folder of ``center_boundary.py``. ``data_root``
    is the folder of the dataset (``data/dso``): it is only used to refuse an
    output folder under it. The layout and the files are described in the
    module docstring. In this order:

    1. ``ensure_outside_data`` on ``cb_dir`` and on ``<cb_dir>/ply`` (a link
       there that leads into the data is refused too) raises ``ValueError``,
       before anything is read;
    2. a ``ply/`` that holds anything raises ``FileExistsError``;
    3. ``meta.json``, ``splits.tsv`` and the sidecars are checked, and the
       source PLYs must exist (``FileNotFoundError`` or ``ValueError``);
    4. the frames are written one by one, each in a folder of its own, and
       ``views.tsv`` and ``folders.csv`` last.

    Nothing is written before step 4, and the source PLYs are only read.
    ``progress``, when given, is called with a line per frame and a last one.
    """
    ply_dir = osp.join(cb_dir, PLY_DIR)
    CB.ensure_outside_data(cb_dir, data_root)
    CB.ensure_outside_data(ply_dir, data_root)
    _ensure_free(ply_dir)
    run = _read_run(cb_dir)
    meta, splits = run['meta'], run['splits']
    samples, sources = meta['samples'], run['sources']
    names = CB.view_names([split['name'] for split in splits])
    cells = _view_cells(meta, splits)
    say = progress or (lambda line: None)

    os.makedirs(ply_dir, exist_ok=True)
    counts, size = [], 0
    for index, (sample, source) in enumerate(zip(samples, sources), start=1):
        folder = osp.join(ply_dir, CB.sidecar_name(sample))
        os.mkdir(folder)
        arrays = _load_sidecar(osp.join(cb_dir, sample['sidecar']),
                               ('label', 'region', 'outcome'))
        for number, name in enumerate(names):
            path = osp.join(folder, name + '.ply')
            write_view_ply(source, path, view_rgb(number, arrays))
            size += osp.getsize(path)
        counts.append([outcome_counts(row) for row in arrays['outcome']])
        say(f'{index}/{len(samples)} {osp.basename(folder)}: {len(names)} '
            f'files, {size / 1e6:.0f} MB so far')
    _write_views_tsv(osp.join(ply_dir, 'views.tsv'), samples, cells, counts)
    _write_folders_csv(osp.join(ply_dir, 'folders.csv'), samples)
    say(f'{len(samples) * len(names)} PLY files ({size / 1e9:.2f} GB), '
        f'views.tsv and folders.csv in {ply_dir}')
    return ply_dir


# ------------------------------------------------------------ command line
def _parse_args(argv: Optional[List[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Export the sample frames of the center/boundary '
                    'analysis for the class-frame viewer.')
    commands = parser.add_subparsers(dest='command', required=True,
                                     metavar='command')
    ply = commands.add_parser(
        'ply', help='one folder per sample frame and one PLY per view',
        description='Write CB_DIR/ply/: for each sample frame a folder of '
                    'PLY files (ground truth, region, flat MSP and one per '
                    'split), each the source PLY of the frame with only the '
                    'colours replaced, and views.tsv and folders.csv. Run it '
                    'from the repo root.')
    ply.add_argument('cb_dir', nargs='?', default=DEFAULT_CB_DIR,
                     help='the output folder of center_boundary.py '
                          '(default: %(default)s)')
    ply.add_argument('--data-root', default=CB.DATA_ROOT,
                     help='the dataset folder, only used to refuse an output '
                          'folder under it (default: %(default)s)')
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """The command line. Only ``ply`` exists: see ``export_ply``.

    It prints a line per frame and a last one, then the viewer command, and
    returns 0.
    """
    args = _parse_args(argv)
    ply_dir = export_ply(args.cb_dir, args.data_root,
                         progress=lambda line: print(line, flush=True))
    print('view it, from a checkout of origin/mac-visualization (copy the '
          'folder there first):', flush=True)
    print(f'  python3 view_class_frames.py 1 --frames-dir {ply_dir} '
          f"--csv {osp.join(ply_dir, 'folders.csv')}", flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
