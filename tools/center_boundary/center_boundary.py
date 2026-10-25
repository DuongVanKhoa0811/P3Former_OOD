"""Per-frame primitives of the center/boundary analysis.

For every frame the analysis has two inputs: the logits that the model dumped
(one npz per frame, float16 [N, 24]) and the annotation PLY that the model
scored. The dump holds no coordinates, so the PLY supplies them. This module
holds what is computed for one frame:

* ``check_alignment``: the dump and the PLY describe the same points. Any
  mismatch is fatal, a NaN or infinite logit included, since it would land in a
  histogram bin as a most-OOD score without any error.
* ``eval_labels``: the evaluation label of every point, used only by the
  boundary rule: its train id 0-23 for an ID point, 24 for OOD (Stop and
  Others share one label) and 25 for ignored.
* ``edge_distance``: the 3D distance from every point to the nearest point of
  the frame with another evaluation label, capped at 3 m. Every point of the
  frame takes part, ignored points included.
* ``regions_and_bands``: the region (boundary when the distance is under
  0.5 m, otherwise center) and the distance band of every point.
* ``frame_scores``: the scores of every point, in float64 so that confident
  points keep their precision. A higher score means more OOD.

  * u = 1 - max_c p_c, flat MSP, computed as the sum of the other classes'
    probabilities.
  * Energy = -logsumexp(z), flat Energy with T = 1.
  * g = min(P_A, P_B) for each two-group split, the split's Group MSP, with
    P_A and P_B each summed over their own side's probabilities, never taken as
    1 minus the other.

Two small helpers go with them: ``label_lut`` reads the raw id -> train id map
from the dataset config, and ``slug`` turns a sequence name into a folder name.

The analysis covers the two-group splits whose Group scores beat the flat
scores on every set, and the sweep logs say which they are:

* ``sweep_logs`` names the two sweep logs of a set;
* ``robust_splits`` reads the six logs and lists the splits with an
  improvement above 0 on Cetran, Test and Test + Cetran, the best worst-case
  improvement first;
* ``split_masks`` turns the list into the class masks that ``frame_scores``
  takes, and ``write_splits_tsv`` / ``read_splits_tsv`` save and load it as
  ``splits.tsv``.

The tool runs many worker processes, so each keeps its math libraries to one
thread. The settings below come before numpy is imported.
"""
import os

for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_name, '1')

import os.path as osp  # noqa: E402
import sys  # noqa: E402
from typing import Dict, List, Mapping, Tuple  # noqa: E402

_REPO_ROOT = osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path.insert(0, _REPO_ROOT)

import numpy as np  # noqa: E402
from mmengine.config import Config  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
import summarize_hierarchy_ablation as sha  # noqa: E402
from sweep_bipartitions import CLASSES, canonical  # noqa: E402
from sweep_bipartitions import partition_name, subsets_to_mask  # noqa: E402

OOD_RAW_IDS = (17, 28)  # raw ids of Stop and Others, the OOD classes
IGNORE_INDEX = 24  # the train id that the label map gives to ignored raw ids
OOD_LABEL = 24  # evaluation labels: 0-23 ID, 24 OOD, 25 ignored
IGNORED_LABEL = 25
CAP = 3.0  # edge distances are capped at 3 m
REGION_CUT = 0.5  # boundary below this distance, center at or above it
BAND_EDGES = (0.25, 0.5, 1.0, 2.0)
BAND_NAMES = ('0-0.25', '0.25-0.5', '0.5-1', '1-2', '2+')
LABEL_CFG = 'configs/_base_/datasets/dso_panoptic_lpmix.py'

# The folder suffix of each set's sweep logs under the dump root:
# bipartitions<sfx>/ and singletons<sfx>/.
SET_LOG_SUFFIX = {'cetran': '', 'test': '_test', 'test_cetran': '_test_cetran'}
# The baselines left out of a split's improvement, which is the mean over the
# Group scores of the others (msp, energy, entropy). That is the ranking of
# summarize_hierarchy_ablation.py with --family group --exclude odin, a tool
# that always drops MaxLogit too.
IMPROVEMENT_EXCLUDE = ('maxlogit', 'odin')
SPLITS_COLUMNS = (('rank', 'name', 'ids_A', 'names_A')
                  + tuple(f'improvement_{key}' for key in SET_LOG_SUFFIX)
                  + ('worst', ))

_CHUNK = 65536  # points per chunk in frame_scores


class AlignmentError(ValueError):
    """A logit dump does not line up with its PLY."""


# ------------------------------------------------------------------ labels
def slug(text: str) -> str:
    """A folder-friendly name: parentheses become spaces, white space '-'.

    '(2024-04-29) One-North Route 2 Day' gives
    '2024-04-29-One-North-Route-2-Day'. This is the rule of the viewer's
    ``pick_class_frames.py``.
    """
    return '-'.join(text.replace('(', ' ').replace(')', ' ').split())


def label_lut(cfg_path: str = LABEL_CFG) -> np.ndarray:
    """Raw semantic id -> train id, int64 [256], from the dataset config.

    It reproduces ``_DSODataset.get_seg_label_mapping``: a raw id that the
    config does not list maps to 24 (ignore). A relative ``cfg_path`` is
    relative to the repo root, so the map does not depend on the working
    directory; an absolute one is used as it is.
    """
    cfg = Config.fromfile(osp.join(_REPO_ROOT, cfg_path))
    lut = np.full(cfg.metainfo['max_label'] + 1, IGNORE_INDEX, dtype=np.int64)
    for raw_id, train_id in cfg.labels_map.items():
        lut[raw_id] = train_id
    return lut


def check_alignment(dump: Mapping[str, np.ndarray], ply: np.ndarray,
                    lut: np.ndarray, ply_path: str, sample_id: str) -> None:
    """Raise ``AlignmentError`` unless the dump describes the PLY's points.

    ``dump`` holds ``logits``, ``ood``, ``valid``, ``mapped`` and
    ``lidar_path``; ``ply`` is the structured array of ``read_dso_ply``;
    ``ply_path`` is the path that the info pkl gives for this frame. The checks
    run in this order, and each message starts with ``<sample_id>: <check>``
    and names no other check:

    * ``points``: every per-point array of the dump has the PLY's length;
    * ``logits``: every logit is finite;
    * ``mapped``: it equals the label map applied to the PLY's semantic ids;
    * ``ood``: it equals "the semantic id is 17 or 28";
    * ``valid``: it equals ``(mapped != 24) | ood``;
    * ``lidar_path``: it names the same file as ``ply_path``.
    """
    arrays = {k: dump[k] for k in ('logits', 'ood', 'valid', 'mapped')}
    n = len(ply)
    short = [f'{k} has {len(a)}' for k, a in arrays.items() if len(a) != n]
    if short:
        raise AlignmentError(
            f"{sample_id}: points differ, {ply_path} has {n} but the dump's "
            f"{' and '.join(short)}")
    finite = np.isfinite(arrays['logits'])
    if not finite.all():
        bad = np.flatnonzero(~finite.all(axis=1))
        raise AlignmentError(
            f'{sample_id}: logits are not all finite, NaN or infinite values '
            f'in {bad.size} of {n} rows, the first row is {bad[0]}')
    mapped, ood, valid = arrays['mapped'], arrays['ood'], arrays['valid']
    semantic = ply['semantic']
    _require_same(sample_id, 'mapped', mapped, lut[semantic],
                  "the label map applied to the PLY's semantic ids")
    _require_same(sample_id, 'ood', ood, np.isin(semantic, OOD_RAW_IDS),
                  "'the PLY's semantic id is 17 or 28'")
    _require_same(sample_id, 'valid', valid, (mapped != IGNORE_INDEX) | ood,
                  "'not ignored, or OOD'")
    dump_path = str(dump['lidar_path'])
    if osp.normpath(dump_path) != osp.normpath(ply_path):
        raise AlignmentError(
            f"{sample_id}: lidar_path differs, the dump has '{dump_path}' "
            f"and the info pkl has '{ply_path}'")


def _require_same(sample_id: str, check: str, actual: np.ndarray,
                  expected: np.ndarray, rule: str) -> None:
    """Raise ``AlignmentError`` for the first point where the arrays differ."""
    bad = np.flatnonzero(actual != expected)
    if bad.size:
        i = bad[0]
        raise AlignmentError(
            f'{sample_id}: {check} differs from {rule} in {bad.size} of '
            f'{len(expected)} entries, the first at index {i} (the dump has '
            f'{actual[i]}, expected {expected[i]})')


def eval_labels(mapped: np.ndarray, ood: np.ndarray) -> np.ndarray:
    """Evaluation label of every point, uint8: 0-23 ID, 24 OOD, 25 ignored.

    An OOD point is labelled 24 whatever its train id, an ID point keeps its
    train id, and every other point (train id 24 and not OOD) is ignored.
    """
    labels = np.where(mapped != IGNORE_INDEX, mapped, IGNORED_LABEL)
    labels = labels.astype(np.uint8)
    labels[np.asarray(ood, dtype=bool)] = OOD_LABEL
    return labels


# ---------------------------------------------------------------- geometry
def edge_distance(xyz: np.ndarray, labels: np.ndarray,
                  cap: float = CAP) -> np.ndarray:
    """3D distance to the nearest point with another label, capped, float32.

    For each label present, one ``cKDTree`` is built over the points of all
    other labels, and only that label's points query it. A point with no point
    of another label within ``cap`` gets ``cap``, and so does every point of a
    frame with a single label.

    The trees use the sliding-midpoint split with uncompacted nodes. The
    answers are the same exact nearest-neighbour distances as with scipy's
    default trees, and the function runs about 2.3 times faster on a LiDAR
    frame.
    """
    xyz = np.ascontiguousarray(xyz, dtype=np.float64)
    dist = np.full(len(xyz), cap, dtype=np.float64)
    for label in np.unique(labels):
        mine = labels == label
        others = ~mine
        if not others.any():
            continue
        tree = cKDTree(xyz[others], balanced_tree=False, compact_nodes=False)
        found, _ = tree.query(xyz[mine], k=1, distance_upper_bound=cap)
        dist[mine] = np.minimum(found, cap)  # inf (nothing within cap) -> cap
    return dist.astype(np.float32)


def regions_and_bands(d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Region (0 center, 1 boundary) and distance band (0-4), both uint8.

    A point is boundary when its edge distance is under ``REGION_CUT``, so
    d = 0.5 m is center. The bands are [0, 0.25), [0.25, 0.5), [0.5, 1),
    [1, 2) and 2 m or more, named in ``BAND_NAMES``.
    """
    region = (d < REGION_CUT).astype(np.uint8)
    band = np.searchsorted(BAND_EDGES, d, side='right').astype(np.uint8)
    return region, band


# ------------------------------------------------------------------ scores
def frame_scores(logits16: np.ndarray, a_masks: np.ndarray) -> np.ndarray:
    """The scores of every point of a frame, float64 [2 + S, N].

    Row 0 is u (flat MSP), row 1 is Energy and row 2 + k is g, the Group MSP
    of split k. ``logits16`` is the dump's float16 [N, 24], and ``a_masks`` is
    bool [S, 24], True for the classes of side A of each split. A higher score
    means more OOD.

    Everything is computed from the logits upcast to float64, in chunks of
    65,536 points to bound the memory. With m the row maximum, e = exp(z - m),
    s the sum of e and p = e / s:

    * u is the sum of p over all classes but the most probable one, so a
      confident point keeps the precision that 1 - max p would lose;
    * Energy is -(m + log s);
    * g is min(P_A, P_B), with P_A the sum of p over side A and P_B the sum
      over side B, each its own sum.
    """
    n = logits16.shape[0]
    side_a = np.ascontiguousarray(a_masks.T, dtype=np.float64)  # [24, S]
    side_b = 1.0 - side_a
    out = np.empty((2 + len(a_masks), n), dtype=np.float64)
    for start in range(0, n, _CHUNK):
        stop = min(start + _CHUNK, n)
        p = logits16[start:stop].astype(np.float64)
        top = p.max(axis=1, keepdims=True)  # m
        p -= top
        np.exp(p, out=p)  # e
        total = p.sum(axis=1, keepdims=True)  # s
        p /= total  # p
        out[2:, start:stop] = np.minimum(p @ side_a, p @ side_b).T
        p[np.arange(stop - start), p.argmax(axis=1)] = 0.0
        out[0, start:stop] = p.sum(axis=1)
        out[1, start:stop] = -(top[:, 0] + np.log(total[:, 0]))
    return out


# ------------------------------------------------------------------ splits
def sweep_logs(dump_root: str, set_key: str) -> List[str]:
    """The two sweep logs of a set: the single-class one, then the random one.

    ``set_key`` is ``'cetran'``, ``'test'`` or ``'test_cetran'``, and the logs
    are ``<dump_root>/singletons<sfx>/bipartitions.log`` and
    ``<dump_root>/bipartitions<sfx>/bipartitions.log`` with ``<sfx>`` from
    ``SET_LOG_SUFFIX``. The order matters: ``parse_logs`` lets a later log's
    row replace an earlier one's, so the random sweep's row wins for a split
    that both logs hold. A missing log raises ``FileNotFoundError`` naming it.
    """
    if set_key not in SET_LOG_SUFFIX:
        raise ValueError(f'unknown set {set_key!r}, expected one of '
                         f'{list(SET_LOG_SUFFIX)}')
    suffix = SET_LOG_SUFFIX[set_key]
    paths = [osp.join(dump_root, kind + suffix, 'bipartitions.log')
             for kind in ('singletons', 'bipartitions')]
    missing = [path for path in paths if not osp.isfile(path)]
    if missing:
        raise FileNotFoundError('sweep log not found: ' + ', '.join(missing))
    return paths


def _group_improvements(summary: Mapping, logs: List[str]) -> Dict[str, float]:
    """Split name -> improvement of its Group scores, from ``summarise``.

    Only splits with Group rows are listed. A split must have them for every
    baseline that the improvement averages over, or a damaged log would shift
    the mean without a word.
    """
    needed = {b for b in sha.BASELINES if b not in IMPROVEMENT_EXCLUDE}
    improvement = {}
    for name, entry in summary.items():
        if 'group' not in entry:
            continue
        have = set(entry['group']['deltas'])
        if have != needed:
            raise ValueError(
                f'split {name} has Group rows for {sorted(have)} in '
                f'{" + ".join(logs)}, expected {sorted(needed)}')
        improvement[name] = sha._improvement(entry['group']['mean'])
    return improvement


def _split_record(name: str, improvement: Dict[str, float]) -> Dict:
    """The record of the split ``name`` (``'s0.1.3'``) with its improvements.

    The name must be the one that ``tools/sweep_bipartitions.py`` gives a
    split: ``s`` and the ids of the smaller side (``canonical``), sorted and
    joined by ``.``, every id one of the 24 classes. Otherwise ``ValueError``.
    ``worst`` is the smallest improvement over the sets.
    """
    try:
        ids = tuple(int(x) for x in name[1:].split('.'))
        valid = (name == partition_name(ids) and ids == canonical(ids)
                 and all(0 <= c < len(CLASSES) for c in ids))
    except ValueError:  # not integers, or canonical refuses the subset
        valid = False
    if not valid:
        raise ValueError(
            f"'{name}' is not the name of a split of the {len(CLASSES)} "
            "classes: 's' and the sorted class ids of the smaller side, "
            "joined by '.', e.g. 's0.1.3'")
    return dict(name=name, ids=ids, names=tuple(CLASSES[c] for c in ids),
                improvement=dict(improvement),
                worst=min(improvement.values()))


def robust_splits(dump_root: str) -> List[Dict]:
    """The splits whose Group scores beat the flat scores on every set.

    For each set in ``SET_LOG_SUFFIX``, the two sweep logs are read with
    ``parse_logs`` and a split's improvement is ``_improvement`` of its
    Group-family mean from ``summarise(rows, exclude=IMPROVEMENT_EXCLUDE)``.
    A split is kept when it is in the logs of all three sets with an
    improvement above 0 on each. The list is ordered by the worst of the three
    improvements, highest first, and by name for equal values.

    Each item has ``name`` (``'s0.1.3'``), ``ids`` (tuple of the class ids of
    side A), ``names`` (tuple of their class names), ``improvement`` (a dict
    over the sets) and ``worst``.

    Three things raise an error rather than being skipped: a missing log, a
    split with some of its Group rows missing from a log, and a kept split
    whose name is not a canonical split name (``ValueError``).
    """
    per_set = {}
    for set_key in SET_LOG_SUFFIX:
        logs = sweep_logs(dump_root, set_key)
        _, summary = sha.summarise(sha.parse_logs(logs),
                                   exclude=set(IMPROVEMENT_EXCLUDE))
        per_set[set_key] = _group_improvements(summary, logs)
    kept = [name for name in per_set['cetran']
            if all(per_set[key].get(name, 0.0) > 0 for key in per_set)]
    splits = [_split_record(name, {key: per_set[key][name] for key in per_set})
              for name in kept]
    splits.sort(key=lambda split: (-split['worst'], split['name']))
    return splits


def split_masks(splits: List[Dict]) -> np.ndarray:
    """Side A of every split as a bool [S, 24] mask, for ``frame_scores``."""
    return subsets_to_mask([split['ids'] for split in splits])


def write_splits_tsv(path: str, splits: List[Dict]) -> None:
    """Write the splits as ``splits.tsv``, tab-separated, one row per split.

    The columns are ``SPLITS_COLUMNS``: the rank (from 1), the name, the ids
    joined by ``.``, the class names joined by ``, ``, the improvement on each
    set and the worst of them. Floats use ``%.4f``.
    """
    with open(path, 'w') as fh:
        fh.write('\t'.join(SPLITS_COLUMNS) + '\n')
        for rank, split in enumerate(splits, start=1):
            cells = [str(rank), split['name'],
                     '.'.join(str(c) for c in split['ids']),
                     ', '.join(split['names'])]
            cells += [f"{split['improvement'][key]:.4f}"
                      for key in SET_LOG_SUFFIX]
            cells.append(f"{split['worst']:.4f}")
            fh.write('\t'.join(cells) + '\n')


def read_splits_tsv(path: str) -> List[Dict]:
    """Read a ``splits.tsv`` back into the items that ``robust_splits`` gives.

    The numbers are those of the file, so the improvements have 4 decimals.
    The row order is the score order of the later steps, so the ranks must run
    1, 2, 3, ... down the file. A file with another header, a row of another
    width, a row out of rank order, or a row whose name, ids and class names
    disagree raises ``ValueError``.
    """
    with open(path) as fh:
        lines = [line for line in fh.read().splitlines() if line.strip()]
    header = '\t'.join(SPLITS_COLUMNS)
    if not lines or lines[0] != header:
        raise ValueError(f'{path} is not a splits.tsv: its first line should '
                         f'be the header {header!r}')
    splits = []
    for line in lines[1:]:
        cells = line.split('\t')
        if len(cells) != len(SPLITS_COLUMNS):
            raise ValueError(f'{path}: a row has {len(cells)} columns, '
                             f'expected {len(SPLITS_COLUMNS)}: {line!r}')
        rank, name, ids, names = cells[:4]
        if rank != str(len(splits) + 1):
            raise ValueError(f'{path}: row {len(splits) + 1} has rank '
                             f'{rank}, the rows must run in rank order')
        improvement = dict(zip(SET_LOG_SUFFIX,
                               (float(x) for x in cells[4:-1])))
        split = _split_record(name, improvement)
        expected = ('.'.join(str(c) for c in split['ids']),
                    ', '.join(split['names']))
        if (ids, names) != expected:
            raise ValueError(f"{path}: the ids '{ids}' and the classes "
                             f"'{names}' do not belong to the name '{name}'")
        split['worst'] = float(cells[-1])
        splits.append(split)
    return splits
