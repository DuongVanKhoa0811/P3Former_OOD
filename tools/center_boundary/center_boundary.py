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

The pass over the two dumps adds every frame to fixed fine histograms (the
bins of ``center_boundary_stats``), and the histograms are all that the later
steps read:

* ``list_frames`` pairs each logit dump with its PLY and its info-pkl entry
  and numbers the blocks of 50 frames that the bootstrap resamples;
* ``analyse_frame`` is the work for one frame, from its files to its scores,
  in one place. It is a plain function, so the pool workers and any other
  caller use the same code;
* ``frame_histogram`` counts the valid points of such a frame in the fine
  bins, by label and distance band, and counts the Energy values that fall
  outside their bins;
* ``accumulate`` runs both for every block in a pool of forked worker
  processes (``_pool``, which the bootstrap of ``summarise`` and
  ``write_sidecars`` use too) and collects the histograms per block (by
  region) and per set (by band), with the counts of every frame. A worker that
  dies (killed for lack of memory, or a crash) raises ``BrokenProcessPool`` in
  the parent, and any other error of a frame names the frame. After an error
  the blocks not yet started are cancelled, the error is named through
  ``progress`` at once, and it is raised once the blocks already running have
  finished;
* ``save_hist`` and ``load_hist`` keep that result as ``hist.npz``.

The results come from the histograms alone:

* ``set_hists`` adds the blocks of each set (Test, Cetran, and the two
  together) into histograms by region and by distance band;
* ``summarise`` writes the three tables of the analysis. ``metrics.tsv``
  holds AUROC, AP, FPR@95, both KL divergences and J for every set, score and
  subset of points (all, center, boundary and each distance band).
  ``bootstrap.tsv`` holds the center-minus-boundary differences of J and AUROC
  with their block-bootstrap intervals and the verdict on the set.
  ``verdict.tsv`` holds the verdict on each score. It also returns the tau95
  thresholds and the coarse bins that the later steps use.

The sample frames come last. They are chosen from the labels alone, before any
score is looked at, and each gets a sidecar once ``summarise`` has fixed the
thresholds:

* ``frame_table`` lists the frames of an accumulated result with their OOD
  counts, and ``select_samples`` picks from that table: in each sequence the
  frame with the most OOD points and the median frame, then the preview
  frames;
* ``largest_ood_object`` and ``closeup_window`` find the object that a
  sample's close-up views are centred on, and the window around it;
* ``outcome_codes`` says which points a prediction view got right or wrong
  (true or false positive or negative), ``prediction_views`` names the 1 + S
  views that have an outcome (the sidecar's ``prediction_views``),
  ``view_names`` the 3 + S PLY files of a frame, and ``sidecar_name`` names a
  sample's file;
* ``write_sidecars`` writes ``samples/<rank>_<sequence>_<frame>.npz`` for
  every sample: the points, labels, distances, regions, scores and the outcome
  of every prediction view, which the PLY files and the website draw from. It
  takes each frame's arrays from ``analyse_frame``.

The tool runs many worker processes, so each keeps its math libraries to one
thread. The settings below come before numpy is imported.
"""
import os

for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_name, '1')

import contextlib  # noqa: E402
import multiprocessing  # noqa: E402
import os.path as osp  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from typing import Callable, Dict, Iterator, List, Mapping  # noqa: E402
from typing import Optional, Sequence, Tuple  # noqa: E402

_REPO_ROOT = osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path.insert(0, _REPO_ROOT)

import numpy as np  # noqa: E402
from mmengine.config import Config  # noqa: E402
from scipy.sparse import coo_matrix  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
import center_boundary_stats as S  # noqa: E402
import summarize_hierarchy_ablation as sha  # noqa: E402
from sweep_bipartitions import CLASSES, canonical  # noqa: E402
from sweep_bipartitions import partition_name, subsets_to_mask  # noqa: E402
# The import pulls in mmcv, mmdet3d and torch (about 1.2 GB of resident
# memory). It stays at module level, so that the parent imports it once before
# the pool forks, and the workers share those pages instead of each importing
# its own copy.
from datasets.transforms.dso_loading import read_dso_ply  # noqa: E402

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

# The two sets of the analysis, in the order of every per-set axis, Test first.
# Test + Cetran is not a third set: it is their sum. Each set's logit dump is a
# folder of the dump root, and its info pkl is a file of the data root.
SETS = ('test', 'cetran')
SET_SOURCES = {'test': ('logits_test', 'dso_infos_test.pkl'),
               'cetran': ('logits', 'dso_infos_cetran.pkl')}
# The keys of the dict that accumulate() returns and hist.npz stores.
HIST_KEYS = ('score_names', 'limit', 'block_hist', 'band_hist', 'energy_out',
             'block_set', 'block_sequence', 'block_first', 'block_last',
             'frame_set', 'frame_index', 'frame_block', 'frame_sample_id',
             'frame_n_points', 'frame_n_id', 'frame_n_ood', 'frame_n_ignored',
             'frame_n_boundary_id', 'frame_n_boundary_ood', 'frame_seconds')

# The sets of the tables: Test, Cetran, and Test + Cetran, their sum. Only the
# first two vote on a score. The subsets of a set's points that each table row
# covers: all of them, the center points, the boundary points, and the points
# of one distance band.
SET_KEYS = ('test', 'cetran', 'test_cetran')
SUBSETS = ('all', 'center', 'boundary', *BAND_NAMES)
METRICS_COLUMNS = ('set', 'score', 'subset', 'n_id', 'n_ood', 'auroc', 'ap',
                   'fpr95', 'kl_id_ood', 'kl_ood_id', 'j')
BOOTSTRAP_COLUMNS = ('set', 'score', 'dj', 'dj_lo', 'dj_hi', 'dauroc',
                     'dauroc_lo', 'dauroc_hi', 'set_verdict')
VERDICT_COLUMNS = ('score', 'test', 'cetran', 'test_cetran', 'verdict')
# AUROC, AP and FPR@95 are written in percent, the KLs and J in nats, and the
# difference of AUROC in percentage points.
_TABLE_FORMATS = dict(
    auroc='%.4f', ap='%.4f', fpr95='%.4f', kl_id_ood='%.6f', kl_ood_id='%.6f',
    j='%.6f', dj='%.6f', dj_lo='%.6f', dj_hi='%.6f', dauroc='%.4f',
    dauroc_lo='%.4f', dauroc_hi='%.4f')

# The sample frames are chosen from the labels alone. Each sequence gives its
# frame with the most OOD points and its median frame among those with at
# least MEDIAN_MIN_OOD, and the two frames of the 2026-10-23 preview are added.
PREVIEW_FRAMES = ('(2024-04-29) One-North Route 2 Day/00000570',
                  '(2026-02-04) Cetran Run AM/00001441')
MEDIAN_MIN_OOD = 1000
# A sample's close-up window is centred on its largest OOD object: OOD points
# are joined when they are at most OBJECT_RADIUS metres apart (a pair exactly
# that far apart is joined), and an object is a chain of joined points. The
# window's half-size is at least MIN_HALF, and HALF_PAD more than half the
# object's horizontal extent.
OBJECT_RADIUS = 0.6
MIN_HALF = 8.0
HALF_PAD = 2.0
# A sidecar stores g and u as log10 of at least this, so a score of exactly 0
# stays finite.
LOG_FLOOR = 1e-300
# What a prediction view says about a point: ignored points are not scored, and
# a scored point is a true or false positive or negative.
IGNORED, TN, TP, FP, FN = 0, 1, 2, 3, 4
COLOURS = {'id': '#2CA02C', 'ood': '#1A5FD0', 'ignored': '#BDBDBD',
           'id_boundary': '#FF8C00', 'ood_boundary': '#D61AD6',
           'fp': '#E41A1C', 'fn': '#E6AB02'}

_CHUNK = 65536  # points per chunk in frame_scores
_INT32_LIMIT = 2 ** 31  # block_hist is int32: a count must stay below this


class AlignmentError(ValueError):
    """A logit dump does not line up with its PLY."""


class SampleError(ValueError):
    """A sample frame cannot give a sidecar: it does not fit its row."""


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
    ``ply_path`` is
    ``os.path.join(data_root, entry['lidar_points']['lidar_path'])``, the
    ``data/dso/...`` form that the dump's own ``lidar_path`` stores. The checks
    run in this order, and each message starts with ``<sample_id>: <check>``
    and names no later check:

    * ``points``: every per-point array of the dump has the PLY's length;
    * ``logits``: every logit is finite;
    * ``mapped``: it equals the label map applied to the PLY's semantic ids;
    * ``ood``: it equals "the semantic id is 17 or 28";
    * ``valid``: it equals ``(mapped != 24) | ood``;
    * ``lidar_path``: it names the same file as ``ply_path``. The two are
      compared by real path (``os.path.realpath``), not by spelling, so a
      relative and an absolute path to one file agree, and so do a symlink and
      its target. A relative path is read from the working directory, which is
      the repo root as everywhere in this tool.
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
    if osp.realpath(dump_path) != osp.realpath(ply_path):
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


# ------------------------------------------------------------------ frames
def list_frames(dump_root: str, data_root: str,
                limit: Optional[int] = None) -> List[Dict]:
    """The frames of both sets, Test first, each set in info-pkl order.

    A set's dump is the folder ``SET_SOURCES[set][0]`` of ``dump_root``, with
    one ``*.npz`` per frame, and its info pkl is the file
    ``SET_SOURCES[set][1]`` of ``data_root``. Frame i of the pkl goes with the
    i-th of the sorted npz files; ``check_alignment`` verifies that pairing
    frame by frame. Each item has:

    * ``set`` (``'test'`` or ``'cetran'``) and ``index``, the position of the
      frame within its set;
    * ``npz``, the dump file, and ``ply``, the annotation PLY:
      ``os.path.join(data_root, entry['lidar_points']['lidar_path'])``;
    * ``sequence``, the PLY's folder name, ``frame_id``, its file stem, and
      ``sample_id``, ``<sequence>/<frame_id>``;
    * ``block``: the number of its block of 50 frames (``assign_blocks``),
      counted over both sets, so that Test's blocks come first. A block never
      crosses a sequence or a set.

    ``limit`` keeps the first ``limit // 2`` frames of each set, for a smoke
    run, and numbers the blocks of the frames it keeps. It is at least 2, and
    each set needs that many frames. Without a limit, a dump whose number of
    npz files differs from its pkl's number of frames raises ``ValueError``,
    and a dump folder that does not exist ``FileNotFoundError``.
    """
    if limit is not None and limit < 2:
        raise ValueError(
            f'limit must be at least 2, one frame of each set, got {limit}')
    frames = []
    n_blocks = 0
    for set_key in SETS:
        folder, pkl = SET_SOURCES[set_key]
        dump_dir = osp.join(dump_root, folder)
        if not osp.isdir(dump_dir):
            raise FileNotFoundError(
                f'{set_key}: the dump folder {dump_dir} does not exist')
        npz = sorted(name for name in os.listdir(dump_dir)
                     if name.endswith('.npz'))
        with open(osp.join(data_root, pkl), 'rb') as fh:
            entries = pickle.load(fh)['data_list']
        if limit is None:
            if len(npz) != len(entries):
                raise ValueError(
                    f'{set_key}: the dump {dump_dir} has {len(npz)} npz files '
                    f'but {pkl} lists {len(entries)} frames')
            n = len(entries)
        else:
            n = limit // 2
            if min(len(npz), len(entries)) < n:
                raise ValueError(
                    f'limit {limit} needs {n} frames of {set_key}, but the '
                    f'dump {dump_dir} has {len(npz)} npz files and {pkl} '
                    f'lists {len(entries)} frames')
        first = len(frames)
        for index in range(n):
            ply = osp.join(data_root,
                           entries[index]['lidar_points']['lidar_path'])
            sequence = osp.basename(osp.dirname(ply))
            frame_id = osp.splitext(osp.basename(ply))[0]
            frames.append(dict(
                set=set_key, index=index, npz=osp.join(dump_dir, npz[index]),
                ply=ply, sample_id=f'{sequence}/{frame_id}',
                sequence=sequence, frame_id=frame_id))
        blocks = S.assign_blocks([f['sequence'] for f in frames[first:]])
        for frame, block in zip(frames[first:], blocks):
            frame['block'] = n_blocks + int(block)
        n_blocks += int(blocks.max()) + 1 if len(blocks) else 0
    return frames


def analyse_frame(frame: Dict, lut: np.ndarray,
                  masks: np.ndarray) -> Dict[str, np.ndarray]:
    """Everything the analysis needs from one frame, from its files.

    ``frame`` is an item of ``list_frames``, ``lut`` the map of ``label_lut``
    and ``masks`` the side-A masks of ``split_masks``. It reads the dump and
    the PLY (only read), runs ``check_alignment``, which raises
    ``AlignmentError`` for a frame that does not line up, and then computes
    ``eval_labels``, ``edge_distance`` over all the points,
    ``regions_and_bands`` and ``frame_scores``. The result holds, for the N
    points of the frame:

    * ``xyz``: float32 [N, 3];
    * ``labels``: uint8 [N], the evaluation labels (24 OOD, 25 ignored);
    * ``d``: float32 [N], the edge distance in metres, at most 3;
    * ``region`` and ``band``: uint8 [N], see ``regions_and_bands``;
    * ``valid``: bool [N], the points that count in a metric (not ignored);
    * ``scores``: float64 [2 + S, N], see ``frame_scores``.

    It keeps no state, so a pool worker and any other caller can use it.
    """
    # The file is opened here, not by np.load(path): numpy 1.24 gives its own
    # handle to NpzFile before zipfile checks the file, so a truncated npz
    # would leave that handle open.
    with open(frame['npz'], 'rb') as fh, np.load(fh) as npz:
        dump = {key: npz[key] for key in npz.files}
    ply = read_dso_ply(frame['ply'])
    check_alignment(dump, ply, lut, frame['ply'], frame['sample_id'])
    xyz = np.stack([ply['x'], ply['y'], ply['z']], axis=1)
    labels = eval_labels(dump['mapped'], dump['ood'])
    d = edge_distance(xyz, labels)
    region, band = regions_and_bands(d)
    return dict(xyz=xyz, labels=labels, d=d, region=region, band=band,
                valid=labels != IGNORED_LABEL,
                scores=frame_scores(dump['logits'], masks))


def frame_histogram(data: Dict[str, np.ndarray],
                    axis: Dict[str, object]) -> Tuple[np.ndarray, int]:
    """Count the valid points of an analysed frame in the fine bins.

    ``data`` is the result of ``analyse_frame`` and ``axis`` the score axis of
    ``center_boundary_stats.score_axis``. Returns ``(hist, energy_out)``:

    * ``hist``, int64 [2 (ID, OOD), 5 (distance band), B], with the bins of
      all the scores one after the other, as ``axis['offsets']`` lays them
      out. Each valid point is counted once in every score;
    * ``energy_out``, the number of valid Energy values outside the Energy
      bins. ``bin_index`` clips them silently into the end bins, so they are
      counted here before they are binned.
    """
    valid = data['valid']
    n_band = len(BAND_NAMES)
    base = ((data['labels'][valid] == OOD_LABEL).astype(np.int64) * n_band
            + data['band'][valid])  # the (label, band) cell of each point
    offsets = axis['offsets']
    hist = np.zeros((2, n_band, int(offsets[-1])), dtype=np.int64)
    energy_out = 0
    for k, kind in enumerate(axis['kinds']):
        edges = S.fine_edges(kind)
        values = data['scores'][k][valid]
        if kind == 'energy':
            energy_out += int(np.count_nonzero(
                (values < edges[0]) | (values > edges[-1])))
        n_bins = len(edges) - 1
        cell = S.bin_index(values, edges)
        cell += base * n_bins  # one flat index per (label, band, bin)
        counts = np.bincount(cell, minlength=2 * n_band * n_bins)
        hist[:, :, offsets[k]:offsets[k + 1]] = counts.reshape(
            2, n_band, n_bins)
    return hist, energy_out


def _frame_counts(data: Dict[str, np.ndarray]) -> Tuple[int, ...]:
    """Points, ID, OOD, ignored, boundary ID and boundary OOD of a frame."""
    labels, valid = data['labels'], data['valid']
    ood = labels == OOD_LABEL
    is_id = valid & ~ood
    boundary = data['region'] == S.BOUNDARY
    return (len(labels), int(np.count_nonzero(is_id)),
            int(np.count_nonzero(ood)), int(np.count_nonzero(~valid)),
            int(np.count_nonzero(boundary & is_id)),
            int(np.count_nonzero(boundary & ood)))


# -------------------------------------------------------------- accumulate
def _pool(workers: int, initializer: Callable,
          initargs: Tuple) -> ProcessPoolExecutor:
    """A pool of ``workers`` forked processes, for a ``with`` statement.

    Every worker calls ``initializer(*initargs)`` when it starts. It is the one
    place that makes a pool (``accumulate``, the bootstrap of ``summarise`` and
    ``write_sidecars`` all use it). The workers are forked, never spawned, and
    the start method is named here rather than left to the platform's default:
    they rely on what the parent holds at that moment (the modules imported at
    the top, ``initargs``, and the fine edges that ``score_axis`` has cached),
    which a fork shares without copying and a spawned process would have to
    import or receive pickled.

    Leaving the ``with`` block, with an error or without, waits for the tasks
    that are running (``shutdown(wait=True)``). It never terminates a worker:
    one halfway through sending its result would leave the executor, which
    still reads results, waiting for the rest of that message for ever (this
    process holds the write end of the pipe, so no end of file comes). A
    caller that wants an error to stop the tasks that have not started must
    cancel their futures before it leaves the block, since the wait also runs
    them; ``Executor.map`` cancels its own when one result raises.
    """
    return ProcessPoolExecutor(
        workers, mp_context=multiprocessing.get_context('fork'),
        initializer=initializer, initargs=initargs)


_WORKER = {}  # what a process needs for a block: lut, masks and axis


def _init_worker(lut: np.ndarray, masks: np.ndarray,
                 axis: Dict[str, object]) -> None:
    """Pool initializer: keep the label map, the masks and the score axis."""
    _WORKER.update(lut=lut, masks=masks, axis=axis)


def _run_block(task: Tuple[int, List[Tuple[int, Dict]]]):
    """Process one block: the work of one pool task.

    ``task`` is ``(block, [(position, frame), ...])``, with ``position`` the
    frame's place in the list that ``accumulate`` got. Returns ``(block, hist,
    energy_out, stats)``: the block's int64 [2, 5, B] histogram (the sum of
    ``frame_histogram``), the Energy count, and for each frame ``(position,
    counts, seconds)`` with the ``_frame_counts`` and the time it took.

    An ``AlignmentError`` passes unchanged: its message names the frame. Any
    other error of a frame (a damaged file, say, whose own message names no
    path) becomes a ``RuntimeError`` that starts with the frame's sample id and
    dump file.
    """
    block, items = task
    axis = _WORKER['axis']
    hist = np.zeros((2, len(BAND_NAMES), int(axis['offsets'][-1])), np.int64)
    energy_out = 0
    stats = []
    for position, frame in items:
        start = time.perf_counter()
        try:
            data = analyse_frame(frame, _WORKER['lut'], _WORKER['masks'])
            frame_hist, frame_energy_out = frame_histogram(data, axis)
            counts = _frame_counts(data)
        except AlignmentError:
            raise
        except Exception as exc:
            raise RuntimeError(
                f"{frame['sample_id']} ({frame['npz']}): {exc!r}") from exc
        hist += frame_hist
        energy_out += frame_energy_out
        stats.append((position, counts, time.perf_counter() - start))
    return block, hist, energy_out, stats


def _collect(futures: set) -> Iterator:
    """The results of the futures in the order they finish.

    Each finished future leaves ``futures`` before its result is yielded, so
    the result can be freed once the caller is done with it, and what stays in
    ``futures`` is the work not yet collected.
    """
    for future in as_completed(list(futures)):
        futures.discard(future)
        yield future.result()


def print_progress(line: str) -> None:
    """Print a progress line at once, so that a log file follows the run."""
    print(line, flush=True)


def accumulate(frames: List[Dict], splits: List[Dict], workers: int,
               limit: Optional[int] = None,
               progress: Optional[Callable[[str], None]] = print_progress
               ) -> Dict:
    """Add every frame to the fine histograms of its block.

    ``frames`` is the result of ``list_frames``, ``splits`` that of
    ``robust_splits`` (or ``read_splits_tsv``). The scores are the ones of
    ``score_axis``: flat MSP, flat Energy, then the splits in order. ``limit``
    is the one that ``list_frames`` got; it is stored so that a later run can
    tell what a ``hist.npz`` was built from.

    There is one task per block, the largest block first, in a
    ``ProcessPoolExecutor``; with ``workers == 1`` the blocks run in this
    process instead. Any frame that does not line up with its PLY stops the
    run with ``AlignmentError``, and any other error of a frame with a
    ``RuntimeError`` that names the frame (see ``_run_block``). A worker that
    dies without raising, killed by the kernel for lack of memory or by a
    crash, makes the executor raise ``BrokenProcessPool`` here instead of
    leaving the run waiting for a result that never comes. After any of these
    errors the blocks not yet started are cancelled, and the error is raised
    once the blocks already running have finished, which can take about two
    block times (a running block cannot be stopped, and killing its worker
    could leave the executor waiting for ever for the rest of a result that
    the worker was halfway through sending). Each time a block is done the
    parent calls ``progress`` (``print_progress`` by default, ``None`` for
    silence) with a line like ``block 12/73 (test, <sequence>, 50 frames)
    done: 600/3605 frames, 412 s``, where 12 counts the blocks done so far.
    With ``workers`` above 1, an error also makes the parent call ``progress``
    with ``error: <message>; waiting for the running blocks``, before it
    waits. The message of a frame's error starts with the frame's sample id,
    so a log names the failing frame at once and not minutes later, when the
    traceback appears. The exception itself is raised unchanged.

    The result is a dict with the arrays below. Strings are numpy unicode
    arrays, so that the result is the same as ``load_hist`` gives back after
    ``save_hist``. B is the number of bins of all the scores together.

    * ``score_names`` and ``limit`` (-1 for none);
    * ``block_hist``: int32 [n_blocks, 2 (ID, OOD), 2 (center, boundary), B],
      the points of each block;
    * ``band_hist``: int64 [2 (test, cetran), 2 (ID, OOD), 5 (distance band),
      B], the points of each set;
    * ``energy_out``: int64 [2 (test, cetran)], the valid Energy values
      outside the Energy bins, which a good run has none of;
    * per block: ``block_set`` (int8, 0 test and 1 cetran), ``block_sequence``
      and ``block_first`` / ``block_last``, the first and the last
      ``frame_index`` of the block, both included;
    * per frame, in the order of ``frames``: ``frame_set`` (int8),
      ``frame_index``, ``frame_block``, ``frame_sample_id``, the counts of
      points (``frame_n_points``), ID, OOD and ignored points and of boundary
      ID and boundary OOD points, and ``frame_seconds``, the time its worker
      spent on it.
    """
    if workers < 1:
        raise ValueError(f'workers must be at least 1, got {workers}')
    if not frames:
        raise ValueError('no frames to accumulate')
    if limit is not None and len(frames) > limit:
        raise ValueError(f'{len(frames)} frames cannot come from a limit '
                         f'of {limit}')
    axis = S.score_axis([split['name'] for split in splits])
    masks, lut = split_masks(splits), label_lut()
    n_bins = int(axis['offsets'][-1])

    members = {}  # block -> the positions of its frames
    for position, frame in enumerate(frames):
        members.setdefault(frame['block'], []).append(position)
    n_blocks = len(members)
    if sorted(members) != list(range(n_blocks)):
        raise ValueError(f'the blocks of the frames must be numbered 0 to '
                         f'{n_blocks - 1} without gaps, got {sorted(members)}')
    block_set = np.zeros(n_blocks, dtype=np.int8)
    block_sequence, block_first, block_last = [], [], []
    for block in range(n_blocks):
        group = [frames[position] for position in members[block]]
        sets = {frame['set'] for frame in group}
        sequences = {frame['sequence'] for frame in group}
        if len(sets) != 1 or len(sequences) != 1:
            raise ValueError(
                f'block {block} must lie in one sequence of one set, but it '
                f'has the sets {sorted(sets)} and the sequences '
                f'{sorted(sequences)}')
        block_set[block] = SETS.index(group[0]['set'])
        block_sequence.append(group[0]['sequence'])
        block_first.append(min(frame['index'] for frame in group))
        block_last.append(max(frame['index'] for frame in group))
    # the largest block first, so that the last blocks to start are small
    order = sorted(range(n_blocks), key=lambda b: (-len(members[b]), b))
    tasks = [(block, [(position, frames[position])
                      for position in members[block]]) for block in order]

    block_hist = np.zeros((n_blocks, 2, 2, n_bins), dtype=np.int32)
    band_hist = np.zeros((len(SETS), 2, len(BAND_NAMES), n_bins), np.int64)
    energy_out = np.zeros(len(SETS), dtype=np.int64)
    frame_counts = np.zeros((6, len(frames)), dtype=np.int64)
    frame_seconds = np.zeros(len(frames), dtype=np.float64)

    start = time.perf_counter()
    # The clean-up for the end of the work, with an error or without: the pool
    # (entered below, when there is one) waits for the blocks that are running,
    # and then _WORKER is cleared. It is closed in the finally clause, after
    # the except clause has cancelled the blocks that have not started. A with
    # statement around the loop would wait before that cancel, and so would
    # run every block that is left.
    cleanup = contextlib.ExitStack()
    futures = set()
    try:
        cleanup.callback(_WORKER.clear)
        if workers == 1:
            _init_worker(lut, masks, axis)
            results = map(_run_block, tasks)
        else:
            # Forked after the imports at the top, so the workers share those
            # pages, and after score_axis has built the cached fine edges.
            executor = cleanup.enter_context(_pool(
                min(workers, n_blocks), _init_worker, (lut, masks, axis)))
            futures = {executor.submit(_run_block, task) for task in tasks}
            results = _collect(futures)
        done_blocks = done_frames = 0
        for block, hist, block_energy_out, stats in results:
            set_index = int(block_set[block])
            boundary, center = hist[:, :2].sum(axis=1), hist[:, 2:].sum(axis=1)
            if max(boundary.max(), center.max()) >= _INT32_LIMIT:
                raise OverflowError(
                    f'block {block} has a count of 2**31 or more in one bin, '
                    'which block_hist (int32) cannot hold')
            block_hist[block, :, S.BOUNDARY] = boundary
            block_hist[block, :, S.CENTER] = center
            band_hist[set_index] += hist
            energy_out[set_index] += block_energy_out
            for position, counts, seconds in stats:
                frame_counts[:, position] = counts
                frame_seconds[position] = seconds
            done_blocks += 1
            done_frames += len(stats)
            if progress is not None:
                progress(
                    f'block {done_blocks}/{n_blocks} ({SETS[set_index]}, '
                    f'{block_sequence[block]}, {len(stats)} frames) done: '
                    f'{done_frames}/{len(frames)} frames, '
                    f'{time.perf_counter() - start:.0f} s')
    except BaseException as exc:
        # Cancel the blocks that have not started. The running ones are left
        # to finish, and their workers must not be killed (see _pool). The
        # finally clause waits for the running blocks instead.
        for future in futures:
            future.cancel()
        if workers > 1 and progress is not None:
            # Name the error now: the traceback appears only when the running
            # blocks are done, minutes later at the real speed. The message of
            # a frame's error starts with the frame's sample id.
            reason = ' '.join(str(exc).split()) or type(exc).__name__
            progress(f'error: {reason}; waiting for the running blocks')
        raise
    finally:
        cleanup.close()

    return dict(
        score_names=np.array(axis['names']),
        limit=-1 if limit is None else int(limit),
        block_hist=block_hist, band_hist=band_hist, energy_out=energy_out,
        block_set=block_set, block_sequence=np.array(block_sequence),
        block_first=np.array(block_first, dtype=np.int64),
        block_last=np.array(block_last, dtype=np.int64),
        frame_set=np.array([SETS.index(f['set']) for f in frames], np.int8),
        frame_index=np.array([f['index'] for f in frames], dtype=np.int64),
        frame_block=np.array([f['block'] for f in frames], dtype=np.int64),
        frame_sample_id=np.array([f['sample_id'] for f in frames]),
        frame_n_points=frame_counts[0], frame_n_id=frame_counts[1],
        frame_n_ood=frame_counts[2], frame_n_ignored=frame_counts[3],
        frame_n_boundary_id=frame_counts[4],
        frame_n_boundary_ood=frame_counts[5], frame_seconds=frame_seconds)


def save_hist(path: str, acc: Dict) -> None:
    """Store the result of ``accumulate`` as an uncompressed npz.

    Strings may be numpy unicode arrays or plain lists of strings. The file is
    written under a temporary name and moved into place, so that an
    interrupted save leaves no partial ``hist.npz``.
    """
    arrays = {}
    for key, value in acc.items():
        array = np.asarray(value)
        if array.dtype == object:
            raise ValueError(f'{key!r} cannot be stored: it is neither a '
                             'number array nor a string array')
        arrays[key] = array
    temporary = path + '.tmp'
    with open(temporary, 'wb') as fh:
        np.savez(fh, **arrays)
    os.replace(temporary, path)


def load_hist(path: str) -> Dict:
    """Read a ``hist.npz`` back into the dict that ``accumulate`` returns.

    The arrays keep their dtypes, strings come back as numpy unicode arrays
    and ``limit`` as an int. A file that lacks any of ``HIST_KEYS`` raises
    ``ValueError`` naming them.
    """
    with np.load(path) as npz:
        acc = {key: npz[key] for key in npz.files}
    missing = [key for key in HIST_KEYS if key not in acc]
    if missing:
        raise ValueError(f'{path} is not a hist.npz of this tool: it lacks '
                         f'{missing}')
    acc['limit'] = int(acc['limit'])
    return acc


# ------------------------------------------------------------------ tables
def set_hists(acc: Dict) -> Dict[str, Dict[str, np.ndarray]]:
    """The histograms of each set of ``SET_KEYS``, by region and by band.

    ``acc`` is the result of ``accumulate`` or ``load_hist``. Each set has

    * ``region``: int64 [2 (ID, OOD), 2 (center, boundary), B], the sum of the
      set's blocks;
    * ``band``: int64 [2 (ID, OOD), 5 (distance band), B], the set's band
      histogram.

    ``test_cetran`` is the sum of ``test`` and ``cetran``. The two views count
    the same points, so the ``region`` of a set summed over its two regions
    equals its ``band`` summed over its five bands.
    """
    hists = {}
    for index, key in enumerate(SETS):
        in_set = acc['block_set'] == index
        hists[key] = dict(
            region=acc['block_hist'][in_set].sum(axis=0, dtype=np.int64),
            band=np.array(acc['band_hist'][index], dtype=np.int64))
    hists['test_cetran'] = {
        part: hists['test'][part] + hists['cetran'][part]
        for part in ('region', 'band')}
    return hists


def _subset_hists(hists: Dict[str, np.ndarray],
                  bins: slice) -> Dict[str, np.ndarray]:
    """The histograms of one score, int64 [2 (ID, OOD), n], for each subset.

    ``hists`` is an entry of ``set_hists`` and ``bins`` the score's slice of
    the bin axis. The subsets are those of ``SUBSETS``: all the points (the
    regions pooled), the center points, the boundary points, and each band.
    """
    region = hists['region'][:, :, bins]
    band = hists['band'][:, :, bins]
    subsets = {'all': region.sum(axis=1), 'center': region[:, S.CENTER],
               'boundary': region[:, S.BOUNDARY]}
    for index, name in enumerate(BAND_NAMES):
        subsets[name] = band[:, index]
    return subsets


_BOOT = {}  # what a bootstrap process needs: the blocks, the axis, the cuts


def _init_bootstrap(block_hist: np.ndarray, axis: Dict[str, object],
                    cuts: List[np.ndarray]) -> None:
    """Pool initializer of ``_bootstrap_deltas``."""
    _BOOT.update(block_hist=block_hist, axis=axis, cuts=cuts)


def _bootstrap_chunk(weights: np.ndarray) -> np.ndarray:
    """The bootstrap deltas of some rows of the weights, in a pool process."""
    return S.bootstrap_deltas(
        _BOOT['block_hist'], weights, _BOOT['axis'], _BOOT['cuts'])


def _bootstrap_deltas(block_hist: np.ndarray, weights: np.ndarray,
                      axis: Dict[str, object], cuts: List[np.ndarray],
                      workers: int) -> np.ndarray:
    """``S.bootstrap_deltas``, with the rows of ``weights`` shared out.

    A row of the result depends on its row of the weights alone, so the rows
    can go to ``workers`` processes in consecutive chunks, and the result is
    the same for every ``workers``. The processes are forked, so they read
    ``block_hist`` where the parent has it. ``S.bootstrap_deltas`` works on a
    float64 copy of it (about 0.8 GB for Test + Cetran), which each process
    would otherwise make for itself; so the parent makes that copy once before
    the fork, and ``S.bootstrap_deltas`` finds nothing left to convert.
    """
    n_chunks = min(workers, len(weights))
    if n_chunks <= 1:
        return S.bootstrap_deltas(block_hist, weights, axis, cuts)
    block_hist = np.ascontiguousarray(block_hist, dtype=np.float64)
    with _pool(n_chunks, _init_bootstrap, (block_hist, axis, cuts)) as pool:
        chunks = pool.map(_bootstrap_chunk, np.array_split(weights, n_chunks))
        return np.concatenate(list(chunks))


def _write_table(path: str, columns: Tuple[str, ...],
                 rows: List[Dict]) -> None:
    """Write dict rows as a tab-separated table under a header line.

    Numbers use the format of ``_TABLE_FORMATS`` for their column, so NaN
    comes out as ``nan``. The file is written under a temporary name and moved
    into place.
    """
    lines = ['\t'.join(columns)]
    for row in rows:
        lines.append('\t'.join(
            _TABLE_FORMATS.get(column, '%s') % row[column]
            for column in columns))
    temporary = path + '.tmp'
    with open(temporary, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    os.replace(temporary, path)


def summarise(acc: Dict, splits: List[Dict], out_dir: str,
              n_resamples: int = 1000, seed: int = 0,
              workers: int = 1) -> Dict:
    """Write ``metrics.tsv``, ``bootstrap.tsv`` and ``verdict.tsv``.

    ``acc`` is the result of ``accumulate`` or ``load_hist``, made for the
    ``splits`` given here, and ``out_dir`` an existing folder. The scores are
    those of ``score_axis``: flat MSP, flat Energy, then the splits in order.
    Everything comes from the histograms of ``set_hists``, for each set of
    ``SET_KEYS``.

    * **Bins.** For each set and score, the coarse bins of the KL divergences
      (``coarse_cuts``) and tau95 (``tau95_index``) come from the histograms of
      all the set's points, the regions pooled. Every subset and every
      bootstrap resample of that set and score reuses those cuts. tau95 is the
      fine edge at its index; a point is predicted OOD when its score is at
      least tau95. A set with no ID point or no OOD point has no such bins and
      raises ``ValueError``.
    * ``metrics.tsv``: a row for each set, score and subset of ``SUBSETS``,
      with the columns ``METRICS_COLUMNS``. The counts of ID and OOD points,
      then AUROC, AP and FPR@95 in percent (``%.4f``), then KL(ID||OOD),
      KL(OOD||ID) and J in nats (``%.6f``). A subset with no ID or no OOD
      point has no metrics: they are ``nan``.
    * ``bootstrap.tsv``: a row for each set and score, with the columns
      ``BOOTSTRAP_COLUMNS``. ``dj`` is J(center) - J(boundary) in nats and
      ``dauroc`` AUROC(center) - AUROC(boundary) in percentage points, both
      from the whole set. Each comes with the 95% percentile interval of
      ``n_resamples`` block-bootstrap resamples (``bootstrap_weights``, with
      ``seed``): blocks are drawn with replacement within each sequence, and
      each sequence keeps its block count. ``set_verdict`` is ``set_verdict``
      of the two intervals. An interval over a resample with an empty subset
      is ``nan`` in the file, and its verdict ``unclear``.
    * ``verdict.tsv``: a row for each score, with the columns
      ``VERDICT_COLUMNS``. They hold the three set verdicts and ``verdict``,
      ``score_verdict`` of the Test and Cetran ones. Test + Cetran is shown
      but does not vote.

    ``workers`` shares the resamples among processes. The result does not
    depend on it. The three files are written once everything is computed, so
    a call that fails while computing leaves none. A missing ``out_dir`` raises
    ``FileNotFoundError``, before anything is computed. An ``n_resamples`` or
    ``workers`` below 1, histograms made for other scores than these splits
    give, and histograms made with other fine bins (a last axis of
    ``block_hist`` or ``band_hist`` that is not the length of the score axis,
    which would slice the scores wrongly) raise ``ValueError``.

    Returns a dict with

    * ``tau_index``: for each set, int64 [n_scores], with n_scores = 2 + the
      number of splits, in score order: flat MSP, flat Energy, then the
      splits. Entry k is the index of tau95 among the fine edges of score k,
      counted from the first bin of that score;
    * ``tau``: the same for the thresholds, float64 [n_scores];
    * ``cuts``: for each set, the list of n_scores arrays of coarse cuts (fine
      bin indices within each score);
    * ``verdicts``: the rows of ``verdict.tsv``, as dicts;
    * ``headline``: ``supports``, ``contradicts`` and ``mixed``, the number of
      splits (not counting the flat scores) under each verdict, and the
      verdicts of ``flat-msp`` and ``flat-energy``.
    """
    if n_resamples < 1:
        raise ValueError(f'n_resamples must be at least 1, got {n_resamples}')
    if workers < 1:
        raise ValueError(f'workers must be at least 1, got {workers}')
    if not osp.isdir(out_dir):
        raise FileNotFoundError(f'the output folder {out_dir} does not exist')
    axis = S.score_axis([split['name'] for split in splits])
    names, kinds, offsets = axis['names'], axis['kinds'], axis['offsets']
    have = [str(name) for name in acc['score_names']]
    if have != names:
        raise ValueError(f'the histograms were made for the scores {have}, '
                         f'but these splits give the scores {names}')
    n_bins = int(offsets[-1])
    for key in ('block_hist', 'band_hist'):
        if acc[key].shape[-1] != n_bins:
            raise ValueError(
                f'{key} has {acc[key].shape[-1]} bins on its last axis, but '
                f'these scores have {n_bins}: the histograms were made with '
                'other fine bins')
    hists = set_hists(acc)

    cuts, tau_index, tau, measured, metric_rows = {}, {}, {}, {}, []
    for key in SET_KEYS:
        cuts[key], indices = [], []
        for k, name in enumerate(names):
            subsets = _subset_hists(
                hists[key], slice(int(offsets[k]), int(offsets[k + 1])))
            pooled_id, pooled_ood = subsets['all'][S.ID], subsets['all'][S.OOD]
            if not pooled_id.any() or not pooled_ood.any():
                raise ValueError(
                    f'set {key} has {pooled_id.sum()} ID and '
                    f'{pooled_ood.sum()} OOD points ({name}); the bins of '
                    'the KL divergences and tau95 need both')
            cuts[key].append(S.coarse_cuts(pooled_id, pooled_ood))
            indices.append(S.tau95_index(pooled_ood))
            for subset in SUBSETS:
                m = S.measures(subsets[subset][S.ID], subsets[subset][S.OOD],
                               cuts[key][k])
                measured[key, k, subset] = m
                metric_rows.append(dict(
                    set=key, score=name, subset=subset, n_id=m['n_id'],
                    n_ood=m['n_ood'], auroc=100 * m['auroc'],
                    ap=100 * m['ap'], fpr95=100 * m['fpr95'],
                    kl_id_ood=m['kl_id_ood'], kl_ood_id=m['kl_ood_id'],
                    j=m['j']))
        tau_index[key] = np.array(indices, dtype=np.int64)
        tau[key] = np.array(
            [S.fine_edges(kinds[k])[i] for k, i in enumerate(indices)],
            dtype=np.float64)

    boot_rows, set_verdicts = [], {}
    for key in SET_KEYS:
        if key == 'test_cetran':
            blocks = np.arange(len(acc['block_set']))
        else:
            blocks = np.flatnonzero(acc['block_set'] == SETS.index(key))
        # a sequence of one set is never one of the other, whatever its name
        sequences = [f"{SETS[acc['block_set'][b]]}/{acc['block_sequence'][b]}"
                     for b in blocks]
        weights = S.bootstrap_weights(sequences, n_resamples, seed)
        deltas = _bootstrap_deltas(
            acc['block_hist'][blocks], weights, axis, cuts[key], workers)
        for k, name in enumerate(names):
            center, boundary = (measured[key, k, 'center'],
                                measured[key, k, 'boundary'])
            ci_dj = S.percentile_ci(deltas[:, k, 0])
            ci_dauroc = S.percentile_ci(deltas[:, k, 1])
            set_verdicts[key, k] = S.set_verdict(ci_dj, ci_dauroc)
            boot_rows.append(dict(
                set=key, score=name, dj=center['j'] - boundary['j'],
                dj_lo=ci_dj[0], dj_hi=ci_dj[1],
                dauroc=100 * (center['auroc'] - boundary['auroc']),
                dauroc_lo=100 * ci_dauroc[0], dauroc_hi=100 * ci_dauroc[1],
                set_verdict=set_verdicts[key, k]))

    verdict_rows = []
    for k, name in enumerate(names):
        row = dict(score=name)
        row.update({key: set_verdicts[key, k] for key in SET_KEYS})
        row['verdict'] = S.score_verdict(row['test'], row['cetran'])
        verdict_rows.append(row)
    headline = {verdict: sum(row['verdict'] == verdict
                             for row in verdict_rows[2:])
                for verdict in ('supports', 'contradicts', 'mixed')}
    headline.update({row['score']: row['verdict'] for row in verdict_rows[:2]})

    _write_table(osp.join(out_dir, 'metrics.tsv'), METRICS_COLUMNS,
                 metric_rows)
    _write_table(osp.join(out_dir, 'bootstrap.tsv'), BOOTSTRAP_COLUMNS,
                 boot_rows)
    _write_table(osp.join(out_dir, 'verdict.tsv'), VERDICT_COLUMNS,
                 verdict_rows)
    return dict(tau_index=tau_index, tau=tau, cuts=cuts,
                verdicts=verdict_rows, headline=headline)


# ----------------------------------------------------------------- samples
def prediction_views(split_names: Sequence[str]) -> List[str]:
    """The prediction views: flat MSP, then one view per split, in order.

    They are the rows of a sidecar's ``outcome`` and ``tau95``.
    """
    return ['flat-msp', *split_names]


def view_names(split_names: Sequence[str]) -> List[str]:
    """The names of all the views of a frame, in the order of its PLY files.

    ``000_gt``, ``001_region``, ``002_flat-msp``, then ``003_<split>`` for the
    first split and so on. The number comes first, so that the viewer steps
    through the views in this order.
    """
    names = ['gt', 'region'] + prediction_views(split_names)
    return [f'{number:03d}_{name}' for number, name in enumerate(names)]


def frame_table(acc: Dict) -> List[Dict]:
    """One row per frame of an accumulated result, in info-pkl order.

    ``acc`` is the result of ``accumulate`` or ``load_hist``, so Test comes
    first. A row has ``set`` (``'test'`` or ``'cetran'``), ``sequence`` and
    ``frame_id`` (the two halves of ``sample_id`` around its last ``/``),
    ``sample_id`` and ``n_ood``, the frame's number of OOD points. These are
    labels only: no score is involved, which is what lets ``select_samples``
    pick the frames before any score is looked at.
    """
    rows = []
    for set_index, sample_id, n_ood in zip(
            acc['frame_set'], acc['frame_sample_id'], acc['frame_n_ood']):
        sample_id = str(sample_id)
        sequence, frame_id = sample_id.rsplit('/', 1)
        rows.append(dict(set=SETS[int(set_index)], sequence=sequence,
                         frame_id=frame_id, sample_id=sample_id,
                         n_ood=int(n_ood)))
    return rows


def _sequence_picks(frames: List[Dict],
                    previews: Sequence[str]) -> List[Tuple[Dict, str]]:
    """The picks of one sequence, ``(row, pick)``, from its rows."""
    most = min(frames, key=lambda row: (-row['n_ood'], row['frame_id']))
    picks = [(most, 'most')] if most['n_ood'] > 0 else []
    eligible = sorted(row['n_ood'] for row in frames
                      if row['n_ood'] >= MEDIAN_MIN_OOD)
    if eligible:
        middle = eligible[(len(eligible) - 1) // 2]
        median = min((row for row in frames if row['n_ood'] == middle),
                     key=lambda row: row['frame_id'])
        if median['sample_id'] != most['sample_id']:
            picks.append((median, 'median'))
    taken = {row['sample_id'] for row, _ in picks}
    for sample_id in previews:
        for row in frames:
            if row['sample_id'] == sample_id and sample_id not in taken:
                picks.append((row, 'preview'))
                taken.add(sample_id)
    return picks


def select_samples(rows: Sequence[Dict],
                   previews: Sequence[str] = PREVIEW_FRAMES) -> List[Dict]:
    """The sample frames: two per sequence, and the preview frames.

    ``rows`` is a ``frame_table``. Sets run in the order of ``SETS`` and the
    sequences of a set in order of first appearance. A sequence gives, in this
    order:

    * ``'most'``: the frame with the most OOD points, a tie going to the lower
      frame id. A sequence with no OOD point gives no pick;
    * ``'median'``: among the frames with at least ``MEDIAN_MIN_OOD`` OOD
      points, sort the counts and take the one at index ``(n - 1) // 2``, the
      lower median. The frame is the one with the lowest frame id among those
      with that count, and it is skipped when it is the ``'most'`` frame;
    * ``'preview'``: each of ``previews`` (sample ids) that is a frame of the
      sequence and is not picked yet.

    Returns the picked rows in that order, each a copy of its row with ``rank``
    (1-based) and ``pick`` added. A ``set`` that is not in ``SETS`` raises
    ``ValueError``, since its frames would be dropped without a word.
    """
    unknown = sorted({row['set'] for row in rows} - set(SETS))
    if unknown:
        raise ValueError(
            f'unknown sets {unknown} in the rows, expected {list(SETS)}')
    picks = []
    for set_key in SETS:
        sequences = {}  # sequence -> its rows, in order of first appearance
        for row in rows:
            if row['set'] == set_key:
                sequences.setdefault(row['sequence'], []).append(row)
        for frames in sequences.values():
            for row, pick in _sequence_picks(frames, previews):
                picks.append(dict(row, rank=len(picks) + 1, pick=pick))
    return picks


def largest_ood_object(xyz: np.ndarray,
                       radius: float = OBJECT_RADIUS) -> np.ndarray:
    """The indices of the points of the largest object among ``xyz`` [N, 3].

    OOD points carry one dummy instance id per class per frame, so objects are
    told apart by distance: two points are joined when they are at most
    ``radius`` metres apart in 3D (a pair exactly ``radius`` apart is joined,
    as ``cKDTree.query_pairs`` has it), and an object is a connected component
    of that graph. Of two objects with as many points, the one with the lower
    component label wins, which is the one that holds the earlier point.
    No points raises ``ValueError``.

    **Memory.** It holds every pair of points within ``radius`` at once, so it
    needs memory in proportion to the number of such pairs, about 50 bytes per
    pair (52 measured): 16 for the int64 index pairs that ``query_pairs``
    returns, and the rest for the sparse graph built from them, which
    ``connected_components`` copies as float64 and again transposed. The number
    of pairs grows with the square of the local point density, not with the
    number of points: the heaviest real sample (70,723 OOD points, 115.6 M
    pairs) took about 7.3 GB at the peak of the whole process, with the 1.3 GB
    of the imports, and 10 s.
    """
    n = len(xyz)
    if n == 0:
        raise ValueError('no points to group into objects')
    pairs = cKDTree(xyz).query_pairs(radius, output_type='ndarray')
    graph = coo_matrix((np.ones(len(pairs), dtype=np.int8),
                        (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    n_objects, component = connected_components(graph, directed=False)
    sizes = np.bincount(component, minlength=n_objects)
    # argmax gives the first of equal sizes, the lowest label
    return np.flatnonzero(component == np.argmax(sizes))


def closeup_window(obj_xyz: np.ndarray) -> Tuple[float, float, float]:
    """The close-up window of an object, ``(cx, cy, h)`` in metres.

    The centre is the midpoint of the object's x range and of its y range. The
    window is the square of side 2 h around it, with h the larger of
    ``MIN_HALF`` and half the object's horizontal extent (the larger of its two
    ranges) plus ``HALF_PAD``.
    """
    x, y = (np.asarray(obj_xyz, dtype=np.float64)[:, i] for i in (0, 1))
    extent = max(x.max() - x.min(), y.max() - y.min())
    return (float((x.min() + x.max()) / 2), float((y.min() + y.max()) / 2),
            float(max(MIN_HALF, extent / 2 + HALF_PAD)))


def outcome_codes(valid: np.ndarray, ood: np.ndarray,
                  predicted: np.ndarray) -> np.ndarray:
    """What a prediction view says about every point, uint8.

    ``valid`` marks the points that count in a metric, ``ood`` the OOD ones and
    ``predicted`` the points that the view calls OOD. An ignored point is
    ``IGNORED`` whatever the view says. A valid OOD point is ``TP`` when
    predicted OOD and ``FN`` otherwise, and a valid ID point is ``FP`` when
    predicted OOD and ``TN`` otherwise.
    """
    code = np.where(ood,
                    np.where(predicted, np.uint8(TP), np.uint8(FN)),
                    np.where(predicted, np.uint8(FP), np.uint8(TN)))
    code = np.where(valid, code, np.uint8(IGNORED))
    return code.astype(np.uint8, copy=False)


def sidecar_name(sample: Dict) -> str:
    """The file stem of a sample's sidecar: ``<rank:02d>_<sequence>_<frame>``.

    ``sample`` is an item of ``select_samples``. The sequence goes through
    ``slug``, so the name is a safe folder and file name.
    """
    sequence = slug(sample['sequence'])
    return f"{sample['rank']:02d}_{sequence}_{sample['frame_id']}"


def _save_sidecar(path: str, arrays: Dict[str, object]) -> None:
    """Write a sidecar as a compressed npz, under a temporary name first."""
    temporary = path + '.tmp'
    with open(temporary, 'wb') as fh:
        np.savez_compressed(fh, **arrays)
    os.replace(temporary, path)


def _sidecar_arrays(sample: Dict, frame: Dict, lut: np.ndarray,
                    masks: np.ndarray, axis: Dict[str, object],
                    tau: np.ndarray) -> Dict[str, object]:
    """The contents of the sidecar of one sample (see ``write_sidecars``).

    ``tau`` is ``tau_index`` of the frame's set, in score order. The frame's
    arrays come from ``analyse_frame``, which reads the files again and checks
    them. A frame whose number of OOD points is not the sample's ``n_ood``, or
    that has none, raises ``SampleError``.
    """
    data = analyse_frame(frame, lut, masks)
    labels, kinds = data['labels'], axis['kinds']
    ood = labels == OOD_LABEL
    n_ood = int(np.count_nonzero(ood))
    if n_ood != sample['n_ood']:
        raise SampleError(
            f"{frame['sample_id']}: the frame has {n_ood} OOD points but the "
            f"sample says n_ood = {sample['n_ood']}; the sample comes from "
            'another run')
    if n_ood == 0:
        raise SampleError(
            f"{frame['sample_id']}: the frame has no OOD point, so there is "
            'no object to centre the close-up window on')
    ood_xyz = data['xyz'][ood]
    window = closeup_window(ood_xyz[largest_ood_object(ood_xyz)])

    # g and u are stored as log10, Energy as it is
    scores = np.empty(data['scores'].shape, dtype=np.float32)
    for k, kind in enumerate(kinds):
        scores[k] = (data['scores'][k] if kind == 'energy' else
                     np.log10(np.maximum(data['scores'][k], LOG_FLOOR)))
    # View 0 (flat MSP) reads score 0 and the view of split k reads score
    # 2 + k, because flat Energy, score 1, has no view. Each is cut at tau95
    # of its own score, and the bin of a point is compared, not its value,
    # as the histograms count it.
    view_scores = [0] + list(range(2, len(kinds)))
    outcome = np.empty((len(view_scores), len(labels)), dtype=np.uint8)
    tau95 = np.empty(len(view_scores), dtype=np.float64)
    for view, k in enumerate(view_scores):
        edges = S.fine_edges(kinds[k])
        predicted = S.bin_index(data['scores'][k], edges) >= tau[k]
        outcome[view] = outcome_codes(data['valid'], ood, predicted)
        tau95[view] = edges[tau[k]]
    return dict(
        xyz=np.ascontiguousarray(data['xyz'], dtype=np.float32),
        label=labels, d=data['d'], region=data['region'],
        outcome=outcome, scores=scores,
        score_names=np.array(axis['names']),
        prediction_views=np.array(prediction_views(axis['names'][2:])),
        tau95=tau95, window=np.array(window, dtype=np.float64),
        rank=np.int64(sample['rank']), set=sample['set'],
        sequence=sample['sequence'], frame_id=sample['frame_id'],
        sample_id=sample['sample_id'], pick=sample['pick'],
        lidar_path=frame['ply'])


def _sidecar_task(task: Tuple[Dict, Dict, np.ndarray, str]) -> str:
    """Write one sidecar: the work of one pool task. Returns its path.

    An ``AlignmentError`` or a ``SampleError`` passes unchanged: its message
    names the frame. Any other error becomes a ``RuntimeError`` that starts
    with the frame's sample id and dump file, as in ``_run_block``.
    """
    sample, frame, tau, path = task
    try:
        _save_sidecar(path, _sidecar_arrays(
            sample, frame, _WORKER['lut'], _WORKER['masks'], _WORKER['axis'],
            tau))
    except (AlignmentError, SampleError):
        raise
    except Exception as exc:
        raise RuntimeError(
            f"{frame['sample_id']} ({frame['npz']}): {exc!r}") from exc
    return path


def write_sidecars(samples: Sequence[Dict], frames: Sequence[Dict],
                   splits: List[Dict], tau_index: Mapping[str, np.ndarray],
                   out_dir: str, workers: int = 1) -> List[str]:
    """Write ``samples/<sidecar_name>.npz`` in ``out_dir`` for every sample.

    ``samples`` is the result of ``select_samples``, ``frames`` that of
    ``list_frames``, ``splits`` the list the histograms were made for, and
    ``tau_index`` the one of ``summarise``: for each set an int64 array of
    2 + S entries in score order, each the index of tau95 among the fine edges
    of its own score. ``out_dir`` must exist. Returns the paths in the order of
    ``samples``.

    The frame of each sample is read again, with the PLY and the alignment
    check, by ``analyse_frame``, so that nothing but the sidecars is kept from
    the pass over the dumps. A sidecar is an npz, written under a temporary
    name and moved into place, with

    * ``xyz`` (float32 [N, 3]), ``label`` (uint8, the evaluation label: 0-23
      ID, 24 OOD, 25 ignored), ``d`` (float32, the edge distance) and
      ``region`` (uint8, 0 center and 1 boundary);
    * ``outcome``, uint8 [1 + S, N]: one row per prediction view, in the
      order of ``prediction_views``, holding ``IGNORED``, ``TN``, ``TP``,
      ``FP`` or ``FN``. A point is predicted OOD when its score falls in a
      fine bin at or above the view's tau95 bin, the threshold of the frame's
      own set. View 0 is flat MSP (score 0) and view k + 1 is split k (score
      2 + k);
    * ``scores``, float32 [2 + S, N], in score order (``score_names``): u,
      Energy, then g of each split. u and g are stored as log10 of at least
      ``LOG_FLOOR``, computed in float64, and Energy as it is;
    * ``score_names`` (the 2 + S rows of ``scores``), ``prediction_views`` (the
      1 + S rows of ``outcome``, flat MSP and then the splits: the output of
      ``prediction_views``, not the longer ``view_names`` of the PLY files) and
      ``tau95`` (float64 [1 + S]), the threshold of each prediction view: the
      lower edge of its tau95 bin;
    * ``window`` (float64 [3]), ``(cx, cy, h)`` of the close-up window around
      the largest OOD object;
    * ``rank``, ``set``, ``sequence``, ``frame_id``, ``sample_id``, ``pick``
      and ``lidar_path`` (the PLY).

    The work of a sample is independent of the others, so ``workers`` processes
    share it, and the files do not depend on ``workers``. An unknown sample, a
    ``tau_index`` that does not fit the splits and two samples with one file
    name raise ``ValueError``, and a sample with no OOD point (``n_ood`` under
    1) raises ``SampleError``; all four are refused before anything is
    written, the ``samples/`` folder included. A frame that does not line up
    with its PLY raises ``AlignmentError``. A frame with another number of OOD
    points than the sample's ``n_ood`` (a row from another run), or with none,
    raises ``SampleError``. Any other error of a frame raises a
    ``RuntimeError`` that names it. After an error the samples not yet started
    are cancelled, and the error is raised once the running ones have
    finished.
    """
    if workers < 1:
        raise ValueError(f'workers must be at least 1, got {workers}')
    if not osp.isdir(out_dir):
        raise FileNotFoundError(f'the output folder {out_dir} does not exist')
    axis = S.score_axis([split['name'] for split in splits])
    n_scores = len(axis['names'])
    for set_key in sorted({sample['set'] for sample in samples}):
        if set_key not in tau_index:
            raise ValueError(f"tau_index has no entry for the set '{set_key}'")
        if len(tau_index[set_key]) != n_scores:
            raise ValueError(
                f"tau_index['{set_key}'] has {len(tau_index[set_key])} "
                f'entries but these splits give {n_scores} scores: it was '
                'made for other splits')
    by_id = {(frame['set'], frame['sample_id']): frame for frame in frames}
    names = [sidecar_name(sample) + '.npz' for sample in samples]
    for sample in samples:
        if (sample['set'], sample['sample_id']) not in by_id:
            raise ValueError(
                f"sample {sample['sample_id']} ({sample['set']}) is not one "
                'of the frames')
        # refused here, not only from the frame (``_sidecar_arrays``), whose
        # check comes after the sidecars before this sample were written
        if sample['n_ood'] < 1:
            raise SampleError(
                f"{sample['sample_id']}: the sample has no OOD point (n_ood "
                f"= {sample['n_ood']}), so there is no object to centre the "
                'close-up window on')
    for name in sorted(set(names)):
        if names.count(name) > 1:
            raise ValueError(
                f'two samples would write the same sidecar {name}')

    samples_dir = osp.join(out_dir, 'samples')
    os.makedirs(samples_dir, exist_ok=True)
    tasks = [(sample, by_id[sample['set'], sample['sample_id']],
              tau_index[sample['set']], osp.join(samples_dir, name))
             for sample, name in zip(samples, names)]
    masks, lut = split_masks(splits), label_lut()
    n_workers = min(workers, len(tasks))
    try:
        if n_workers <= 1:
            _init_worker(lut, masks, axis)
            return list(map(_sidecar_task, tasks))
        with _pool(n_workers, _init_worker, (lut, masks, axis)) as executor:
            # map cancels the samples that have not started when one fails
            return list(executor.map(_sidecar_task, tasks))
    finally:
        _WORKER.clear()
