"""Pure histogram statistics of the center/boundary analysis.

The analysis never keeps per-point scores. It counts the points of every score
in fixed fine bins, and every number it reports comes from those counts. This
module has no command line and does not touch the data. It holds:

* the fine bins of the three score kinds (``g``, ``u``, ``energy``) and the
  binning of values into them;
* the score axis, which lays all scores out one after the other on a single
  concatenated bin axis;
* the blocks of consecutive frames that the bootstrap resamples;
* the measures of one pair of histograms: AUROC / AP / FPR@95, the equal-mass
  coarse bins, the KL divergences and their sum J, and the tau95 threshold;
* the block bootstrap of the center-minus-boundary differences of J and AUROC,
  their percentile intervals, and the verdict rules that read the intervals.

Conventions: a higher score means more OOD, OOD is the positive class, and a
function that takes both histograms takes the ID one before the OOD one. A
histogram is a 1-D array of counts over the fine bins of one score;
``merge_bins`` and ``merge_below`` also accept more axes and work on the last.
A subset with no ID or no OOD point has no metric: ``measures`` gives NaN for
it, a percentile interval over NaN is NaN, and a NaN bound never decides a
verdict.
"""
import functools
import itertools
import os.path as osp
import sys
from typing import Dict, Sequence, Tuple

import numpy as np

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path.insert(0, osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__)))))

from evaluation.functional.ood_eval import metrics_from_histograms  # noqa: E402

ID, OOD = 0, 1  # the label axis of the histograms
CENTER, BOUNDARY = 0, 1  # the region axis
FLOOR = 1e-40  # g and u below this share the first fine bin, [0, FLOOR)


# ------------------------------------------------------------------- bins
@functools.lru_cache(maxsize=None)
def fine_edges(kind: str) -> np.ndarray:
    """Fine bin edges of a score kind: float64, strictly increasing, cached.

    The array is shared between calls, so it is read-only.

    * ``'g'`` and ``'u'``: one bin [0, 1e-40), then 100 log-spaced bins per
      decade from 1e-40 to 0.01, then bins of width 1e-4 up to 0.5 (g, which
      never exceeds it) or 1.0 (u). Every power of ten from 1e-40 to 0.1 is an
      exact edge.
    * ``'energy'``: bins of width 0.005 over [-200, 50].
    """
    if kind in ('g', 'u'):
        log = 10.0 ** (np.arange(-4000, -199) / 100)
        for p in range(-40, -1):
            # the 39 decade edges 1e-40 ... 1e-2: exact, not 10 ** p
            log[(p + 40) * 100] = float(f'1e{p}')
        top = 5000 if kind == 'g' else 10000
        linear = np.arange(101, top + 1) / 1e4
        edges = np.concatenate([[0.0], log, linear])
    elif kind == 'energy':
        edges = -200 + np.arange(50001) / 200
    else:
        raise ValueError(
            f"unknown score kind {kind!r}, expected 'g', 'u' or 'energy'")
    edges.flags.writeable = False
    return edges


def bin_index(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Bin of every value, as int64: bin i is [edges[i], edges[i + 1]).

    A value below the first edge goes to bin 0 and a value at or above the
    last edge goes to the last bin. NaN is not rejected here: it sorts after
    every edge, so it would be counted in the last bin.
    """
    index = np.searchsorted(edges, values, side='right') - 1
    return np.clip(index, 0, len(edges) - 2).astype(np.int64, copy=False)


def score_axis(split_names: Sequence[str]) -> Dict[str, object]:
    """Lay the scores out on one concatenated bin axis.

    The scores are flat MSP (kind ``u``), flat Energy (``energy``) and one g
    per split, in that order. Score k owns the bins ``offsets[k]:offsets[k+1]``
    of the concatenated axis.
    """
    names = ['flat-msp', 'flat-energy'] + list(split_names)
    kinds = ['u', 'energy'] + ['g'] * len(split_names)
    sizes = [len(fine_edges(kind)) - 1 for kind in kinds]
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    return dict(names=names, kinds=kinds, offsets=offsets)


# ----------------------------------------------------------------- blocks
def assign_blocks(sequences: Sequence[str], size: int = 50,
                  min_tail: int = 25) -> np.ndarray:
    """Block id of every frame, as 0-based int64.

    ``sequences`` holds the sequence of each frame, in order. A block is
    ``size`` consecutive frames of one sequence, and a block never crosses a
    sequence. What is left after the full blocks of a sequence forms its own
    block when it has at least ``min_tail`` frames or when there is no full
    block; otherwise it joins the last full block. A sequence that comes back
    after another one raises ``ValueError``.
    """
    block_ids = []
    seen = set()
    next_block = 0
    for sequence, run in itertools.groupby(sequences):
        if sequence in seen:
            raise ValueError(f'sequence {sequence!r} is not contiguous')
        seen.add(sequence)
        n_full, tail = divmod(sum(1 for _ in run), size)
        block_sizes = [size] * n_full
        if tail and (tail >= min_tail or n_full == 0):
            block_sizes.append(tail)
        elif tail:
            block_sizes[-1] += tail
        for block_size in block_sizes:
            block_ids.extend([next_block] * block_size)
            next_block += 1
    return np.array(block_ids, dtype=np.int64)


# --------------------------------------------------------------- measures
def ood_metrics(hist_id: np.ndarray,
                hist_ood: np.ndarray) -> Dict[str, float]:
    """``auroc``, ``ap`` and ``fpr95`` in [0, 1] from the ID and OOD histograms.

    OOD is the positive class, so this calls ``metrics_from_histograms`` with
    the two histograms the other way round.
    """
    return metrics_from_histograms(hist_ood, hist_id)


def coarse_cuts(hist_id: np.ndarray, hist_ood: np.ndarray,
                n_coarse: int = 100) -> np.ndarray:
    """Cuts of up to ``n_coarse`` coarse bins of equal mass, as fine indices.

    The mass is that of the equal-weight mixture of the ID and the OOD
    distribution. The result is int64, starts at 0, ends at the number of fine
    bins and is strictly increasing; cuts that coincide are dropped, so a fine
    bin that holds several n_coarse-ths of the mass leaves fewer coarse bins.
    A coarse bin holds no more than ``1 / n_coarse`` plus the largest fine
    mass, up to rounding.
    """
    hist_id = np.asarray(hist_id)
    hist_ood = np.asarray(hist_ood)
    if hist_id.ndim != 1 or hist_id.shape != hist_ood.shape:
        raise ValueError('need two 1-D histograms of equal length')
    n_id, n_ood = hist_id.sum(), hist_ood.sum()
    if n_id == 0 or n_ood == 0:
        raise ValueError(
            f'need both ID and OOD points, got {n_id} ID / {n_ood} OOD')
    mass = 0.5 * hist_id / n_id + 0.5 * hist_ood / n_ood
    cumulative = np.concatenate([[0.0], np.cumsum(mass)])
    cuts = np.searchsorted(
        cumulative, np.arange(1, n_coarse) / n_coarse, side='left')
    return np.unique(np.concatenate([[0], cuts, [len(mass)]])).astype(np.int64)


def merge_bins(hist: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    """Sum the fine bins between consecutive cuts, along the last axis.

    ``cuts`` must be strictly increasing, from 0 to the length of that axis;
    anything else raises ``ValueError`` (``np.add.reduceat`` would not).
    Integer counts come back as int64.
    """
    hist = np.asarray(hist)
    cuts = np.asarray(cuts)
    if (cuts.ndim != 1 or len(cuts) < 2 or cuts[0] != 0
            or cuts[-1] != hist.shape[-1] or np.any(np.diff(cuts) <= 0)):
        raise ValueError(
            f'cuts must increase strictly from 0 to {hist.shape[-1]}')
    return np.add.reduceat(hist, cuts[:-1], axis=-1)


def kl_divergences(c_id: np.ndarray, c_ood: np.ndarray,
                   alpha: float = 0.5) -> Tuple[float, float, float]:
    """KL(ID||OOD), KL(OOD||ID) and J, their sum, in nats.

    The inputs are counts over the same bins: two 1-D arrays of one length,
    or ``ValueError``. Adding ``alpha`` to every count keeps empty bins
    finite; the counts are then normalised.
    """
    p = np.asarray(c_id, dtype=np.float64) + alpha
    q = np.asarray(c_ood, dtype=np.float64) + alpha
    if p.ndim != 1 or p.shape != q.shape:
        raise ValueError(
            'need two 1-D count arrays of equal length, got shapes '
            f'{p.shape} and {q.shape}')
    p /= p.sum()
    q /= q.sum()
    kl_id_ood = float(np.sum(p * np.log(p / q)))
    kl_ood_id = float(np.sum(q * np.log(q / p)))
    return kl_id_ood, kl_ood_id, kl_id_ood + kl_ood_id


def tau95_index(hist_ood: np.ndarray) -> int:
    """Index of tau95 among the fine edges.

    tau95 is the largest edge with at least 95% of the OOD points at or above
    it. It is the cut at which ``metrics_from_histograms`` reads FPR@95, and
    this makes the same comparison, ``tail / n_ood >= 0.95``.
    """
    hist_ood = np.asarray(hist_ood, dtype=np.int64)
    n_ood = int(hist_ood.sum())
    if hist_ood.ndim != 1 or n_ood == 0:
        raise ValueError('need a 1-D histogram with OOD points')
    tail = np.cumsum(hist_ood[::-1])[::-1]
    return int(np.flatnonzero(tail / n_ood >= 0.95)[-1])


def measures(hist_id: np.ndarray, hist_ood: np.ndarray,
             cuts: np.ndarray) -> Dict[str, float]:
    """All measures of one pair of fine histograms.

    The point counts ``n_id`` and ``n_ood`` (ints), the metrics ``auroc``,
    ``ap`` and ``fpr95`` on the fine bins, and the KL divergences
    ``kl_id_ood``, ``kl_ood_id`` and ``j`` on the coarse bins given by
    ``cuts``. With no ID point or no OOD point the counts are still returned
    and the six other values are NaN: the subset has no metric, and the
    metric and KL code is not called.
    """
    n_id, n_ood = int(np.sum(hist_id)), int(np.sum(hist_ood))
    if n_id == 0 or n_ood == 0:
        nan = float('nan')
        return dict(n_id=n_id, n_ood=n_ood, auroc=nan, ap=nan, fpr95=nan,
                    kl_id_ood=nan, kl_ood_id=nan, j=nan)
    result = dict(n_id=n_id, n_ood=n_ood)
    result.update(ood_metrics(hist_id, hist_ood))
    kl_id_ood, kl_ood_id, j = kl_divergences(
        merge_bins(hist_id, cuts), merge_bins(hist_ood, cuts))
    result.update(kl_id_ood=kl_id_ood, kl_ood_id=kl_ood_id, j=j)
    return result


def merge_below(hist: np.ndarray, edges: np.ndarray,
                cut: float) -> Tuple[np.ndarray, np.ndarray]:
    """Merge the bins below ``cut`` into one, along the last axis.

    Returns the new histogram and its edges. ``cut`` must be one of the
    ``edges`` (``ValueError`` otherwise), so no bin is split. If ``cut`` is
    the first edge, nothing lies below it and the layout is unchanged.
    """
    hist = np.asarray(hist)
    edges = np.asarray(edges)
    if hist.shape[-1] != len(edges) - 1:
        raise ValueError(
            f'{hist.shape[-1]} bins do not fit {len(edges)} edges')
    j = int(np.searchsorted(edges, cut, side='left'))
    if j == len(edges) or edges[j] != cut:
        raise ValueError(f'{cut!r} is not a bin edge')
    j = max(j, 1)
    head = hist[..., :j].sum(axis=-1, keepdims=True)
    return (np.concatenate([head, hist[..., j:]], axis=-1),
            np.concatenate([edges[:1], edges[j:]]))


# -------------------------------------------------------------- bootstrap
def bootstrap_weights(block_sequence: Sequence[str], n_resamples: int = 1000,
                      seed: int = 0) -> np.ndarray:
    """How often each block is drawn in each resample, as int32 [R, n_blocks].

    ``block_sequence[b]`` is the sequence of block b. A resample draws, within
    each sequence and with replacement, as many blocks as the sequence has, so
    the weights of a sequence always add up to its block count. The draws
    come from ``np.random.default_rng(seed)``, resample by resample and, in
    each, one sequence after the other in order of first appearance.
    """
    blocks_of = {}
    for block, sequence in enumerate(block_sequence):
        blocks_of.setdefault(sequence, []).append(block)
    groups = [np.array(blocks) for blocks in blocks_of.values()]
    rng = np.random.default_rng(seed)
    weights = np.zeros((n_resamples, len(block_sequence)), dtype=np.int32)
    for r in range(n_resamples):
        for blocks in groups:
            draw = rng.integers(0, len(blocks), len(blocks))
            weights[r, blocks] = np.bincount(draw, minlength=len(blocks))
    return weights


def bootstrap_deltas(block_hist: np.ndarray, weights: np.ndarray,
                     axis: Dict[str, object],
                     cuts: Sequence[np.ndarray]) -> np.ndarray:
    """Center minus boundary, per resample and score: float64 [R, S, 2].

    ``block_hist`` holds the counts of each block, int32
    [n_blocks, 2 (label), 2 (region), B], with the bins of all S scores laid
    out as ``axis`` (from ``score_axis``) says. ``weights`` is
    [R, n_blocks], as ``bootstrap_weights`` makes it, and ``cuts[k]`` holds
    the coarse cuts of score k. Entry [r, k] is (J_center - J_boundary,
    AUROC_center - AUROC_boundary) of score k in resample r, AUROC in [0, 1];
    it is NaN when the resample leaves a subset without ID or OOD points.

    A row of the result depends only on that row of ``weights``, so any rows
    of the weights give the same rows of the result, whatever the split.
    """
    offsets = axis['offsets']
    n_scores = len(axis['names'])
    flat = np.ascontiguousarray(block_hist, dtype=np.float64)
    flat = flat.reshape(len(flat), -1)  # one float64 copy, none per resample
    weights = np.asarray(weights, dtype=np.float64)
    deltas = np.empty((len(weights), n_scores, 2))
    for r, row in enumerate(weights):
        # exact: every product and partial sum is an integer below 2**53
        counts = np.rint(row @ flat).astype(np.int64).reshape(2, 2, -1)
        for k in range(n_scores):
            bins = slice(offsets[k], offsets[k + 1])
            center = measures(
                counts[ID, CENTER, bins], counts[OOD, CENTER, bins], cuts[k])
            boundary = measures(
                counts[ID, BOUNDARY, bins], counts[OOD, BOUNDARY, bins],
                cuts[k])
            deltas[r, k] = (center['j'] - boundary['j'],
                            center['auroc'] - boundary['auroc'])
    return deltas


def percentile_ci(values: np.ndarray) -> Tuple[float, float]:
    """The 95% percentile interval: the 2.5th and 97.5th percentile.

    A NaN among ``values`` (a resample with an empty subset) makes the
    interval (nan, nan).
    """
    values = np.asarray(values, dtype=np.float64)
    if np.isnan(values).any():
        return float('nan'), float('nan')
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


# ---------------------------------------------------------------- verdict
def _above_zero(ci: Tuple[float, float]) -> bool:
    return bool(ci[0] > 0 and ci[1] > 0)


def _below_zero(ci: Tuple[float, float]) -> bool:
    return bool(ci[0] < 0 and ci[1] < 0)


def set_verdict(ci_dj: Tuple[float, float],
                ci_dauroc: Tuple[float, float]) -> str:
    """The verdict on one set, from the intervals of dJ and dAUROC.

    ``'center'`` when both intervals lie above 0, ``'boundary'`` when both
    lie below 0, otherwise ``'unclear'``. An interval lies above (below) 0
    when both its bounds do, strictly. Each test is a positive comparison, so
    a NaN bound fails them all and the verdict is ``'unclear'``.
    """
    if _above_zero(ci_dj) and _above_zero(ci_dauroc):
        return 'center'
    if _below_zero(ci_dj) and _below_zero(ci_dauroc):
        return 'boundary'
    return 'unclear'


def score_verdict(test: str, cetran: str) -> str:
    """The verdict on one score, from its set verdicts on Test and Cetran.

    ``'supports'`` when both are ``'center'``, ``'contradicts'`` when both are
    ``'boundary'``, otherwise ``'mixed'``. Test + Cetran does not vote.
    """
    if test == cetran == 'center':
        return 'supports'
    if test == cetran == 'boundary':
        return 'contradicts'
    return 'mixed'
