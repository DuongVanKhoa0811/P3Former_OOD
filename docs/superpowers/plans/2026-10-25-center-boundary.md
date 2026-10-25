# Center or Boundary Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** For flat MSP, flat Energy and the Group MSP g of each of the 33 robust two-group splits, measure whether ID and OOD scores separate better at object centers than at object boundaries on DSO Test and Cetran. Show the evidence as PLY files and a private website.

**Architecture:** The tools and the page live in `tools/center_boundary/`; the tests stay in `tests/`. `center_boundary.py` makes one CPU pass over both logit dumps and their PLYs with worker processes. For each frame it checks the dump against the PLY, computes each point's distance to another label and the 35 scores in float64, and adds the frame to fixed fine histograms of its 50-frame block. `center_boundary_stats.py` holds the histogram statistics (metrics, KL and J, τ95, block bootstrap, verdict) as pure functions. Three tools read the outputs: `plot_center_boundary.py` draws the figures and `summary.md`, `export_center_boundary.py ply` writes the PLY views, and `build_center_boundary_site.py` builds a static site whose page draws the views on canvases from compact per-frame binaries.

**Tech Stack:** Python 3.8, numpy 1.24, scipy 1.10 (`cKDTree`, `connected_components`), matplotlib 3.5 (Agg), mmengine `Config` (for the label map only), plain HTML/CSS/JS with canvas, and node 12 for one test.

**Spec:** `docs/superpowers/specs/2026-10-23-center-boundary-design.md`. Read it whole before starting a task. Where this plan and the spec disagree, the spec wins and the disagreement is reported, with one exception the user asked for on 2026-10-25: the tools live in `tools/center_boundary/`, so the spec's `tools/<name>.py` is `tools/center_boundary/<name>.py`.

## Global Constraints

- `$PY` means `/home/khoadv/miniconda3/envs/p3former/bin/python`; bare `python` is another env. Everything runs from the repo root, `/home/khoadv/projects/OOD_PanSeg_3D/P3Former_OOD`, on server A.
- **Git.**
  - Commit only on `ood-baselines/center-boundary`, one commit per task. Never commit on `ood-baselines/occuq`, and never push.
  - Every commit command starts with `[ "$(git branch --show-current)" = ood-baselines/center-boundary ] &&`.
  - Messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
  - Once approved, this plan is committed on its own before Task 1.
- `data/` is read-only. PLYs and pkls are opened with `'rb'`. Nothing is written, renamed or deleted under `data/` or under the annotation tree it links to (`/mnt/ssd/khoadv/projects/OOD_PanSeg_3D/data/DSO_Dataset/Annotation_Final`).
- The divided-mass and OOD-resemblance analyses are not used.
  - Never read `divided_mass/` or `resemblance*/`.
  - Never import or copy from `tools/divided_mass.py`, `tools/ood_class_resemblance.py` or their plot tools.
  - The 33 splits come from the six sweep logs only.
- No change to the model, the configs, the dumps or the sweep logs. No GPU.
- Python 3.8 syntax: `typing.List/Dict/Tuple/Optional/Sequence`, no `X | Y`, no `list[int]`.
- **Scores.** Higher means more OOD. They are computed from the float16 logits upcast to float64.
  - g = min(P_A, P_B), with P_A and P_B each summed over their own side.
  - u = 1 − max_c p_c, computed as the sum of the other classes' probabilities.
  - Energy = −logsumexp(z), with T = 1.
  - Order everywhere: flat MSP (`flat-msp`), flat Energy (`flat-energy`), then the 33 splits in `splits.tsv` order.
- Every new function takes the ID histogram before the OOD one. `ood_metrics(hist_id, hist_ood)` calls `metrics_from_histograms(hist_ood, hist_id)`.
- **Ground truth.** OOD: raw 17 or 28. ID: mapped ≠ 24. Ignored: every other point; it stays in the geometry but is left out of every metric.
- **Evaluation labels.** Train id 0–23 for ID, 24 for OOD, 25 for ignored.
- **Geometry.**
  - d is the 3D distance to the nearest point of the frame with another evaluation label, capped at 3 m.
  - Boundary when d < 0.5 m, center when d ≥ 0.5 m.
  - Bands: [0, 0.25), [0.25, 0.5), [0.5, 1), [1, 2), ≥ 2 m.
- **Fine bins.**
  - g and u: one bin [0, 1e-40), then 100 log-spaced bins per decade from 1e-40 to 0.01, then bins of width 1e-4 up to 0.5 (g) or 1.0 (u). Every power of ten is an exact edge.
  - Energy: bins of width 0.005 over [−200, 50]. Values outside are counted, and the count must be 0.
- **Blocks.** 50 consecutive frames of one sequence, in pkl order. A tail under 25 frames joins the previous block, so Test has 53 blocks and Cetran 20.
- **KL.**
  - Up to 100 coarse bins per score and set, of equal mass under the equal-weight ID/OOD mixture with the regions pooled, cut at fine edges.
  - Add 0.5 to every count. Values are in nats.
  - J = KL(ID‖OOD) + KL(OOD‖ID).
- **τ95.** The largest fine edge with at least 95% of the set's OOD points at or above it. A point is predicted OOD when its score is at least τ95.
- **Bootstrap.** 1,000 resamples with seed 0. Blocks are drawn with replacement within each sequence, and each sequence keeps its block count. The intervals are 95% percentile intervals.
- **Verdict.**
  - Per set: "center" when the ΔJ and ΔAUROC intervals both lie above 0, "boundary" when both lie below 0, otherwise "unclear".
  - Per score: "supports" when the set verdict is center on both Test and Cetran, "contradicts" when it is boundary on both, otherwise "mixed".
  - Test + Cetran never votes. AP and FPR@95 never vote.
- **Checks.**
  - Agreement with the sweep logs within 0.1 AUROC, 0.1 AP and 0.5 FPR@95, after the g and u fine bins below 1e-7 are merged into one.
  - Rows with τ95 < 1e-5 are listed but exempt.
  - Under 1% of any g or u score's OOD points may fall in [0, 1e-40).
  - A FAIL is never hidden.
- **Samples.** They are picked from labels only, before any score is looked at. At most 14.
  - Per sequence: the frame with the most OOD points, and the median frame among those with at least 1,000 OOD points. Ties go to the lower frame id.
  - Plus the two preview frames, `(2024-04-29) One-North Route 2 Day/00000570` and `(2026-02-04) Cetran Run AM/00001441`.
  - Close-up window: centred on the largest OOD object (OOD points joined when closer than 0.6 m), with half-size max(8 m, half the object's horizontal extent + 2 m).
- **Colours.** ID and TN #2CA02C, OOD and TP #1A5FD0, ignored #BDBDBD, ID boundary #FF8C00, OOD boundary #D61AD6, FP #E41A1C, FN #E6AB02.
- **Outputs.** `work_dirs/p3former_2xb1_3x_dso_ood_dump/center_boundary/`, a symlink to `/mnt/sandisk/khoadv/P3Former_OOD/p3former_2xb1_3x_dso_ood_dump/center_boundary/`.
- A is shared. Check the load before a long job, size `--workers` to the free cores, and start multi-hour jobs with `nohup setsid`.
- **Tests.** Synthetic data only. They follow `tests/test_sweep_bipartitions.py`: a module docstring with the run command, `sys.path` inserts, functions that print `<name> passed`, and a `__main__` runner that ends with `ALL TESTS PASSED`. They may use `pytest.raises`.
- Shell scripts written for the user use full paths, few variables and plain comments.

## Calls made in this plan

The spec leaves these open, and these are this plan's choices. Change them here before execution if any is wrong.

1. `--limit N` keeps the first N // 2 frames of Test and of Cetran. The smoke run's `--limit 20` therefore reads 20 frames.
2. A score and set's coarse KL bins are fixed from the whole set. Every subset and every bootstrap resample uses them.
3. "The median" frame is taken at the lower median of the eligible OOD counts, at the lowest frame id with that count.
4. Test + Cetran also gets bootstrap intervals and a set verdict. They are reported but never vote.
5. On the website, the left side toggles between ground truth and center/boundary. The colouring picker on the right holds the 34 prediction views (flat MSP and the 33 splits), and N / P step through them.
6. `summary.md` holds the tables and some templated facts. The written reading goes into the experiment record and `DOCs.md`, so that a re-run never overwrites it.
7. Small additions beyond the spec:
   - the statistics live in their own module and test file;
   - the analysis gets `--skip-accumulate` and `--resamples`;
   - non-finite logits fail the alignment check;
   - output folders inside `data/` are refused, and so are non-empty `ply/` and `site/` folders;
   - the website keeps the close-up window's points even beyond ±45 m;
   - Cetran's totals (980 frames and 295,519,481 points, from its dump log) and the sweep logs' ID/OOD counts are checked exactly;
   - a test runs `decode.js` under node.
8. The viewer, `view_class_frames.py`, is not on this branch. It is on `origin/mac-visualization` (commit 1185b73), so the tests copy its folder regex, file order and `load_csv_meta`. The viewer runs on the Mac, so `ply/` (about 4.5 GB) has to be copied there to be viewed.

## Review Focus

1. **The page's decoder drifts from the encoder.** If `decode.js` unpacks the 2-bit outcomes differently from `encode_frame`, the page shows another split's errors and nothing looks broken. Task 11 runs `decode.js` under node on an encoded frame.
2. **Non-finite logits.** A NaN or ±inf logit would land in a bin as a most-OOD score, without any error. Task 3 makes it an alignment failure and tests it.
3. **Mixed runs.** These would mix the outputs of two runs silently:
   - `--skip-accumulate` over a `hist.npz` built for another split list or another `--limit`. Task 8 refuses it.
   - An export or a site build over files left by an earlier run. Tasks 10 and 12 refuse non-empty `ply/` and `site/` folders.

   Parts C and D take the frame list from `meta.json`, never from a glob of `samples/`.
4. **Writing under `data/`.** A mistyped `--out-dir`, or a symlink that resolves into the annotation tree, would write next to the dataset. `ensure_outside_data` guards both the analysis and the export, and Tasks 8 and 10 test it, a symlink included.
5. **A close-up window that extends past ±45 m.** The page would draw a half-empty close-up. In Task 11, `prepare_frame` keeps the window's points, and a test covers it.

## Files

| File | Responsibility |
| --- | --- |
| `tools/center_boundary/center_boundary_stats.py` | pure histogram statistics: fine bins, binning, blocks, metrics, coarse bins, KL and J, τ95, bootstrap, verdicts |
| `tools/center_boundary/center_boundary.py` | Part A command line: frames and alignment, edge distances, scores, accumulation, the split list, tables, samples and sidecars, checks |
| `tools/center_boundary/plot_center_boundary.py` | Part B: figures and `summary.md` |
| `tools/center_boundary/export_center_boundary.py` | Part C: the `ply` subcommand |
| `tools/center_boundary/build_center_boundary_site.py` | Part D: frame binaries, manifest, the site folder |
| `tools/center_boundary/site/index.html`, `decode.js` | the page and its decoder, which the site build copies into `CB_DIR/site/` |
| `tests/center_boundary_fixtures.py` | synthetic PLYs, dumps, pkls and sweep logs; cached analysed datasets |
| `tests/test_center_boundary_stats.py` | Tasks 1–2. The spec puts these tests in `test_center_boundary.py`; here they follow the module split. |
| `tests/test_center_boundary.py` | Tasks 3–8 |
| `tests/test_plot_center_boundary.py`, `tests/test_export_center_boundary.py`, `tests/test_build_center_boundary_site.py` | Parts B–D |
| `DOCs.md`, `docs/experiments/<date>-center-boundary.md`, `.claude/CLAUDE.md`, `.claude/memory.md`, `.claude/rules/{branches,offline-tools,testing}.md` | Task 15 |

Every new test file starts like this:

```python
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.join(_REPO_ROOT, 'tools'), os.path.join(_REPO_ROOT, 'tools', 'center_boundary'),
           os.path.join(_REPO_ROOT, 'tests')):
    sys.path.insert(0, _p)
import center_boundary_stats as S        # and/or: import center_boundary as CB; import center_boundary_fixtures as fx
```

`tools/center_boundary/` must be on the path. With only `tools/` there, `import center_boundary` does not fail: it returns the folder itself as an empty namespace package, and the first `CB.<name>` raises `AttributeError`.

Each tool puts three folders on `sys.path`, the way `tools/sweep_bipartitions.py` puts two: its own folder, `tools/` (for `sweep_bipartitions` and `summarize_hierarchy_ablation`) and the repo root. They are one, two and three `osp.dirname`s of `osp.abspath(__file__)`.

---

### Task 1: Bins, blocks and measures

**Files:**
- Create: `tools/center_boundary/center_boundary_stats.py`
- Test: `tests/test_center_boundary_stats.py`

**Interfaces:**
- Consumes: `evaluation.functional.ood_eval.metrics_from_histograms`, and `binary_ood_metrics` in the test.
- Produces:
  - `ID, OOD = 0, 1` (label axis); `CENTER, BOUNDARY = 0, 1` (region axis); `FLOOR = 1e-40`.
  - `fine_edges(kind: str) -> np.ndarray`:
    - `kind` is `'g'`, `'u'` or `'energy'`;
    - float64, strictly increasing, cached and read-only.
  - `bin_index(values: np.ndarray, edges: np.ndarray) -> np.ndarray`:
    - int64; bin i is [edges[i], edges[i+1]);
    - values below the first edge go to bin 0, values at or above the last edge go to the last bin.
  - `score_axis(split_names: Sequence[str]) -> Dict[str, object]`:
    - `names = ['flat-msp', 'flat-energy', *split_names]`;
    - `kinds = ['u', 'energy', 'g', ...]`;
    - `offsets`: int64 [S + 1], where score k owns bins `offsets[k]:offsets[k+1]` of the concatenated axis.
  - `assign_blocks(sequences: Sequence[str], size: int = 50, min_tail: int = 25) -> np.ndarray`: an int64 block id per frame, 0-based.
  - `ood_metrics(hist_id, hist_ood) -> Dict[str, float]`: `auroc`, `ap`, `fpr95` in [0, 1].
  - `coarse_cuts(hist_id, hist_ood, n_coarse: int = 100) -> np.ndarray`: int64 fine-bin indices, starting at 0 and ending at n.
  - `merge_bins(hist: np.ndarray, cuts: np.ndarray) -> np.ndarray`: sums along the last axis.
  - `kl_divergences(c_id, c_ood, alpha: float = 0.5) -> Tuple[float, float, float]`: KL(ID‖OOD), KL(OOD‖ID) and J.
  - `tau95_index(hist_ood) -> int`.
  - `measures(hist_id, hist_ood, cuts) -> Dict[str, float]`: `n_id`, `n_ood`, `auroc`, `ap`, `fpr95`, `kl_id_ood`, `kl_ood_id`, `j`.
  - `merge_below(hist: np.ndarray, edges: np.ndarray, cut: float) -> Tuple[np.ndarray, np.ndarray]`:
    - merges the bins below `cut` into one, along the last axis, and returns the new histogram and edges;
    - raises `ValueError` when `cut` is not an edge.

- [ ] **Step 1: Write the failing tests** in `tests/test_center_boundary_stats.py`

```python
def test_fine_edges():
    g, u, e = S.fine_edges('g'), S.fine_edges('u'), S.fine_edges('energy')
    assert (len(g) - 1, len(u) - 1, len(e) - 1) == (8701, 13701, 50000)
    for edges in (g, u, e):
        assert np.all(np.diff(edges) > 0)
    assert g[0] == 0.0 and g[1] == 1e-40 and g[-1] == 0.5 and u[-1] == 1.0
    assert np.array_equal(g, u[:len(g)])
    edge_set = set(g.tolist())
    for p in range(-40, 0):                       # 1e-7 and 1e-5 included
        assert float(f'1e{p}') in edge_set
    assert ((g >= 1e-7) & (g < 1e-6)).sum() == 100
    assert np.allclose(np.diff(g[g >= 0.01]), 1e-4, rtol=0, atol=1e-12)
    assert e[0] == -200.0 and e[-1] == 50.0 and np.allclose(np.diff(e), 0.005)


def test_bin_index():
    g = S.fine_edges('g')
    b = S.bin_index(np.array([0.0, 5e-41, 1e-40, 1e-7, np.nextafter(1e-7, 0), 0.5, 0.7]), g)
    assert b[0] == b[1] == 0 and b[2] == 1
    assert g[b[3]] == 1e-7 and g[b[4] + 1] == 1e-7          # an edge opens its own bin
    assert b[5] == b[6] == len(g) - 2                        # top bin closed, overflow clipped


def test_score_axis():
    ax = S.score_axis(['s0.1', 's16'])
    assert ax['names'] == ['flat-msp', 'flat-energy', 's0.1', 's16']
    assert ax['kinds'] == ['u', 'energy', 'g', 'g']
    assert list(ax['offsets']) == [0, 13701, 63701, 72402, 81103]


def test_assign_blocks():
    assert S.assign_blocks(['a'] * 1486 + ['b'] * 681 + ['c'] * 458).max() + 1 == 53
    assert S.assign_blocks(['d'] * 401 + ['e'] * 202 + ['f'] * 377).max() + 1 == 20
    assert np.bincount(S.assign_blocks(['x'] * 74)).tolist() == [74]
    assert np.bincount(S.assign_blocks(['x'] * 75)).tolist() == [50, 25]
    assert np.bincount(S.assign_blocks(['x'] * 20)).tolist() == [20]
    assert np.bincount(S.assign_blocks(['x'] * 60 + ['y'] * 10)).tolist() == [60, 10]
    with pytest.raises(ValueError):
        S.assign_blocks(['x', 'y', 'x'])                     # a sequence must be contiguous


def test_coarse_cuts():
    rng = np.random.RandomState(0)
    h_id, h_ood = rng.poisson(50, 2000), rng.poisson(5, 2000)
    cuts = S.coarse_cuts(h_id, h_ood)
    assert cuts[0] == 0 and cuts[-1] == 2000 and np.all(np.diff(cuts) > 0) and len(cuts) <= 101
    w = 0.5 * h_id / h_id.sum() + 0.5 * h_ood / h_ood.sum()
    assert S.merge_bins(w, cuts).max() <= 0.01 + w.max() + 1e-12
    h_id[700] = 10 * h_id.sum()                              # one fine bin holds ~45% of the mixture
    cuts = S.coarse_cuts(h_id, h_ood)
    assert 701 in cuts and len(cuts) < 101                   # coinciding cuts dropped


def test_kl_divergences():
    a, b, j = S.kl_divergences(np.array([3, 1]), np.array([1, 3]))
    assert np.isclose(a, 0.4 * np.log(7 / 3)) and np.isclose(b, a) and np.isclose(j, 0.8 * np.log(7 / 3))
    assert S.kl_divergences(np.array([4, 2, 9]), np.array([4, 2, 9]))[2] == 0.0
    a, _, j = S.kl_divergences(np.array([5, 0]), np.array([0, 5]))   # +0.5 keeps empty bins finite
    assert np.isclose(a, 5 / 6 * np.log(11)) and np.isclose(j, 5 / 3 * np.log(11))


def test_tau95_and_measures():
    assert S.tau95_index(np.array([3, 2, 5, 90])) == 2
    assert S.tau95_index(np.array([10, 0, 5, 85])) == 0
    rng = np.random.RandomState(1)
    h_id, h_ood = rng.poisson(30, 500), rng.poisson(3, 500)
    j = S.tau95_index(h_ood)
    tail = np.cumsum(h_ood[::-1])[::-1]
    assert tail[j] / h_ood.sum() >= 0.95 and tail[j + 1] / h_ood.sum() < 0.95
    assert np.isclose(S.ood_metrics(h_id, h_ood)['fpr95'], h_id[j:].sum() / h_id.sum())
    m = S.measures(h_id, h_ood, S.coarse_cuts(h_id, h_ood))
    assert (m['n_id'], m['n_ood']) == (h_id.sum(), h_ood.sum()) and m['j'] > 0


def test_metrics_match_binary_ood_metrics():
    rng = np.random.RandomState(2)
    s = np.array([1e-9, 3e-6, 2e-3, 0.02, 0.3])[rng.randint(0, 5, 4000)]
    ood = rng.rand(4000) < 0.1 + 0.15 * (s > 1e-3)
    n = len(S.fine_edges('g')) - 1
    b = S.bin_index(s, S.fine_edges('g'))
    m = S.ood_metrics(np.bincount(b[~ood], minlength=n), np.bincount(b[ood], minlength=n))
    ref = binary_ood_metrics([s], [ood], num_bins=2**20)
    assert all(abs(m[k] - ref[k]) < 1e-9 for k in ('auroc', 'ap', 'fpr95'))


def test_merge_below():
    g = S.fine_edges('g')
    h = np.arange(len(g) - 1)
    merged, edges = S.merge_below(h, g, 1e-7)
    j = int(np.flatnonzero(g == 1e-7)[0])
    assert merged[0] == h[:j].sum() and np.array_equal(merged[1:], h[j:]) and merged.sum() == h.sum()
    assert edges[0] == 0.0 and edges[1] == 1e-7 and len(edges) == len(merged) + 1
    with pytest.raises(ValueError):
        S.merge_below(h, g, 1.5e-7)
```

- [ ] **Step 2: Run the tests and check that they fail**

Run: `$PY -m pytest -q tests/test_center_boundary_stats.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'center_boundary_stats'`.

- [ ] **Step 3: Implement the functions above in `tools/center_boundary/center_boundary_stats.py`.** The module docstring says what it holds; it has no CLI.
  - **Edges.**
    - The log part is `10.0 ** (np.arange(-4000, -199) / 100)`, with the 39 decade edges overwritten by `float(f'1e{p}')`.
    - The linear part is `np.arange(101, 5001) / 1e4` for g and `np.arange(101, 10001) / 1e4` for u.
    - The edges are `[0.0, *log, *linear]`.
    - Energy is `-200 + np.arange(50001) / 200`.
  - **`bin_index`** is `np.clip(np.searchsorted(edges, values, side='right') - 1, 0, len(edges) - 2)`.
  - **`assign_blocks`.**
    - Per contiguous run of one sequence: `n // size` full blocks.
    - The remainder forms its own block when it is ≥ `min_tail` or there is no full block; otherwise it joins the last full block.
    - A sequence that reappears after another raises `ValueError`.
  - **`coarse_cuts`.**
    - The mixture mass is w = 0.5·h_id/N_id + 0.5·h_ood/N_ood, and F = [0, cumsum(w)].
    - cut_k = `np.searchsorted(F, k / n_coarse, side='left')` for k = 1…n_coarse−1.
    - The cuts are `np.unique([0, *cut_k, n])`.
  - **`kl_divergences`.** p = (c_id + α)/Σ and q = (c_ood + α)/Σ; KL(p‖q) = Σ p·log(p/q).
  - **`tau95_index`.** The largest j with `tail[j] / n_ood >= 0.95`, which is the comparison `metrics_from_histograms` makes.
  - **`merge_below`.** Finds j with `edges[j] == cut` exactly.

- [ ] **Step 4: Run the tests and check that they pass**

Run: `$PY -m pytest -q tests/test_center_boundary_stats.py`
Expected: 9 passed. `$PY tests/test_center_boundary_stats.py` also ends with `ALL TESTS PASSED`.

- [ ] **Step 5: Commit**

```bash
[ "$(git branch --show-current)" = ood-baselines/center-boundary ] && git add tools/center_boundary/center_boundary_stats.py tests/test_center_boundary_stats.py && git commit -m "Add histogram bins, blocks and measures for the center/boundary analysis" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2: Bootstrap and verdict

**Files:**
- Modify: `tools/center_boundary/center_boundary_stats.py`
- Test: `tests/test_center_boundary_stats.py`

**Interfaces:**
- Consumes: `measures`, `score_axis`, `ID/OOD/CENTER/BOUNDARY` (Task 1).
- Produces:
  - `bootstrap_weights(block_sequence: Sequence[str], n_resamples: int = 1000, seed: int = 0) -> np.ndarray`:
    - int32 [R, nb]: how often each block is drawn in each resample;
    - `block_sequence[b]` is the sequence of block b.
  - `bootstrap_deltas(block_hist: np.ndarray, weights: np.ndarray, axis: Dict, cuts: Sequence[np.ndarray]) -> np.ndarray`:
    - `block_hist` is int32 [nb, 2 (label), 2 (region), B];
    - returns float64 [R, S, 2]: (J_center − J_boundary, AUROC_center − AUROC_boundary), with AUROC in [0, 1].
  - `percentile_ci(values: np.ndarray) -> Tuple[float, float]`: `np.percentile(values, [2.5, 97.5])`.
  - `set_verdict(ci_dj, ci_dauroc) -> str`: `'center' | 'boundary' | 'unclear'`, with strict inequalities.
  - `score_verdict(test: str, cetran: str) -> str`: `'supports' | 'contradicts' | 'mixed'`.

- [ ] **Step 1: Write the failing tests** (append them to the test file and to its `__main__` runner)

```python
def test_bootstrap_weights():
    seq = ['a'] * 5 + ['b'] * 3
    w = S.bootstrap_weights(seq, n_resamples=200, seed=0)
    assert w.shape == (200, 8) and w.dtype == np.int32
    assert np.array_equal(w, S.bootstrap_weights(seq, n_resamples=200, seed=0))
    assert not np.array_equal(w, S.bootstrap_weights(seq, n_resamples=200, seed=1))
    assert np.all(w[:, :5].sum(1) == 5) and np.all(w[:, 5:].sum(1) == 3)   # within each sequence
    assert w[:, :5].max() > 1                                              # with replacement


def _known_blocks(rng, nb):
    h = np.zeros((nb, 2, 2, 3), np.int32)
    n = rng.randint(50, 500, nb)
    h[:, S.ID, S.CENTER, 0] = n                                     # center: perfectly separated
    h[:, S.OOD, S.CENTER, 2] = n // 10 + 1
    h[:, S.ID, S.BOUNDARY] = h[:, S.OOD, S.BOUNDARY] = rng.randint(1, 50, (nb, 3))   # boundary: identical
    return h


def test_bootstrap_ci_covers_known_difference():
    rng = np.random.RandomState(0)
    h = _known_blocks(rng, 12)
    axis = {'names': ['x'], 'kinds': ['g'], 'offsets': np.array([0, 3])}
    w = S.bootstrap_weights(['a'] * 7 + ['b'] * 5, n_resamples=300)
    d = S.bootstrap_deltas(h, w, axis, [np.array([0, 1, 2, 3])])
    assert d.shape == (300, 1, 2)
    assert np.allclose(d[:, 0, 1], 0.5)                             # ΔAUROC = 1.0 - 0.5 in every resample
    assert np.all(d[:, 0, 0] > 0)                                   # J(boundary) = 0
    noisy = h.copy()
    noisy[:, S.OOD, S.CENTER, 0] = rng.randint(0, 40, 12)           # center now varies by block
    d = S.bootstrap_deltas(noisy, w, axis, [np.array([0, 1, 2, 3])])
    full = noisy.sum(0)
    m_c = S.measures(full[S.ID, S.CENTER], full[S.OOD, S.CENTER], np.array([0, 1, 2, 3]))
    m_b = S.measures(full[S.ID, S.BOUNDARY], full[S.OOD, S.BOUNDARY], np.array([0, 1, 2, 3]))
    lo, hi = S.percentile_ci(d[:, 0, 1])
    assert lo <= m_c['auroc'] - m_b['auroc'] <= hi


def test_verdict_rules():
    assert S.set_verdict((0.1, 0.3), (0.2, 0.5)) == 'center'
    assert S.set_verdict((-0.3, -0.1), (-0.5, -0.2)) == 'boundary'
    assert S.set_verdict((0.1, 0.3), (-0.1, 0.2)) == 'unclear'
    assert S.set_verdict((0.0, 0.3), (0.1, 0.2)) == 'unclear'      # a bound at 0 is not above 0
    assert S.set_verdict((-0.3, 0.0), (-0.2, -0.1)) == 'unclear'
    assert S.set_verdict((0.1, 0.3), (-0.5, -0.2)) == 'unclear'
    table = {('center', 'center'): 'supports', ('boundary', 'boundary'): 'contradicts'}
    for t in ('center', 'boundary', 'unclear'):
        for c in ('center', 'boundary', 'unclear'):
            assert S.score_verdict(t, c) == table.get((t, c), 'mixed')
```

- [ ] **Step 2: Run the tests and check that they fail**

Run: `$PY -m pytest -q tests/test_center_boundary_stats.py`
Expected: the three new tests fail with `AttributeError`.

- [ ] **Step 3: Implement them.**
  - **`bootstrap_weights`.**
    - Use `rng = np.random.default_rng(seed)`, with the sequences in order of first appearance.
    - For each resample, and then each sequence with n_s blocks: `draw = rng.integers(0, n_s, n_s)`, then `w[r, blocks_of_s] = np.bincount(draw, minlength=n_s)`.
  - **`bootstrap_deltas`.**
    - Cast `block_hist` to float64 once, reshaped [nb, −1].
    - Per resample: `H = np.rint(weights[r] @ flat).astype(np.int64)`, which is exact below 2^53.
    - Per score k: run `measures` on the center and boundary slices with `cuts[k]`.
    - The resamples may be split across processes, but the result must not depend on how.

- [ ] **Step 4: Run the tests and check that they pass**

Run: `$PY -m pytest -q tests/test_center_boundary_stats.py`
Expected: 12 passed.

- [ ] **Step 5: Commit**

```bash
[ "$(git branch --show-current)" = ood-baselines/center-boundary ] && git add tools/center_boundary/center_boundary_stats.py tests/test_center_boundary_stats.py && git commit -m "Add the block bootstrap and the verdict rules" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3: Frame primitives

**Files:**
- Create: `tools/center_boundary/center_boundary.py`, `tests/center_boundary_fixtures.py`
- Test: `tests/test_center_boundary.py`

**Interfaces:**
- Consumes: `datasets.transforms.dso_loading.read_dso_ply`, and `p3former.utils.ood_scores.compute_ood_scores` in the test.
- Produces, in `center_boundary.py`:
  - **Constants.**
    - `OOD_RAW_IDS = (17, 28)`, `IGNORE_INDEX = 24`, `OOD_LABEL = 24`, `IGNORED_LABEL = 25`.
    - `CAP = 3.0`, `REGION_CUT = 0.5`, `BAND_EDGES = (0.25, 0.5, 1.0, 2.0)`.
    - `BAND_NAMES = ('0-0.25', '0.25-0.5', '0.5-1', '1-2', '2+')`.
    - `LABEL_CFG = 'configs/_base_/datasets/dso_panoptic_lpmix.py'`.
  - `class AlignmentError(ValueError)`.
  - `slug(text: str) -> str`. This is `'-'.join(text.replace('(', ' ').replace(')', ' ').split())`, as in the viewer's `pick_class_frames.py`.
  - `label_lut(cfg_path: str = LABEL_CFG) -> np.ndarray`: int64 [256]. Raw ids missing from `labels_map` map to 24.
  - `check_alignment(dump: Mapping[str, np.ndarray], ply: np.ndarray, lut: np.ndarray, ply_path: str, sample_id: str) -> None`:
    - raises `AlignmentError("<sample_id>: <check> ...")`;
    - the checks run in this order: `points`, `logits` (all finite), `mapped`, `ood`, `valid`, `lidar_path` (normpaths equal).
  - `eval_labels(mapped: np.ndarray, ood: np.ndarray) -> np.ndarray`: uint8.
  - `edge_distance(xyz: np.ndarray, labels: np.ndarray, cap: float = CAP) -> np.ndarray`: float32.
  - `regions_and_bands(d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]`: uint8 region (0 center, 1 boundary) and uint8 band (0–4).
  - `frame_scores(logits16: np.ndarray, a_masks: np.ndarray) -> np.ndarray`:
    - float64 [2 + S, N]: row 0 is u, row 1 is Energy, row 2 + k is g of split k;
    - `a_masks` is bool [S, 24], True for the classes of side A.
- Produces, in `center_boundary_fixtures.py`:
  - `PLY_DTYPE`: the DSO 27-byte record, i.e. x, y, z, intensity, device_id `<f4`; semantic `u1`; instance `<u2`; isVisible `u1`; red, green, blue `u1`.
  - `write_ply(path: str, records: np.ndarray) -> None`: writes the header of a real DSO file (`ply`, `format binary_little_endian 1.0`, `element vertex N`, one `property` line per field, `end_header`, LF line endings), then the records.
  - `aligned_dump(records, lut, ply_path, logits=None, seed=0) -> Dict[str, object]`: an npz-like dict with `logits` (float16 [N, 24]), `ood`, `valid`, `mapped` (int16) and `lidar_path`, consistent with `records`.

- [ ] **Step 1: Write the failing tests**

```python
def test_excluded_analyses_not_used():
    folder = os.path.join(_REPO_ROOT, 'tools', 'center_boundary')
    paths = glob.glob(os.path.join(folder, '*.py')) + glob.glob(os.path.join(folder, 'site', '*'))
    assert os.path.join(folder, 'center_boundary.py') in paths
    for path in paths:
        text = open(path).read()
        for word in ('divided_mass', 'resemblance'):
            assert word not in text, f'{path} mentions {word}'


def test_slug_and_label_lut():
    assert CB.slug('(2024-04-29) One-North Route 2 Day') == '2024-04-29-One-North-Route-2-Day'
    lut = CB.label_lut()
    assert lut.shape == (256,) and lut[3] == 0 and lut[15] == 16 and lut[27] == 23
    assert all(lut[r] == 24 for r in (0, 17, 25, 26, 28, 29, 30, 255))


def _aligned_frame(n=200):
    rng = np.random.RandomState(0)
    rec = np.zeros(n, fx.PLY_DTYPE)
    rec['x'], rec['y'], rec['z'] = rng.uniform(-5, 5, (3, n))
    rec['semantic'] = rng.choice([0, 3, 8, 15, 17, 22, 24, 28], n)
    lut = CB.label_lut()
    return fx.aligned_dump(rec, lut, 'x/a.ply'), rec, lut


def test_check_alignment_raises_on_each_mismatch():
    dump, ply, lut = _aligned_frame()
    CB.check_alignment(dump, ply, lut, 'x/a.ply', 'seq/00000001')
    mutations = (
        ('points', lambda d: d.update(logits=d['logits'][1:], mapped=d['mapped'][1:])),
        ('logits', lambda d: d['logits'].__setitem__((0, 0), np.nan)),
        ('mapped', lambda d: d['mapped'].__setitem__(0, (d['mapped'][0] + 1) % 24)),
        ('ood', lambda d: d['ood'].__setitem__(0, not d['ood'][0])),
        ('valid', lambda d: d['valid'].__setitem__(0, not d['valid'][0])),
        ('lidar_path', lambda d: d.update(lidar_path='y/a.ply')))
    for check, mutate in mutations:
        bad = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in dump.items()}
        mutate(bad)
        with pytest.raises(CB.AlignmentError, match=check):
            CB.check_alignment(bad, ply, lut, 'x/a.ply', 'seq/00000001')


def test_eval_labels():
    mapped = np.array([0, 23, 24, 24, 5], np.int16)
    ood = np.array([0, 0, 1, 0, 0], bool)
    assert CB.eval_labels(mapped, ood).tolist() == [0, 23, 24, 25, 5]


def test_edge_distance_brute_force():
    rng = np.random.RandomState(0)
    xyz = rng.uniform(0, 6, (400, 3)).astype(np.float32)
    labels = rng.choice(np.array([0, 3, 24, 25], np.uint8), 400)
    xyz = np.concatenate([xyz, xyz[:10]])                       # duplicates: 5 same label, 5 another
    labels = np.concatenate([labels, labels[:5], (labels[5:10] + 1) % 26]).astype(np.uint8)
    d = CB.edge_distance(xyz, labels)
    full = np.linalg.norm(xyz[:, None].astype(np.float64) - xyz[None], axis=-1)
    full[labels[:, None] == labels[None]] = np.inf             # same label never counts; ignored (25) does
    assert d.dtype == np.float32 and np.allclose(d, np.minimum(full.min(1), 3.0), atol=1e-5)
    assert np.all(d[[5, 6, 7, 8, 9, 405, 406, 407, 408, 409]] == 0)
    assert np.all(CB.edge_distance(xyz, np.zeros(len(xyz), np.uint8)) == 3.0)
    far = np.array([[0, 0, 0], [4, 0, 0]], np.float32)
    assert CB.edge_distance(far, np.array([1, 2], np.uint8)).tolist() == [3.0, 3.0]   # the cap


def test_regions_and_bands():
    d = np.array([0, 0.2499, 0.25, 0.4999, 0.5, 0.9999, 1.0, 1.9999, 2.0, 3.0], np.float32)
    region, band = CB.regions_and_bands(d)
    assert region.tolist() == [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]   # d = 0.5 is center
    assert band.tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]


def test_frame_scores_brute_force():
    rng = np.random.RandomState(0)
    z = (2 * rng.randn(30, 24)).astype(np.float16)
    z[:20, 5] = 30                                              # confident: u and g near 1e-13
    masks = np.zeros((3, 24), bool)
    masks[0, 5] = True; masks[1, [0, 1, 2]] = True; masks[2, 12:] = True
    s = CB.frame_scores(z, masks)
    assert s.shape == (5, 30) and s.dtype == np.float64
    for i in range(30):
        zi = [float(v) for v in z[i]]
        m = max(zi)
        lse = m + math.log(math.fsum(math.exp(v - m) for v in zi))
        p = [math.exp(v - lse) for v in zi]
        top = max(range(24), key=lambda c: p[c])
        u = math.fsum(p[c] for c in range(24) if c != top)
        assert abs(s[0, i] - u) <= 1e-12 * u and abs(s[1, i] + lse) <= 1e-9
        for k in range(3):
            g = min(math.fsum(p[c] for c in range(24) if masks[k, c]),
                    math.fsum(p[c] for c in range(24) if not masks[k, c]))
            assert abs(s[2 + k, i] - g) <= 1e-12 * g
    ref = compute_ood_scores(torch.from_numpy(z.astype(np.float32)))['energy'].numpy()
    assert np.allclose(s[1], ref, atol=1e-4)
```

- [ ] **Step 2: Run the tests and check that they fail**

Run: `$PY -m pytest -q tests/test_center_boundary.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'center_boundary_fixtures'`. `import center_boundary` does not fail yet: the folder from Task 1 imports as an empty namespace package.

- [ ] **Step 3: Implement the fixtures helpers and the functions above**
  - **Threads.** Before importing numpy, `center_boundary.py` sets `os.environ.setdefault` to `'1'` for `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS`, since it runs as many worker processes.
  - **`label_lut`.** Uses `mmengine.config.Config.fromfile(cfg_path)`, then `cfg.labels_map` and `cfg.metainfo['max_label']`, as `_DSODataset.get_seg_label_mapping` does.
  - **`edge_distance`.** For each label L present:
    - build `cKDTree` over the float64 xyz of the points whose label ≠ L;
    - query the points of label L with `k=1, distance_upper_bound=cap`;
    - inf becomes `cap`, and the result is `min(d, cap)`;
    - when no other label exists, every point gets `cap`.
  - **`regions_and_bands`.** The band is `np.searchsorted(BAND_EDGES, d, side='right')`, and the region is `d < REGION_CUT`.
  - **`frame_scores`.** It may work in chunks of 65,536 points.
    - z = float64 logits, m = row max, e = exp(z − m), s = Σe, p = e / s.
    - u: zero p at the argmax column, then sum the row.
    - Energy = −(m + log s).
    - P_A = p @ A.T and P_B = p @ (1 − A).T, with A = `a_masks` as float64; g = min(P_A, P_B), transposed to [S, N].

- [ ] **Step 4: Run the tests and check that they pass**

Run: `$PY -m pytest -q tests/test_center_boundary.py`
Expected: 7 passed.

- [ ] **Step 5: Commit**

```bash
[ "$(git branch --show-current)" = ood-baselines/center-boundary ] && git add tools/center_boundary/center_boundary.py tests/center_boundary_fixtures.py tests/test_center_boundary.py && git commit -m "Add frame alignment, edge distances and float64 scores" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4: The split list from the sweep logs

**Files:**
- Modify: `tools/center_boundary/center_boundary.py`, `tests/center_boundary_fixtures.py`
- Test: `tests/test_center_boundary.py`

**Interfaces:**
- Consumes: `parse_logs`, `summarise` and `_improvement` from `tools/summarize_hierarchy_ablation.py`, and `CLASSES` and `canonical` from `tools/sweep_bipartitions.py`.
- Produces, in `center_boundary.py`:
  - `SET_LOG_SUFFIX = {'cetran': '', 'test': '_test', 'test_cetran': '_test_cetran'}`.
  - `sweep_logs(dump_root: str, set_key: str) -> List[str]`:
    - returns `[<dump_root>/singletons<sfx>/bipartitions.log, <dump_root>/bipartitions<sfx>/bipartitions.log]`, in that order;
    - raises `FileNotFoundError` naming a missing log.
  - `robust_splits(dump_root: str) -> List[Dict]`:
    - keys: `name`, `ids` (tuple of int), `names` (tuple of class names), `improvement` (dict over `cetran`, `test`, `test_cetran`), `worst`;
    - ordered by −worst, then by name.
  - `split_masks(splits: List[Dict]) -> np.ndarray`: bool [S, 24].
  - `write_splits_tsv(path: str, splits: List[Dict]) -> None` and `read_splits_tsv(path: str) -> List[Dict]`.
    - Columns: `rank name ids_A names_A improvement_cetran improvement_test improvement_test_cetran worst`, tab-separated.
    - The ids are joined with `.` and the names with `, `; floats use `%.4f`.
- Produces, in the fixtures:
  - `write_sweep_log(path: str, rows: Dict[str, Tuple[float, float, float]], n_id: int, n_ood: int) -> None`:
    - writes the real layout: the `work_dir = '...'` line, the `# offline bipartition sweep: ...` line, `Point-level OOD evaluation: <n_id> ID points, <n_ood> OOD points (...)`, the header and `method | AUROC | AP | FPR@95` rows.
  - `write_sweep_logs(dump_root, improvement, singletons=None, counts=None) -> None`:
    - writes all six logs;
    - the flat rows are fixed: msp 90/30/30, maxlogit 91/31/29, odin 92/32/28, energy 93/40/26, entropy 92/38/31;
    - for each split, the `_group_msp`, `_group_energy` and `_group_entropy` rows are the flat rows with AUROC raised by the split's improvement, and `_group_odin` equals odin;
    - `counts[set] = (n_id, n_ood)`, defaulting to (1000, 100).

- [ ] **Step 1: Write the failing tests**

```python
def test_robust_splits_from_sweep_logs():
    imp = {'cetran': {'s16': 5.0, 's0.1': 2.0, 's3.4': 2.0, 's7': 4.0},
           'test': {'s16': 9.0, 's0.1': 3.0, 's3.4': 6.0, 's7': -1.0},
           'test_cetran': {'s16': 7.0, 's0.1': 2.5, 's3.4': 4.0, 's7': 1.0}}
    single = {k: {'s16': -50.0, 's7': 10.0} for k in imp}       # the random sweep's rows must win
    with tempfile.TemporaryDirectory() as root:
        fx.write_sweep_logs(root, imp, singletons=single)
        splits = CB.robust_splits(root)
        assert [s['name'] for s in splits] == ['s16', 's0.1', 's3.4']   # s7 fails on test; tie by name
        assert splits[0]['ids'] == (16,) and splits[0]['names'] == ('overhead-bridge',)
        assert splits[0]['improvement'] == pytest.approx({'cetran': 5.0, 'test': 9.0, 'test_cetran': 7.0})
        assert splits[0]['worst'] == pytest.approx(5.0)
        assert CB.split_masks(splits)[1].nonzero()[0].tolist() == [0, 1]
        path = os.path.join(root, 'splits.tsv')
        CB.write_splits_tsv(path, splits)
        back = CB.read_splits_tsv(path)
        assert [(s['name'], s['ids']) for s in back] == [(s['name'], s['ids']) for s in splits]
    with tempfile.TemporaryDirectory() as root:
        fx.write_sweep_logs(root, {k: {'s5.3': 1.0} for k in imp})   # not a canonical name
        with pytest.raises(ValueError):
            CB.robust_splits(root)
```

- [ ] **Step 2: Run the test and check that it fails**

Run: `$PY -m pytest -q tests/test_center_boundary.py::test_robust_splits_from_sweep_logs`
Expected: FAIL with `AttributeError: ... 'write_sweep_logs'`.

- [ ] **Step 3: Implement the functions above.**
  - Per set: `rows = parse_logs(sweep_logs(...))`, then `_, summary = summarise(rows, exclude={'maxlogit', 'odin'})`, and the improvement is `_improvement(summary[name]['group']['mean'])`.
  - Keep the names present on all three sets with an improvement > 0 on each.
  - `ids = tuple(int(x) for x in name[1:].split('.'))`, and it must equal `canonical(ids)`; otherwise raise `ValueError`.
  - Class names come from `CLASSES`.

- [ ] **Step 4: Run the test and check that it passes**

Run: `$PY -m pytest -q tests/test_center_boundary.py`
Expected: 8 passed.

- [ ] **Step 5: Commit**

```bash
[ "$(git branch --show-current)" = ood-baselines/center-boundary ] && git add tools/center_boundary/center_boundary.py tests/center_boundary_fixtures.py tests/test_center_boundary.py && git commit -m "List the robust splits from the sweep logs" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 5: The analysis pass and `hist.npz`

**Files:**
- Modify: `tools/center_boundary/center_boundary.py`, `tests/center_boundary_fixtures.py`
- Test: `tests/test_center_boundary.py`

**Interfaces:**
- Consumes: Task 1 (`fine_edges`, `bin_index`, `score_axis`, `assign_blocks`) and Tasks 3–4.
- Produces, in `center_boundary.py`:
  - `SETS = ('test', 'cetran')` and `SET_SOURCES = {'test': ('logits_test', 'dso_infos_test.pkl'), 'cetran': ('logits', 'dso_infos_cetran.pkl')}`.
  - `list_frames(dump_root: str, data_root: str, limit: Optional[int] = None) -> List[Dict]`:
    - keys: `set`, `index` (within its set), `npz`, `ply`, `sample_id`, `sequence`, `frame_id`, `block` (global; Test's blocks first);
    - Test comes first, then Cetran, each in pkl order;
    - `ply = os.path.join(data_root, entry['lidar_points']['lidar_path'])`, and frame i is the i-th of the sorted `*.npz`;
    - with `limit`, it keeps the first `limit // 2` frames of each set;
    - without it, a dump whose npz count differs from its pkl raises `ValueError`.
  - `accumulate(frames: List[Dict], splits: List[Dict], workers: int) -> Dict`. Its keys:
    - `score_names` and `limit` (−1 for none);
    - `block_hist`: int32 [nb, 2 label, 2 region, B];
    - `band_hist`: int64 [2 set, 2 label, 5 band, B];
    - `energy_out`: int64 [2];
    - per block: `block_set` (int8, 0 test / 1 cetran), `block_sequence`, `block_first`, `block_last`;
    - per frame: `frame_set`, `frame_index`, `frame_block`, `frame_sample_id`, `frame_n_points`, `frame_n_id`, `frame_n_ood`, `frame_n_ignored`, `frame_n_boundary_id`, `frame_n_boundary_ood`, `frame_seconds`.
  - `save_hist(path: str, acc: Dict) -> None` and `load_hist(path: str) -> Dict`. These use uncompressed `np.savez`. Strings are stored as numpy unicode arrays, and `save_hist` also accepts plain lists of strings.
- Produces, in the fixtures:
  - `make_dataset(root: str, seed: int = 0) -> Dict[str, str]`, returning `root`, `dump_root` and `data_root`. It writes:
    - **PLYs** at `<root>/data/dso/annotations/<seq>/<frame:08d>.ply`. Each frame has 3,000 points:
      - a car (raw 3) box of 300 points near (6, 3);
      - 200 vegetation points (raw 24) near (−10, 8);
      - 100 noise points (raw 0);
      - 20 points beyond 45 m (raw 11);
      - an OOD blob of 2 m at (12, −4), raw 17 on even frames and 28 on odd ones, holding `(i * 97) % 1600` points;
      - road (raw 8) at z = 0 over ±40 m for the rest.
    - **pkls** `dso_infos_test.pkl` and `dso_infos_cetran.pkl`, laid out like the real ones.
    - **Dumps** under `<root>/dump/logits_test/` and `<root>/dump/logits/`, written with `aligned_dump`.
      - Logits are 2·N(0, 1), plus 6–10 on the true class, plus 20 more on every 10th ID point, plus 1.5 on a random class for OOD points.
      - `lidar_path` is the absolute PLY path.
    - **Sweep logs** for the robust splits `s16` (6.0), `s0.1.2.3.4` (4.0) and `s9.10` (2.0) on every set, and for `s22` (−1.0 on test, 1.0 on the others). They carry the dataset's true ID/OOD counts.

    The sequences are, for test, `(2024-01-01) Seq A` (80 frames) and `(2024-01-01) Seq B` (30), and for cetran, `(2026-01-01) Seq C` (60) and `(2026-01-01) Seq D` (26).
  - `accumulated_dataset() -> Dict`: built once per process in a temporary directory removed at exit. It returns `make_dataset`'s paths plus `frames`, `splits` and `acc` (from `accumulate(..., workers=2)`).

- [ ] **Step 1: Write the failing tests**

```python
def test_list_frames_and_blocks():
    ds = fx.accumulated_dataset()
    frames = CB.list_frames(ds['dump_root'], ds['data_root'])
    assert len(frames) == 196 and {f['set'] for f in frames[:110]} == {'test'}
    assert np.bincount([f['block'] for f in frames]).tolist() == [50, 30, 30, 60, 26]
    assert frames[0]['sample_id'] == '(2024-01-01) Seq A/00000000'
    limited = CB.list_frames(ds['dump_root'], ds['data_root'], limit=20)
    assert [f['set'] for f in limited] == ['test'] * 10 + ['cetran'] * 10


def test_block_sums_equal_direct_histograms():
    ds = fx.accumulated_dataset()
    acc, splits = ds['acc'], ds['splits']
    axis = S.score_axis([s['name'] for s in splits])
    masks, direct = CB.split_masks(splits), np.zeros((2, 2, 5, axis['offsets'][-1]), np.int64)
    for f in ds['frames']:
        with np.load(f['npz']) as z:
            logits, mapped, ood = z['logits'], z['mapped'], z['ood']
        ply = read_dso_ply(f['ply'])
        labels = CB.eval_labels(mapped, ood)
        _, band = CB.regions_and_bands(CB.edge_distance(np.stack([ply['x'], ply['y'], ply['z']], 1), labels))
        scores, valid = CB.frame_scores(logits, masks), labels != CB.IGNORED_LABEL
        for k, kind in enumerate(axis['kinds']):
            b = S.bin_index(scores[k, valid], S.fine_edges(kind)) + axis['offsets'][k]
            np.add.at(direct[CB.SETS.index(f['set'])], (ood[valid].astype(int), band[valid], b), 1)
    assert np.array_equal(acc['band_hist'], direct)
    for s in (0, 1):
        summed = acc['block_hist'][acc['block_set'] == s].sum(0, dtype=np.int64)
        assert np.array_equal(summed[:, S.BOUNDARY], direct[s][:, :2].sum(1))
        assert np.array_equal(summed[:, S.CENTER], direct[s][:, 2:].sum(1))
    assert acc['frame_n_ood'].sum() == direct[:, S.OOD].sum() // len(axis['kinds'])


def test_alignment_failure_is_fatal():
    ds = fx.accumulated_dataset()
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(ds['dump_root'], os.path.join(tmp, 'dump'))
        npz = sorted(glob.glob(os.path.join(tmp, 'dump', 'logits', '*.npz')))[3]
        with np.load(npz) as z:
            data = {k: z[k] for k in z.files}
        data['mapped'][0] = (data['mapped'][0] + 1) % 24
        np.savez(npz, **data)
        frames = CB.list_frames(os.path.join(tmp, 'dump'), ds['data_root'])
        with pytest.raises(CB.AlignmentError, match='Seq C/00000003'):
            CB.accumulate(frames, ds['splits'], workers=2)


def test_hist_roundtrip():
    acc = fx.accumulated_dataset()['acc']
    with tempfile.TemporaryDirectory() as tmp:
        CB.save_hist(os.path.join(tmp, 'hist.npz'), acc)
        back = CB.load_hist(os.path.join(tmp, 'hist.npz'))
        assert list(back['score_names']) == list(acc['score_names'])
        assert np.array_equal(back['block_hist'], acc['block_hist'])
        assert np.array_equal(back['band_hist'], acc['band_hist'])
```

- [ ] **Step 2: Run the tests and check that they fail**

Run: `$PY -m pytest -q tests/test_center_boundary.py`
Expected: the four new tests fail with `AttributeError`.

- [ ] **Step 3: Implement the fixtures and the functions above.**
  - **`accumulate`.**
    - One `multiprocessing.Pool` task per block, the largest first. With `workers == 1` it runs in-process.
    - The pool initializer holds the LUT, the masks, the score axis and the edges.
  - **Per frame**, in the worker:
    1. Load the npz and the PLY, and run `check_alignment`.
    2. Compute `eval_labels`, `edge_distance` over all points, `regions_and_bands` and `frame_scores`.
    3. Take the valid points (label ≠ 25). For each score k, compute `bin_index(...) + offsets[k]`.
    4. Add one `np.bincount` of `((ood * 5 + band) * B + bin)` with `minlength = 10 * B` into the block's int64 [2, 5, B].
    5. Count the valid Energy values outside [−200, 50].
  - **The parent.**
    - `block_hist[b, :, BOUNDARY]` is the band sum over {0, 1}, and `block_hist[b, :, CENTER]` the sum over {2, 3, 4}. Assert that every count is < 2^31 before casting to int32.
    - Add each block to `band_hist[set]`.
  - **Progress.** It prints `block 12/73 (test, <sequence>, 50 frames) done: 600/3605 frames, 412 s` after each block.

- [ ] **Step 4: Run the tests and check that they pass**

Run: `$PY -m pytest -q tests/test_center_boundary.py`
Expected: 12 passed.

- [ ] **Step 5: Commit**

```bash
[ "$(git branch --show-current)" = ood-baselines/center-boundary ] && git add tools/center_boundary/center_boundary.py tests/center_boundary_fixtures.py tests/test_center_boundary.py && git commit -m "Accumulate per-block histograms over the logit dumps" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 6: Metric, bootstrap and verdict tables

**Files:**
- Modify: `tools/center_boundary/center_boundary.py`
- Test: `tests/test_center_boundary.py`

**Interfaces:**
- Consumes: Tasks 1–2 statistics and the `acc` dict (Task 5).
- Produces:
  - `SET_KEYS = ('test', 'cetran', 'test_cetran')` and `SUBSETS = ('all', 'center', 'boundary', *BAND_NAMES)`.
  - `set_hists(acc: Dict) -> Dict[str, Dict[str, np.ndarray]]`:
    - for each set key, `region` is int64 [2 label, 2 region, B] and `band` is int64 [2, 5, B];
    - `test_cetran` is the sum of the other two.
  - `summarise(acc: Dict, splits: List[Dict], out_dir: str, n_resamples: int = 1000, seed: int = 0, workers: int = 1) -> Dict`.
    - It writes the three tables below and returns:
      - `tau_index` {set key: int64 [S]} and `tau` {set key: float64 [S]};
      - `cuts` {set key: list of arrays};
      - `verdicts` (the rows of `verdict.tsv`);
      - `headline` = {`supports`, `contradicts`, `mixed` (counts over the splits), `flat-msp`, `flat-energy` (their verdicts)}.
    - `metrics.tsv`:
      - columns `set score subset n_id n_ood auroc ap fpr95 kl_id_ood kl_ood_id j`;
      - AUROC, AP and FPR@95 in % with `%.4f`; the KLs and J with `%.6f`.
    - `bootstrap.tsv`:
      - columns `set score dj dj_lo dj_hi dauroc dauroc_lo dauroc_hi set_verdict`;
      - ΔAUROC in percentage points;
      - the estimates come from the whole set and the intervals from the resamples.
    - `verdict.tsv`:
      - columns `score test cetran test_cetran verdict`;
      - `verdict` is `score_verdict(test, cetran)`.

- [ ] **Step 1: Write the failing test**

```python
def test_summarise_tables():
    ds = fx.accumulated_dataset()
    acc, splits = ds['acc'], ds['splits']
    names = ['flat-msp', 'flat-energy'] + [s['name'] for s in splits]
    with tempfile.TemporaryDirectory() as tmp:
        out = CB.summarise(acc, splits, tmp, n_resamples=50)
        rows = list(csv.DictReader(open(os.path.join(tmp, 'metrics.tsv')), delimiter='\t'))
        assert len(rows) == 3 * len(names) * 8
        by = {(r['set'], r['score'], r['subset']): r for r in rows}
        for key in CB.SET_KEYS:
            for name in names:
                a, c, b = (by[(key, name, x)] for x in ('all', 'center', 'boundary'))
                assert int(a['n_ood']) == int(c['n_ood']) + int(b['n_ood'])
                assert int(a['n_id']) == sum(int(by[(key, name, x)]['n_id']) for x in CB.BAND_NAMES)
                assert float(c['j']) >= 0 and float(b['j']) >= 0
        h = CB.set_hists(acc)['test']['region'].sum(1)
        sl = slice(0, S.score_axis(names[2:])['offsets'][1])        # flat-msp
        assert abs(float(by[('test', 'flat-msp', 'all')]['auroc'])
                   - 100 * S.ood_metrics(h[S.ID, sl], h[S.OOD, sl])['auroc']) < 1e-3
        j = out['tau_index']['test'][0]
        assert abs(float(by[('test', 'flat-msp', 'all')]['fpr95'])
                   - 100 * h[S.ID, sl][j:].sum() / h[S.ID, sl].sum()) < 1e-3
        verdict = list(csv.DictReader(open(os.path.join(tmp, 'verdict.tsv')), delimiter='\t'))
        assert [r['score'] for r in verdict] == names
        assert {r['verdict'] for r in verdict} <= {'supports', 'contradicts', 'mixed'}
        assert sum(out['headline'][k] for k in ('supports', 'contradicts', 'mixed')) == len(splits)
        boot = list(csv.DictReader(open(os.path.join(tmp, 'bootstrap.tsv')), delimiter='\t'))
        assert len(boot) == 3 * len(names)
        assert all(float(r['dauroc_lo']) <= float(r['dauroc_hi']) for r in boot)
```

- [ ] **Step 2: Run the test and check that it fails**

Run: `$PY -m pytest -q tests/test_center_boundary.py::test_summarise_tables`
Expected: FAIL with `AttributeError: ... 'summarise'`.

- [ ] **Step 3: Implement `set_hists` and `summarise`.**
  - **Per set and score:**
    - the coarse cuts come from the pooled `all` histograms;
    - `tau95_index` comes from the `all` OOD histogram;
    - τ95 is the fine edge at that index.
  - **The bootstrap** runs per set key over that key's blocks: Test's, Cetran's, or all 73 for `test_cetran`, which resamples within its six sequences. It calls `bootstrap_weights(..., n_resamples, seed)` and `bootstrap_deltas`.
  - **The set verdict** is `set_verdict(percentile_ci(ΔJ), percentile_ci(ΔAUROC))`.

- [ ] **Step 4: Run the tests and check that they pass**

Run: `$PY -m pytest -q tests/test_center_boundary.py`
Expected: 13 passed.

- [ ] **Step 5: Commit**

```bash
[ "$(git branch --show-current)" = ood-baselines/center-boundary ] && git add tools/center_boundary/center_boundary.py tests/test_center_boundary.py && git commit -m "Write the center/boundary metric, bootstrap and verdict tables" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 7: Sample frames and sidecars

**Files:**
- Modify: `tools/center_boundary/center_boundary.py`
- Test: `tests/test_center_boundary.py`

**Interfaces:**
- Consumes: Tasks 3–6 (`summarise(...)['tau_index']`).
- Produces:
  - **Constants.**
    - `PREVIEW_FRAMES` (the two sample ids), `MEDIAN_MIN_OOD = 1000`, `OBJECT_RADIUS = 0.6`, `MIN_HALF = 8.0`, `HALF_PAD = 2.0`, `LOG_FLOOR = 1e-300`.
    - Outcome codes `IGNORED, TN, TP, FP, FN = 0, 1, 2, 3, 4`.
    - `COLOURS = {'id': '#2CA02C', 'ood': '#1A5FD0', 'ignored': '#BDBDBD', 'id_boundary': '#FF8C00', 'ood_boundary': '#D61AD6', 'fp': '#E41A1C', 'fn': '#E6AB02'}`.
  - `prediction_views(split_names) -> List[str]` returns `['flat-msp', *split_names]`. `view_names(split_names) -> List[str]` returns `['000_gt', '001_region', '002_flat-msp', '003_<split 1>', ...]`.
  - `frame_table(acc: Dict) -> List[Dict]`: one row per frame in pkl order, with `set`, `sequence`, `frame_id`, `sample_id`, `n_ood`. These are labels only.
  - `select_samples(rows: Sequence[Dict], previews: Sequence[str] = PREVIEW_FRAMES) -> List[Dict]`: the rows of the picked frames, plus `rank` (1-based) and `pick` (`'most' | 'median' | 'preview'`).
  - `largest_ood_object(xyz: np.ndarray, radius: float = OBJECT_RADIUS) -> np.ndarray`: the indices of its points.
  - `closeup_window(obj_xyz: np.ndarray) -> Tuple[float, float, float]`: `(cx, cy, h)`.
  - `outcome_codes(valid, ood, predicted) -> np.ndarray`: uint8.
  - `sidecar_name(sample: Dict) -> str`: `f"{rank:02d}_{slug(sequence)}_{frame_id}"`.
  - `write_sidecars(samples, frames, splits, tau_index, out_dir, workers=1) -> List[str]`.
    - It writes `samples/<sidecar_name>.npz` with `np.savez_compressed`, with these keys:
      - `xyz` (f32 [N, 3]), `label` (u8), `d` (f32), `region` (u8);
      - `outcome`: u8 [1 + S, N], in `prediction_views` order;
      - `scores`: f32 [2 + S, N] in score order, holding log10(max(x, 1e-300)) for u and g, computed in float64;
      - `score_names` and `view_names` (the prediction views);
      - `tau95`: f64 [1 + S], the threshold values of the prediction views from the frame's set;
      - `window`: f64 [3];
      - `rank`, `set`, `sequence`, `frame_id`, `sample_id`, `pick`, `lidar_path`.

- [ ] **Step 1: Write the failing tests**

```python
def _rows(seq, counts, set_='test'):
    return [dict(set=set_, sequence=seq, frame_id=f'{i:08d}', sample_id=f'{seq}/{i:08d}', n_ood=c)
            for i, c in enumerate(counts)]


def test_select_samples():
    rows = (_rows('A', [500, 9000, 1200, 9000, 3000, 4000])      # most: tie -> 1; median of 5 eligible -> 4000
            + _rows('B', [10, 999, 20])                           # nothing >= 1000: most only
            + _rows('C', [0, 0])                                  # no OOD point: no pick
            + _rows('D', [2000, 50], 'cetran')                    # median is the most: one pick
            + _rows('E', [1000, 1000, 1500, 1000, 7000], 'cetran'))   # median 1000 at the lowest id
    picks = CB.select_samples(rows, previews=('A/00000004', 'E/00000004', 'Z/00000000'))
    assert [(p['rank'], p['sample_id'], p['pick']) for p in picks] == [
        (1, 'A/00000001', 'most'), (2, 'A/00000005', 'median'), (3, 'A/00000004', 'preview'),
        (4, 'B/00000001', 'most'), (5, 'D/00000000', 'most'),
        (6, 'E/00000004', 'most'), (7, 'E/00000000', 'median')]   # E/4 already picked; Z absent
    six = [r for k, seq in enumerate('UVWXYZ') for r in _rows(seq, [1500, 3000, 2000], 'test' if k < 3 else 'cetran')]
    assert len(CB.select_samples(six, previews=('U/00000000', 'Z/00000000'))) == 14   # the most there can be


def test_largest_object_and_window():
    grid = lambda nx, ny, nz: np.stack(np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz)), -1).reshape(-1, 3) * 0.3
    small = grid(10, 10, 1) + [20, 5, 0]
    big = grid(10, 10, 3) + [10, 5, 0]
    lone = np.arange(20)[:, None] * [2.0, 0, 0] + [40, 40, 0]
    idx = CB.largest_ood_object(np.concatenate([small, big, lone]).astype(np.float32))
    assert sorted(idx.tolist()) == list(range(100, 400))
    assert CB.closeup_window(np.array([[8, 4, 0], [12, 6, 2], [10, 5, 1]], np.float32)) == (10.0, 5.0, 8.0)
    assert CB.closeup_window(np.array([[0, 0, 0], [30, 6, 0]], np.float32)) == (15.0, 3.0, 17.0)


def test_outcome_codes():
    valid = np.array([0, 1, 1, 1, 1], bool)
    ood = np.array([0, 0, 1, 0, 1], bool)
    pred = np.array([1, 0, 1, 1, 0], bool)
    assert CB.outcome_codes(valid, ood, pred).tolist() == [CB.IGNORED, CB.TN, CB.TP, CB.FP, CB.FN]


def test_sidecars():
    ds = fx.accumulated_dataset()
    with tempfile.TemporaryDirectory() as tmp:
        out = CB.summarise(ds['acc'], ds['splits'], tmp, n_resamples=20)
        samples = CB.select_samples(CB.frame_table(ds['acc']), previews=())
        paths = CB.write_sidecars(samples, ds['frames'], ds['splits'], out['tau_index'], tmp)
        assert len(paths) == len(samples) > 0
        assert os.path.basename(paths[0]) == CB.sidecar_name(samples[0]) + '.npz'
        frame = next(f for f in ds['frames'] if f['sample_id'] == samples[0]['sample_id'])
        ply = read_dso_ply(frame['ply'])
        with np.load(paths[0]) as sc, np.load(frame['npz']) as z:
            assert np.array_equal(sc['xyz'], np.stack([ply['x'], ply['y'], ply['z']], 1))
            u = CB.frame_scores(z['logits'], CB.split_masks(ds['splits']))[0]
            valid, ood = sc['label'] != CB.IGNORED_LABEL, sc['label'] == CB.OOD_LABEL
            pred = S.bin_index(u, S.fine_edges('u')) >= out['tau_index'][frame['set']][0]
            assert np.array_equal(sc['outcome'][0], CB.outcome_codes(valid, ood, pred))
            assert np.allclose(sc['scores'][0], np.log10(np.maximum(u, 1e-300)), atol=1e-5)
            assert sc['outcome'].shape == (1 + len(ds['splits']), len(u)) and sc['window'][2] >= 8.0
```

- [ ] **Step 2: Run the tests and check that they fail**

Run: `$PY -m pytest -q tests/test_center_boundary.py`
Expected: the four new tests fail with `AttributeError`.

- [ ] **Step 3: Implement the functions above.**
  - **`select_samples`.**
    - Sets run in `SETS` order; within a set, sequences run in order of first appearance.
    - **most**: the largest `n_ood`, ties to the lower frame id. There is no pick when the maximum is 0.
    - **median**: among the frames with `n_ood >= 1000`, sort the counts and take m at index `(n - 1) // 2`. The pick is the lowest frame id with count m, and it is skipped when it is the most frame.
    - **preview**: a preview frame present in the sequence and not already picked is added after that sequence's picks.
    - Ranks run in that order.
  - **`largest_ood_object`.**
    - Build the pairs with `cKDTree(xyz).query_pairs(radius, output_type='ndarray')`, then a `scipy.sparse.coo_matrix`, then `connected_components(directed=False)`.
    - Return the largest component; a tie goes to the lower component label.
  - **`closeup_window`.**
    - The centre is the midpoint of the object's x range and y range.
    - The extent is max(x range, y range), and h = max(8.0, extent / 2 + 2.0), returned as Python floats.
  - **`write_sidecars`.**
    - Re-read the frame, re-run `check_alignment`, and recompute the labels, d, the region and the scores.
    - For a prediction view, `predicted = bin_index(score, fine_edges(kind)) >= tau_index[set][k]`. Bin indices, not float comparisons, keep the sidecars consistent with the histograms.
    - The window is computed on the xyz of the OOD points.

- [ ] **Step 4: Run the tests and check that they pass**

Run: `$PY -m pytest -q tests/test_center_boundary.py`
Expected: 17 passed.

- [ ] **Step 5: Commit**

```bash
[ "$(git branch --show-current)" = ood-baselines/center-boundary ] && git add tools/center_boundary/center_boundary.py tests/test_center_boundary.py && git commit -m "Pick the sample frames from labels and write their sidecars" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 8: Checks and the command line

**Files:**
- Modify: `tools/center_boundary/center_boundary.py`, `tests/center_boundary_fixtures.py`
- Test: `tests/test_center_boundary.py`

**Interfaces:**
- Consumes: Tasks 1–7.
- Produces:
  - **Constants.**
    - `DUMP_ROOT = 'work_dirs/p3former_2xb1_3x_dso_ood_dump'` and `DATA_ROOT = 'data/dso'`.
    - `EXPECTED_TOTALS = {'test': (2625, 1123003311), 'cetran': (980, 295519481)}`, the frames and points in the two dump logs.
    - `EXPECTED_SPLITS = (33, 's0.1.3.5.10.16', 's6.8.13.14.15.20.21.22')`.
    - `SWEEP_TOL = {'auroc': 0.1, 'ap': 0.1, 'fpr95': 0.5}`, `SWEEP_MERGE_BELOW = 1e-7`, `SWEEP_EXEMPT_TAU = 1e-5`, `BOTTOM_BIN_MAX_SHARE = 0.01`, `MAX_SAMPLES = 14`.
  - `sweep_point_counts(dump_root: str) -> Dict[str, Tuple[int, int]]`: (ID, OOD) from the `Point-level OOD evaluation` line of each set's random-sweep log.
  - `sweep_metrics(hist_id, hist_ood, kind: str) -> Dict[str, float]`: in %, with the bins below 1e-7 merged for kinds `g` and `u`.
  - `sweep_status(ours: Dict[str, float], sweep: Tuple[float, float, float], tau: Optional[float]) -> str`:
    - `'EXEMPT'` when `tau is not None and tau < 1e-5`;
    - otherwise `'PASS'` when every |difference| ≤ its tolerance;
    - otherwise `'FAIL'`.
    - `tau` is None for Energy.
  - `compare_with_sweep(hists, splits, tau, dump_root) -> List[Dict]`.
    - One row per set key and score: flat-msp against `msp`, flat-energy against `energy`, and split s against `<s>_group_msp`.
    - Each row holds `set`, `score`, `sweep_key`, our metrics, the sweep's, the differences, `tau95` and `status`.
  - `ensure_outside_data(path: str, data_root: str) -> None`: raises `ValueError` when `os.path.realpath(path)` lies inside the realpath of `data_root` or of `<data_root>/annotations`.
  - `run_checks(acc, splits, hists, tau, samples, sidecars, dump_root, limited, expected_totals=EXPECTED_TOTALS, expected_splits=EXPECTED_SPLITS) -> Tuple[List[Dict], List[Dict]]`.
    - It returns the items and the sweep rows. Each item has `name`, `status` (`PASS | FAIL | EXEMPT | NOT RUN`) and `detail`.
    - The items, in order:
      - `alignment`: every frame checked;
      - `totals`: frames and points against `expected_totals`;
      - `point counts`: ID and OOD against `sweep_point_counts`;
      - `split list`;
      - `sweep`: FAIL if any row FAILs;
      - `range`: Energy outside its bins is 0 on every set, and the OOD share in [0, 1e-40) is < 1% for every g and u score and set;
      - `samples`: at most 14, one sidecar each.
    - With `limited`, `totals`, `point counts` and `sweep` are `NOT RUN (--limit)`.
  - `write_checks(path: str, items: List[Dict], sweep_rows: List[Dict]) -> int`.
    - It returns the number of FAILs.
    - The first line is `# Center/boundary checks`, then `Status: ALL PASS` or `Status: <n> FAIL (read nothing else until this is understood)`.
    - Then one line per item, `- <STATUS> <name>: <detail>`, then a table of every sweep row with its differences and τ95.
  - `write_meta(out_dir, acc, splits, summary, samples, n_fail, args) -> None` writes `meta.json` with these keys:
    - `sets`: per set key, the frames, points, `n_id`, `n_ood`, `n_ignored`, the boundary shares of ID and OOD, and frames per sequence;
    - `blocks`, `bins`, `tau95` ({set: {score: value}}), `score_names`, `splits`;
    - `samples`: each pick plus its sidecar path, window and point count;
    - `n_resamples`, `seed`, `limit`, `checks` ({`n_fail`}).
  - `main(argv: Optional[List[str]] = None) -> int`, the command line:

    ```
    $PY tools/center_boundary/center_boundary.py [--dump-root DIR] [--data-root DIR] [--out-dir DIR]
                                 [--workers N] [--limit N] [--resamples 1000] [--skip-accumulate]
    ```

    - Defaults: `--out-dir <dump-root>/center_boundary` and `--workers min(16, cpu_count)`.
    - It returns 0 even when checks FAIL, after printing `checks: <p> PASS, <f> FAIL, <e> EXEMPT, <n> NOT RUN`.
    - `--skip-accumulate` loads `hist.npz` and raises `ValueError` when its `score_names` ("hist.npz holds other score names") or its `limit` ("... limit ...") differ from the current run's.
  - Fixtures: `analysed_dataset() -> Dict` is built once per process. It returns `make_dataset`'s paths plus `cb_dir`, where `main` ran with `--workers 2 --resamples 50`.

- [ ] **Step 1: Write the failing tests**

```python
def test_sweep_check_rules():
    sweep = (90.0, 30.0, 20.0)
    assert CB.sweep_status({'auroc': 90.05, 'ap': 30.09, 'fpr95': 20.4}, sweep, tau=1e-3) == 'PASS'
    assert CB.sweep_status({'auroc': 90.2, 'ap': 30.0, 'fpr95': 20.0}, sweep, tau=1e-3) == 'FAIL'
    assert CB.sweep_status({'auroc': 90.0, 'ap': 30.0, 'fpr95': 25.0}, sweep, tau=5e-6) == 'EXEMPT'
    assert CB.sweep_status({'auroc': 90.0, 'ap': 30.0, 'fpr95': 25.0}, sweep, tau=1e-5) == 'FAIL'
    assert CB.sweep_status({'auroc': 90.0, 'ap': 30.0, 'fpr95': 25.0}, sweep, tau=None) == 'FAIL'
    g = S.fine_edges('g')
    n, j = len(g) - 1, int(np.flatnonzero(g == 1e-7)[0])
    h_id, h_ood = np.zeros(n, np.int64), np.zeros(n, np.int64)
    h_id[j - 300], h_ood[j - 100] = 40, 40                    # OOD above ID only below 1e-7
    h_id[n - 1] = h_ood[n - 1] = 5
    merged = CB.sweep_metrics(h_id, h_ood, 'g')
    expect = S.ood_metrics(np.r_[h_id[:j].sum(), h_id[j:]], np.r_[h_ood[:j].sum(), h_ood[j:]])
    assert all(np.isclose(merged[k], 100 * expect[k]) for k in expect)
    assert merged['auroc'] < 100 * S.ood_metrics(h_id, h_ood)['auroc']
    e_id, e_ood = np.zeros(50000, np.int64), np.zeros(50000, np.int64)
    e_id[10], e_ood[20] = 40, 40                               # Energy bins are never merged
    assert CB.sweep_metrics(e_id, e_ood, 'energy')['auroc'] == pytest.approx(100.0)


def test_checks_never_hide_fail():
    items = [dict(name='alignment', status='PASS', detail='196 frames'),
             dict(name='split list', status='FAIL', detail='3 splits, expected 33')]
    with tempfile.TemporaryDirectory() as tmp:
        assert CB.write_checks(os.path.join(tmp, 'checks.md'), items, []) == 1
        text = open(os.path.join(tmp, 'checks.md')).read()
        assert 'Status: 1 FAIL' in text and '- FAIL split list: 3 splits, expected 33' in text


def test_out_dir_inside_data_is_refused():
    with tempfile.TemporaryDirectory() as root:
        data = os.path.join(root, 'data', 'dso')
        os.makedirs(os.path.join(data, 'annotations'))
        for bad in (data, os.path.join(data, 'cb'), os.path.join(data, 'annotations', 'x')):
            with pytest.raises(ValueError):
                CB.ensure_outside_data(bad, data)
        os.symlink(data, os.path.join(root, 'link'))
        with pytest.raises(ValueError):
            CB.ensure_outside_data(os.path.join(root, 'link', 'cb'), data)
        CB.ensure_outside_data(os.path.join(root, 'out'), data)


def test_cli_end_to_end():
    cb = fx.analysed_dataset()['cb_dir']
    for name in ('hist.npz', 'splits.tsv', 'meta.json', 'metrics.tsv', 'bootstrap.tsv', 'verdict.tsv', 'checks.md'):
        assert os.path.getsize(os.path.join(cb, name)) > 0
    meta = json.load(open(os.path.join(cb, 'meta.json')))
    assert {'sets', 'blocks', 'bins', 'tau95', 'samples', 'splits', 'n_resamples', 'seed', 'limit', 'checks'} <= set(meta)
    assert 0 < len(meta['samples']) == len(glob.glob(os.path.join(cb, 'samples', '*.npz')))
    checks = open(os.path.join(cb, 'checks.md')).read()
    for line in ('- PASS alignment', '- PASS point counts', '- FAIL totals', '- FAIL split list', '- PASS samples'):
        assert line in checks                                  # the fixture is not server A's data


def test_limit_run_and_skip_accumulate():
    ds = fx.analysed_dataset()
    with tempfile.TemporaryDirectory() as tmp:
        args = ['--dump-root', ds['dump_root'], '--data-root', ds['data_root'], '--out-dir', tmp,
                '--workers', '2', '--resamples', '20']
        assert CB.main(args + ['--limit', '20']) == 0
        checks = open(os.path.join(tmp, 'checks.md')).read()
        for name in ('totals', 'point counts', 'sweep'):
            assert f'- NOT RUN {name}' in checks
        with pytest.raises(ValueError, match='limit'):
            CB.main(args + ['--skip-accumulate'])
        acc = CB.load_hist(os.path.join(tmp, 'hist.npz'))
        acc['score_names'] = ['flat-msp', 'flat-energy'] + ['s0'] * (len(acc['score_names']) - 2)
        CB.save_hist(os.path.join(tmp, 'hist.npz'), acc)
        with pytest.raises(ValueError, match='score'):
            CB.main(args + ['--limit', '20', '--skip-accumulate'])
```

- [ ] **Step 2: Run the tests and check that they fail**

Run: `$PY -m pytest -q tests/test_center_boundary.py`
Expected: the five new tests fail with `AttributeError`.

- [ ] **Step 3: Implement the functions above.**
  - **`main`, in order:**
    1. `ensure_outside_data(out_dir, data_root)`.
    2. `robust_splits` → `splits.tsv`.
    3. `list_frames`.
    4. `accumulate` and `save_hist`, or `load_hist` with its two checks.
    5. `summarise`.
    6. `select_samples(frame_table(acc))` → `write_sidecars`.
    7. `run_checks` → `write_checks`.
    8. `write_meta`.
  - **Printing.** At the start it prints `3605 frames (2625 test, 980 cetran), 73 blocks, 33 splits, 16 workers`; at the end, the checks line.

- [ ] **Step 4: Run the tests and check that they pass**

Run: `$PY -m pytest -q tests/test_center_boundary.py && $PY tests/test_center_boundary.py`
Expected: 22 passed, and the script run ends with `ALL TESTS PASSED`.

- [ ] **Step 5: Commit**

```bash
[ "$(git branch --show-current)" = ood-baselines/center-boundary ] && git add tools/center_boundary/center_boundary.py tests/center_boundary_fixtures.py tests/test_center_boundary.py && git commit -m "Add the center/boundary checks and command line" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 9: Figures and `summary.md` (Part B)

**Files:**
- Create: `tools/center_boundary/plot_center_boundary.py`
- Modify: `tests/center_boundary_fixtures.py`
- Test: `tests/test_plot_center_boundary.py`

**Interfaces:**
- Consumes:
  - `load_hist`, `read_splits_tsv`, `set_hists`, `SET_KEYS`, `BAND_NAMES` (center_boundary);
  - `fine_edges`, `score_axis`, `merge_bins` (stats);
  - `metrics.tsv`, `bootstrap.tsv`, `verdict.tsv`, `checks.md`, `meta.json`.
- Produces:
  - **Command line.** `$PY tools/center_boundary/plot_center_boundary.py [CB_DIR]`; the default is `work_dirs/p3former_2xb1_3x_dso_ood_dump/center_boundary`.
  - **Figures**, for each set key, as `.png` (150 dpi) and `.pdf`:
    - `plots/<set>/<NN>_<score>`, where NN is the 2-digit position in score order (00 flat-msp, 01 flat-energy, 02… the splits);
    - `plots/<set>/summary` and `plots/<set>/profile`.
  - **`summary.md`.**
  - `display_density(hist: np.ndarray, kind: str) -> Tuple[np.ndarray, np.ndarray, float]`:
    - x: the n + 1 display edges, in log10 for g and u;
    - y: the n densities per unit of x, divided by the region's total including the bottom bin;
    - the share in [0, 1e-40).
  - `write_summary_md(cb_dir: str) -> str` and `main(argv: Optional[List[str]] = None) -> int`.
  - Fixtures: `plotted_dataset() -> Dict` is `analysed_dataset()` after `main([cb_dir])` has run once.

- [ ] **Step 1: Write the failing tests**

```python
def test_display_density_area():
    edges = S.fine_edges('g')
    h = np.zeros(len(edges) - 1, np.int64)
    h[0], h[3000], h[5000] = 10, 30, 60                      # 10% in [0, 1e-40)
    x, y, bottom = PB.display_density(h, 'g')
    assert bottom == pytest.approx(0.1)
    assert np.sum(y * np.diff(x)) == pytest.approx(0.9)       # x holds the display edges in log10


def test_plots_and_summary():
    ds = fx.plotted_dataset()
    cb = ds['cb_dir']
    names = ['flat-msp', 'flat-energy'] + [s['name'] for s in CB.read_splits_tsv(os.path.join(cb, 'splits.tsv'))]
    for key in CB.SET_KEYS:
        stems = [f'{i:02d}_{name}' for i, name in enumerate(names)] + ['summary', 'profile']
        for stem in stems:
            for ext in ('png', 'pdf'):
                assert os.path.getsize(os.path.join(cb, 'plots', key, f'{stem}.{ext}')) > 0
    text = open(os.path.join(cb, 'summary.md')).read()
    for part in ('## Checks', 'Status:', '## Verdict', 'supports', '## Distance profile', '## Reading'):
        assert part in text
```

- [ ] **Step 2: Run the tests and check that they fail**

Run: `$PY -m pytest -q tests/test_plot_center_boundary.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'plot_center_boundary'`.

- [ ] **Step 3: Implement it** in the style of `tools/plot_ood_score_distributions.py`: the Agg backend; ID `tab:blue` and OOD `tab:red` drawn with `fill_between` (alpha 0.3) plus a line; no y ticks; the top, right and left spines off. The spec's Part B fixes what each figure shows. This step fixes the rest:
  - **Display bins.** g and u merge every 10 fine log bins below 0.01, then use the fine edges nearest to 10^(−2 + k/10). Energy merges every 20 fine bins. The bin [0, 1e-40) is left out of the curve, and its ID and OOD shares are written in the panel corner.
  - **Score figure.** The center and boundary panels share an x range. Panel title: `center · J 1.23 (KL ID‖OOD 0.61, OOD‖ID 0.62) · AUROC 93.10 · AP 40.12 · FPR@95 25.30`. Suptitle: `<set> · <score> — side A: <names>`.
  - **Summary figure.** One row per score, the references first. Dumbbells of center (filled) against boundary (open) for AUROC and for J, each with its Δ CI as text, and the set verdict letter (C, B or ·) at the far right.
  - **Profile figure.** One thin grey line per split, flat MSP bold black, flat Energy bold dashed, and a dashed vertical line at the 0.5 m cut.
  - **`summary.md` sections:**
    - `## Checks`: the lines of `checks.md`.
    - `## Verdict`: the counts plus the two references.
    - One `## <set>` table per set: score, AUROC c, AUROC b, ΔAUROC [CI], J c, J b, ΔJ [CI], set verdict.
    - `## Distance profile`: AUROC per band, for every score and set.
    - `## Reading`: templated facts, plus "The interpretation is in the experiment record."

- [ ] **Step 4: Run the tests and check that they pass**

Run: `$PY -m pytest -q tests/test_plot_center_boundary.py`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
[ "$(git branch --show-current)" = ood-baselines/center-boundary ] && git add tools/center_boundary/plot_center_boundary.py tests/center_boundary_fixtures.py tests/test_plot_center_boundary.py && git commit -m "Plot the center/boundary distributions and write summary.md" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 10: PLY samples (Part C)

**Files:**
- Create: `tools/center_boundary/export_center_boundary.py`
- Test: `tests/test_export_center_boundary.py`

**Interfaces:**
- Consumes:
  - from center_boundary: `slug`, `view_names`, `prediction_views`, `COLOURS`, the outcome codes, `OOD_LABEL`, `IGNORED_LABEL`, `ensure_outside_data`, `read_splits_tsv`;
  - `meta.json` (`samples` in rank order, `tau95`), the sidecars, and `read_dso_ply`.
- Produces:
  - **Command line.** `$PY tools/center_boundary/export_center_boundary.py ply [CB_DIR] [--data-root data/dso]`.
  - `view_rgb(view: int, sidecar: Mapping) -> np.ndarray`: uint8 [N, 3]. View 0 is gt, view 1 is region, and view v ≥ 2 is prediction view v − 2.
  - `write_view_ply(src: str, dst: str, rgb: np.ndarray) -> None`.
  - `export_ply(cb_dir: str, data_root: str) -> str`, which returns the `ply/` folder.
  - **Files.**
    - `ply/<rank:02d>_<slug(sequence)>_<frame_id>/<NNN>_<view>.ply`: 36 per frame, named by `view_names`.
    - `ply/views.tsv`:
      - columns `view score ids_A names_A tau95_test tau95_cetran`, then `f<rank:02d>_tp f.._fp f.._tn f.._fn` for each frame;
      - `-` in the score and count columns of `000_gt` and `001_region`.
    - `ply/folders.csv`: header `class_id,name,color`, then one row per frame, `<rank>,<set> | <sequence> | <frame_id> | <pick>,` with an empty colour.
  - **Refusals.** A non-empty `ply/` raises `FileExistsError`, and a `cb_dir` inside the data root raises `ValueError`.

- [ ] **Step 1: Write the failing tests.** The viewer's rules are copied from `view_class_frames.py` on `origin/mac-visualization` (commit 1185b73); `git show origin/mac-visualization:view_class_frames.py` prints them.

```python
_VIEWER_DIR_RE = re.compile(r'^(\d{1,3})_(.+)$')


def _viewer_rank_key(path):
    head = path.name.split('_', 1)[0]
    return (int(head), path.name) if head.isdigit() else (10 ** 9, path.name)


def _viewer_load_csv_meta(csv_path):           # verbatim logic of the viewer's load_csv_meta
    meta = {}
    with open(csv_path, newline='') as fh:
        for r in csv.DictReader(fh):
            cid = int(r['class_id'])
            if cid in meta:
                continue
            raw = (r.get('color') or '').strip()
            try:
                color = tuple(int(c) for c in raw.split(',')) if raw else None
            except ValueError:
                color = None
            meta[cid] = {'name': r['name'], 'color': color}
    return meta


def _exported():                                 # one export per process, on the shared dataset
    ds = fx.analysed_dataset()
    ply = os.path.join(ds['cb_dir'], 'ply')
    if not os.path.isdir(ply):
        EX.export_ply(ds['cb_dir'], ds['data_root'])
    return ds, ply


def test_ply_bytes_and_colours():
    ds, ply = _exported()
    meta = json.load(open(os.path.join(ds['cb_dir'], 'meta.json')))
    first = meta['samples'][0]
    folder = os.path.join(ply, f"{first['rank']:02d}_{CB.slug(first['sequence'])}_{first['frame_id']}")
    sc = np.load(os.path.join(ds['cb_dir'], first['sidecar']))
    src = read_dso_ply(str(sc['lidar_path']))
    src_raw = open(str(sc['lidar_path']), 'rb').read()
    header = len(src_raw) - src.size * src.dtype.itemsize
    files = sorted(os.listdir(folder))
    assert len(files) == 36
    for v, name in enumerate(files):
        path = os.path.join(folder, name)
        out = read_dso_ply(path)
        raw = open(path, 'rb').read()
        assert len(raw) == len(src_raw) and raw[:header] == src_raw[:header]
        for field in src.dtype.names:
            if field not in ('red', 'green', 'blue'):
                assert np.array_equal(out[field], src[field])
        assert np.array_equal(np.stack([out['red'], out['green'], out['blue']], 1), EX.view_rgb(v, sc))
    gt, rgb = EX.view_rgb(0, sc), lambda h: [int(h[i:i + 2], 16) for i in (1, 3, 5)]
    assert gt[sc['label'] == CB.OOD_LABEL].tolist()[0] == rgb('#1A5FD0')
    assert gt[sc['label'] == CB.IGNORED_LABEL].tolist()[0] == rgb('#BDBDBD')
    region = EX.view_rgb(1, sc)
    idb = (sc['label'] < 24) & (sc['region'] == 1)
    assert region[idb].tolist()[0] == rgb('#FF8C00')
    pred = EX.view_rgb(2, sc)
    for code, colour in ((CB.TN, '#2CA02C'), (CB.TP, '#1A5FD0'), (CB.FP, '#E41A1C'), (CB.FN, '#E6AB02')):
        hit = sc['outcome'][0] == code
        if hit.any():
            assert (pred[hit] == rgb(colour)).all()


def test_viewer_layout_and_tables():
    ds, ply = _exported()
    meta = json.load(open(os.path.join(ds['cb_dir'], 'meta.json')))
    folders = sorted(p for p in pathlib.Path(ply).iterdir() if p.is_dir())
    assert [int(_VIEWER_DIR_RE.match(p.name).group(1)) for p in folders] == [s['rank'] for s in meta['samples']]
    names = CB.view_names([s['name'] for s in CB.read_splits_tsv(os.path.join(ds['cb_dir'], 'splits.tsv'))])
    assert [p.stem for p in sorted(folders[0].glob('*.ply'), key=_viewer_rank_key)] == names
    csv_meta = _viewer_load_csv_meta(os.path.join(ply, 'folders.csv'))
    assert sorted(csv_meta) == [s['rank'] for s in meta['samples']]
    assert all(m['color'] is None and m['name'].startswith(('test | ', 'cetran | ')) for m in csv_meta.values())
    rows = list(csv.DictReader(open(os.path.join(ply, 'views.tsv')), delimiter='\t'))
    assert [r['view'] for r in rows] == names and rows[0]['score'] == '-'
    for s in meta['samples']:
        with np.load(os.path.join(ds['cb_dir'], s['sidecar'])) as sc:
            n_valid = int((sc['label'] != CB.IGNORED_LABEL).sum())
        r = s['rank']
        assert sum(int(rows[2][f'f{r:02d}_{k}']) for k in ('tp', 'fp', 'tn', 'fn')) == n_valid


def test_refusals():
    ds, _ = _exported()
    with pytest.raises(FileExistsError):
        EX.export_ply(ds['cb_dir'], ds['data_root'])
    with pytest.raises(ValueError):
        EX.export_ply(os.path.join(ds['data_root'], 'cb'), ds['data_root'])
```

- [ ] **Step 2: Run the tests and check that they fail**

Run: `$PY -m pytest -q tests/test_export_center_boundary.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'export_center_boundary'`.

- [ ] **Step 3: Implement it.**
  - **`write_view_ply`.**
    1. `data = read_dso_ply(src)`.
    2. The header is the first `os.path.getsize(src) - data.size * data.dtype.itemsize` bytes of `src`.
    3. Check that N equals `len(rgb)`.
    4. `out = data.copy()`, then replace `red`, `green` and `blue`.
    5. Write the header, then `out.tobytes()`.

    The source is opened only for reading.
  - **Colours.**
    - Ignored points are grey in every view.
    - Region view: ID center #2CA02C, ID boundary #FF8C00, OOD center #1A5FD0, OOD boundary #D61AD6.
    - Prediction views: TN #2CA02C, TP #1A5FD0, FP #E41A1C, FN #E6AB02.
  - **Viewer command**, for the module docstring and the experiment record: `python3 view_class_frames.py 1 --frames-dir <ply> --csv <ply>/folders.csv`, from a checkout of `origin/mac-visualization`.
    - N / P step through the views of a frame.
    - ] / [ move to the next frame, which opens on `000_gt`.

- [ ] **Step 4: Run the tests and check that they pass**

Run: `$PY -m pytest -q tests/test_export_center_boundary.py`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
[ "$(git branch --show-current)" = ood-baselines/center-boundary ] && git add tools/center_boundary/export_center_boundary.py tests/test_export_center_boundary.py && git commit -m "Export the sample frames as PLY views for the class-frame viewer" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 11: The website's frame format (Part D)

**Files:**
- Create: `tools/center_boundary/build_center_boundary_site.py`, `tools/center_boundary/site/decode.js`
- Test: `tests/test_build_center_boundary_site.py`

**Interfaces:**
- Consumes: the sidecar keys (Task 7).
- Produces:
  - `HALF_EXTENT = 45.0` and `SITE_CLASS = {'ignored': 0, 'id_center': 1, 'id_boundary': 2, 'ood_center': 3, 'ood_boundary': 4}`.
  - `prepare_frame(sidecar: Mapping) -> Tuple[np.ndarray, np.ndarray, np.ndarray]`.
    - It keeps the points with |x| ≤ 45 and |y| ≤ 45, plus every point of the close-up window (|x − cx| ≤ h and |y − cy| ≤ h).
    - It sorts them by their float32 z, ascending, with a stable sort.
    - It returns:
      - `xyz_cm`: int16 [n, 3], rounded centimetres;
      - `cls`: uint8 [n];
      - `out2`: uint8 [V, n], with TN 0, TP 1, FP 2, FN 3, and 0 for ignored points.
  - `encode_frame(xyz_cm, cls, out2) -> bytes` and `decode_frame(buf: bytes) -> Dict[str, np.ndarray]`, which returns `xyz_cm`, `cls` and `out2`.
  - **Layout**, little-endian:
    - `b'CBF1'`, then uint32 n, uint32 V, uint32 0;
    - then int16 x[n], int16 y[n], int16 z[n], then uint8 cls[n];
    - then uint8 bits[n·⌈V/4⌉], point-major: view v of point i sits at byte i·⌈V/4⌉ + v // 4, in bits 2·(v % 4) and 2·(v % 4) + 1.
  - **`decode.js`** defines `decodeFrame(arrayBuffer)`, which returns `{n, nViews, x, y, z, cls, outcome(v, i)}`.
    - It is exported as `module.exports = {decodeFrame}` under node and as `window.CBDecode = {decodeFrame}` in a browser.

- [ ] **Step 1: Write the failing tests**

```python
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
    assert np.abs(back['xyz_cm'] / 100.0 - sc['xyz'][idx]).max() <= 0.01
    assert np.all(np.diff(back['xyz_cm'][:, 2]) >= 0)                       # z order
    ood, ign, bnd = sc['label'][idx] == 24, sc['label'][idx] == 25, sc['region'][idx] == 1
    expect_cls = np.where(ign, 0, np.where(ood, 3, 1) + bnd)
    assert np.array_equal(back['cls'], expect_cls)
    expect_out = np.where(sc['outcome'][:, idx] == 0, 0, sc['outcome'][:, idx] - 1)
    assert np.array_equal(back['out2'], expect_out)


def test_points_beyond_45m_dropped_but_window_kept():
    sc = _fake_sidecar(window=(44.0, 0.0, 8.0))
    xyz_cm, _, _ = SITE.prepare_frame(sc)
    x, y = xyz_cm[:, 0] / 100.0, xyz_cm[:, 1] / 100.0
    outside = (np.abs(x) > 45.01) | (np.abs(y) > 45.01)
    assert outside.any() and np.all((np.abs(x[outside] - 44) <= 8.01) & (np.abs(y[outside]) <= 8.01))
    assert len(xyz_cm) == len(_kept(sc))


def test_js_decoder_matches_python():
    node = shutil.which('node')
    if node is None:
        pytest.skip('node not installed')
    sc = _fake_sidecar(n=300)
    buf = SITE.encode_frame(*SITE.prepare_frame(sc))
    want = SITE.decode_frame(buf)
    js = os.path.join(_REPO_ROOT, 'tools', 'center_boundary', 'site', 'decode.js')
    script = ("const d=require(process.argv[1]);const b=require('fs').readFileSync(process.argv[2]);"
              "const f=d.decodeFrame(b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength));const out=[];"
              "for(let v=0;v<f.nViews;v++){const r=[];for(let i=0;i<f.n;i++)r.push(f.outcome(v,i));out.push(r);}"
              "console.log(JSON.stringify({x:Array.from(f.x),y:Array.from(f.y),z:Array.from(f.z),"
              "cls:Array.from(f.cls),out:out}));")
    with tempfile.NamedTemporaryFile(suffix='.bin') as fh:
        fh.write(buf)
        fh.flush()
        got = json.loads(subprocess.run([node, '-e', script, js, fh.name], capture_output=True,
                                        text=True, check=True).stdout)
    assert np.array_equal(np.stack([got['x'], got['y'], got['z']], 1), want['xyz_cm'])
    assert got['cls'] == want['cls'].tolist() and np.array_equal(np.array(got['out']), want['out2'])
```

The `__main__` runner catches `pytest.skip.Exception` and prints `test_js_decoder_matches_python skipped`.

- [ ] **Step 2: Run the tests and check that they fail**

Run: `$PY -m pytest -q tests/test_build_center_boundary_site.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'build_center_boundary_site'`.

- [ ] **Step 3: Implement `prepare_frame`, `encode_frame` and `decode_frame` in Python, and `decodeFrame` in `decode.js`.**
  - `decode.js` is ES5-compatible, with no dependencies. It uses `Int16Array` and `Uint8Array` views on the buffer at the offsets of the layout above.

- [ ] **Step 4: Run the tests and check that they pass**

Run: `$PY -m pytest -q tests/test_build_center_boundary_site.py`
Expected: 3 passed. The node test runs on A, where node v12 is installed.

- [ ] **Step 5: Commit**

```bash
[ "$(git branch --show-current)" = ood-baselines/center-boundary ] && git add tools/center_boundary/build_center_boundary_site.py tools/center_boundary/site/decode.js tests/test_build_center_boundary_site.py && git commit -m "Add the website's frame format with Python and JS decoders" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 12: Site build and page (Part D)

**Files:**
- Modify: `tools/center_boundary/build_center_boundary_site.py`
- Create: `tools/center_boundary/site/index.html`
- Test: `tests/test_build_center_boundary_site.py`

**Interfaces:**
- Consumes:
  - Task 11, plus the Part A outputs (`meta.json`, `splits.tsv`, `metrics.tsv`, `bootstrap.tsv`, `verdict.tsv`, `checks.md`, the sidecars) and the Part B PNGs;
  - `COLOURS`, `view_names`, `prediction_views` and `BAND_NAMES` from center_boundary.
- Produces:
  - `build_manifest(cb_dir: str) -> Dict` and `build_site(cb_dir: str) -> str`, which returns `site/`.
  - **Command line.** `$PY tools/center_boundary/build_center_boundary_site.py [CB_DIR]`.
  - **`site/` holds** `index.html`, `decode.js`, `manifest.json`, `frames/<rank:02d>.bin` and `plots/<set>/*.png` (no PDFs).
  - **Refusals.** A non-empty `site/` raises `FileExistsError`, and a missing `plots/` raises `FileNotFoundError` ("run plot_center_boundary.py first").
  - **`manifest.json`** keys:
    - `title` and `created`;
    - `checks`: {`status`, `n_fail`, `lines`};
    - `colours` (`COLOURS`) and `class_codes` (`SITE_CLASS`);
    - `headline`;
    - `sets`: per set key, {`label`, `frames`, `points`, `n_id`, `n_ood`, `boundary_share_id`, `boundary_share_ood`};
    - `views`: 36 entries in `view_names` order, each {`index`, `key`, `label`}.
      - The 34 prediction views also carry `ids_A`, `names_A`, `tau95` {test, cetran}, `metrics` {set: {all, center, boundary: {auroc, ap, fpr95, j}}}, `bootstrap` {set: {dauroc, dauroc_lo, dauroc_hi, dj, dj_lo, dj_hi, set_verdict}}, `verdict` and `plot` {set: path}.
    - `frames`: each {`rank`, `set`, `sequence`, `frame_id`, `pick`, `file`, `n_points`, `window` {cx, cy, h}, `counts` {view key: {tp, fp, tn, fn}}};
    - `tables`: {set: rows};
    - `profile`: {set: {score: [AUROC per band]}};
    - `plots`: {summary: {set: path}, profile: {set: path}}.

- [ ] **Step 1: Write the failing tests**

```python
def _built():
    ds = fx.plotted_dataset()
    site = os.path.join(ds['cb_dir'], 'site')
    if not os.path.isdir(site):
        SITE.build_site(ds['cb_dir'])
    return ds, site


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


def test_site_refusals():
    ds, _ = _built()
    with pytest.raises(FileExistsError):
        SITE.build_site(ds['cb_dir'])
```

- [ ] **Step 2: Run the tests and check that they fail**

Run: `$PY -m pytest -q tests/test_build_center_boundary_site.py`
Expected: the two new tests fail with `AttributeError: ... 'build_site'`.

- [ ] **Step 3: Implement `build_manifest` and `build_site`.**
  - The frame list comes from `meta.json['samples']`.
  - `build_site` copies `index.html` and `decode.js` from `tools/center_boundary/site/`, found from the tool's own folder (`osp.dirname(osp.abspath(__file__))`), not from the working directory.

- [ ] **Step 4: Load the `artifact-design` skill, then write `tools/center_boundary/site/index.html`.** The spec's Part D lists what the page shows. This step fixes the rest:
  - **Look.** Read the 2026-10-23 preview with the Artifact tool (`action: "read"` on https://claude.ai/artifact/KE5f11F3LkBBuCexGQfKsU) and reuse its fonts, its light and dark tokens with the two dark-mode guards, `.rule`, `.legend`, the `.two` pairs and the lightbox. The title is `<title>Center or Boundary</title>`.
  - **Checks.** The checks status heads the page; any FAIL shows in red, with its count.
  - **Results.** Tabs for Test, Cetran and Test + Cetran.
  - **Samples.**
    - Each colouring is labelled by its number, name and side-A classes, e.g. `003 s0.1.3.5.10.16 — car, bicycle, …`.
    - The left canvas of each view row shows the toggle (ground truth or center/boundary), and the right one the chosen prediction.
    - Canvases are white in both themes. ] / [ wrap around the frames, and Esc closes the lightbox.
  - **Cameras.** Exactly as `.claude/memory.md` ("Point-cloud preview images") gives them, with the spec's half-size rule. The 3D close-up uses only the window's points, re-sorted by p·f on the page.
  - **Frames.** Each one is fetched with `fetch('frames/NN.bin')` the first time it is shown, then cached.
  - **Syntax check.** Copy the page's last `<script>` block into the scratchpad and run `node --check` on it.

- [ ] **Step 5: Run the tests and check that they pass**

Run: `$PY -m pytest -q tests/test_build_center_boundary_site.py`
Expected: 5 passed.

- [ ] **Step 6: Commit**

```bash
[ "$(git branch --show-current)" = ood-baselines/center-boundary ] && git add tools/center_boundary/build_center_boundary_site.py tools/center_boundary/site/index.html tests/test_build_center_boundary_site.py && git commit -m "Build the center/boundary website" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 13: Smoke run on real frames, review, fixes

**Files:**
- Modify: whatever the review's findings touch, each fix with a test.

- [ ] **Step 1: Run the whole suite**

Run: `$PY -m pytest -q tests`
Expected: every test passes: the 120 existing ones plus the new ones.

- [ ] **Step 2: Run the analysis on 20 real frames**

```bash
mkdir -p /mnt/sandisk/khoadv/P3Former_OOD/p3former_2xb1_3x_dso_ood_dump/center_boundary_smoke
$PY tools/center_boundary/center_boundary.py --limit 20 --workers 8 --out-dir /mnt/sandisk/khoadv/P3Former_OOD/p3former_2xb1_3x_dso_ood_dump/center_boundary_smoke
```

Expected:
- It starts with `20 frames (10 test, 10 cetran), 2 blocks, 33 splits, 8 workers`.
- `checks.md` shows:
  - PASS `alignment`;
  - PASS `split list` (33 splits, s0.1.3.5.10.16 … s6.8.13.14.15.20.21.22);
  - NOT RUN `totals`, `point counts` and `sweep`;
  - PASS `range` and `samples`.
- 4 sidecars: the most and median frames of One-North Route 2 Day and of 2026-01-28 Cetran Run AM.

The time per frame, from the block lines, gives the full-run estimate: 3,605 × (seconds per frame) / workers.

- [ ] **Step 3: Run Parts B–D on the smoke folder**

```bash
SMOKE=/mnt/sandisk/khoadv/P3Former_OOD/p3former_2xb1_3x_dso_ood_dump/center_boundary_smoke
$PY tools/center_boundary/plot_center_boundary.py $SMOKE && $PY tools/center_boundary/export_center_boundary.py ply $SMOKE && $PY tools/center_boundary/build_center_boundary_site.py $SMOKE
```

Expected:
- 4 PLY folders of 36 files each; one file of each kind reads with `read_dso_ply` with the source's vertex count.
- `site/manifest.json` lists 4 frames, and `node` decodes `site/frames/01.bin` through `decode.js`.
- Serving `site/` with `$PY -m http.server 8765 --directory $SMOKE/site` (in the background), `curl -sf -o /dev/null` gets `index.html`, `decode.js`, `manifest.json` and `frames/01.bin`. Stop the server afterwards.
- Copy one plot of each kind into the scratchpad and look at it.

- [ ] **Step 4: Review.** Dispatch one reviewer with superpowers:requesting-code-review, over `git diff <plan commit>..HEAD`.
  - **Scope:** `tools/center_boundary/` (the five tools and the page), the fixtures and the tests.
  - **Focus:**
    - correctness against the spec: bins, τ95, coarse bins and KL, bootstrap, verdict, alignment, the sample rules, PLY bytes and the frame encoding;
    - maintainability;
    - this plan's Review Focus.
  - Tell the reviewer not to read `divided_mass/`, `resemblance*/` or those tools.

- [ ] **Step 5: Address the findings** with superpowers:receiving-code-review.
  - Each accepted finding gets a fix and a test.
  - Re-run `$PY -m pytest -q tests`.
  - If any tool changed: `rm -r` the smoke folder, then repeat Steps 2–3.

- [ ] **Step 6: Commit the fixes**

```bash
[ "$(git branch --show-current)" = ood-baselines/center-boundary ] && git add tools/center_boundary/ tests/ && git commit -m "Address the review of the center/boundary tools" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 14: Full run and publication

No tracked file changes, so no commit. The controlling session runs this task, because it needs the Artifact tool and a detached job.

- [ ] **Step 1: Check the machine:** `uptime; top -bn1 | head -20; free -g`. Choose `--workers`: 16 when the load average is under 30 of the 64 cores, fewer otherwise. Then edit `run.sh` in Step 3 to match.

- [ ] **Step 2: Create the output folder and its symlink**

```bash
mkdir -p /mnt/sandisk/khoadv/P3Former_OOD/p3former_2xb1_3x_dso_ood_dump/center_boundary
[ -e work_dirs/p3former_2xb1_3x_dso_ood_dump/center_boundary ] || ln -s /mnt/sandisk/khoadv/P3Former_OOD/p3former_2xb1_3x_dso_ood_dump/center_boundary work_dirs/p3former_2xb1_3x_dso_ood_dump/center_boundary
```

- [ ] **Step 3: Write `/mnt/sandisk/khoadv/P3Former_OOD/p3former_2xb1_3x_dso_ood_dump/center_boundary/run.sh`**

```bash
#!/bin/bash
# Center/boundary analysis: the full run on server A (CPU only, no GPU).
# It is started detached with nohup setsid; its log is run.log next to this file.
cd /home/khoadv/projects/OOD_PanSeg_3D/P3Former_OOD || exit 1

# Part A: the analysis (about 30-45 min with 16 workers)
/home/khoadv/miniconda3/envs/p3former/bin/python tools/center_boundary/center_boundary.py --workers 16 || exit 1

# Part B: the figures and summary.md
/home/khoadv/miniconda3/envs/p3former/bin/python tools/center_boundary/plot_center_boundary.py || exit 1

# Part C: the PLY samples (about 4.5 GB)
/home/khoadv/miniconda3/envs/p3former/bin/python tools/center_boundary/export_center_boundary.py ply || exit 1

# Part D: the website's files (Claude publishes them afterwards)
/home/khoadv/miniconda3/envs/p3former/bin/python tools/center_boundary/build_center_boundary_site.py || exit 1

echo DONE
```

- [ ] **Step 4: Start it detached**

```bash
CB=/mnt/sandisk/khoadv/P3Former_OOD/p3former_2xb1_3x_dso_ood_dump/center_boundary
nohup setsid bash -c "bash $CB/run.sh > $CB/run.log 2>&1" < /dev/null > /dev/null 2>&1 &
```

Expected: the block lines appear in `run.log`, and the log ends with `DONE`. Wait with a long-interval Monitor or check; don't poll often.

- [ ] **Step 5: Read `checks.md` first.**
  - Expected:
    - `Status: ALL PASS`;
    - `totals`: test 2625 frames, 1123003311 points, and cetran 980 frames, 295519481 points;
    - `point counts`, per set as ID / OOD: cetran 253052359 / 7683321, test 1007780208 / 15893792, test_cetran 1260832567 / 23577113;
    - `split list`: 33;
    - `samples`: 14.
  - **Any FAIL:** stop. Report the failing lines to the user, and read no results until the failure is understood.

- [ ] **Step 6: Read `summary.md`** and note the headline counts and the two references' verdicts.

- [ ] **Step 7: Publish the site** with the Artifact tool, privately.
  - **First publish:**
    - `file_path` = `$CB/site/index.html`;
    - `files` = `decode.js`, `manifest.json`, every `plots/**.png` and `frames/01.bin`–`frames/07.bin`;
    - `icon` = `chart`;
    - a one-sentence `description`.
  - **Second publish:** the same `file_path`, with `frames/08.bin`–`frames/14.bin`.
  - Keep each publish ≤ 64 MB; check with `du -ch` first.
  - If the tool refuses paths under the symlinked `/mnt/sandisk` folder, copy `site/` into the scratchpad and publish from there.

- [ ] **Step 8: Ask the user to look at the page:** every frame draws, the pickers and keys work, and both themes read.

---

### Task 15: Documentation

**Files:**
- Create: `docs/experiments/<run date>-center-boundary.md`
- Modify: `DOCs.md`, `.claude/CLAUDE.md`, `.claude/memory.md`, `.claude/rules/branches.md`, `.claude/rules/offline-tools.md`, `.claude/rules/testing.md`

- [ ] **Step 1: Write the experiment record.** It holds:
  - the smoke and full commands, `run.sh` and the timings from `run.log`;
  - `checks.md` and its sweep table;
  - the headline, the per-set tables and the distance profile;
  - the website link;
  - the PLY folder and the viewer command;
  - the reading, written after reading the results. It states the spec's caveats: the comparison is descriptive, not causal; voxels are shared; anything on the ground gets a boundary strip; Cetran has only 20 blocks; and the 33 splits were selected on these same sets.

- [ ] **Step 2: Add a `DOCs.md` entry,** `## <run date> — Center or boundary: where do the robust splits separate ID from OOD?`. It holds what was run and why, the key command, the headline table and the conclusion, and links to the record.

- [ ] **Step 3: Update `.claude/CLAUDE.md`.**
  - "This is branch `ood-baselines/center-boundary`, created from `ood-baselines/grouping` at a39291e".
  - Replace the progress log with a short one: what this branch inherits from grouping, in a few lines, and this work's status, numbers and links. Grouping's long log stays on grouping.

- [ ] **Step 4: Update the rules.**
  - `branches.md`: add the row `ood-baselines/center-boundary` | the center/boundary analysis of the 33 robust splits, the PLY samples and the private website | `ood-baselines/grouping`.
  - `offline-tools.md`: one entry per new tool, named by its path under `tools/` (e.g. `center_boundary/plot_center_boundary.py`), with its command and outputs.
  - `.claude/memory.md`: add the website link next to the preview note.
  - `testing.md`: the new count and time, taken from `$PY -m pytest -q tests`.

- [ ] **Step 5: Verify**

Run: `$PY -m pytest -q tests && git status --short && git diff --stat`
Expected: all pass, and only the seven documentation files above change.

- [ ] **Step 6: Commit**

```bash
[ "$(git branch --show-current)" = ood-baselines/center-boundary ] && git add DOCs.md docs/experiments/ .claude/CLAUDE.md .claude/memory.md .claude/rules/branches.md .claude/rules/offline-tools.md .claude/rules/testing.md && git commit -m "Document the center/boundary analysis" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
