# 2026-10-26 — Center or boundary: where do the robust splits separate ID from OOD?

Full record of the `DOCs.md` entry of the same date ([DOCs.md](../../DOCs.md)). Paths are relative to the repo root.

On 2026-10-23 the user proposed: "Point of the object: the center of the object will be
stable, but the boundary will be noisier". Put as a question: are the ID and OOD scores of
points better separated at object centers than at object boundaries? This analysis asks it
of flat MSP, flat Energy and the Group MSP of each of the 33 robust two-group splits, on DSO
Test (2,625 frames) and Cetran (980 frames), with Test + Cetran for reference. It ran on
server A, on the CPU, from the existing logit dumps and the PLY labels. Nothing under
`data/` was written.

- Spec: `docs/superpowers/specs/2026-10-23-center-boundary-design.md`. Plan:
  `docs/superpowers/plans/2026-10-25-center-boundary.md`.
- Code: `tools/center_boundary/`. The run used commit 4c11b08. The website's frame files
  were rebuilt at 7f2a778 (R21 under "Deviations and decisions").
- Outputs: `work_dirs/p3former_2xb1_3x_dso_ood_dump/center_boundary/`, a link to
  `/mnt/sandisk/khoadv/P3Former_OOD/p3former_2xb1_3x_dso_ood_dump/center_boundary/`.
- Website, private to its owner: https://claude.ai/artifact/MJnh72uxFnceydtoGv1Seb

## Method

- **The 33 splits** come from the six sweep logs alone:
  `bipartitions{,_test,_test_cetran}/bipartitions.log` and
  `singletons{,_test,_test_cetran}/bipartitions.log` under
  `work_dirs/p3former_2xb1_3x_dso_ood_dump/`.
  - A split is robust when its Group-family improvement, as `summarize_hierarchy_ablation.py
    --family group --exclude odin` computes it, is above 0 on Cetran, Test and Test +
    Cetran.
  - They are ordered by the worst of the three, from `s0.1.3.5.10.16` (17.87) down to
    `s6.8.13.14.15.20.21.22` (0.083), and written to `splits.tsv`.
  - Three are single classes: `s16` {overhead-bridge}, `s17` {gate} and `s12` {building}.
- **Ground truth**, as in `_OODPointMetric`. OOD: raw 17 (Stop) or 28 (Others). ID: the
  mapped label is not 24. Every other point is ignored: it stays in the geometry, and no
  metric counts it.
- **Center and boundary.**
  - d is the 3D distance from a point to the nearest point of the same frame with another
    evaluation label, capped at 3 m. The evaluation labels are the 24 train ids, one OOD
    label and one ignored label. So an ignored point counts as another label, and two
    touching instances of one class make no boundary.
  - A point is boundary when d < 0.5 m and center otherwise.
  - The distance profile uses five bands: 0–0.25, 0.25–0.5, 0.5–1, 1–2 and ≥ 2 m.
- **Scores**, higher = more OOD, from the float16 logits upcast to float64:
  - flat MSP: u = 1 − max_c p_c, computed as the sum of the other classes' probabilities;
  - flat Energy: −logsumexp(z), with T = 1;
  - each split: g = min(P_A, P_B), with each side's mass summed over its own classes. For
    two groups, Group MSP = g − 1, so g ranks the points as Group MSP does.
- **Measures**, for each set, score and subset of points (all, center, boundary, each band):
  - AUROC, AP and FPR@95 from fixed fine histograms. g and u: one bin [0, 1e-40), then 100
    log-spaced bins per decade up to 0.01, then bins of width 1e-4. Energy: bins of width
    0.005 over [−200, 50].
  - J = KL(ID‖OOD) + KL(OOD‖ID), in nats, on 100 coarse bins of equal mass per score and
    set, with 0.5 added to every count. All subsets of one score and set share these bins. J
    depends on them, so it is compared only within one score and set.
  - τ95 is the largest fine edge with at least 95% of the set's OOD points at or above it. A
    point is predicted OOD when its score is at least τ95. Only the sample views use it.
- **Verdict**, fixed in the spec before any score was looked at.
  - ΔAUROC = AUROC(center) − AUROC(boundary), in percentage points (pp). ΔJ = J(center) −
    J(boundary), in nats.
  - Their 95% percentile intervals come from a block bootstrap with 1,000 resamples and
    seed 0. A block is 50 consecutive frames of one sequence; a tail under 25 frames joins
    the previous block. Blocks are drawn with replacement within each sequence, and each
    sequence keeps its block count. Test has 53 blocks (30, 14 and 9 in its three
    sequences) and Cetran 20 (8, 4 and 8).
  - Per set: `center` when both intervals lie above 0, `boundary` when both lie below 0,
    `unclear` otherwise.
  - Per score: `supports` when the set verdict is `center` on both Test and Cetran,
    `contradicts` when it is `boundary` on both, `mixed` otherwise.
  - Test + Cetran is reported but never votes, since it contains the other two. AP and
    FPR@95 never vote: AP depends on the share of OOD points, which differs between the
    regions.

## Tools and outputs

All the code is in `tools/center_boundary/`:

| module | part | what it does |
| --- | --- | --- |
| `center_boundary_stats.py` | library | the histogram statistics: bins, blocks, metrics, coarse bins, KL and J, τ95, bootstrap, verdicts |
| `center_boundary.py` | A | the pass over both dumps and their PLYs, the tables, the sample sidecars and `checks.md` |
| `plot_center_boundary.py` | B | the figures and `summary.md` |
| `export_center_boundary.py ply` | C | the PLY views of the sample frames |
| `build_center_boundary_site.py`, `site/index.html`, `site/decode.js` | D | the website's folder and its page |

The 47 new tests use synthetic data: `tests/test_center_boundary_stats.py` (15),
`tests/test_center_boundary.py` (22), `tests/test_plot_center_boundary.py` (2),
`tests/test_export_center_boundary.py` (3) and `tests/test_build_center_boundary_site.py`
(5), with fixtures in `tests/center_boundary_fixtures.py`. The suite now has 167 tests.

The outputs, in `work_dirs/p3former_2xb1_3x_dso_ood_dump/center_boundary/`:

| output | content |
| --- | --- |
| `hist.npz` (467 MB) | the fine histograms per block and region, and per set and band, with per-frame counts and times |
| `splits.tsv` | the 33 splits |
| `metrics.tsv` | AUROC, AP, FPR@95, both KLs, J and the counts for every set, score and subset (840 rows) |
| `bootstrap.tsv`, `verdict.tsv` | ΔAUROC and ΔJ with their intervals and the set verdict; the verdict per score |
| `checks.md` | the checks, with the whole comparison against the sweep logs |
| `summary.md` | the tables of this record, written by Part B; a re-run overwrites it |
| `meta.json` | frames, blocks, bins, τ95 and the sample frames |
| `plots/<set>/` | 37 figures per set as PNG and PDF (19 MB in all): `<NN>_<score>`, `summary` and `profile` |
| `samples/` (395 MB) | one sidecar per sample frame |
| `ply/` (5.17 GB) | 14 frame folders of 36 PLY views, `views.tsv` and `folders.csv` |
| `site/` (124 MB) | the website, 128 files |
| `run.sh`, `run.log` | the full run |

## Smoke run

On 2026-10-26, on the first 10 frames of each set, before the full run. It was run again in
a fresh folder after the fixes of the whole-branch review (commit 4c11b08), and that folder
is the one kept:
`/mnt/sandisk/khoadv/P3Former_OOD/p3former_2xb1_3x_dso_ood_dump/center_boundary_smoke/`.

```bash
PY=/home/khoadv/miniconda3/envs/p3former/bin/python
SMOKE=/mnt/sandisk/khoadv/P3Former_OOD/p3former_2xb1_3x_dso_ood_dump/center_boundary_smoke
$PY tools/center_boundary/center_boundary.py --limit 20 --workers 8 --out-dir $SMOKE
$PY tools/center_boundary/plot_center_boundary.py $SMOKE && $PY tools/center_boundary/export_center_boundary.py ply $SMOKE && $PY tools/center_boundary/build_center_boundary_site.py $SMOKE
```

- It printed `20 frames (10 test, 10 cetran), 2 blocks, 33 splits, 8 workers`. The first
  smoke run took 38 s. A frame took 2.25 s on Test and 1.44 s on Cetran (median, on one
  worker).
- `checks.md`: 4 PASS, 0 FAIL, 3 NOT RUN. Alignment passed on 20 frames and 7,611,203
  points. The totals, the point counts and the sweep comparison need the whole sets.
- 3 sidecars: One-North Route 2 Day frames 00000009 (most) and 00000005 (median), and
  2026-01-28 Cetran Run AM frame 00000005 (most). The 10 Cetran frames hold at most 969 OOD
  points each, so none reaches the 1,000 that a median pick needs.
- Parts B–D: 3 frame folders of 36 PLY files, and a site of 117 files (34.2 MB, with the
  frames still as `.bin`).
- Each set has one block there, so the smoke run's intervals have zero width. It checks the
  pipeline only.

## Full run

The output folder and its `work_dirs` link were made first. `run.sh` sits in the output
folder and was started detached:

```bash
CB=/mnt/sandisk/khoadv/P3Former_OOD/p3former_2xb1_3x_dso_ood_dump/center_boundary
nohup setsid bash -c "bash $CB/run.sh > $CB/run.log 2>&1" < /dev/null > /dev/null 2>&1 &
```

`run.sh`:

```bash
#!/bin/bash
# Center/boundary analysis: the full run on server A (CPU only, no GPU).
# It is started detached with nohup setsid; its log is run.log next to this file.
#
# To stop it early, kill its whole process group, then check that no worker is left:
#   kill -TERM -- -<process group>      (the number is printed at the top of run.log)
#   pgrep -af center_boundary.py        (should print nothing; kill any leftover by its pid)

cd /home/khoadv/projects/OOD_PanSeg_3D/P3Former_OOD || exit 1

# Which code made these results, and the process group to kill if needed
echo "commit: $(git rev-parse HEAD)"
echo "process group: $(ps -o pgid= $$)"
date

# Part A: the analysis of all 3,605 frames (about 10-15 min with 16 workers)
nice -n 5 /home/khoadv/miniconda3/envs/p3former/bin/python tools/center_boundary/center_boundary.py --workers 16 || exit 1
date

# Part B: the figures and summary.md
nice -n 5 /home/khoadv/miniconda3/envs/p3former/bin/python tools/center_boundary/plot_center_boundary.py || exit 1
date

# Part C: the PLY samples for the viewer (about 5 GB)
nice -n 5 /home/khoadv/miniconda3/envs/p3former/bin/python tools/center_boundary/export_center_boundary.py ply || exit 1
date

# Part D: the website's files (Claude publishes them afterwards)
nice -n 5 /home/khoadv/miniconda3/envs/p3former/bin/python tools/center_boundary/build_center_boundary_site.py || exit 1
date

echo DONE
```

`run.log` starts with `commit: 4c11b0832f816aa1b8d59c811b757552facefad2` and `3605 frames
(2625 test, 980 cetran), 73 blocks, 33 splits, 16 workers`, and ends with `DONE`. The times
come from its date stamps (2026-10-26, server A):

| part | wall time | what `run.log` reports |
| --- | ---: | --- |
| A, analysis | 575 s | the 73 blocks done at 537 s, the tables at 554 s, the 14 sidecars at 572 s; then `checks: 7 PASS, 0 FAIL, 0 NOT RUN; sweep rows: 94 PASS, 11 EXEMPT, 0 FAIL` |
| B, figures | 21 s | 37 figures per set as PNG and PDF, `summary.md`, `Status: ALL PASS` |
| C, PLY | 15 s | 504 PLY files (5.17 GB), `views.tsv` and `folders.csv` |
| D, site | 5 s | 128 files, 97.0 MB, frames as `.bin`; `checks: ALL PASS` |
| all | 616 s | 12:13:55 to 12:24:11 |

A frame took 2.44 s on Test and 1.49 s on Cetran (median, on one worker, from
`frame_seconds` in `hist.npz`), 7,823 s of worker time in all.

The artifact host then refused the `.bin` frame files (R21). After the old `site/` was
removed, `build_center_boundary_site.py` rebuilt it at commit 7f2a778, with the frames as
base64 text: 128 files, 124 MB.

## Checks

`checks.md` of the full run, `Status: ALL PASS`:

```text
- PASS alignment: 3605 frames, 1418522792 points: every dump lines up with its PLY (the run stops at the first frame that does not)
- PASS totals: test 2625 frames, 1123003311 points; cetran 980 frames, 295519481 points
- PASS point counts: ID / OOD points: cetran 253052359 / 7683321; test 1007780208 / 15893792; test_cetran 1260832567 / 23577113
- PASS split list: 33 splits, from s0.1.3.5.10.16 to s6.8.13.14.15.20.21.22
- PASS sweep: 105 rows, 94 PASS, 11 EXEMPT (tau95 below 1e-05), 0 FAIL
- PASS range: Energy values outside their bins: 0 on test, 0 on cetran; no OOD point of a g or u score in [0, 1e-40)
- PASS samples: 14 samples (at most 14), 14 sidecars
```

- The totals are those of the dump logs, and the ID / OOD point counts those of the sweep
  logs.
- The sweep check compares the whole-set AUROC, AP and FPR@95 of flat MSP, flat Energy and
  each split's Group MSP with the same rows of the set's sweep logs, which scored the same
  dumps in float32. The sweep cannot order points whose g or u is below about 1e-7, so the g
  and u bins below 1e-7 are merged first. A row passes within 0.1 AUROC, 0.1 AP and 0.5
  FPR@95. A row whose τ95 is below 1e-5 is listed but exempt. Appendix A holds the whole
  table.
  - On the 94 PASS rows the largest differences are 0.005 AUROC, 0.068 AP (Cetran `s2.16`)
    and 0.481 FPR@95 (Test `s0.2.5.16.17.18.19`).
  - The 11 EXEMPT rows are `s2.16`, `s4.16`, `s16`, `s17` and `s3.4.8.17` on Test, `s16` and
    `s17` on Cetran, and `s2.16`, `s4.16`, `s16` and `s17` on Test + Cetran. Ten of them
    fall within the tolerances anyway. Test `s17` (τ95 = 3.981e-7) differs by −0.528 on
    FPR@95.
  - The differences lean one way: this analysis gives a lower AP than the sweep on 104 of
    the 105 rows, and a higher FPR@95 on 99.
- No subset of the full run is empty: `metrics.tsv` and `bootstrap.tsv` hold no NaN.
- Before the full run, the whole-branch review recomputed the smoke run with its own code:
  all 840 `metrics.tsv` rows (within 5e-5 pp, KL and J within 5e-7) and all 105 τ95.

## Results

### Headline

All 33 splits support the hypothesis: each is `center` on Test and on Cetran. None
contradicts it, and none is mixed. Both flat references support it as well. All 35 scores
are `center` on Test + Cetran too: every ΔAUROC and ΔJ interval of every score lies above 0
on all three sets.

| set | flat MSP ΔAUROC | flat Energy ΔAUROC | splits: ΔAUROC, median (range) | splits: lowest ΔAUROC bound | splits: ΔJ, median (range) | splits: lowest ΔJ bound |
| --- | ---: | ---: | --- | --- | --- | --- |
| Test | +14.84 | +10.39 | +10.27 (+6.07 to +17.92) | +1.94 (`s3.6.14.15`) | +2.80 (+1.33 to +3.78) | +0.49 (`s3.6.14.15`) |
| Cetran | +13.22 | +13.14 | +10.48 (+8.14 to +16.15) | +4.97 (`s7.12.18`) | +4.51 (+3.02 to +8.05) | +2.36 (`s0.4.10.13.16.18.23`) |
| Test + Cetran | +14.20 | +10.93 | +10.68 (+8.56 to +15.44) | +5.89 (`s3.6.14.15`) | +3.02 (+2.02 to +4.04) | +1.27 (`s3.6.14.15`) |

ΔAUROC in pp, ΔJ in nats. A bound is the lower end of a 95% interval.

### Boundary shares

| set | frames | ID points | OOD points | ignored points | boundary share of ID | boundary share of OOD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Test | 2,625 | 1,007,780,208 | 15,893,792 | 99,329,311 | 17.21% | 28.06% |
| Cetran | 980 | 253,052,359 | 7,683,321 | 34,783,801 | 20.12% | 30.01% |
| Test + Cetran | 3,605 | 1,260,832,567 | 23,577,113 | 134,113,112 | 17.79% | 28.70% |

From `meta.json`. The spec's probe of seven frames had estimated 14% of the ID points and
25% of the OOD points.

### Test

AUROC in %, J in nats; c is the center, b the boundary. Δ is center minus boundary, with its
95% interval.

| score | AUROC c | AUROC b | ΔAUROC [CI] | J c | J b | ΔJ [CI] | set verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| flat-msp | 88.69 | 73.85 | +14.84 [+11.38, +17.94] | 2.813 | 0.893 | +1.919 [+1.216, +3.197] | center |
| flat-energy | 93.97 | 83.58 | +10.39 [+6.66, +14.11] | 4.705 | 1.982 | +2.723 [+1.757, +3.888] | center |
| s0.1.3.5.10.16 | 94.98 | 81.44 | +13.54 [+10.44, +16.96] | 5.166 | 1.519 | +3.647 [+2.699, +4.657] | center |
| s2.3.4.5.6.16 | 95.87 | 81.67 | +14.20 [+11.15, +17.73] | 5.402 | 1.618 | +3.784 [+2.924, +4.771] | center |
| s0.2.5.16.17.18.19 | 94.25 | 80.54 | +13.71 [+10.76, +16.52] | 4.494 | 1.429 | +3.065 [+2.122, +4.250] | center |
| s2.3.10.12.17.18.19 | 94.98 | 85.04 | +9.93 [+6.75, +13.37] | 5.183 | 2.042 | +3.142 [+2.389, +4.144] | center |
| s10.12.17.18.19 | 95.02 | 85.24 | +9.78 [+6.53, +13.24] | 5.116 | 2.085 | +3.030 [+2.293, +3.970] | center |
| s0.1.2.3.4.6.7.10.16.17.18 | 94.11 | 77.67 | +16.44 [+12.73, +20.29] | 4.519 | 1.200 | +3.320 [+2.323, +4.561] | center |
| s3.16.18 | 94.33 | 76.64 | +17.69 [+14.26, +21.53] | 4.778 | 1.193 | +3.585 [+2.705, +4.561] | center |
| s7.13.16.17.23 | 94.92 | 80.21 | +14.71 [+11.46, +18.07] | 4.809 | 1.449 | +3.360 [+2.567, +4.366] | center |
| s10.12.17.19 | 95.13 | 86.48 | +8.65 [+5.56, +11.97] | 5.096 | 2.264 | +2.832 [+2.096, +3.665] | center |
| s2.16 | 96.63 | 85.16 | +11.47 [+8.56, +14.56] | 5.763 | 2.101 | +3.663 [+2.677, +4.994] | center |
| s0.4.10.12.13.19 | 95.14 | 86.64 | +8.50 [+5.24, +11.81] | 5.008 | 2.317 | +2.690 [+1.779, +3.593] | center |
| s12.17 | 94.99 | 85.07 | +9.92 [+6.32, +13.92] | 4.823 | 2.213 | +2.610 [+1.841, +3.470] | center |
| s2.4.10.12.13.19 | 95.22 | 86.71 | +8.50 [+5.26, +11.81] | 5.028 | 2.334 | +2.694 [+1.840, +3.612] | center |
| s4.16 | 96.46 | 85.00 | +11.46 [+8.12, +15.19] | 5.610 | 2.122 | +3.488 [+2.576, +4.498] | center |
| s16 | 96.67 | 86.49 | +10.18 [+7.23, +13.48] | 5.876 | 2.351 | +3.525 [+2.569, +4.788] | center |
| s12.23 | 95.03 | 84.76 | +10.27 [+6.63, +14.31] | 4.876 | 2.197 | +2.679 [+1.890, +3.494] | center |
| s17 | 92.20 | 81.95 | +10.25 [+6.99, +13.59] | 3.897 | 1.585 | +2.312 [+1.520, +3.931] | center |
| s4.5.6.16 | 96.04 | 82.28 | +13.76 [+10.76, +17.03] | 5.464 | 1.753 | +3.710 [+2.831, +4.713] | center |
| s4.12 | 94.89 | 84.90 | +9.99 [+6.29, +14.05] | 4.719 | 2.214 | +2.505 [+1.712, +3.345] | center |
| s7.12.23 | 95.00 | 84.86 | +10.14 [+6.62, +14.13] | 4.963 | 2.164 | +2.799 [+2.003, +3.628] | center |
| s3.13 | 92.59 | 79.75 | +12.84 [+10.04, +15.85] | 4.190 | 1.322 | +2.868 [+2.315, +3.605] | center |
| s6.12.13 | 95.20 | 85.43 | +9.77 [+6.01, +13.76] | 4.825 | 2.323 | +2.501 [+1.641, +3.433] | center |
| s7.12.18 | 94.77 | 84.23 | +10.54 [+6.88, +14.70] | 5.292 | 2.157 | +3.135 [+2.404, +3.945] | center |
| s12.16 | 94.50 | 85.20 | +9.30 [+5.76, +13.25] | 4.603 | 2.233 | +2.370 [+1.654, +3.182] | center |
| s2.12 | 94.97 | 85.04 | +9.93 [+6.30, +13.85] | 4.761 | 2.189 | +2.573 [+1.797, +3.448] | center |
| s1.2.3.6.9.10.11.14.15.16.20 | 91.95 | 79.27 | +12.69 [+9.37, +15.96] | 3.787 | 1.417 | +2.371 [+1.533, +3.746] | center |
| s12 | 94.95 | 85.11 | +9.84 [+6.20, +13.87] | 4.764 | 2.233 | +2.531 [+1.753, +3.392] | center |
| s5.12 | 95.00 | 85.23 | +9.77 [+6.28, +13.52] | 4.793 | 2.233 | +2.560 [+1.770, +3.443] | center |
| s0.4.10.13.16.18.23 | 93.68 | 75.76 | +17.92 [+14.64, +21.28] | 4.296 | 1.001 | +3.296 [+2.556, +4.137] | center |
| s3.4.8.17 | 91.63 | 81.33 | +10.29 [+5.80, +14.35] | 3.581 | 1.526 | +2.055 [+1.231, +3.630] | center |
| s3.6.14.15 | 92.12 | 86.06 | +6.07 [+1.94, +9.92] | 3.569 | 2.241 | +1.328 [+0.490, +3.048] | center |
| s0.1.2.3.5.9.10.11.13.14.15.20 | 90.16 | 78.97 | +11.18 [+8.07, +14.77] | 4.139 | 1.482 | +2.657 [+2.110, +3.657] | center |
| s6.8.13.14.15.20.21.22 | 91.65 | 80.75 | +10.90 [+7.76, +13.67] | 4.170 | 1.513 | +2.657 [+2.004, +3.665] | center |

### Cetran

| score | AUROC c | AUROC b | ΔAUROC [CI] | J c | J b | ΔJ [CI] | set verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| flat-msp | 93.07 | 79.85 | +13.22 [+11.18, +15.35] | 4.636 | 1.559 | +3.077 [+2.594, +3.883] | center |
| flat-energy | 95.96 | 82.82 | +13.14 [+7.14, +21.60] | 5.319 | 2.071 | +3.248 [+2.286, +4.380] | center |
| s0.1.3.5.10.16 | 97.45 | 86.45 | +11.00 [+7.90, +15.29] | 6.970 | 2.346 | +4.624 [+4.044, +5.591] | center |
| s2.3.4.5.6.16 | 97.47 | 85.32 | +12.15 [+8.36, +17.57] | 7.308 | 2.238 | +5.069 [+4.489, +5.989] | center |
| s0.2.5.16.17.18.19 | 97.88 | 88.08 | +9.80 [+7.29, +12.98] | 9.314 | 2.822 | +6.493 [+5.924, +7.372] | center |
| s2.3.10.12.17.18.19 | 96.20 | 88.06 | +8.14 [+5.32, +11.66] | 7.510 | 2.774 | +4.736 [+4.076, +5.937] | center |
| s10.12.17.18.19 | 95.81 | 86.66 | +9.16 [+6.11, +13.06] | 6.277 | 2.492 | +3.784 [+3.121, +5.098] | center |
| s0.1.2.3.4.6.7.10.16.17.18 | 97.80 | 88.70 | +9.10 [+5.76, +13.95] | 7.559 | 2.758 | +4.801 [+4.227, +5.968] | center |
| s3.16.18 | 97.12 | 85.59 | +11.53 [+7.35, +17.51] | 7.103 | 2.216 | +4.887 [+4.358, +5.747] | center |
| s7.13.16.17.23 | 96.80 | 86.07 | +10.73 [+6.98, +16.40] | 6.512 | 2.197 | +4.315 [+3.749, +5.461] | center |
| s10.12.17.19 | 95.77 | 84.52 | +11.26 [+8.02, +15.13] | 6.096 | 2.253 | +3.844 [+3.253, +4.888] | center |
| s2.16 | 96.25 | 81.60 | +14.65 [+9.46, +20.99] | 6.738 | 1.857 | +4.880 [+4.050, +6.235] | center |
| s0.4.10.12.13.19 | 95.59 | 85.00 | +10.59 [+7.45, +14.15] | 6.495 | 2.224 | +4.271 [+3.655, +5.115] | center |
| s12.17 | 95.57 | 85.09 | +10.48 [+6.83, +14.65] | 7.289 | 2.678 | +4.611 [+3.901, +5.584] | center |
| s2.4.10.12.13.19 | 95.45 | 84.58 | +10.87 [+7.48, +14.65] | 6.376 | 2.212 | +4.164 [+3.527, +5.052] | center |
| s4.16 | 96.09 | 80.31 | +15.78 [+10.41, +22.79] | 5.618 | 1.538 | +4.080 [+3.324, +5.316] | center |
| s16 | 95.88 | 79.72 | +16.15 [+10.36, +23.80] | 6.513 | 1.668 | +4.845 [+4.102, +6.028] | center |
| s12.23 | 94.63 | 85.35 | +9.28 [+5.49, +13.88] | 6.714 | 2.522 | +4.192 [+3.437, +5.315] | center |
| s17 | 96.91 | 81.18 | +15.73 [+11.97, +19.63] | 10.398 | 2.347 | +8.051 [+7.486, +8.657] | center |
| s4.5.6.16 | 96.31 | 82.09 | +14.22 [+9.72, +20.33] | 6.344 | 1.681 | +4.664 [+3.965, +5.630] | center |
| s4.12 | 94.94 | 84.58 | +10.36 [+6.57, +14.68] | 6.920 | 2.476 | +4.443 [+3.702, +5.507] | center |
| s7.12.23 | 94.87 | 86.05 | +8.82 [+5.47, +13.18] | 7.082 | 2.572 | +4.510 [+3.745, +5.619] | center |
| s3.13 | 96.73 | 87.19 | +9.54 [+5.59, +15.08] | 6.368 | 2.689 | +3.680 [+3.147, +4.488] | center |
| s6.12.13 | 94.80 | 84.51 | +10.29 [+6.53, +14.65] | 6.950 | 2.550 | +4.400 [+3.642, +5.379] | center |
| s7.12.18 | 94.75 | 86.35 | +8.39 [+4.97, +13.04] | 7.185 | 2.876 | +4.309 [+3.582, +5.173] | center |
| s12.16 | 94.79 | 83.96 | +10.83 [+6.86, +15.51] | 6.933 | 2.468 | +4.465 [+3.721, +5.473] | center |
| s2.12 | 94.66 | 84.80 | +9.86 [+6.16, +14.01] | 6.998 | 2.578 | +4.421 [+3.681, +5.447] | center |
| s1.2.3.6.9.10.11.14.15.16.20 | 95.60 | 86.30 | +9.31 [+6.78, +12.66] | 8.338 | 2.432 | +5.906 [+5.292, +6.850] | center |
| s12 | 94.50 | 84.09 | +10.42 [+6.57, +14.87] | 6.751 | 2.480 | +4.270 [+3.535, +5.336] | center |
| s5.12 | 94.58 | 84.49 | +10.10 [+6.61, +14.30] | 6.914 | 2.326 | +4.588 [+3.853, +5.603] | center |
| s0.4.10.13.16.18.23 | 95.20 | 84.52 | +10.68 [+6.86, +16.14] | 4.933 | 1.915 | +3.018 [+2.359, +3.804] | center |
| s3.4.8.17 | 98.09 | 87.83 | +10.25 [+7.04, +14.72] | 9.294 | 3.018 | +6.276 [+5.755, +7.275] | center |
| s3.6.14.15 | 95.69 | 82.20 | +13.49 [+9.68, +18.25] | 9.137 | 1.836 | +7.301 [+6.580, +8.313] | center |
| s0.1.2.3.5.9.10.11.13.14.15.20 | 95.21 | 85.88 | +9.33 [+6.67, +12.97] | 8.641 | 2.550 | +6.090 [+5.490, +6.862] | center |
| s6.8.13.14.15.20.21.22 | 94.84 | 83.71 | +11.14 [+9.37, +12.69] | 5.558 | 2.108 | +3.450 [+2.996, +4.586] | center |

### Test + Cetran (does not vote)

| score | AUROC c | AUROC b | ΔAUROC [CI] | J c | J b | ΔJ [CI] | set verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| flat-msp | 90.20 | 76.00 | +14.20 [+11.89, +16.50] | 3.172 | 1.092 | +2.080 [+1.495, +3.188] | center |
| flat-energy | 94.69 | 83.76 | +10.93 [+7.87, +14.43] | 4.809 | 1.941 | +2.867 [+2.134, +3.797] | center |
| s0.1.3.5.10.16 | 95.78 | 82.91 | +12.87 [+10.33, +15.95] | 5.524 | 1.720 | +3.805 [+3.062, +4.712] | center |
| s2.3.4.5.6.16 | 96.42 | 82.93 | +13.49 [+10.86, +16.66] | 5.774 | 1.738 | +4.036 [+3.412, +4.803] | center |
| s0.2.5.16.17.18.19 | 95.52 | 82.84 | +12.67 [+10.43, +15.38] | 5.073 | 1.732 | +3.341 [+2.568, +4.446] | center |
| s2.3.10.12.17.18.19 | 95.40 | 86.23 | +9.16 [+6.84, +11.89] | 5.618 | 2.231 | +3.387 [+2.810, +4.172] | center |
| s10.12.17.18.19 | 95.30 | 86.06 | +9.23 [+6.92, +12.03] | 5.326 | 2.201 | +3.125 [+2.513, +3.860] | center |
| s0.1.2.3.4.6.7.10.16.17.18 | 95.38 | 81.14 | +14.24 [+11.28, +17.78] | 5.073 | 1.605 | +3.468 [+2.662, +4.650] | center |
| s3.16.18 | 95.27 | 79.84 | +15.44 [+12.49, +18.97] | 5.293 | 1.500 | +3.793 [+3.120, +4.602] | center |
| s7.13.16.17.23 | 95.47 | 82.17 | +13.30 [+10.55, +16.60] | 5.143 | 1.643 | +3.500 [+2.919, +4.187] | center |
| s10.12.17.19 | 95.37 | 86.20 | +9.17 [+6.91, +11.94] | 5.321 | 2.240 | +3.082 [+2.563, +3.697] | center |
| s2.16 | 96.61 | 84.58 | +12.03 [+9.39, +15.11] | 5.841 | 1.919 | +3.922 [+3.160, +5.139] | center |
| s0.4.10.12.13.19 | 95.38 | 86.47 | +8.91 [+6.55, +11.60] | 5.279 | 2.299 | +2.980 [+2.343, +3.714] | center |
| s12.17 | 95.19 | 85.67 | +9.53 [+6.96, +12.65] | 5.054 | 2.220 | +2.835 [+2.310, +3.566] | center |
| s2.4.10.12.13.19 | 95.39 | 86.48 | +8.92 [+6.64, +11.59] | 5.283 | 2.301 | +2.982 [+2.386, +3.706] | center |
| s4.16 | 96.42 | 84.06 | +12.35 [+9.45, +15.81] | 5.617 | 1.867 | +3.750 [+3.043, +4.551] | center |
| s16 | 96.55 | 85.05 | +11.50 [+8.74, +14.82] | 5.924 | 2.006 | +3.917 [+3.163, +4.946] | center |
| s12.23 | 94.95 | 85.76 | +9.19 [+6.61, +12.34] | 5.033 | 2.226 | +2.807 [+2.237, +3.470] | center |
| s17 | 93.67 | 81.84 | +11.82 [+9.01, +14.87] | 4.453 | 1.616 | +2.837 [+2.120, +4.421] | center |
| s4.5.6.16 | 96.17 | 82.65 | +13.52 [+10.88, +16.75] | 5.589 | 1.683 | +3.906 [+3.285, +4.691] | center |
| s4.12 | 94.96 | 85.49 | +9.47 [+6.82, +12.71] | 4.892 | 2.190 | +2.702 [+2.164, +3.405] | center |
| s7.12.23 | 95.00 | 85.96 | +9.04 [+6.52, +12.12] | 5.230 | 2.241 | +2.989 [+2.410, +3.674] | center |
| s3.13 | 93.87 | 82.01 | +11.86 [+9.09, +14.96] | 4.623 | 1.607 | +3.015 [+2.545, +3.704] | center |
| s6.12.13 | 95.19 | 85.93 | +9.26 [+6.67, +12.40] | 4.968 | 2.279 | +2.690 [+2.106, +3.471] | center |
| s7.12.18 | 94.79 | 85.55 | +9.24 [+6.62, +12.36] | 5.652 | 2.340 | +3.313 [+2.749, +3.982] | center |
| s12.16 | 94.63 | 85.54 | +9.09 [+6.56, +12.18] | 4.807 | 2.179 | +2.628 [+2.157, +3.328] | center |
| s2.12 | 94.93 | 85.67 | +9.26 [+6.67, +12.33] | 4.886 | 2.186 | +2.700 [+2.161, +3.439] | center |
| s1.2.3.6.9.10.11.14.15.16.20 | 93.25 | 81.06 | +12.19 [+9.94, +14.58] | 4.269 | 1.557 | +2.712 [+1.932, +4.095] | center |
| s12 | 94.87 | 85.53 | +9.34 [+6.71, +12.56] | 4.876 | 2.187 | +2.689 [+2.170, +3.395] | center |
| s5.12 | 94.94 | 85.70 | +9.24 [+6.78, +12.20] | 4.910 | 2.190 | +2.721 [+2.181, +3.476] | center |
| s0.4.10.13.16.18.23 | 94.04 | 78.90 | +15.14 [+12.19, +18.65] | 4.382 | 1.281 | +3.101 [+2.609, +3.752] | center |
| s3.4.8.17 | 93.65 | 82.97 | +10.68 [+7.42, +14.13] | 4.267 | 1.815 | +2.451 [+1.723, +3.946] | center |
| s3.6.14.15 | 93.60 | 85.05 | +8.56 [+5.89, +11.56] | 4.059 | 2.041 | +2.019 [+1.274, +3.779] | center |
| s0.1.2.3.5.9.10.11.13.14.15.20 | 91.92 | 80.70 | +11.22 [+9.02, +13.74] | 4.882 | 1.594 | +3.288 [+2.762, +4.343] | center |
| s6.8.13.14.15.20.21.22 | 92.72 | 81.96 | +10.76 [+8.65, +12.83] | 4.323 | 1.691 | +2.632 [+2.119, +3.550] | center |

### Distance profile

The bands are of the distance to the nearest point of another label, in metres; the first
two make up the boundary. Points per band:

Test:

| band (m) | ID points | OOD points | share of ID | share of OOD |
| --- | ---: | ---: | ---: | ---: |
| 0-0.25 | 81,781,126 | 2,167,063 | 8.11% | 13.63% |
| 0.25-0.5 | 91,657,314 | 2,292,728 | 9.09% | 14.43% |
| 0.5-1 | 161,493,488 | 3,348,158 | 16.02% | 21.07% |
| 1-2 | 254,507,846 | 3,501,421 | 25.25% | 22.03% |
| 2+ | 418,340,434 | 4,584,422 | 41.51% | 28.84% |

Cetran:

| band (m) | ID points | OOD points | share of ID | share of OOD |
| --- | ---: | ---: | ---: | ---: |
| 0-0.25 | 24,453,488 | 1,014,319 | 9.66% | 13.20% |
| 0.25-0.5 | 26,456,595 | 1,291,456 | 10.45% | 16.81% |
| 0.5-1 | 27,688,711 | 2,186,199 | 10.94% | 28.45% |
| 1-2 | 42,194,711 | 2,486,674 | 16.67% | 32.36% |
| 2+ | 132,258,854 | 704,673 | 52.27% | 9.17% |

Test + Cetran:

| band (m) | ID points | OOD points | share of ID | share of OOD |
| --- | ---: | ---: | ---: | ---: |
| 0-0.25 | 106,234,614 | 3,181,382 | 8.43% | 13.49% |
| 0.25-0.5 | 118,113,909 | 3,584,184 | 9.37% | 15.20% |
| 0.5-1 | 189,182,199 | 5,534,357 | 15.00% | 23.47% |
| 1-2 | 296,702,557 | 5,988,095 | 23.53% | 25.40% |
| 2+ | 550,599,288 | 5,289,095 | 43.67% | 22.43% |

AUROC and J per band, for the two references and over the 33 splits (median, lowest and
highest per band):

Test:

| measure | score | 0-0.25 | 0.25-0.5 | 0.5-1 | 1-2 | 2+ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| AUROC (%) | flat-msp | 66.38 | 79.92 | 87.20 | 88.77 | 88.90 |
| AUROC (%) | flat-energy | 77.34 | 88.48 | 92.90 | 92.58 | 95.32 |
| AUROC (%) | splits, median | 77.98 | 90.56 | 94.56 | 96.07 | 94.80 |
| AUROC (%) | splits, lowest | 67.58 | 82.60 | 88.70 | 90.87 | 90.64 |
| AUROC (%) | splits, highest | 81.17 | 91.86 | 95.49 | 97.13 | 97.74 |
| J (nats) | flat-msp | 0.434 | 1.461 | 2.549 | 2.866 | 2.830 |
| J (nats) | flat-energy | 1.237 | 2.829 | 4.006 | 4.261 | 5.688 |
| J (nats) | splits, median | 1.358 | 3.114 | 4.459 | 5.361 | 5.957 |
| J (nats) | splits, lowest | 0.462 | 1.711 | 2.915 | 3.413 | 3.466 |
| J (nats) | splits, highest | 1.605 | 3.462 | 4.923 | 6.117 | 8.374 |

Cetran:

| measure | score | 0-0.25 | 0.25-0.5 | 0.5-1 | 1-2 | 2+ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| AUROC (%) | flat-msp | 75.88 | 83.19 | 89.04 | 89.65 | 93.06 |
| AUROC (%) | flat-energy | 78.16 | 86.44 | 94.23 | 93.46 | 95.31 |
| AUROC (%) | splits, median | 80.13 | 88.76 | 94.52 | 94.97 | 95.65 |
| AUROC (%) | splits, lowest | 73.93 | 84.15 | 92.27 | 91.84 | 93.34 |
| AUROC (%) | splits, highest | 85.40 | 91.21 | 95.94 | 97.11 | 98.92 |
| J (nats) | flat-msp | 1.109 | 2.085 | 3.435 | 3.447 | 4.392 |
| J (nats) | flat-energy | 1.512 | 2.692 | 4.680 | 4.053 | 4.995 |
| J (nats) | splits, median | 1.694 | 3.271 | 5.867 | 6.981 | 7.103 |
| J (nats) | splits, lowest | 1.039 | 2.128 | 4.073 | 4.650 | 4.500 |
| J (nats) | splits, highest | 2.370 | 3.842 | 6.886 | 9.044 | 11.792 |

Test + Cetran:

| measure | score | 0-0.25 | 0.25-0.5 | 0.5-1 | 1-2 | 2+ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| AUROC (%) | flat-msp | 69.45 | 81.30 | 88.60 | 90.32 | 89.33 |
| AUROC (%) | flat-energy | 77.88 | 88.32 | 93.83 | 93.55 | 95.39 |
| AUROC (%) | splits, median | 79.05 | 89.47 | 94.92 | 96.10 | 94.78 |
| AUROC (%) | splits, lowest | 72.05 | 84.41 | 90.10 | 92.42 | 91.10 |
| AUROC (%) | splits, highest | 81.00 | 91.04 | 95.57 | 97.11 | 97.57 |
| J (nats) | flat-msp | 0.616 | 1.652 | 2.884 | 3.189 | 2.910 |
| J (nats) | flat-energy | 1.262 | 2.710 | 4.324 | 4.299 | 5.408 |
| J (nats) | splits, median | 1.260 | 2.832 | 4.709 | 5.477 | 5.937 |
| J (nats) | splits, lowest | 0.728 | 1.939 | 3.342 | 3.955 | 3.656 |
| J (nats) | splits, highest | 1.571 | 3.345 | 5.070 | 6.267 | 8.340 |

The AUROC of every score in every band, on Test and Cetran, is in Appendix B. J per band for
every score is in `metrics.tsv` and `summary.md`.

### AP and FPR@95 by region (they do not vote)

| set | score | AUROC all / c / b | AP all / c / b | FPR@95 all / c / b |
| --- | --- | --- | --- | --- |
| Test | flat-msp | 86.26 / 88.69 / 73.85 | 13.75 / 16.23 / 10.21 | 51.37 / 47.86 / 78.93 |
| Test | flat-energy | 92.36 / 93.97 / 83.58 | 35.45 / 40.37 / 24.42 | 42.58 / 36.88 / 74.72 |
| Cetran | flat-msp | 90.42 / 93.07 / 79.85 | 28.27 / 31.38 / 23.59 | 32.36 / 23.69 / 66.94 |
| Cetran | flat-energy | 93.14 / 95.96 / 82.82 | 40.30 / 54.35 / 32.93 | 26.40 / 17.17 / 62.51 |
| Test + Cetran | flat-msp | 87.76 / 90.20 / 76.00 | 18.06 / 20.73 / 14.18 | 46.08 / 41.78 / 75.37 |
| Test + Cetran | flat-energy | 92.88 / 94.69 / 83.76 | 35.51 / 45.05 / 24.35 | 37.96 / 31.46 / 71.49 |

FPR@95 is lower at the center for all 35 scores on every set. Over the splits its median is
20.05% at the center against 73.54% at the boundary on Test, and 19.30% against 58.90% on
Cetran. AP is higher at the center for 27 of the 35 scores on Test, 33 on Cetran and 30 on
Test + Cetran. AP depends on the share of OOD points, which is higher at the boundary.

## Sample frames, PLY files and website

### Sample frames

They were picked from the labels only, before any score was looked at. In each sequence: the
frame with the most OOD points, and the median frame among those with at least 1,000 OOD
points. Then the two preview frames of 2026-10-23. The close-up window is centred on the
frame's largest OOD object (OOD points joined when closer than 0.6 m), with a half-size of
max(8 m, half the object's horizontal extent + 2 m).

| rank | set | sequence | frame | pick | OOD points | points | window half-size (m) |
| ---: | --- | --- | --- | --- | ---: | ---: | ---: |
| 1 | Test | (2024-04-29) One-North Route 2 Day | 00000571 | most | 43,520 | 448,858 | 8.0 |
| 2 | Test | (2024-04-29) One-North Route 2 Day | 00000180 | median | 4,205 | 373,585 | 8.0 |
| 3 | Test | (2024-04-29) One-North Route 2 Day | 00000570 | preview | 32,242 | 442,842 | 8.0 |
| 4 | Test | (2025-03-02) Ubin Route 1 | 00000650 | most | 70,723 | 439,810 | 12.0 |
| 5 | Test | (2025-03-02) Ubin Route 1 | 00000074 | median | 13,117 | 429,963 | 10.1 |
| 6 | Test | (2025-03-02) Ubin Route 3 | 00000275 | most | 49,203 | 478,505 | 8.0 |
| 7 | Test | (2025-03-02) Ubin Route 3 | 00000244 | median | 5,267 | 480,779 | 8.1 |
| 8 | Cetran | (2026-01-28) Cetran Run AM | 00001320 | most | 27,770 | 319,763 | 8.0 |
| 9 | Cetran | (2026-01-28) Cetran Run AM | 00000891 | median | 6,238 | 331,181 | 8.0 |
| 10 | Cetran | (2026-01-28) Cetran Run AM-clean | 00000652 | most | 30,859 | 282,274 | 8.0 |
| 11 | Cetran | (2026-01-28) Cetran Run AM-clean | 00000437 | median | 6,708 | 314,500 | 8.0 |
| 12 | Cetran | (2026-02-04) Cetran Run AM | 00001466 | most | 30,450 | 319,748 | 8.0 |
| 13 | Cetran | (2026-02-04) Cetran Run AM | 00001536 | median | 3,646 | 355,883 | 8.0 |
| 14 | Cetran | (2026-02-04) Cetran Run AM | 00001441 | preview | 20,329 | 299,089 | 8.0 |

### PLY files

`work_dirs/p3former_2xb1_3x_dso_ood_dump/center_boundary/ply/` holds one folder per sample
frame, `<rank>_<sequence>_<frame>/`, with 36 views each: `000_gt`, `001_region`,
`002_flat-msp`, then `003_<split>` to `035_<split>` in `splits.tsv` order. A prediction view
colours each point TN, TP, FP or FN at τ95 of the frame's own set. Each file is the source
PLY with only its colours replaced. `views.tsv` gives each view's classes, its τ95 and its
TP / FP / TN / FN counts per frame; `folders.csv` names the folders for the viewer. In all:
504 files, 5.17 GB.

The viewer, `view_class_frames.py`, is on `origin/mac-visualization` (commit 1185b73), not
on this branch, and runs on the Mac. Copy `ply/` into that checkout and run this from there
(`run.log` prints the same command with the full path on A):

```bash
python3 view_class_frames.py 1 --frames-dir ply --csv ply/folders.csv
```

N / P step through the views of a frame and keep the camera; ] / [ move to the next or
previous frame. Keep the viewer in its first colour mode, `semantic`.

### Website

https://claude.ai/artifact/MJnh72uxFnceydtoGv1Seb, private to its owner.

- It shows the checks, the verdict counts, the per-set tables with every figure, and the 14
  sample frames.
- It draws each frame on three canvases, as the 2026-10-23 preview did: a 3D close-up from
  the sensor toward the object, a top close-up and the whole frame (±45 m). Ground truth or
  center/boundary is on the left, and any of the 34 prediction views on the right.
- N / P step through the colourings and ] / [ through the frames. A click enlarges a canvas.
- The canvases colour ID green and OOD blue. The density figures colour ID blue and OOD red.

It was published from `site/` (commit 7f2a778) in three parts, since one publish carries at
most 64 MB: the page, `decode.js`, `manifest.json`, the 111 PNGs and frames 01–05 (58.7 MB);
frames 06–13 (59.0 MB); frame 14 (6.0 MB). The live version holds all 128 files. Before
publishing, the Python decoder and `decode.js` read all 14 frame files alike. Frame 01, read
back from the host, has the same sha256 as the local file.

Still open: the user's look at the published page, the spec's last check (every frame
draws, the pickers and keys work, both themes read). A headless-browser run of the local
site has passed: all 14 frames, the keys, focus and dark mode.

## Reading

- **On these sets, by the fixed rule, the hypothesis holds for every score.** All 33 splits
  support it, and so do flat MSP and flat Energy. No score is `unclear` on any set. This is
  a statement about Test and Cetran, these 33 splits and the 0.5 m rule. It says nothing yet
  about other data.
- **The gap is about 10 pp of AUROC.** At the center the splits reach a median AUROC of
  94.97% on Test and 95.69% on Cetran; at the boundary, 84.86% and 85.00%. Their ΔAUROC has
  a median of +10.27 pp on Test and +10.48 pp on Cetran. The lowest ΔAUROC interval bound of
  any score is +1.94 pp on Test (`s3.6.14.15`, whose ΔAUROC of +6.07 pp is also the
  smallest) and +4.97 pp on Cetran (`s7.12.18`). Every ΔJ interval lies above 0 too. Of the
  measures that do not vote, FPR@95 is lower at the center for every score, and AP is higher
  there for most scores (see "AP and FPR@95 by region").
- **The grouping does not create the gap.** The flat references show it as well: ΔAUROC
  +14.84 pp for flat MSP and +10.39 pp for flat Energy on Test, +13.22 and +13.14 pp on
  Cetran. The splits' median gap is smaller than flat MSP's on both sets. The splits also
  lift the AUROC in both regions: their median is above flat MSP's at the center and at the
  boundary, on both sets.
- **The 0.5 m cut does not mark a jump.** AUROC rises with the distance to the nearest point
  of another label. It rises fastest right at the edge and, over the splits, levels off past
  1 m.
  - Every score rises from 0–0.25 m to 0.25–0.5 m, and again to 0.5–1 m, on every set.
  - The largest step is the one inside the boundary, from 0–0.25 m to 0.25–0.5 m: for all 35
    scores on Test and 34 of the 35 on Cetran. Over the splits its median is +12.27 pp on
    Test and +8.29 pp on Cetran.
  - The step across the cut, to 0.5–1 m, is smaller (+4.10 and +6.00 pp), and the next one
    smaller again (+1.59 and +0.72 pp).

  So the cut falls inside a rise that starts at the label edge, and the boundary's deficit
  is largest in its inner band: there flat MSP reaches 66.38% on Test and the splits a
  median of 77.98%. J also rises across both boundary bands and the cut, for every score. On
  Cetran its largest step is the one across the cut (29 of the 35 scores), but the step
  before it is large too: over the splits, median +1.46 nats against +2.53.
- **Past 1 m the splits' AUROC stops improving.** From 1–2 m to ≥ 2 m the splits' median
  step is −1.23 pp on Test, where 21 of the 33 lose AUROC, and −0.07 pp on Cetran, where 17
  of the 33 do. J keeps rising there on Test: for 32 of the 35 scores it rises across all
  four steps.
- **Test and Cetran agree on the direction and on the median size.** The ranking of the
  splits differs: a split's ΔAUROC on Test says little about its ΔAUROC on Cetran. The
  Spearman correlation over the 33 splits is 0.05, and the per-split difference (Cetran
  minus Test) runs from −7.34 to +7.42 pp. Cetran's ΔAUROC intervals are also wider (see
  Caveats).
- **OOD points lie near another label more often than ID points.** 28.06% of Test's OOD
  points are boundary, against 17.21% of its ID points; on Cetran, 30.01% against 20.12%.
  Every score's center AUROC is above its whole-set AUROC, on every set.
- **The density figures** (`plots/<set>/<NN>_<score>`) show more overlap at the boundary, in
  different ways. For flat MSP the ID scores spread toward the OOD side while the OOD scores
  barely move, on both sets. For flat Energy and the splits looked at on Test (`s16`,
  `s0.1.3.5.10.16`), both distributions move toward each other.
- **Open.** The comparison is descriptive (see Caveats). Voxel sharing is a likely
  mechanism, as the spec says, and this run does not test it; a test would compare the
  boundary points whose voxel also holds another label with those whose voxel does not. The
  robust splits are still not confirmed online, on data they were not selected on.

## Caveats

From the spec's "Risks and caveats":

- **Descriptive, not causal.** Boundary points come from other classes and other ranges than
  center points. The comparison describes where the scores separate. It does not show that
  being near another label causes the overlap.
- **Voxel sharing.** The model scores a cylindrical grid of 480 × 360 × 32 voxels, each
  about 0.10 m radially, 0.0175·ρ m around and 0.5 m high, and every point takes its voxel's
  logits. A boundary point often shares its voxel, and so its score, with points of another
  label. That is a likely mechanism of the effect. It is part of how the model scores, and
  this run does not measure it.
- **Ground contact.** Anything standing on the ground gets a 0.5 m boundary strip, and an
  object under about 1 m tall is mostly boundary.
- **Far points.** Points beyond the 50 m grid are clamped onto the outer voxels and are
  sparse, so most come out center. They stay in every result.
- **Cetran has only 20 blocks** (8, 4 and 8 per sequence), against Test's 53. Its ΔAUROC
  intervals are wider: their median width is 8.07 pp against 6.70 pp on Test, and they are
  wider for 28 of the 35 scores. Its ΔJ intervals are not: the median width is 1.68 nats
  against 1.79 on Test, and they are wider for only 14 of the 35 scores. With so few blocks
  per sequence, the bootstrap sees few independent units, so these intervals are rough.
- **Selection.** The 33 splits were selected on these same sets, by an improvement above 0
  on Cetran, Test and Test + Cetran. This analysis describes them; a claim beyond these sets
  needs other data. The 0.5 m rule, the bins, the blocks and the verdict rule were all fixed
  in the spec before the run.
- **Bins.** J depends on the coarse bins, so it is compared only within one score and set.
- **Splits near saturation.** For some splits many OOD points have g within a few float32
  steps of 0. The sweep tied those points and this analysis orders them, so the whole-set
  numbers, mostly FPR@95, can differ from the sweep's. The sweep check exempts such rows
  (τ95 below 1e-5); there are 11.

## Deviations and decisions

Rulings from the run's ledger that change what a user sees or runs:

- **Tool folder.** The tools live in `tools/center_boundary/`, as the user asked on
  2026-10-25. The spec's `tools/<name>.py` is `tools/center_boundary/<name>.py`.
- **R2, τ95 order.** The τ95 arrays are in score order: flat MSP, flat Energy, then the 33
  splits. The prediction view of flat MSP uses index 0, and the view of split k uses index
  2 + k. The plan's "S" meant two different counts.
- **R10, empty subsets.** A subset with no ID or no OOD point gets NaN metrics and J instead
  of an error, and a NaN interval makes the set verdict `unclear`. No subset of the full run
  is empty.
- **R13, worker pool.** The pass uses a forked `concurrent.futures.ProcessPoolExecutor`
  instead of `multiprocessing.Pool`. A killed worker now raises `BrokenProcessPool` instead
  of hanging the detached run, and a frame's error names its sample id and npz.
- **R14, sidecar key.** The sidecars list their 34 prediction views under
  `prediction_views`. The plan's name, `view_names`, is the function that lists the 36 PLY
  views.
- **R15, stale sidecars.** A run removes the old `samples/*.npz` before it writes new
  sidecars, and writes `meta.json` last, so a re-run never mixes two runs' sidecars.
- **R17, the `data/` guard.** The tools refuse an output folder anywhere under the repo's
  `data/`, the data root, its annotation tree or the link targets of `data/`'s entries, by
  abspath and realpath, component by component. The plan guarded only `data/dso` and the
  annotation tree.
- **R19, `views.tsv`.** Its `score` column holds the score's name (`flat-msp`, `s16`, ...),
  as the other tables do, instead of the score's kind (`u` or `g`).
- **R20, stopping a run.** Forked workers outlive a parent that is killed abruptly. So
  `run.sh` logs its process group: stop a run with `kill -TERM -- -<group>`, then check with
  `pgrep -af center_boundary.py`.
- **R21, frame files.** The artifact host refused the `.bin` frames
  (`application/octet-stream`) on the first publish. The site's frames are now
  `frames/<rank:02d>.txt`, the base64 text of the unchanged CBF1 bytes, and `decode.js`
  gained `bytesFromBase64`. This costs a third more bytes: the site is 124 MB, published in
  three parts. Spec Part D and the plan still say `.bin`.
- **Plan call 7, window points.** The site keeps the points of the close-up window even
  beyond ±45 m, so a window at the edge is not drawn half empty. Spec Part D says that only
  the points within ±45 m are kept. The whole-frame canvas is still clipped to ±45 m.
- **Colours.** The density figures draw ID blue and OOD red, in the style of
  `plot_ood_score_distributions.py`. The canvases and the PLY files draw ID green and OOD
  blue (#1A5FD0), as the preview did. The page's caption says so.
- **Smoke run.** It gave 3 sidecars, where the plan guessed 4: the first 10 Cetran frames
  hold at most 969 OOD points each, so Cetran had no median pick.

## Appendix A: the sweep comparison of `checks.md`

The whole-set AUROC, AP and FPR@95 of each score, in percent (ours), against the same row of
the set's sweep logs (sweep). The g and u bins below 1e-07 are merged into one first. A row
passes within 0.1 AUROC, 0.1 AP and 0.5 FPR@95; a row with τ95 below 1e-05 is exempt. Energy
is never exempt.

| set | score | sweep key | AUROC | sweep | diff | AP | sweep | diff | FPR@95 | sweep | diff | tau95 | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test | flat-msp | msp | 86.264 | 86.26 | +0.004 | 13.753 | 13.75 | +0.003 | 51.371 | 51.15 | +0.221 | 0.002512 | PASS |
| test | flat-energy | energy | 92.364 | 92.36 | +0.004 | 35.446 | 35.47 | -0.024 | 42.576 | 42.56 | +0.016 | -4.105 | PASS |
| test | s0.1.3.5.10.16 | s0.1.3.5.10.16_group_msp | 92.546 | 92.55 | -0.004 | 28.076 | 28.12 | -0.044 | 39.110 | 38.94 | +0.170 | 6.166e-05 | PASS |
| test | s2.3.4.5.6.16 | s2.3.4.5.6.16_group_msp | 93.028 | 93.03 | -0.002 | 30.304 | 30.34 | -0.036 | 37.016 | 36.91 | +0.106 | 3.162e-05 | PASS |
| test | s0.2.5.16.17.18.19 | s0.2.5.16.17.18.19_group_msp | 92.158 | 92.16 | -0.002 | 24.809 | 24.85 | -0.041 | 41.861 | 41.38 | +0.481 | 0.0001514 | PASS |
| test | s2.3.10.12.17.18.19 | s2.3.10.12.17.18.19_group_msp | 92.895 | 92.90 | -0.005 | 20.758 | 20.77 | -0.012 | 31.989 | 31.97 | +0.019 | 0.0005495 | PASS |
| test | s10.12.17.18.19 | s10.12.17.18.19_group_msp | 92.944 | 92.94 | +0.004 | 21.221 | 21.23 | -0.009 | 32.170 | 31.82 | +0.350 | 0.0005012 | PASS |
| test | s0.1.2.3.4.6.7.10.16.17.18 | s0.1.2.3.4.6.7.10.16.17.18_group_msp | 91.312 | 91.31 | +0.002 | 27.746 | 27.78 | -0.034 | 47.960 | 47.52 | +0.440 | 0.0001479 | PASS |
| test | s3.16.18 | s3.16.18_group_msp | 91.009 | 91.01 | -0.001 | 29.419 | 29.46 | -0.041 | 49.253 | 49.18 | +0.073 | 6.457e-05 | PASS |
| test | s7.13.16.17.23 | s7.13.16.17.23_group_msp | 91.493 | 91.49 | +0.003 | 21.427 | 21.46 | -0.033 | 42.079 | 42.07 | +0.009 | 8.511e-05 | PASS |
| test | s10.12.17.19 | s10.12.17.19_group_msp | 93.076 | 93.08 | -0.004 | 21.489 | 21.50 | -0.011 | 29.713 | 29.60 | +0.113 | 0.0003467 | PASS |
| test | s2.16 | s2.16_group_msp | 94.102 | 94.10 | +0.002 | 36.072 | 36.12 | -0.048 | 29.459 | 29.45 | +0.009 | 6.166e-06 | EXEMPT |
| test | s0.4.10.12.13.19 | s0.4.10.12.13.19_group_msp | 93.265 | 93.27 | -0.005 | 23.368 | 23.38 | -0.012 | 31.136 | 31.14 | -0.004 | 0.0003548 | PASS |
| test | s12.17 | s12.17_group_msp | 92.161 | 92.16 | +0.001 | 21.494 | 21.51 | -0.016 | 36.547 | 36.38 | +0.167 | 0.0001622 | PASS |
| test | s2.4.10.12.13.19 | s2.4.10.12.13.19_group_msp | 93.301 | 93.30 | +0.001 | 23.472 | 23.49 | -0.018 | 30.894 | 30.77 | +0.124 | 0.000302 | PASS |
| test | s4.16 | s4.16_group_msp | 93.626 | 93.63 | -0.004 | 34.293 | 34.34 | -0.047 | 32.355 | 32.38 | -0.025 | 5.888e-06 | EXEMPT |
| test | s16 | s16_group_msp | 94.216 | 94.21 | +0.006 | 39.696 | 39.75 | -0.054 | 29.249 | 29.06 | +0.189 | 3.548e-06 | EXEMPT |
| test | s12.23 | s12.23_group_msp | 92.257 | 92.26 | -0.003 | 21.735 | 21.75 | -0.015 | 36.671 | 36.54 | +0.131 | 0.0002239 | PASS |
| test | s17 | s17_group_msp | 90.403 | 90.37 | +0.033 | 14.377 | 14.38 | -0.003 | 41.512 | 42.04 | -0.528 | 3.981e-07 | EXEMPT |
| test | s4.5.6.16 | s4.5.6.16_group_msp | 93.226 | 93.23 | -0.004 | 31.930 | 31.97 | -0.040 | 36.369 | 36.04 | +0.329 | 1.905e-05 | PASS |
| test | s4.12 | s4.12_group_msp | 92.019 | 92.02 | -0.001 | 21.389 | 21.40 | -0.011 | 37.764 | 37.42 | +0.344 | 0.0001549 | PASS |
| test | s7.12.23 | s7.12.23_group_msp | 92.353 | 92.35 | +0.003 | 21.752 | 21.76 | -0.008 | 37.631 | 37.22 | +0.411 | 0.0002754 | PASS |
| test | s3.13 | s3.13_group_msp | 89.600 | 89.60 | +0.000 | 10.520 | 10.53 | -0.010 | 37.471 | 37.35 | +0.121 | 1.585e-05 | PASS |
| test | s6.12.13 | s6.12.13_group_msp | 92.504 | 92.50 | +0.004 | 24.036 | 24.05 | -0.014 | 38.001 | 37.62 | +0.381 | 0.0001445 | PASS |
| test | s7.12.18 | s7.12.18_group_msp | 92.209 | 92.21 | -0.001 | 21.500 | 21.51 | -0.010 | 39.692 | 39.59 | +0.102 | 0.0003311 | PASS |
| test | s12.16 | s12.16_group_msp | 91.836 | 91.84 | -0.004 | 19.271 | 19.28 | -0.009 | 37.503 | 37.16 | +0.343 | 0.0001549 | PASS |
| test | s2.12 | s2.12_group_msp | 92.160 | 92.16 | +0.000 | 21.428 | 21.44 | -0.012 | 36.721 | 36.48 | +0.241 | 0.0001622 | PASS |
| test | s1.2.3.6.9.10.11.14.15.16.20 | s1.2.3.6.9.10.11.14.15.16.20_group_msp | 89.863 | 89.86 | +0.003 | 10.825 | 10.83 | -0.005 | 39.306 | 39.27 | +0.036 | 0.000537 | PASS |
| test | s12 | s12_group_msp | 92.113 | 92.11 | +0.003 | 21.689 | 21.70 | -0.011 | 37.437 | 37.28 | +0.157 | 0.0001514 | PASS |
| test | s5.12 | s5.12_group_msp | 92.343 | 92.34 | +0.003 | 21.571 | 21.58 | -0.009 | 35.620 | 35.30 | +0.320 | 0.000195 | PASS |
| test | s0.4.10.13.16.18.23 | s0.4.10.13.16.18.23_group_msp | 90.200 | 90.20 | -0.000 | 19.044 | 19.07 | -0.026 | 45.786 | 45.62 | +0.166 | 0.0001585 | PASS |
| test | s3.4.8.17 | s3.4.8.17_group_msp | 89.966 | 89.97 | -0.004 | 17.740 | 17.77 | -0.030 | 51.495 | 51.11 | +0.385 | 5.888e-06 | EXEMPT |
| test | s3.6.14.15 | s3.6.14.15_group_msp | 91.171 | 91.17 | +0.001 | 16.160 | 16.18 | -0.020 | 43.855 | 43.79 | +0.065 | 0.0001 | PASS |
| test | s0.1.2.3.5.9.10.11.13.14.15.20 | s0.1.2.3.5.9.10.11.13.14.15.20_group_msp | 88.139 | 88.14 | -0.001 | 8.515 | 8.52 | -0.005 | 40.219 | 40.04 | +0.179 | 0.0006761 | PASS |
| test | s6.8.13.14.15.20.21.22 | s6.8.13.14.15.20.21.22_group_msp | 89.818 | 89.82 | -0.002 | 10.993 | 11.00 | -0.007 | 37.148 | 37.12 | +0.028 | 0.00123 | PASS |
| cetran | flat-msp | msp | 90.421 | 90.42 | +0.001 | 28.268 | 28.27 | -0.002 | 32.364 | 32.32 | +0.044 | 0.015 | PASS |
| cetran | flat-energy | energy | 93.139 | 93.14 | -0.001 | 40.298 | 40.33 | -0.032 | 26.403 | 26.35 | +0.053 | -3.47 | PASS |
| cetran | s0.1.3.5.10.16 | s0.1.3.5.10.16_group_msp | 95.474 | 95.47 | +0.004 | 45.976 | 46.02 | -0.044 | 22.314 | 22.16 | +0.154 | 0.0002818 | PASS |
| cetran | s2.3.4.5.6.16 | s2.3.4.5.6.16_group_msp | 95.287 | 95.29 | -0.003 | 45.259 | 45.30 | -0.041 | 22.780 | 22.59 | +0.190 | 0.0001288 | PASS |
| cetran | s0.2.5.16.17.18.19 | s0.2.5.16.17.18.19_group_msp | 96.147 | 96.15 | -0.003 | 43.066 | 43.10 | -0.034 | 17.669 | 17.64 | +0.029 | 0.000871 | PASS |
| cetran | s2.3.10.12.17.18.19 | s2.3.10.12.17.18.19_group_msp | 94.661 | 94.66 | +0.001 | 42.108 | 42.12 | -0.012 | 24.041 | 23.97 | +0.071 | 0.001905 | PASS |
| cetran | s10.12.17.18.19 | s10.12.17.18.19_group_msp | 94.076 | 94.08 | -0.004 | 41.604 | 41.62 | -0.016 | 26.399 | 26.24 | +0.159 | 0.001413 | PASS |
| cetran | s0.1.2.3.4.6.7.10.16.17.18 | s0.1.2.3.4.6.7.10.16.17.18_group_msp | 96.117 | 96.12 | -0.003 | 47.539 | 47.57 | -0.031 | 18.755 | 18.60 | +0.155 | 0.0007762 | PASS |
| cetran | s3.16.18 | s3.16.18_group_msp | 94.974 | 94.97 | +0.004 | 44.819 | 44.86 | -0.041 | 25.140 | 25.07 | +0.070 | 0.0001905 | PASS |
| cetran | s7.13.16.17.23 | s7.13.16.17.23_group_msp | 94.870 | 94.87 | +0.000 | 39.887 | 39.93 | -0.043 | 24.467 | 24.46 | +0.007 | 0.0002239 | PASS |
| cetran | s10.12.17.19 | s10.12.17.19_group_msp | 93.549 | 93.55 | -0.001 | 42.068 | 42.08 | -0.012 | 28.689 | 28.50 | +0.189 | 0.0008318 | PASS |
| cetran | s2.16 | s2.16_group_msp | 93.525 | 93.52 | +0.005 | 44.452 | 44.52 | -0.068 | 30.398 | 30.33 | +0.068 | 1.585e-05 | PASS |
| cetran | s0.4.10.12.13.19 | s0.4.10.12.13.19_group_msp | 93.540 | 93.54 | -0.000 | 40.152 | 40.17 | -0.018 | 27.800 | 27.77 | +0.030 | 0.001 | PASS |
| cetran | s12.17 | s12.17_group_msp | 93.418 | 93.42 | -0.002 | 42.004 | 42.02 | -0.016 | 30.371 | 30.30 | +0.071 | 0.0004365 | PASS |
| cetran | s2.4.10.12.13.19 | s2.4.10.12.13.19_group_msp | 93.334 | 93.33 | +0.004 | 40.128 | 40.14 | -0.012 | 29.062 | 28.87 | +0.192 | 0.0007762 | PASS |
| cetran | s4.16 | s4.16_group_msp | 93.030 | 93.03 | -0.000 | 44.896 | 44.96 | -0.064 | 32.384 | 32.39 | -0.006 | 1.698e-05 | PASS |
| cetran | s16 | s16_group_msp | 92.726 | 92.72 | +0.006 | 43.411 | 43.48 | -0.069 | 33.049 | 32.98 | +0.069 | 7.943e-06 | EXEMPT |
| cetran | s12.23 | s12.23_group_msp | 92.794 | 92.79 | +0.004 | 37.705 | 37.72 | -0.015 | 29.106 | 29.10 | +0.006 | 0.000537 | PASS |
| cetran | s17 | s17_group_msp | 94.417 | 94.41 | +0.007 | 45.931 | 46.02 | -0.089 | 21.725 | 21.67 | +0.055 | 8.71e-06 | EXEMPT |
| cetran | s4.5.6.16 | s4.5.6.16_group_msp | 93.708 | 93.71 | -0.002 | 37.855 | 37.91 | -0.055 | 29.250 | 29.24 | +0.010 | 3.89e-05 | PASS |
| cetran | s4.12 | s4.12_group_msp | 92.811 | 92.81 | +0.001 | 38.521 | 38.54 | -0.019 | 30.763 | 30.59 | +0.173 | 0.0003981 | PASS |
| cetran | s7.12.23 | s7.12.23_group_msp | 93.153 | 93.15 | +0.003 | 35.957 | 35.97 | -0.013 | 28.124 | 28.05 | +0.074 | 0.0007079 | PASS |
| cetran | s3.13 | s3.13_group_msp | 94.934 | 94.93 | +0.004 | 41.561 | 41.62 | -0.059 | 22.370 | 22.27 | +0.100 | 6.457e-05 | PASS |
| cetran | s6.12.13 | s6.12.13_group_msp | 92.713 | 92.71 | +0.003 | 38.655 | 38.67 | -0.015 | 31.276 | 31.23 | +0.046 | 0.0003802 | PASS |
| cetran | s7.12.18 | s7.12.18_group_msp | 93.107 | 93.11 | -0.003 | 36.736 | 36.75 | -0.014 | 29.885 | 29.79 | +0.095 | 0.0007244 | PASS |
| cetran | s12.16 | s12.16_group_msp | 92.572 | 92.57 | +0.002 | 38.819 | 38.83 | -0.011 | 31.923 | 31.80 | +0.123 | 0.0003548 | PASS |
| cetran | s2.12 | s2.12_group_msp | 92.645 | 92.64 | +0.005 | 37.986 | 38.00 | -0.014 | 31.229 | 31.16 | +0.069 | 0.0003715 | PASS |
| cetran | s1.2.3.6.9.10.11.14.15.16.20 | s1.2.3.6.9.10.11.14.15.16.20_group_msp | 93.958 | 93.96 | -0.002 | 28.792 | 28.80 | -0.008 | 24.285 | 24.12 | +0.165 | 0.00263 | PASS |
| cetran | s12 | s12_group_msp | 92.349 | 92.35 | -0.001 | 37.434 | 37.45 | -0.016 | 32.123 | 32.06 | +0.063 | 0.0003236 | PASS |
| cetran | s5.12 | s5.12_group_msp | 92.537 | 92.54 | -0.003 | 36.118 | 36.13 | -0.012 | 31.093 | 31.08 | +0.013 | 0.0004074 | PASS |
| cetran | s0.4.10.13.16.18.23 | s0.4.10.13.16.18.23_group_msp | 93.167 | 93.17 | -0.003 | 34.380 | 34.42 | -0.040 | 30.519 | 30.52 | -0.001 | 0.0002692 | PASS |
| cetran | s3.4.8.17 | s3.4.8.17_group_msp | 96.409 | 96.41 | -0.001 | 52.019 | 52.08 | -0.061 | 18.855 | 18.83 | +0.025 | 0.000138 | PASS |
| cetran | s3.6.14.15 | s3.6.14.15_group_msp | 93.180 | 93.18 | +0.000 | 23.689 | 23.69 | -0.001 | 22.202 | 22.17 | +0.032 | 0.00138 | PASS |
| cetran | s0.1.2.3.5.9.10.11.13.14.15.20 | s0.1.2.3.5.9.10.11.13.14.15.20_group_msp | 93.544 | 93.54 | +0.004 | 27.363 | 27.37 | -0.007 | 26.407 | 26.31 | +0.097 | 0.002344 | PASS |
| cetran | s6.8.13.14.15.20.21.22 | s6.8.13.14.15.20.21.22_group_msp | 92.659 | 92.66 | -0.001 | 25.506 | 25.51 | -0.004 | 26.665 | 26.52 | +0.145 | 0.004898 | PASS |
| test_cetran | flat-msp | msp | 87.760 | 87.76 | -0.000 | 18.057 | 18.06 | -0.003 | 46.079 | 45.76 | +0.319 | 0.003715 | PASS |
| test_cetran | flat-energy | energy | 92.878 | 92.88 | -0.002 | 35.514 | 35.54 | -0.026 | 37.962 | 37.95 | +0.012 | -3.97 | PASS |
| test_cetran | s0.1.3.5.10.16 | s0.1.3.5.10.16_group_msp | 93.524 | 93.52 | +0.004 | 33.152 | 33.19 | -0.038 | 33.840 | 33.63 | +0.210 | 8.511e-05 | PASS |
| test_cetran | s2.3.4.5.6.16 | s2.3.4.5.6.16_group_msp | 93.840 | 93.84 | +0.000 | 34.605 | 34.65 | -0.045 | 32.242 | 31.91 | +0.332 | 4.266e-05 | PASS |
| test_cetran | s0.2.5.16.17.18.19 | s0.2.5.16.17.18.19_group_msp | 93.546 | 93.55 | -0.004 | 30.040 | 30.08 | -0.040 | 33.188 | 32.95 | +0.238 | 0.0002188 | PASS |
| test_cetran | s2.3.10.12.17.18.19 | s2.3.10.12.17.18.19_group_msp | 93.553 | 93.55 | +0.003 | 25.673 | 25.68 | -0.007 | 28.347 | 28.16 | +0.187 | 0.0007413 | PASS |
| test_cetran | s10.12.17.18.19 | s10.12.17.18.19_group_msp | 93.419 | 93.42 | -0.001 | 25.918 | 25.93 | -0.012 | 28.893 | 28.84 | +0.053 | 0.0006607 | PASS |
| test_cetran | s0.1.2.3.4.6.7.10.16.17.18 | s0.1.2.3.4.6.7.10.16.17.18_group_msp | 92.954 | 92.95 | +0.004 | 33.545 | 33.58 | -0.035 | 39.658 | 39.43 | +0.228 | 0.000195 | PASS |
| test_cetran | s3.16.18 | s3.16.18_group_msp | 92.414 | 92.41 | +0.004 | 33.968 | 34.01 | -0.042 | 42.589 | 42.51 | +0.079 | 7.943e-05 | PASS |
| test_cetran | s7.13.16.17.23 | s7.13.16.17.23_group_msp | 92.631 | 92.63 | +0.001 | 26.327 | 26.36 | -0.033 | 36.143 | 35.70 | +0.443 | 0.0001023 | PASS |
| test_cetran | s10.12.17.19 | s10.12.17.19_group_msp | 93.339 | 93.34 | -0.001 | 26.092 | 26.10 | -0.008 | 28.324 | 28.23 | +0.094 | 0.0004365 | PASS |
| test_cetran | s2.16 | s2.16_group_msp | 94.157 | 94.16 | -0.003 | 37.927 | 37.98 | -0.053 | 28.064 | 27.90 | +0.164 | 8.128e-06 | EXEMPT |
| test_cetran | s0.4.10.12.13.19 | s0.4.10.12.13.19_group_msp | 93.532 | 93.53 | +0.002 | 27.231 | 27.24 | -0.009 | 29.126 | 28.84 | +0.286 | 0.0004467 | PASS |
| test_cetran | s12.17 | s12.17_group_msp | 92.698 | 92.70 | -0.002 | 26.126 | 26.14 | -0.014 | 32.646 | 32.54 | +0.106 | 0.0002188 | PASS |
| test_cetran | s2.4.10.12.13.19 | s2.4.10.12.13.19_group_msp | 93.507 | 93.51 | -0.003 | 27.253 | 27.27 | -0.017 | 28.880 | 28.78 | +0.100 | 0.000389 | PASS |
| test_cetran | s4.16 | s4.16_group_msp | 93.659 | 93.66 | -0.001 | 36.616 | 36.67 | -0.054 | 30.180 | 30.16 | +0.020 | 8.128e-06 | EXEMPT |
| test_cetran | s16 | s16_group_msp | 94.047 | 94.04 | +0.007 | 40.391 | 40.45 | -0.059 | 28.630 | 28.52 | +0.110 | 4.571e-06 | EXEMPT |
| test_cetran | s12.23 | s12.23_group_msp | 92.657 | 92.66 | -0.003 | 25.235 | 25.25 | -0.015 | 32.124 | 31.87 | +0.254 | 0.0002951 | PASS |
| test_cetran | s17 | s17_group_msp | 91.652 | 91.63 | +0.022 | 22.819 | 22.85 | -0.031 | 33.974 | 34.45 | -0.476 | 7.079e-07 | EXEMPT |
| test_cetran | s4.5.6.16 | s4.5.6.16_group_msp | 93.545 | 93.55 | -0.005 | 33.552 | 33.60 | -0.048 | 33.126 | 33.07 | +0.056 | 2.344e-05 | PASS |
| test_cetran | s4.12 | s4.12_group_msp | 92.458 | 92.46 | -0.002 | 25.117 | 25.13 | -0.013 | 33.260 | 33.18 | +0.080 | 0.0002138 | PASS |
| test_cetran | s7.12.23 | s7.12.23_group_msp | 92.829 | 92.83 | -0.001 | 25.178 | 25.19 | -0.012 | 32.291 | 31.96 | +0.331 | 0.0003631 | PASS |
| test_cetran | s3.13 | s3.13_group_msp | 91.266 | 91.27 | -0.004 | 16.301 | 16.32 | -0.019 | 32.342 | 32.24 | +0.102 | 2.188e-05 | PASS |
| test_cetran | s6.12.13 | s6.12.13_group_msp | 92.839 | 92.84 | -0.001 | 27.421 | 27.43 | -0.009 | 33.247 | 33.10 | +0.147 | 0.0001995 | PASS |
| test_cetran | s7.12.18 | s7.12.18_group_msp | 92.671 | 92.67 | +0.001 | 25.171 | 25.18 | -0.009 | 35.140 | 34.97 | +0.170 | 0.0004074 | PASS |
| test_cetran | s12.16 | s12.16_group_msp | 92.251 | 92.25 | +0.001 | 23.611 | 23.62 | -0.009 | 33.750 | 33.59 | +0.160 | 0.0002042 | PASS |
| test_cetran | s2.12 | s2.12_group_msp | 92.520 | 92.52 | -0.000 | 25.021 | 25.03 | -0.009 | 32.732 | 32.73 | +0.002 | 0.0002188 | PASS |
| test_cetran | s1.2.3.6.9.10.11.14.15.16.20 | s1.2.3.6.9.10.11.14.15.16.20_group_msp | 91.157 | 91.16 | -0.003 | 14.298 | 14.30 | -0.002 | 33.831 | 33.68 | +0.151 | 0.0008318 | PASS |
| test_cetran | s12 | s12_group_msp | 92.400 | 92.40 | +0.000 | 25.132 | 25.14 | -0.008 | 33.951 | 33.69 | +0.261 | 0.000195 | PASS |
| test_cetran | s5.12 | s5.12_group_msp | 92.617 | 92.62 | -0.003 | 24.877 | 24.89 | -0.013 | 32.241 | 32.21 | +0.031 | 0.0002512 | PASS |
| test_cetran | s0.4.10.13.16.18.23 | s0.4.10.13.16.18.23_group_msp | 91.200 | 91.20 | +0.000 | 22.509 | 22.54 | -0.031 | 41.628 | 41.51 | +0.118 | 0.0001778 | PASS |
| test_cetran | s3.4.8.17 | s3.4.8.17_group_msp | 91.920 | 91.92 | -0.000 | 26.744 | 26.79 | -0.046 | 40.441 | 40.16 | +0.281 | 1.072e-05 | PASS |
| test_cetran | s3.6.14.15 | s3.6.14.15_group_msp | 92.112 | 92.11 | +0.002 | 18.388 | 18.40 | -0.012 | 35.056 | 34.87 | +0.186 | 0.000166 | PASS |
| test_cetran | s0.1.2.3.5.9.10.11.13.14.15.20 | s0.1.2.3.5.9.10.11.13.14.15.20_group_msp | 89.839 | 89.84 | -0.001 | 12.008 | 12.01 | -0.002 | 36.209 | 36.05 | +0.159 | 0.0008913 | PASS |
| test_cetran | s6.8.13.14.15.20.21.22 | s6.8.13.14.15.20.21.22_group_msp | 90.841 | 90.84 | +0.001 | 14.485 | 14.49 | -0.005 | 33.781 | 33.61 | +0.171 | 0.001622 | PASS |

## Appendix B: AUROC per distance band, every score

AUROC in %, per band of the distance to the nearest point of another label, in metres.

Test:

| score | 0-0.25 | 0.25-0.5 | 0.5-1 | 1-2 | 2+ |
| --- | ---: | ---: | ---: | ---: | ---: |
| flat-msp | 66.38 | 79.92 | 87.20 | 88.77 | 88.90 |
| flat-energy | 77.34 | 88.48 | 92.90 | 92.58 | 95.32 |
| s0.1.3.5.10.16 | 75.67 | 86.35 | 92.46 | 94.58 | 96.22 |
| s2.3.4.5.6.16 | 74.95 | 87.46 | 93.51 | 95.74 | 97.04 |
| s0.2.5.16.17.18.19 | 73.35 | 86.47 | 92.60 | 93.45 | 95.13 |
| s2.3.10.12.17.18.19 | 78.49 | 90.56 | 94.66 | 96.07 | 94.53 |
| s10.12.17.18.19 | 78.52 | 90.89 | 94.72 | 96.17 | 94.61 |
| s0.1.2.3.4.6.7.10.16.17.18 | 69.82 | 84.27 | 91.85 | 93.71 | 95.03 |
| s3.16.18 | 67.95 | 84.16 | 91.63 | 94.05 | 95.56 |
| s7.13.16.17.23 | 72.21 | 86.80 | 92.98 | 95.82 | 95.97 |
| s10.12.17.19 | 80.72 | 91.48 | 94.85 | 96.34 | 94.81 |
| s2.16 | 78.85 | 90.57 | 95.01 | 96.93 | 97.74 |
| s0.4.10.12.13.19 | 81.08 | 91.47 | 94.91 | 96.01 | 94.82 |
| s12.17 | 78.51 | 90.94 | 94.69 | 96.29 | 94.80 |
| s2.4.10.12.13.19 | 81.02 | 91.64 | 94.96 | 96.15 | 94.92 |
| s4.16 | 78.27 | 90.90 | 94.93 | 96.70 | 97.61 |
| s16 | 80.18 | 91.86 | 95.49 | 97.13 | 97.74 |
| s12.23 | 77.76 | 90.79 | 94.78 | 96.37 | 94.75 |
| s17 | 76.02 | 86.97 | 92.35 | 93.49 | 91.76 |
| s4.5.6.16 | 75.66 | 87.93 | 93.59 | 96.07 | 97.33 |
| s4.12 | 78.33 | 90.83 | 94.56 | 96.15 | 94.76 |
| s7.12.23 | 77.98 | 90.76 | 94.82 | 96.32 | 94.63 |
| s3.13 | 73.04 | 85.62 | 92.01 | 95.05 | 90.87 |
| s6.12.13 | 78.98 | 91.21 | 94.95 | 96.26 | 95.02 |
| s7.12.18 | 77.31 | 90.24 | 94.43 | 95.98 | 94.46 |
| s12.16 | 78.68 | 91.03 | 94.68 | 96.16 | 93.42 |
| s2.12 | 78.63 | 90.78 | 94.63 | 96.26 | 94.81 |
| s1.2.3.6.9.10.11.14.15.16.20 | 74.72 | 83.23 | 89.19 | 91.10 | 93.61 |
| s12 | 78.56 | 90.99 | 94.66 | 96.25 | 94.80 |
| s5.12 | 79.02 | 90.73 | 94.66 | 96.30 | 94.80 |
| s0.4.10.13.16.18.23 | 67.58 | 82.60 | 90.43 | 94.25 | 95.18 |
| s3.4.8.17 | 75.23 | 86.50 | 92.24 | 92.05 | 91.03 |
| s3.6.14.15 | 81.17 | 90.17 | 93.59 | 92.37 | 91.63 |
| s0.1.2.3.5.9.10.11.13.14.15.20 | 74.50 | 82.90 | 88.70 | 90.87 | 90.64 |
| s6.8.13.14.15.20.21.22 | 75.77 | 84.98 | 90.88 | 93.12 | 90.74 |

Cetran:

| score | 0-0.25 | 0.25-0.5 | 0.5-1 | 1-2 | 2+ |
| --- | ---: | ---: | ---: | ---: | ---: |
| flat-msp | 75.88 | 83.19 | 89.04 | 89.65 | 93.06 |
| flat-energy | 78.16 | 86.44 | 94.23 | 93.46 | 95.31 |
| s0.1.3.5.10.16 | 82.02 | 89.77 | 95.45 | 96.32 | 97.72 |
| s2.3.4.5.6.16 | 80.57 | 88.93 | 95.21 | 96.39 | 98.23 |
| s0.2.5.16.17.18.19 | 84.29 | 90.98 | 95.62 | 97.11 | 98.07 |
| s2.3.10.12.17.18.19 | 83.86 | 91.21 | 95.28 | 95.97 | 95.65 |
| s10.12.17.18.19 | 82.20 | 90.01 | 94.94 | 95.83 | 94.84 |
| s0.1.2.3.4.6.7.10.16.17.18 | 85.40 | 91.15 | 95.59 | 97.09 | 98.07 |
| s3.16.18 | 81.58 | 88.76 | 94.65 | 96.26 | 97.75 |
| s7.13.16.17.23 | 81.40 | 89.52 | 94.99 | 96.71 | 96.75 |
| s10.12.17.19 | 78.93 | 88.66 | 95.12 | 95.84 | 94.86 |
| s2.16 | 76.05 | 85.85 | 94.49 | 95.67 | 96.50 |
| s0.4.10.12.13.19 | 79.81 | 88.87 | 94.87 | 94.94 | 95.02 |
| s12.17 | 79.77 | 89.07 | 95.17 | 95.64 | 94.93 |
| s2.4.10.12.13.19 | 79.25 | 88.53 | 94.77 | 94.97 | 94.74 |
| s4.16 | 74.60 | 84.63 | 94.13 | 95.33 | 97.23 |
| s16 | 73.93 | 84.15 | 94.23 | 95.38 | 96.36 |
| s12.23 | 80.61 | 88.86 | 94.42 | 94.45 | 93.56 |
| s17 | 75.31 | 85.71 | 93.49 | 94.92 | 98.19 |
| s4.5.6.16 | 77.25 | 85.77 | 93.92 | 95.15 | 97.15 |
| s4.12 | 79.40 | 88.46 | 94.77 | 94.68 | 94.36 |
| s7.12.23 | 81.49 | 89.46 | 94.33 | 94.44 | 94.06 |
| s3.13 | 82.45 | 90.74 | 95.75 | 96.65 | 96.58 |
| s6.12.13 | 79.52 | 88.25 | 94.39 | 94.43 | 93.92 |
| s7.12.18 | 82.42 | 89.34 | 94.05 | 94.32 | 93.93 |
| s12.16 | 78.71 | 87.89 | 94.58 | 94.60 | 93.89 |
| s2.12 | 79.82 | 88.52 | 94.52 | 94.51 | 93.53 |
| s1.2.3.6.9.10.11.14.15.16.20 | 82.16 | 89.38 | 93.19 | 92.96 | 96.68 |
| s12 | 78.95 | 87.93 | 94.39 | 94.35 | 93.45 |
| s5.12 | 79.72 | 88.09 | 94.21 | 94.31 | 93.59 |
| s0.4.10.13.16.18.23 | 81.08 | 87.18 | 93.50 | 94.67 | 94.25 |
| s3.4.8.17 | 83.50 | 91.02 | 95.94 | 96.92 | 98.92 |
| s3.6.14.15 | 77.75 | 85.57 | 92.27 | 91.84 | 97.47 |
| s0.1.2.3.5.9.10.11.13.14.15.20 | 81.79 | 88.92 | 92.86 | 92.61 | 96.18 |
| s6.8.13.14.15.20.21.22 | 80.13 | 86.75 | 92.30 | 94.06 | 93.34 |
