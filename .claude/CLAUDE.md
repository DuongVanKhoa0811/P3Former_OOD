# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

Fork of [P3Former](https://github.com/InternRobotics/P3Former) (DETR-style transformer for LiDAR point cloud panoptic segmentation, on the OpenMMLab mmdetection3d stack), used as the baseline for out-of-distribution (OOD) panoptic segmentation research (`origin` = DuongVanKhoa0811/P3Former_OOD, `upstream` = InternRobotics/P3Former). On top of upstream it adds:

- **DSO dataset** support: a 24-class LiDAR dataset with a native PLY loader, an info-pkl converter, and extra Cetran test sets.
- **Post-hoc point-level OOD scoring** from the auxiliary semantic branch: MSP, MaxLogit, ODIN, Energy and Entropy, each also in hierarchy-aware Group and Group-Normalised (GN) variants, plus an OOD metric.
- **Offline analysis tools** that recompute any score or class hierarchy from dumped per-point logits, without running the model.

This is `main`. On 2026-12-10 it took in `ood-baselines/center-boundary` (which holds `ood-baselines/flat` and `ood-baselines/grouping`) and `ood-baselines/occuq`, so it has every line of work: the flat baselines, the Group / GN work, the center/boundary analysis of the 33 robust two-group splits, and OCCUQ's feature-density score. `rules/branches.md` lists the branches. `trash/`, `work_dirs/`, `data/`, `checkpoint/`, `papers/`, a root-level `CLAUDE.md` and `AGENTS.md` are gitignored.

## Rules

The detailed instructions are split by topic into `.claude/rules/`. Rules without `paths` frontmatter load at the start of every session; the scoped ones load when Claude reads a matching file.

`.claude/memory.md` lists the servers the repo runs on (A, B and C), how to tell which one a session is on, and what differs on each. It loads with this file: @memory.md

| Rule | Topic |
| --- | --- |
| `branches.md` | the OOD branches and how changes move between them |
| `environment.md` | Python interpreter, pinned stack, run from the repo root |
| `commands.md` | train, test, multi-GPU and data-preparation commands; outputs and checkpoints |
| `testing.md` | unit-test suite |
| `configs.md` | config naming, variants, generated configs, overrides |
| `experiment-log.md` | `DOCs.md` working log and reference documents |
| `machine-resources.md` | GPU, RAM and disk budgets; detached long jobs; copying data to another server |
| `dso-dataset.md` | DSO class set, OOD classes, splits |
| `offline-tools.md` | analysis scripts in `tools/` |
| `torch-cuda-pitfalls.md` | TF32, CUDA `bincount` and cuSOLVER in torch 1.10 (scoped: Python code) |
| `architecture/registry.md` | registry pattern and `custom_imports` |
| `architecture/data-pipeline.md` | datasets, loading, class mapping, voxelization (scoped: data code) |
| `architecture/model.md` | segmentor and P3Former head internals (scoped: `p3former/`) |
| `architecture/ood-pipeline.md` | how OOD scores flow from the head to the metric |

## Progress log (updated 2026-12-10)

Numbers are in %, and ΔAUROC in percentage points. The dates in brackets are `DOCs.md` entries; the long ones link to their full record in `docs/experiments/`. Grouping's long log (2026-08-12 to 2026-10-06) stays on `ood-baselines/grouping`.

### Inherited from `ood-baselines/grouping`

- **Models**: `work_dirs/p3former_2xb1_3x_{dso,semantickitti}/epoch_36.pth`. DSO test PQ 46.50, mIoU 48.66; SemanticKITTI val PQ 60.32.
- **Online OOD scores** from the auxiliary semantic branch: MSP, MaxLogit, ODIN, Energy and Entropy, their Group and GN variants, and the point-level metric [08-12 to 08-21]. Energy is the best flat score.
- **Logit dumps**: Cetran (980 frames, `logits/`) and the held-out test split (2,625 frames, `logits_test/` on `/mnt/sandisk`). Together they are test + Cetran [09-10, 09-15].
- **Bipartition sweep**: 500 random two-group splits plus the 24 single-class splits, scored offline on Cetran, test and test + Cetran [09-15, 09-30]. 33 splits have an improvement above 0 on all three sets; these are the robust splits. None is confirmed online yet.
- The grouping branch holds the divided-mass and OOD-resemblance analyses of 2026-09-30 (their tools and `DOCs.md` entries came along); this branch does not use them.

### Center or boundary [10-26]

Spec `docs/superpowers/specs/2026-10-23-center-boundary-design.md`, plan `docs/superpowers/plans/2026-10-25-center-boundary.md`, record `docs/experiments/2026-10-26-center-boundary.md`.

| Component | Status |
| --- | --- |
| Question | The user's hypothesis: an object's center is stable and its boundary noisier. Do ID and OOD point scores separate better at object centers than at boundaries? A point is boundary when a point of another label lies within 0.5 m. Scores: flat MSP, flat Energy and the Group MSP g = min(P_A, P_B) of the 33 robust splits, on Test (2,625 frames) and Cetran (980). |
| Tools | `tools/center_boundary/` (see `rules/offline-tools.md`), with 47 synthetic tests. Every task was reviewed, and the whole branch once before the full run. |
| Full run | Done on A on 2026-10-26 at 4c11b08: 3,605 frames and 1,418,522,792 points in about 10 min with 16 CPU workers. The outputs are in `work_dirs/p3former_2xb1_3x_dso_ood_dump/center_boundary/` (on `/mnt/sandisk`). Every check passes, and the whole-set metrics match the sweep logs (105 rows: 94 PASS, 11 exempt, 0 FAIL). |
| Verdict | All 33 splits support the hypothesis, and so do flat MSP and flat Energy. Every interval of ΔAUROC and ΔJ (center minus boundary, 1,000 block-bootstrap resamples) lies above 0 on Test, Cetran and Test + Cetran. The splits' ΔAUROC: median +10.27 on Test (+6.07 to +17.92) and +10.48 on Cetran (+8.14 to +16.15). Flat MSP +14.84 and +13.22; flat Energy +10.39 and +13.14. |
| Distance profile | AUROC rises with the distance to another label, most inside the boundary. On Test most splits peak at 1–2 m and 21 of the 33 lose AUROC at ≥ 2 m; on Cetran they stay about level there. The 0.5 m cut marks no jump. |
| Boundary shares | 17.21% of the ID points and 28.06% of the OOD points on Test; 20.12% and 30.01% on Cetran. |
| Samples | 14 frames picked from the labels. PLY views in `center_boundary/ply/` (504 files, 5.17 GB; the viewer is on `origin/mac-visualization`). Private website: https://claude.ai/artifact/MJnh72uxFnceydtoGv1Seb (128 files, frames as base64 text). |
| Open | The comparison is descriptive, and the 33 splits were selected on these same sets. The voxel-sharing mechanism is untested. The robust splits are still not confirmed online on data they were not selected on. The user's look at the published page, the spec's last check (every frame draws, the pickers and keys work, both themes read), is still pending; a headless-browser run of the local site passed all 14 frames, the keys, focus and dark mode. |

### OCCUQ (done 2026-10-10)

- **Built** (plan `docs/superpowers/plans/2026-10-07-occuq-density.md`): OCCUQ's feature-density OOD score. A spectrally normalised residual-MLP head, `_OCCUQHead`, sits next to `sem_queries` in `_P3FormerHead(occuq_cfg=...)`; `tools/fit_occuq_gmm.py` fits one Gaussian per ID class on the training split; `predict` scores `density` (the head's features) and `density_pe` (the base model's `pe_features`). Three configs: `_occuq_pe` (evaluation only), `_occuq_a` (head trained on the frozen model) and `_occuq_c` (end-to-end fine-tune); A and C ran with seeds 0–2. `tools/compare_occuq_grouping.py` compares them with grouping.
- **Verdict** against the best of the 33 robust grouping splits (like-for-like improvement, over the seeds). No variant beats grouping on any set:

  | variant | Cetran | test | test + Cetran |
  | --- | --- | --- | --- |
  | pe | worse | worse | worse |
  | A | worse | worse | worse |
  | C | worse | worse | worse |

- **Transfer** (added 2026-10-22): chosen on one set, the best split does not transfer. With the Group score it was chosen with, Cetran's best split gives −7.30 on test and test's gives 5.59 on Cetran, beating none of the 33 splits there. Against that held-out split, C would be `better` on Cetran; every other verdict stays `worse`.
- **Log.** The `DOCs.md` entry of 2026-10-10 summarizes the result. Its full record (commands, per-set and cross-set tables, C's per-seed PQ / mIoU, the dead-dimension check) is `docs/experiments/2026-10-10-occuq-density.md`.

### Standing decisions

- **Scores and protocol.** Scores are post-hoc, from the auxiliary semantic branch, with no retraining. Point-level AUROC / AP / FPR@95, where a higher score means more OOD. The OOD classes are SemanticKITTI raw 52/99 and DSO raw 17/28 (see `rules/architecture/ood-pipeline.md`).
- **Ranking metric.** improvement = mean ΔAUROC + mean ΔAP − mean ΔFPR@95 over the Group family. MaxLogit is excluded, because `group_maxlogit` ≡ `maxlogit` for a partition.
- **Selection bias.** A split picked on one evaluation set must be confirmed on data it was not picked on before it is reported.
- **Long jobs** are started detached (`nohup setsid`).
- **Git.** Commits and pushes happen only when asked. Pushes to protected branches use the owner bypass of the pull-request rule (see `rules/branches.md`). `CLAUDE.md` lives in `.claude/` and is tracked.

### Open housekeeping

- The docstrings in `p3former/utils/ood_scores.py` still cite the deleted `trash/Done/eval_ood_from_logits.py`. A verbatim port lives in `tests/test_ood_scores.py`.
- Cleanup candidate on A: `work_dirs/less_use/p3former_{1xb2,4xb1}_3x_semantickitti/` (about 2.0 GB).
