# DOCs

Experiment notes for this repository, newest first. `README.md` is upstream P3Former's and
describes the original setup. An entry longer than about 40 lines keeps a summary here and its
full record in `docs/experiments/`.

## Setup and commands (server A)

The commands in use today. Every command in this file runs from the repository root with the
`p3former` environment active. Servers B and C differ in the interpreter, the disks and how a GPU
job starts: see `.claude/memory.md`. B's environment is built differently: see the 2026-10-07 entry.

| Path | Contents |
| --- | --- |
| `data/semantickitti` | symlink to `/mnt/ssd/khoadv/projects/OOD_PanSeg_3D/data/SemanticKITTI` |
| `data/dso/annotations` | symlink to the DSO labels, `/mnt/ssd/khoadv/projects/OOD_PanSeg_3D/data/DSO_Dataset/Annotation_Final` |
| `data/dso/dso_infos_{train,val,test,cetran,test_cetran,mini}.pkl` | DSO info pkls; `mini` is 5 test frames with Stop and Others, for smoke tests |
| `checkpoint/semantickitti_val_62.6.pth` | the official SemanticKITTI checkpoint, for the `8xb2` configs |
| `work_dirs/p3former_2xb1_3x_{dso,semantickitti}/epoch_36.pth` | our own runs |

```bash
# environment: base conda's libmamba solver is broken, so --solver=classic; the PyTorch URL must be one line
conda create -n p3former python=3.8 -y --solver=classic
conda activate p3former
pip install torch==1.10.1+cu111 torchvision==0.11.2+cu111 torchaudio==0.10.1 -f https://download.pytorch.org/whl/cu111/torch_stable.html
pip install openmim
mim install mmengine==0.7.4
mim install mmcv==2.0.0rc4
mim install mmdet==3.0.0
mim install mmdet3d==1.1.0
wget https://data.pyg.org/whl/torch-1.10.0%2Bcu113/torch_scatter-2.0.9-cp38-cp38-linux_x86_64.whl
pip install torch_scatter-2.0.9-cp38-cp38-linux_x86_64.whl
pip install yapf==0.40.1   # newer yapf breaks mmengine 0.7.4 (FormatCode 'verify' kwarg)

# data: link SemanticKITTI, then write the info pkls
mkdir -p data
ln -s /mnt/ssd/khoadv/projects/OOD_PanSeg_3D/data/SemanticKITTI data/semantickitti
python tools/create_data.py semantickitti --root-path data/semantickitti --out-dir data/semantickitti --extra-tag semantickitti
python tools/create_data.py dso --out-dir data/dso --extra-tag dso   # expects data/dso/annotations

# train on both GPUs: batch 1 per GPU, effective batch 2
CUDA_VISIBLE_DEVICES=0,1 bash dist_train.sh configs/p3former/p3former_2xb1_3x_dso.py 2
CUDA_VISIBLE_DEVICES=0,1 bash dist_train.sh configs/p3former/p3former_2xb1_3x_semantickitti.py 2

# test: the val split by default; another split through the nested ann_file
CUDA_VISIBLE_DEVICES=1 python test.py configs/p3former/p3former_2xb1_3x_dso.py work_dirs/p3former_2xb1_3x_dso/epoch_36.pth
CUDA_VISIBLE_DEVICES=1 python test.py configs/p3former/p3former_2xb1_3x_dso.py work_dirs/p3former_2xb1_3x_dso/epoch_36.pth --cfg-options test_dataloader.dataset.dataset.ann_file=dso_infos_test.pkl
```

- Use `bash`, not `sh`, for `dist_train.sh` and `dist_test.sh`: they use bash-only `${@:4}`, and
  Ubuntu's `sh` is dash ("Bad substitution"). `PORT=...` in front overrides the default port,
  29503 for training and 29500 for testing, when it is busy.
- Append `--resume` to continue an interrupted training run from the latest checkpoint. Outputs
  land in `work_dirs/<config-name>/`; checkpoints every 5 epochs, val PQ table every epoch.
- DSO splits: val is Chinatown Route 1 Day (401 frames); the held-out test split is One-North
  Route 2 Day + Ubin Route 1 + Ubin Route 3 (2,625 frames), where the two rural Ubin routes are a
  deliberate urban→rural domain shift. `dso_infos_test_cetran.pkl` adds the 980 Cetran frames.
- SemanticKITTI "testing" means the val split (4071 scans): the official test split is
  unlabeled (submission-only, via the `_submit` config).
- The setup, training and testing commands as first logged, for the `1xb2` and `4xb1` configs and
  with their run status: [docs/experiments/2026-08-05-setup-and-commands.md](docs/experiments/2026-08-05-setup-and-commands.md).

## 2026-10-26: Center or boundary: where do the robust splits separate ID from OOD?

Spec: [docs/superpowers/specs/2026-10-23-center-boundary-design.md](docs/superpowers/specs/2026-10-23-center-boundary-design.md).
Plan: [docs/superpowers/plans/2026-10-25-center-boundary.md](docs/superpowers/plans/2026-10-25-center-boundary.md).

The user's hypothesis: an object's center is stable and its boundary noisier. Put as a question: are
ID and OOD scores better separated at object centers than at object boundaries?
`tools/center_boundary/` asks it of flat MSP, flat Energy and the Group MSP g = min(P_A, P_B) of the
33 robust two-group splits, on DSO Test (2,625 frames) and Cetran (980 frames). It runs on the CPU,
from the logit dumps and the PLY labels. A point is boundary when a point of another label (another
class, OOD or ignored) lies within 0.5 m, and center otherwise. The verdict rule was fixed in the
spec: a score supports the hypothesis when the 95% block-bootstrap intervals of ΔAUROC and ΔJ
(center minus boundary; J is the symmetric KL, in nats) both lie above 0 on Test and on Cetran.

```bash
# full run on A: ~10 min with 16 workers; each step reads the outputs of the one before
python tools/center_boundary/center_boundary.py --workers 16
python tools/center_boundary/plot_center_boundary.py
python tools/center_boundary/export_center_boundary.py ply
python tools/center_boundary/build_center_boundary_site.py
```

| set | boundary share of ID / OOD points | flat MSP ΔAUROC | flat Energy ΔAUROC | 33 splits: ΔAUROC, median (range) | 33 splits: lowest ΔAUROC bound |
| --- | --- | ---: | ---: | --- | ---: |
| Test | 17.21% / 28.06% | +14.84 | +10.39 | +10.27 (+6.07 to +17.92) | +1.94 |
| Cetran | 20.12% / 30.01% | +13.22 | +13.14 | +10.48 (+8.14 to +16.15) | +4.97 |

- ΔAUROC in percentage points. All 33 splits support the hypothesis, and so do both flat references;
  none contradicts it or is mixed. The flat references show the same gap, so the grouping does not
  create it.
- The separation grows with the distance to another label: AUROC rises most inside the boundary,
  from the 0–0.25 m band to the 0.25–0.5 m band, and keeps rising across the 0.5 m cut. On Test most
  splits peak at 1–2 m and 21 of the 33 lose AUROC at ≥ 2 m; on Cetran they stay about level there.
  The cut marks no jump.
- Test and Cetran agree on the direction and the median size; the ranking of the splits by ΔAUROC
  differs (Spearman 0.05 over the 33 splits).
- The comparison is descriptive: the regions hold different classes and ranges, a boundary point
  often shares a voxel (and so a score) with another label, anything on the ground gets a boundary
  strip, Cetran has only 20 blocks, and the 33 splits were selected on these same sets.
- Every check passes: each dump lines up with its PLY, and the whole-set metrics match the sweep
  logs (105 rows: 94 PASS, 11 exempt, 0 FAIL).
- Website (private): https://claude.ai/artifact/MJnh72uxFnceydtoGv1Seb. PLY views of the 14 sample
  frames: `work_dirs/p3former_2xb1_3x_dso_ood_dump/center_boundary/ply/` (5.17 GB; the viewer is on
  `origin/mac-visualization`).

Full record (method, commands, checks, per-set tables, distance profile, samples, reading, deviations): [docs/experiments/2026-10-26-center-boundary.md](docs/experiments/2026-10-26-center-boundary.md)

## 2026-10-10: OCCUQ density scores vs the robust grouping splits (DSO)

Spec: [docs/superpowers/specs/2026-10-07-occuq-density-design.md](docs/superpowers/specs/2026-10-07-occuq-density-design.md).
Plan: [docs/superpowers/plans/2026-10-07-occuq-density.md](docs/superpowers/plans/2026-10-07-occuq-density.md).

OCCUQ (Heidrich, Beemelmanns et al., ICRA 2025) scores a point by the density of its voxel feature
under one full-covariance Gaussian per class, fitted on the training split. **pe** fits the
Gaussians on the base checkpoint's `pe_features`, with no training; **A** trains a spectrally
normalized residual-MLP head on the frozen base model; **C** trains the same head while fine-tuning
the whole model. A and C ran with seeds 0, 1 and 2 on server C's V100s. Each score is reduced to
I = (AUROC − R_AUROC) + (AP − R_AP) − (FPR@95 − R_FPR@95), with R the mean of the base model's flat
MSP, Energy and Entropy, and compared with the best of the 33 robust grouping splits (the
divided-mass entry of 2026-09-30).

```bash
../store/occuq/run_variant.sh pe | a 0 1 2 | c 0 1 2   # server C, inside a PBS GPU job: fit + evaluate (+ train; TRAIN_ONLY=1 trains only)
python tools/compare_occuq_grouping.py --pe <dir> --a <seed dirs> --c <seed dirs> --out <report.md>
```

| I (like-for-like) | Cetran | test | test + Cetran |
| --- | --- | --- | --- |
| best robust split | 31.99 | 41.00 | 32.38 |
| flat Energy (base model) | 9.45 | 21.34 | 16.77 |
| OCCUQ pe | -22.12 | -37.17 | -33.13 |
| OCCUQ A (mean of 3 seeds) | 1.64 | -15.70 | -12.29 |
| OCCUQ C (mean of 3 seeds) | 7.30 | -14.70 | -9.81 |

- All nine verdicts are `worse`: no variant beats any of the 33 splits, and every mean stays below
  flat Energy.
- A's head features score far better than pe's `pe_features`, and C is 1.0 to 5.7 points above A.
- C keeps PQ (mean 35.14 / 47.05 / 46.61 on Cetran / test / test + Cetran, against the base model's
  35.35 / 46.50 / 46.20). The three dead `pe_features` dimensions do not explain `density_pe`'s weak
  AP.
- Added on 2026-10-22: chosen on one set, the best split does not transfer. With the Group score it
  was chosen with, Cetran's `s3.4.8.17` gives −7.30 on test and test's `s16` gives 5.59 on Cetran,
  beating none of the 33 splits there. Against that held-out split, all three C seeds (5.97 to 9.19)
  would beat grouping on Cetran; every other verdict stays `worse`.

Full record (commands, run script and PBS jobs, out-of-memory history, per-set, per-seed and cross-set tables, dead-dimension check): [docs/experiments/2026-10-10-occuq-density.md](docs/experiments/2026-10-10-occuq-density.md)

## 2026-10-07: Environment setup on the H200 server (server B)

The pinned stack of "Setup and commands" does not run on the 4× H200 server. The H200 is sm_90 and
the cu111 builds stop at sm_86: `torch 1.10.1+cu111` fails even a scalar add
(`no kernel image is available for execution on the device`), and the prebuilt mmcv wheels have no
sm_90 code and no PTX (checked: 2.0.0rc4 for cu111 and 2.0.1 for cu118; no 2.0.0rc4 wheel exists for
cu118). The `p3former` env on B keeps every other pin, moves torch to `2.0.1+cu118` (torch 2.0 is
the first release with sm_90 kernels) and compiles mmcv for sm_90. The compile needs a CUDA 11.8
nvcc inside the env, because torch refuses to build extensions with the system nvcc 12.8
(major-version mismatch), and nvcc 11.8 needs gcc-11 because it rejects the default gcc 12:

```bash
conda create -n p3former python=3.8 -y   # the default libmamba solver works on B
conda activate p3former
pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
conda install -y -c nvidia/label/cuda-11.8.0 cuda-nvcc=11.8 cuda-libraries-dev=11.8 cuda-cccl=11.8 \
    cuda-nvrtc-dev=11.8 cuda-driver-dev=11.8 cuda-nvtx=11.8 cuda-profiler-api=11.8
printf 'torch==2.0.1+cu118\ntorchvision==0.15.2+cu118\nnumpy==1.24.4\nyapf==0.40.1\nmmcv==2.0.0rc4\n' > constraints.txt
pip install openmim ninja yapf==0.40.1 mmengine==0.7.4 -c constraints.txt
CUDA_HOME=$CONDA_PREFIX FORCE_CUDA=1 MMCV_WITH_OPS=1 TORCH_CUDA_ARCH_LIST="9.0" MAX_JOBS=48 CC=gcc-11 CXX=g++-11 \
    pip install --no-build-isolation --no-binary mmcv --no-cache-dir mmcv==2.0.0rc4 -c constraints.txt
pip install mmdet==3.0.0 mmdet3d==1.1.0 -c constraints.txt
pip install torch_scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.0.0+cu118.html
```

The constraints file stops later installs from replacing torch, numpy, yapf or the sm_90 mmcv
build. No separate spconv is needed: the backbone and head import sparse conv from `mmcv.ops`.
Checks:

- `pip check` reports no broken requirements.
- The 81 unit tests pass.
- On an H200, P3Former built from `p3former_2xb1_3x_dso_ood.py` runs on 30k synthetic points.
  Predict returns the masks and the five OOD scores, and a training step runs with backward.
  Peak GPU memory is 5.5 GB.

Differences from the torch 1.10 env:

- cuSOLVER ops (`cholesky`, `inv`) now work on the GPU.
- `torch.backends.cuda.matmul.allow_tf32` defaults to False (it was True in torch 1.10);
  cuDNN convs still use TF32. Expect small numeric differences from the 1.10 runs.
- `torch.distributed.launch` now passes `--local-rank`, which `test.py` rejects
  (`train.py` accepts both spellings), so `bash dist_test.sh` fails. Use single-GPU
  `python test.py`, or `torchrun --nproc_per_node=N test.py <config> <ckpt> --launcher pytorch`.

## 2026-09-30: Do the best splits group the classes the OOD points resemble? (feature space)

Spec: [docs/superpowers/specs/2026-09-29-divided-mass-resemblance-design.md](docs/superpowers/specs/2026-09-29-divided-mass-resemblance-design.md).
Plan: [docs/superpowers/plans/2026-09-30-divided-mass-resemblance.md](docs/superpowers/plans/2026-09-30-divided-mass-resemblance.md).

Which ID classes do the OOD points look like in `pe_features`, the 256-d input of the
semantic classifier, and in its "appearance" part without the positional embedding? And
does the best split put those classes on one side, as the 09-15 reading suggested?
`tools/extract_point_features.py` samples the features (Cetran 1.25 M, Test 3.0 M samples);
`tools/ood_class_resemblance.py` runs a cosine kNN (k = 10) against a class-balanced ID
bank, where r_OOD(c) is class c's share of the OOD points' neighbours (4.17 % = no
preference). Re-run on 2026-10-04 after a sampling fix (`84521b0`), with seeds 1 and 2 as a
noise check; no conclusion changed.

```bash
W=work_dirs/p3former_2xb1_3x_dso_ood_dump; CFG=configs/p3former/p3former_2xb1_3x_dso_ood.py; CKPT=work_dirs/p3former_2xb1_3x_dso/epoch_36.pth
python tools/extract_point_features.py $CFG $CKPT --ann dso_infos_cetran.pkl --out-dir $W/features_cetran --check-dump $W/logits     # ~6 min, GPU
python tools/extract_point_features.py $CFG $CKPT --ann dso_infos_test.pkl --out-dir $W/features_test --check-dump $W/logits_test  # ~7 min
python tools/ood_class_resemblance.py --device cuda:0                                               # -> $W/resemblance/ (~1.5 min)
```

- **The OOD points resemble structures**: building, perimeter-barrier and gate on Test (26 /
  16 / 9 %); gate, perimeter-barrier and person on Cetran against the full bank.
- **Class level: resemblance matches the winning splits.** ρ(r_OOD, improvement) is 0.76 /
  0.58 / 0.61 on Test / Test + Cetran / Cetran (full bank), 0.92 / 0.79 / 0.69 in the
  appearance space. Overhead-bridge is the exception: the best split on Test, yet r_OOD only
  1.4 %, because the positional part of `pe_features` hides the resemblance from the kNN.
- **Split level: the literal hypothesis gets mixed support.** Grouping the most-resembled
  classes on the small side is about as good as separating them on Test; lumping them with
  everything else hurts (median improvement −18 to −25).
- **Refined:** the best split cuts *through* the OOD points' neighbourhoods. The "cut
  through" log ratio predicts the improvement on every set (ρ 0.48–0.70), less well than
  the divided precision of the divided-mass entry below (0.72–0.84).
- Caveats: correlational only, over splits selected on the evaluation data; seed noise in ρ reaches
  0.12 at the class level and 0.03 at the split level.

Full record (method, commands, Tables A–D, seed and k = 50 checks, figures, t-SNE): [docs/experiments/2026-09-30-ood-resemblance.md](docs/experiments/2026-09-30-ood-resemblance.md)

## 2026-09-30: Why some two-group splits beat flat: divided mass

Spec: [docs/superpowers/specs/2026-09-29-divided-mass-resemblance-design.md](docs/superpowers/specs/2026-09-29-divided-mass-resemblance-design.md).
Plan: [docs/superpowers/plans/2026-09-30-divided-mass-resemblance.md](docs/superpowers/plans/2026-09-30-divided-mass-resemblance.md).

For a split A | B, Group MSP is m − 1, where m = min(P_A, P_B) is the *divided mass*; a point is
divided at δ when m ≥ δ, so the OOD / ID divided shares are Group MSP's TPR / FPR at the threshold
δ − 1. `tools/divided_mass.py` histograms m (and flat MSP's u = 1 − max p) from the logit dumps for
the 24 single-class splits, now all scored with `sweep_bipartitions.py --subsets singletons`, and
the 500 sweep splits, then joins the sweep's metric deltas; all 21 checks pass.

```bash
W=work_dirs/p3former_2xb1_3x_dso_ood_dump
python tools/sweep_bipartitions.py --backend torch --device cuda:0 $W/logits --subsets singletons --out-dir $W/singletons
python tools/sweep_bipartitions.py --backend torch --device cuda:1 $W/logits_test --subsets singletons --out-dir $W/singletons_test
python tools/sweep_bipartitions.py --backend torch --device cuda:0 $W/logits_test $W/logits --subsets singletons --out-dir $W/singletons_test_cetran
python tools/divided_mass.py --backend torch --device cuda:0        # -> $W/divided_mass/ (~7 min)
```

- **Robust splits** (improvement > 0 on all three sets): there are now **33**, because
  {building} joined {overhead-bridge} and {gate}; 29 of them contain one of those three.
- **Mechanism.** A split beats flat when it keeps far more of flat MSP's uncertain OOD points
  than of its uncertain ID points. At δ = 0.05 every single-class winner has a selectivity of
  1.8–31 and a divided precision of 10–78 %, against flat's 6–11 %. A clean ratio is
  necessary, not sufficient: FPR@95 equals the ID divided share at δ95, the depth at which
  95 % of the OOD points are divided ({bicycle} on Test: δ95 = 9.3e-10, improvement −40.1).
- **Divided precision is the best single predictor**: ρ 0.87–0.95 with ΔAP and 0.72–0.74 with
  the improvement at δ = 0.05, 0.79–0.84 at δ = 0.3.
- **Cetran vs Test: the OOD population shifts.** Test's OOD points lean far less toward
  truck, gate and bicycle (truck 15.6 → 6.4 %, gate 11.4 → 0.53 %), so truck and bicycle do
  not transfer and gate weakens (+17.5 → +6.6); overhead-bridge's share grows (11.1 → 18.2 %)
  and it becomes Test's best split.
- **Float32 ties.** On 21 / 50 / 43 splits the implemented Group MSP FPR@95 depends on float32
  rounding, and online also on the bins; the `exact_*` columns hold float32-free values.
- The splits are still selected on the evaluation data, so any split must be confirmed online before
  it is reported.

Full record (commands, checks, float32 analysis, Tables A–C, figures, reading): [docs/experiments/2026-09-30-divided-mass.md](docs/experiments/2026-09-30-divided-mass.md)

## 2026-09-24: Offline GN rankings withdrawn (Codex review)

Codex finding on the sweep: its bins are refined only towards the range ends, but GN MSP / GN
Entropy pile up at an interior value, so their offline metrics are invalid (test vehicle-vs-rest GN
MSP FPR@95 98.38 offline vs 76.99 online) — yet the tool still ranked them and the 2026-09-15 entry
concluded "GN never beats flat".

- Action: that GN conclusion is withdrawn; `sweep_bipartitions.py` no longer prints a GN ranking and
  `summarize_hierarchy_ablation.py --family gn` refuses sweep logs (marker line
  `# offline bipartition sweep`).
- The GN rows stay in the log (GN Energy is exact); rank the GN family from test.py logs, or add
  interior-adaptive bins first.

## 2026-09-15: Random two-group partitions of the 24 classes (offline sweep)

`tools/sweep_bipartitions.py` scores 500 random two-group partitions of the 24 classes
(seed 0) straight from the logit dumps, without running the model; vehicle-vs-rest
(`s0.1.2.3.4` = `p_v_hgcno`) is always included. A held-out test dump was added, so the
sweep runs on Cetran, test and test + Cetran. With log-spaced bins the flat and Group rows
reproduce the online metric to <= 0.05, with one exception; the GN family is not ranked
offline (see 2026-09-24).

```bash
W=work_dirs/p3former_2xb1_3x_dso_ood_dump
python tools/sweep_bipartitions.py --backend torch --device cuda:0 $W/logits                                                        # Cetran      -> $W/bipartitions
python tools/sweep_bipartitions.py --backend torch --device cuda:0 $W/logits_test --out-dir $W/bipartitions_test                    # test
python tools/sweep_bipartitions.py --backend torch --device cuda:0 $W/logits_test $W/logits --out-dir $W/bipartitions_test_cetran   # test + Cetran
```

Results (Group MSP as AUROC/AP/FPR@95, improvement = mean dAUROC + mean dAP - mean dFPR@95):

| split (flat MSP; flat Energy) | above flat | best split | its Group MSP | improvement |
| --- | --- | --- | --- | --- |
| Cetran (90.42/28.27/32.32; 93.14/40.33/26.35) | 61 | `s1.3.17` {bicycle, truck, gate} | 96.84/54.34/17.13 | +27.69 |
| test (86.26/13.75/51.15; 92.36/35.47/42.56) | 136 | `s16` {overhead-bridge} | 94.21/39.75/29.06 | +34.78 |
| test + Cetran (87.76/18.06/45.76; 92.88/35.54/37.95) | 99 | `s16` {overhead-bridge} | 94.04/40.45/28.52 | +27.42 |

- The Cetran winners do not transfer: on test alone `s1.3.17` and vehicle-vs-rest fall below flat
  (-0.27 and -10.88), and the Cetran~test rank correlation of the improvement is +0.61. 32 splits
  beat flat on both Cetran and test.
- The best split isolates the classes the OOD points are confused with, and those depend on the
  scenes (truck / gate on Cetran, overhead-bridge on the test routes); the gain is in the MSP /
  Entropy scores, while Group Energy moves by < 1 point.
- These are selections on the evaluation data: confirm a split online on data it was not picked on
  before reporting it.

Full record (commands, backends, bins, top 5, single classes, most robust splits): [docs/experiments/2026-09-15-bipartition-sweep.md](docs/experiments/2026-09-15-bipartition-sweep.md)

## 2026-09-10: Recording per-point logits; ID/OOD score-distribution figure

`ood_cfg.save_logits=True` now attaches the per-point float16 semantic logits
(`pred_pts_seg['sem_logits']`), and `_OODLogitsDumpMetric` writes one npz per frame
(logits + ood/valid/mapped GT; refuses a non-empty out_dir) — any score or hierarchy is
then recomputable offline, no further GPU passes. `p3former_2xb1_3x_dso_ood_dump.py` =
Cetran split + dump (~20 GB) + `_OODPointMetric` incl. the `p_v_hgcno` variant as
cross-check (PQ dropped):

```bash
CUDA_VISIBLE_DEVICES=0 python test.py configs/p3former/p3former_2xb1_3x_dso_ood_dump.py work_dirs/p3former_2xb1_3x_dso/epoch_36.pth --work-dir work_dirs/p3former_2xb1_3x_dso_ood_dump
python tools/plot_ood_score_distributions.py work_dirs/p3former_2xb1_3x_dso_ood_dump/logits
```

- The figure (after trash/ID_OOD_scores.png): one column per hierarchy (`--hierarchies`, default
  current + `p_v_hgcno`), one row per group with the ID vs OOD densities of the points that group
  claims (largest group mass), then the combined score row annotated with the recomputed
  AUROC/AP/FPR@95; x = `1 − max_g P_g` on a log scale (monotone in Group-MSP, metrics unchanged; a
  linear axis collapses into a spike at full confidence).
- Smoke-verified on the 5-frame mini: offline recomputation matches the logged `group_msp` /
  `p_v_hgcno_group_msp` rows to ±0.02 (float16). Unit tests: `tests/test_ood_logits_dump.py`.

## 2026-09-10: Why `p_v_hgcno` (vehicle vs rest) beats the current 6-group hierarchy

Full 203-hierarchy ablation on Cetran-only: best is `p_v_hgcno` = {vehicle} | {all other classes},
Group MSP **96.00 AUROC / 47.23 AP / 18.42 FPR@95** vs flat MSP 90.42/28.27/32.32; the current
6-group hierarchy lands *below* flat (improvement −6).

```bash
python tools/summarize_hierarchy_ablation.py --family group --exclude odin work_dirs/p3former_2xb1_3x_dso_ood_hier/b*/*/*.log
```

- Group-MSP calls a point ID when one group collects most of its softmax mass, so putting classes in
  the same group absorbs confusion between them.
- Principle: the best grouping is determined by **where the model is reliable on the test
  distribution**, not by the semantic ontology. A group boundary is useful only if the model
  separates ID points across OOD points.
- Caveat: selected on Cetran-only among 203 candidates — confirm on test / test+Cetran (step 4 of
  the 2026-08-25 entry) before reporting.

## 2026-08-25: Testing different class hierarchies (DSO)

Extra hierarchies are scored in the same inference pass: `class_groups_variants=dict(name=[...])`
under `ood_cfg` emits `name_group_*` / `name_gn_*` keys. Ablation runs on the Cetran-only
split (980 frames, ~3% OOD).

1. **Define** — `tools/make_dso_hierarchy_variants.py` enumerates every set partition of the
   six base groups in `GROUPS` (202 partitions with 2–6 groups, checked against the Stirling
   numbers 31/90/65/15/1; named by block initials, e.g. `p_vh_gcno` = {vehicle+human} |
   {ground+construction+nature+object}, `p_v_h_g_c_n_o` = the current hierarchy) plus `sp`
   (every group halved) — 203 hierarchies. Edit `GROUPS` / `SPLIT` to change the base, then
   `python tools/make_dso_hierarchy_variants.py` → `configs/p3former/hier/*_b{1..17}.py`
   (12 hierarchies each, Cetran split, OOD metric only, flat + current scores included).
2. **Run** — one batch at a time (~140 GB RAM, ~10–12 min each):
   ```bash
   for i in $(seq 1 17); do
     CUDA_VISIBLE_DEVICES=1 python test.py \
       configs/p3former/hier/p3former_2xb1_3x_dso_ood_hier_b$i.py \
       work_dirs/p3former_2xb1_3x_dso/epoch_36.pth \
       --work-dir work_dirs/p3former_2xb1_3x_dso_ood_hier/b$i
   done
   ```
3. **Rank** — `python tools/summarize_hierarchy_ablation.py --family group|gn [--exclude odin,entropy] work_dirs/p3former_2xb1_3x_dso_ood_hier/b*/*/*.log`
   prints per hierarchy Δ = hierarchy − flat (dAUROC/dAP/dFPR@95) per baseline, their mean,
   and `improvement` = mean dAUROC + mean dAP − mean dFPR@95 (sort key). MaxLogit is always
   excluded (its group/GN formulation is wrong).
4. **Confirm** the winner on test / test+Cetran: copy its groups into `class_groups` of
   `p3former_2xb1_3x_dso_ood.py` and run the 2026-08-19 commands.

## 2026-08-21: OOD baselines for the 2xb1 SemanticKITTI model

`configs/p3former/p3former_2xb1_3x_semantickitti_ood.py` mirrors the 8xb2 OOD config on top
of `p3former_2xb1_3x_semantickitti.py` (our own 2-GPU batch-1 run, last epoch):

```bash
CUDA_VISIBLE_DEVICES=0 python test.py configs/p3former/p3former_2xb1_3x_semantickitti_ood.py work_dirs/p3former_2xb1_3x_semantickitti/epoch_36.pth
```

Val (4071 scans; PQ 60.32, PQ† 62.99, mIoU 62.49 vs 62.63 / 66.25 / 66.77 for the official
checkpoint; same 476.8M ID / 9.4M OOD points):

| method         | AUROC | AP    | FPR@95 |
| -------------- | ----- | ----- | ------ |
| MSP            | 87.25 | 12.79 | 41.39  |
| MaxLogit       | 90.03 | 32.50 | 44.38  |
| ODIN           | 91.46 | 26.94 | 38.33  |
| Energy         | 90.20 | 33.26 | 44.47  |
| Entropy        | 88.33 | 17.40 | 40.99  |
| Group MSP      | 90.65 | 17.26 | 36.16  |
| Group MaxLogit | 90.03 | 32.50 | 44.38  |
| Group ODIN     | 27.45 | 1.20  | 94.44  |
| Group Energy   | 90.39 | 35.17 | 44.37  |
| Group Entropy  | 91.03 | 22.14 | 35.74  |
| GN MSP         | 71.81 | 12.70 | 89.49  |
| GN MaxLogit    | 87.88 | 28.51 | 52.50  |
| GN ODIN        | 88.47 | 12.27 | 44.20  |
| GN Energy      | 88.14 | 30.65 | 52.56  |
| GN Entropy     | 71.86 | 12.49 | 89.49  |

- Same picture as the official checkpoint, ~1 point lower across the board; here ODIN is the best
  flat AUROC and Group MSP/Entropy give the lowest FPR@95.

## 2026-08-21: Group / Group-Normalised OOD scores (GroupPaper)

Hierarchy-aware variants of the five scores from `papers/RelatedPapers/GroupPaper.pdf` (Eq. 2–8),
ported from `trash/Done/eval_ood_from_logits.py` with our sign convention (`−max`): Group sums
softmax mass per semantic group (logits keep max / logsumexp within the group), then max over
groups; GN chance-corrects with `[P_g − K_g/C]_+` (probabilities) or `− log K_g` (logits). Six
groups (vehicle / human / ground / construction / nature / object) = the paper's Table 2 for
SemanticKITTI and the script's `dso24` preset for DSO, set via `ood_cfg.class_groups` in both OOD
configs; `_OODPointMetric` now evaluates every `ood_*` key the model emits.

- The Group/GN rows in the three tables of 2026-08-12 and 2026-08-19 come from the 2026-08-21
  re-runs (flat rows reproduced exactly).
- Reading: Group MSP/Entropy help on all splits (SemanticKITTI MSP FPR@95 43.45 → 36.89); Group
  MaxLogit ≡ MaxLogit by construction; Group ODIN collapses (at T=1000 the group sums are dominated
  by group size); GN hurts the probability scores on SemanticKITTI but is the best family on DSO (GN
  Energy 93.8–93.9 AUROC, FPR@95 ≈ 30–33).
- `_PanopticSegMetric` now stores only its two masks — it used to copy every `pred_pts_seg` key,
  doubling the evaluator's RAM with 15 scores (the first Cetran re-run was OOM-killed at 251 GB).

## 2026-08-21: Entropy added as a fifth OOD score

`entropy` = softmax Shannon entropy `−Σ_c p_c log p_c` (natural log, higher = more OOD; as in
`trash/Done/eval_ood_from_logits.py`). Emitted as `ood_entropy` and included in `_OODPointMetric`'s
default keys — no config changes.

- The Entropy rows in the three tables of 2026-08-12 and 2026-08-19 come from re-running the three
  evals on 2026-08-21 (the other rows reproduced exactly).
- Note: one eval needs ~17 GB (SemanticKITTI) to ~25 GB (DSO) of GPU memory; it OOMs in spconv
  (`cuda execution failed with error 2`) when less is free.

## 2026-08-19: Point-level OOD baselines on DSO (MSP / MaxLogit / ODIN / Energy)

Same post-hoc protocol as the 2026-08-12 SemanticKITTI entry, ported to the 24-class DSO
model via `configs/p3former/p3former_2xb1_3x_dso_ood.py`: scores from the first 24 channels
of the aux semantic branch; OOD = raw 17 (Stop) + 28 (Others); raw 0/29/30/255
(Noise/Sky/Water Body/Unlabelled) excluded. Checkpoint:
`work_dirs/p3former_2xb1_3x_dso/epoch_36.pth`.

```bash
CUDA_VISIBLE_DEVICES=0 python test.py configs/p3former/p3former_2xb1_3x_dso_ood.py work_dirs/p3former_2xb1_3x_dso/epoch_36.pth --work-dir work_dirs/p3former_2xb1_3x_dso_ood/test --cfg-options test_dataloader.dataset.dataset.ann_file=dso_infos_test.pkl
CUDA_VISIBLE_DEVICES=1 python test.py configs/p3former/p3former_2xb1_3x_dso_ood.py work_dirs/p3former_2xb1_3x_dso/epoch_36.pth --work-dir work_dirs/p3former_2xb1_3x_dso_ood/test_cetran --cfg-options test_dataloader.dataset.dataset.ann_file=dso_infos_test_cetran.pkl
```

Held-out test split (2,625 frames; PQ 46.50, mIoU 48.66; 1.008B ID / 15.9M OOD points = 1.55% OOD).
Test + Cetran (3,605 frames; PQ 46.19, mIoU 47.94; 1.261B ID / 23.6M OOD points = 1.84% OOD).

| method | Test: AUROC / AP / FPR@95 | Test + Cetran: AUROC / AP / FPR@95 |
| --- | --- | --- |
| MSP | 86.26 / 13.76 / 51.15 | 87.76 / 18.06 / 45.76 |
| MaxLogit | 92.08 / 34.24 / 42.70 | 92.67 / 35.90 / 38.12 |
| ODIN | 86.53 / 19.51 / 69.63 | 89.36 / 27.19 / 55.64 |
| Energy | 92.36 / 35.47 / 42.55 | 92.88 / 35.55 / 37.94 |
| Entropy | 87.84 / 20.23 / 50.40 | 89.38 / 26.12 / 44.90 |
| Group MSP | 89.33 / 14.50 / 45.99 | 89.97 / 16.30 / 40.66 |
| Group MaxLogit | 92.08 / 34.24 / 42.70 | 92.67 / 35.90 / 38.12 |
| Group ODIN | 22.40 / 0.92 / 96.21 | 24.43 / 1.11 / 96.08 |
| Group Energy | 92.35 / 35.01 / 42.56 | 92.88 / 36.03 / 37.95 |
| Group Entropy | 89.67 / 18.91 / 46.41 | 90.45 / 21.85 / 40.78 |
| GN MSP | 92.35 / 18.08 / 34.11 | 92.07 / 19.81 / 39.89 |
| GN MaxLogit | 93.54 / 35.99 / 33.18 | 93.75 / 36.28 / 30.36 |
| GN ODIN | 65.68 / 6.10 / 96.09 | 70.95 / 8.60 / 94.82 |
| GN Energy | 93.79 / 36.53 / 32.81 | 93.94 / 36.31 / 29.96 |
| GN Entropy | 92.11 / 13.70 / 34.11 | 91.75 / 14.49 / 39.89 |

- Energy and MaxLogit are the strongest on both splits (as on SemanticKITTI); ODIN's T=1000
  flattening hurts noticeably more here than on SemanticKITTI.
- Smoke test: 5-frame `dso_infos_mini.pkl` (frames of `dso_infos_test.pkl` verified to contain
  Stop/Others).

## 2026-08-18: Cetran test sets

The three Cetran AV-test-centre sequences (401 + 202 + 377 = 980 frames, ~300k pts/frame,
fully labeled; both future-OOD classes Stop/Others present in all three) are now optional
test sets. Manual review of the per-frame PNGs confirmed the three runs cover
non-overlapping content (the 01-28 "AM-clean" re-export shares frame stems with "AM" but
different scenes). `create_data.py dso` writes them only when all three dirs exist and they
never enter train/val:

- `dso_infos_cetran.pkl` — Cetran only (980 frames)
- `dso_infos_test_cetran.pkl` — held-out test + Cetran (3,605 frames)

Evaluate the 24-class model on them with the usual override, e.g.:

```bash
CUDA_VISIBLE_DEVICES=1 python test.py configs/p3former/p3former_2xb1_3x_dso.py work_dirs/p3former_2xb1_3x_dso/epoch_36.pth --cfg-options test_dataloader.dataset.dataset.ann_file=dso_infos_test_cetran.pkl
```

## 2026-08-15: 2xb1 SemanticKITTI config; DSO 24-class test commands

SemanticKITTI on both of this machine's GPUs (batch 1 per GPU, effective batch 2 — same
recipe as 1xb2, ~half the per-GPU memory and wall-clock):

```bash
CUDA_VISIBLE_DEVICES=0,1 bash dist_train.sh configs/p3former/p3former_2xb1_3x_semantickitti.py 2
```

DSO 24-class run — held-out test split (2,625 frames; One-North Route 2 Day + the two rural
Ubin routes). Without the `--cfg-options` override, test.py evaluates the val split:

```bash
CUDA_VISIBLE_DEVICES=1 python test.py configs/p3former/p3former_2xb1_3x_dso.py work_dirs/p3former_2xb1_3x_dso/epoch_36.pth --cfg-options test_dataloader.dataset.dataset.ann_file=dso_infos_test.pkl
```

## 2026-08-14: DSO class-set revision (24 classes)

Spec (of the DSO support that this revises): [docs/superpowers/specs/2026-08-05-dso-dataset-design.md](docs/superpowers/specs/2026-08-05-dso-dataset-design.md).
Plan: [docs/superpowers/plans/2026-08-05-dso-dataset.md](docs/superpowers/plans/2026-08-05-dso-dataset.md).

The DSO class definitions changed (new names; e.g. road→Paved Road, fence→Other Barrier,
net-fence→Perimeter Barrier). Training now covers **24 classes** instead of 16:

- **Things (train 0–8):** car, bicycle, motorcycle, truck, bus, person, rider, **traffic-sign**
  (raw 19), **traffic-cone** (raw 20) — signs/cones carry real instance ids (~17.6 and ~4.2 per
  frame) and are now things; the loader keeps their instance bits (`DSO_THING_RAW_IDS`
  gained 19, 20).
- **Stuff (train 9–23):** paved-road, unpaved-road, sidewalk, building, window, perimeter-barrier,
  other-barrier, overhead-bridge, gate, pole-like-object, drain, terrain, trunks, vegetation,
  obscurant (ascending raw id).
- **Ignored (→ 24):** Noise (0), **Stop (17)** and **Others (28)** — reserved as future OOD classes
  — Sky (29) and Water Body (30) — 2D-only — Unlabelled (255).

Head is now 25-way (`num_classes=25`, `cls_channels=(256,256,25)`); pkls/splits unchanged. **Old
16-class checkpoints are incompatible — DSO must be retrained** (same commands as 2026-08-06, in the
[setup record](docs/experiments/2026-08-05-setup-and-commands.md); smoke-verified: 19.6 GB at batch
2, so the 4xb1 A5000 OOM situation is unchanged). Committed on `dso-dataset`, merged into
`ood-baselines`.

Caveat for eval: many traffic-cone instances are below the `min_num_points=50` PQ cutoff
(~40 pts/instance on average), so cone PQ reflects only the larger instances — standard
SemanticKITTI convention, left as is.

Update: the 24-class 1xb2 run OOM'd mid-epoch-3 in the thing-mask loss (~27 GB allocation
spike on instance-dense frames — signs/cones roughly double the thing masks; the run also
shared GPU 0 with a ~15 GB job). Use the 2-GPU batch-1 config instead (same effective
batch 2, ~half the per-GPU activations):

```bash
CUDA_VISIBLE_DEVICES=0,1 bash dist_train.sh configs/p3former/p3former_2xb1_3x_dso.py 2
```

## 2026-08-12: Point-level OOD baselines (MSP / MaxLogit / ODIN / Energy)

Spec: [docs/superpowers/specs/2026-08-12-ood-baselines-design.md](docs/superpowers/specs/2026-08-12-ood-baselines-design.md).
Plan: [docs/superpowers/plans/2026-08-12-ood-baselines.md](docs/superpowers/plans/2026-08-12-ood-baselines.md).

Post-hoc OOD scoring from the aux semantic branch; OOD classes = raw 52 (other-structure) + 99
(other-object); raw 0/1 (unlabeled/outlier) excluded. It was built on the branch `ood-baselines`.

```bash
CUDA_VISIBLE_DEVICES=0 python test.py configs/p3former/p3former_8xb2_3x_semantickitti_ood.py checkpoint/semantickitti_val_62.6.pth
```

Results (val, 4071 scans, official checkpoint; PQ table unchanged at 62.63;
476.8M ID / 9.4M OOD points = 1.94% OOD):

| method         | AUROC | AP    | FPR@95 |
| -------------- | ----- | ----- | ------ |
| MSP            | 87.48 | 16.29 | 43.45  |
| MaxLogit       | 91.28 | 40.28 | 39.98  |
| ODIN           | 90.87 | 32.42 | 40.70  |
| Energy         | 91.59 | 43.71 | 39.98  |
| Entropy        | 88.57 | 24.70 | 42.91  |
| Group MSP      | 90.11 | 17.17 | 36.89  |
| Group MaxLogit | 91.28 | 40.28 | 39.98  |
| Group ODIN     | 33.45 | 1.30  | 93.68  |
| Group Energy   | 91.51 | 41.97 | 39.96  |
| Group Entropy  | 90.55 | 24.32 | 36.50  |
| GN MSP         | 68.69 | 12.01 | 89.41  |
| GN MaxLogit    | 89.75 | 36.29 | 45.16  |
| GN ODIN        | 89.02 | 13.17 | 40.55  |
| GN Energy      | 89.93 | 37.70 | 45.17  |
| GN Entropy     | 68.68 | 10.88 | 89.41  |

- ODIN = temperature-scaled MSP (T=1000, ε=0 per docs/others/baselines/OOD_Baseline.pdf); Energy
  uses T=1. Higher score = more OOD everywhere.
- Smoke test: add
  `--cfg-options test_dataloader.dataset.dataset.ann_file=semantickitti_infos_mini.pkl` (20-scan
  mini pkl generated from the val infos).
- Unit tests: `tests/test_ood_scores.py`, `tests/test_ood_eval.py`, `tests/test_ood_metric.py`.

## 2026-08-05: Validate pretrained checkpoint on SemanticKITTI val

Checkpoint: `checkpoint/semantickitti_val_62.6.pth` (official release, reference PQ 62.6 on val).

```bash
CUDA_VISIBLE_DEVICES=1 bash dist_test.sh configs/p3former/p3former_8xb2_3x_semantickitti.py checkpoint/semantickitti_val_62.6.pth 1
```

Results (4071 val scans, ~6.5 min on one RTX 6000 Ada, ~1.2 GB GPU memory):

| PQ    | PQ†   | RQ    | SQ    | mIoU  | PQ_things | PQ_stuff |
| ----- | ----- | ----- | ----- | ----- | --------- | -------- |
| 62.63 | 66.25 | 72.42 | 76.17 | 66.77 | 69.36     | 57.74    |

- Matches the reference PQ 62.6 for this checkpoint.
- Use `bash`, not `sh` (script uses bash-only `${@:4}`; Ubuntu's `sh` is dash → "Bad substitution").
- `CUDA_VISIBLE_DEVICES` picks the GPU; `PORT=...` overrides the default 29500 if the port is busy.
- Logs and results go to `work_dirs/p3former_8xb2_3x_semantickitti/`.
