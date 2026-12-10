# Offline analysis tools (`tools/`)

These tools read test.py logs, the logit dumps, or the feature samples; the center/boundary tools also read the annotation PLYs, which they never write. Only `extract_point_features.py` and `fit_occuq_gmm.py` run the model. Each tool's module docstring lists its inputs, its outputs and a run command.

- `make_dso_hierarchy_variants.py`: generates the `configs/p3former/hier/` configs. They cover every set partition of the six base groups plus one split hierarchy, 203 hierarchies in 17 batches, on the Cetran split.
- `summarize_hierarchy_ablation.py LOG... --family group|gn`: prints the per-hierarchy Δ vs flat and `improvement` = mean ΔAUROC + mean ΔAP − mean ΔFPR@95, with an optional `--plot`. It refuses `--family gn` on sweep logs.
- `sweep_bipartitions.py DUMP_DIR...`: scores random two-group class partitions from the logit dumps.
  - Several directories are evaluated as one split; the test dump plus the Cetran dump equal `dso_infos_test_cetran.pkl`.
  - Use `--backend torch --device cuda:N` for the large splits.
  - Its GN MSP / GN Entropy rows are approximate, so don't rank the GN family from it.
  - `--subsets singletons` (or a JSON list of subsets) scores explicit splits instead of random ones, e.g. all 24 single-class splits. It requires `--out-dir`, so the random sweep's `bipartitions/` is never overwritten.
- `plot_ood_score_distributions.py DUMP_DIR`: plots ID vs OOD Group-MSP densities per group.
- `divided_mass.py [--backend torch --device cuda:N]`: for every split scored by the sweeps (`bipartitions*/`, `singletons*/`), histograms the divided mass m = min(P_A, P_B) from the logit dumps, and flat MSP's u = 1 − max p. It writes `divided_mass/`:
  - `histograms.npz` and one `<set>.tsv` per set, holding the divided shares, precision, selectivity, δ95 and the joined metric deltas at each δ;
  - `flat.tsv`, `robust.tsv` and `rho.tsv`;
  - `summary.md`, with consistency checks against the sweep logs and the float32-tie section.

  It takes ~7 min on a GPU.
- `plot_divided_mass.py [DIVIDED_DIR] [--threshold δ] [--top N]`: writes `bubble_singletons_<δ>`, `bubble_robust_<δ>` (top N ≤ 10 keyed by rank) and `rho_vs_threshold` into `divided_mass/`.
- `extract_point_features.py CONFIG CKPT --ann PKL --out-dir DIR [--check-dump LOGITS_DIR]`: runs the model once on a GPU (~25 GB) and saves weighted per-frame samples of `pe_features`, the semantic classifier's input, together with the positional embedding.
  - Per frame it keeps up to 64 ID points per class and 512 OOD points.
  - It refuses a non-empty `--out-dir`.
  - Every frame checks that the captured features reproduce the logits (`feat @ W^T`).
  - `--check-dump` also compares the sampled points' logits, labels and OOD flags with a logit dump.
  - Large outputs go on `/mnt/sandisk` (`features_{cetran,test}`).
- `ood_class_resemblance.py [--k 10] [--reference SET] [--chunk N] [--out-dir DIR]`: kNN resemblance of the OOD samples to each ID class, plus per-split statistics. It writes `resemblance/` (`profile_*`, `splits_*`, `placement.tsv`, `rho.tsv` and `summary.md`).
  - Per class: r_OOD, r_ID and the contrast.
  - Per split: R_A, E_A, the feature-divided shares and the literal placement test.
  - A class with no ID samples in a set is left out of that set's bank and reported as NaN, not 0.
  - `--reference test_cetran` measures every set against the Test + Cetran bank.
- `plot_ood_class_resemblance.py [RES_DIR] [--space full|appearance]`: the profile, feature-bubble and hypothesis figures.
- `plot_feature_tsne.py [--space full|appearance]`: a t-SNE of the feature samples, with one fixed colour per class (`CLASS_COLOURS`) and OOD in black.
- `fit_occuq_gmm.py CONFIG CKPT --features head|pe --out FILE [--check N] [--from-sums PATH] [--limit N]`: runs the model over the training split on a GPU (~15–30 min) and fits OCCUQ's one Gaussian per ID class. `--limit N` stops after N frames, for smoke runs. The details are in `architecture/ood-pipeline.md`.
- `compare_occuq_grouping.py --pe DIR --a SEED_DIR... --c SEED_DIR... --out REPORT.md`: reads logs only. It compares the OCCUQ runs with the 33 robust splits of `divided_mass/robust.tsv`. Every score is reduced to a single-score improvement against the mean of the flat MSP, Energy and Entropy rows, and each variant gets a verdict per set against the best split: `better`, `worse` or `too close to call`.
- `center_boundary/center_boundary.py [--workers N] [--limit N] [--resamples 1000] [--skip-accumulate] [--out-dir DIR]`: the center/boundary analysis (Part A). It lists the 33 robust splits from the six sweep logs. For every frame of the Test and Cetran dumps it checks the dump against its PLY, measures each point's 3D distance to the nearest point of another label (boundary when under 0.5 m), and bins the scores of flat MSP, flat Energy and each split's g = min(P_A, P_B), in float64. Its statistics are in `center_boundary/center_boundary_stats.py`, which has no command line. It writes `<dump-root>/center_boundary/` (`work_dirs/p3former_2xb1_3x_dso_ood_dump/center_boundary`, a link to `/mnt/sandisk`):
  - `hist.npz`, `splits.tsv` and `meta.json`;
  - `metrics.tsv` (AUROC, AP, FPR@95, KL and J per set, score and subset), `bootstrap.tsv` (ΔAUROC and ΔJ, center minus boundary, with block-bootstrap intervals and the set verdict) and `verdict.tsv`;
  - `samples/`, one sidecar per sample frame;
  - `checks.md`, to read first: a FAIL stops the reading of the results.

  The full run takes ~10 min with 16 workers, on the CPU. `--limit 20 --out-dir <another folder>` is a smoke run; without `--out-dir` it replaces the full run's outputs. `--skip-accumulate` redoes the tables from the `hist.npz` of an earlier run with the same splits and limit. It refuses an output folder under `data/`, the data root, its annotation tree or the targets of `data/`'s links.
- `center_boundary/plot_center_boundary.py [CB_DIR]`: the figures `plots/<set>/<NN>_<score>`, `summary` and `profile`, as PNG and PDF, and `summary.md`. ~20 s. `CB_DIR` defaults to the analysis' output folder, here and in the next two tools.
- `center_boundary/export_center_boundary.py ply [CB_DIR]`: writes `ply/`, one folder per sample frame with 36 PLY views (`000_gt`, `001_region`, `002_flat-msp`, then one per split, coloured TP / FP / TN / FN at τ95), plus `views.tsv` and `folders.csv`; ~5.2 GB in ~15 s. It refuses a non-empty `ply/`. The viewer is `view_class_frames.py` on `origin/mac-visualization`; the module docstring has its command.
- `center_boundary/build_center_boundary_site.py [CB_DIR]`: writes `site/`, the private website: the page and `decode.js` (copied from `center_boundary/site/`), `manifest.json`, the PNGs and one base64 frame file per sample frame. It refuses a non-empty `site/`. Claude publishes the folder with the Artifact tool, in parts of at most 64 MB.
