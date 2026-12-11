# Branches

All work is on `main`. On 2026-12-10 `main` was moved forward to `ood-baselines/center-boundary`, and `ood-baselines/occuq` was merged into it. It now holds every line of work that had a branch of its own.

| Branch | State |
| --- | --- |
| `main` | everything: DSO dataset support, the flat OOD baselines, the Group / GN work with its split analyses, the center/boundary analysis and OCCUQ |
| `ood-baselines/flat`, `ood-baselines/grouping`, `ood-baselines/center-boundary`, `ood-baselines/occuq` | the stacked branches of 2026-09-29 to 2026-10-26, kept as they were on 2026-12-10. `main` contains all four; don't commit to them. |
| `dso-dataset` | DSO support, which `main` contains, plus one commit that `main` must not get: `c244581` adds six `ipdb` stops for a training walkthrough, and they halt every train and test run. Never merge this branch into `main`. |
| `duy/ood-baselines` | a collaborator's feature-distance (Mahalanobis) work, forked from the pre-split history at `90af8ea`; not merged |
| `archive/ood-baselines-pre-split` | the old `ood-baselines` as it was before it was split on 2026-09-29 |
| `mac-visualization` (on origin only) | Mac-side viewers for DSO and HD-OOD3D outputs, among them `view_class_frames.py` for the center/boundary PLY samples. Its history shares no commit with `main`. |

- New work goes on `main`, or on a short-lived branch that is merged back into `main`. `DOCs.md`, its records in `docs/experiments/` and the progress log in `.claude/CLAUDE.md` exist once, on `main`.
- A plain `ood-baselines` branch can't exist while any `ood-baselines/*` does: git stores the ref `ood-baselines` as a file and `ood-baselines/*` inside a directory of the same name.
- On GitHub, the ruleset "Restriction for merge and delete" (no deletion, no force-push, pull request required, owner bypass) should target `refs/heads/ood-baselines/**` and `refs/heads/archive/**`.
- `main` is under a pull-request rule too. A direct push by the owner goes through with the bypass, and GitHub answers "Bypassed rule violations for refs/heads/main" (seen on 2026-12-11).
