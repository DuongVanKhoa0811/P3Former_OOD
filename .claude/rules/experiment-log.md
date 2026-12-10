# Experiment log and reference documents

- `DOCs.md` is the experiment log, newest first, below a standing "Setup and commands" section. Read the relevant entry before re-running an experiment.
- Each experiment gets a concise entry, `## YYYY-MM-DD: <title>` (`YYYY-MM-DD to YYYY-MM-DD` when it ran over several days). In this order it holds: links to the spec and the plan when they exist, what was run and why, the key command, the headline result table, two to four bullets with the conclusions, and the link to the full record. Add a new entry at the top, right below "Setup and commands".
- When the full record is long (more than about 40 lines: every command, run scripts, job or crash history, per-set or per-seed tables), it goes to `docs/experiments/<entry date>-<slug>.md`, and the `DOCs.md` entry keeps the summary and links to it.
- Design specs and plans are in `docs/superpowers/`.
- The baseline papers are in `docs/others/baselines/`, and the OOD hyperparameters come from `OOD_Baseline.pdf`.
