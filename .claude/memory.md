# Servers

The repo is cloned on three servers, A, B and C. Work out which one a session runs on before running anything on a GPU or using a machine path. The working directory usually tells; the GPU names from `nvidia-smi --query-gpu=name --format=csv,noheader` settle it.

| Server | Working directory | GPUs |
| --- | --- | --- |
| A | `/home/khoadv/projects/OOD_PanSeg_3D/P3Former_OOD` | 2× NVIDIA RTX 6000 Ada Generation |
| B | `/home/<user>/khoadv/projects/OOD_PanSeg_3D/P3Former_OOD` | 4× NVIDIA H200 |
| C | `/home/users/<user>/projects/OOD_PanSeg_3D/P3Former_OOD` | none on the login node, which has no `nvidia-smi` but has `/opt/pbs`; Tesla V100-SXM2-32GB inside a PBS job |

If nothing matches, this is a new machine: ask the user, then add it here without its address.

`environment.md` and `machine-resources.md` describe A; on B and C, the sections below take their place. Results can differ slightly between servers, since the GPUs differ and B runs a newer torch, so compare numbers made on the same server.

The repo is public, so login addresses (hosts, IPs, users, jump hosts) stay out of it. Claude's auto-memory on A has them; elsewhere, ask the user.

## A: the main workstation

- Interpreter, hardware, disk and long jobs: see `environment.md` and `machine-resources.md`.
- A holds every dataset, checkpoint and result. `tools/copy_to_server.sh` copies them to B and C.
- In Claude Code's shell, `LD_LIBRARY_PATH` breaks `ssh`: run `env -u LD_LIBRARY_PATH ssh ...`, and the same for `rsync`.

## B: a 4× H200 server

- Interpreter: `~/anaconda3/envs/p3former/bin/python`. It has torch 2.0.1+cu118 instead of the pinned 1.10.1+cu111, which has no kernels for the H200 (sm_90); mmcv, mmdet, mmdet3d and mmengine are the pinned versions. The `DOCs.md` entry of 2026-10-07 has the commands that built it. On 2026-10-08 it imported and saw the GPUs; no train or eval run with it has been checked yet.
- Clone: `~/khoadv/projects/OOD_PanSeg_3D/P3Former_OOD`. The data copied from A is in `~/khoadv/projects/OOD_PanSeg_3D/store`, symlinked into the clone.
- Disk: `/home` has ~2.2 TB free and `/` only ~8 GB. There is no `/mnt/sandisk`; put large outputs in the store.
- The login account is shared with other projects: keep everything under `~/khoadv/`.
- GPU jobs run as on A: check `nvidia-smi`, pick a GPU with `CUDA_VISIBLE_DEVICES`, and start long jobs with `nohup setsid`.
- Copied from A on 2026-10-08: the core tier of `copy_to_server.sh` (DSO data and pkls, the DSO checkpoint, small result logs). The SemanticKITTI and analysis tiers are not there. Copies run at ~2.8 MB/s through a relay.

## C: a PBS cluster with V100s

- The login node has no GPU. GPU work runs only as PBS jobs submitted with `qsub`, never with `CUDA_VISIBLE_DEVICES` or `nohup` on the login node. A job keeps running after the session ends; `qstat -u $USER` lists it. The PBS commands are in `/opt/pbs/bin`, which a non-login shell may not have on `PATH`.
- The user can submit to `v100q` and `aimcq`, not to `a100q` or `h100q`. The nodes: three with 8× V100-SXM2-32GB and one with 4, plus an 8× A100 node that was offline on 2026-10-08. Walltime is at most 100 h. The V100 is sm_70, which the pinned torch supports.
- The user's job header:

  ```bash
  #!/bin/bash
  #PBS -N <job name>
  #PBS -q v100q
  #PBS -l select=1:ncpus=40:ngpus=1:mem=256gb
  #PBS -l walltime=99:00:00
  #PBS -P 20260103
  #PBS -j oe
  #PBS -o <absolute path of the log>
  cd "$PBS_O_WORKDIR" || exit $?
  ```

  `~/Trash/gpu_check.pbs` is a 5-minute job that checks the GPU.
- Interpreter: `~/miniconda3/envs/p3former/bin/python`, with the pinned stack. On 2026-10-08 it imported on the login node; no GPU job has used it yet.
- Clone: `~/projects/OOD_PanSeg_3D/P3Former_OOD`. The data copied from A is in `~/projects/OOD_PanSeg_3D/store`, symlinked into the clone.
- Disk: `/home/users` is NFS shared with the compute nodes, with ~129 TB free. It compresses, so `du` shows the 128 GB store as ~79 GB; `du --apparent-size` matches A. `/scratch` (BeeGFS) exists only on the compute nodes. There is no `/mnt/sandisk`; put large outputs in the store.
- Copied from A on 2026-10-08: the core tier, verified identical to A.

# Point-cloud preview images

How the center/boundary preview of 2026-10-23 was drawn (https://claude.ai/artifact/KE5f11F3LkBBuCexGQfKsU, private to its owner). Its scripts are in `work_dirs/center_boundary_preview/` on C, which git ignores: `explore.py` finds the OOD objects, `render.py` draws the PNGs, and both import `common.py`. Run them from the repo root with the p3former interpreter: `python work_dirs/center_boundary_preview/render.py work_dirs/center_boundary_preview work_dirs/center_boundary_preview/img`. The full run's website of 2026-10-26 (https://claude.ai/artifact/MJnh72uxFnceydtoGv1Seb, also private to its owner) follows this preview: its page draws the same three views and colours on canvases, from the files that `tools/center_boundary/build_center_boundary_site.py` builds out of the sample sidecars. `docs/experiments/2026-10-26-center-boundary.md` describes it.

- **Choosing frames.** Use the labels only, never the scores. Group the OOD points (raw 17 and 28) into objects by joining points closer than 0.6 m (`cKDTree.query_pairs`, then `scipy.sparse.csgraph.connected_components`). Pick frames whose largest object is big and within about 15 m of the sensor, one from test and one from Cetran.
- **Three views per frame.** Each view is drawn once per colouring with the same geometry, so a page can flip between them.
  - *3D close-up*: the points of a square window of side 2h around the object (h = 8 m for one object, 10 m for two), at all heights. An orthographic camera looks from the sensor toward the object, 25° down. With θ = atan2(cy, cx) and φ = 25°: forward f = (cos θ cos φ, sin θ cos φ, −sin φ), right r = f × ẑ normalised, up u = r × f. Plot (p·r, p·u) and draw the farthest points first (largest p·f), so near points cover far ones. The limits are the 0.5–99.5th percentiles of the horizontal coordinate and the 0.5–99.8th of the vertical one, padded by 3%.
  - *Top close-up*: the same window from above, x to the right and y up. Points are sorted by z so higher points are drawn on top. A black triangle marks the sensor, with a 2 m scale bar.
  - *Whole frame*: ±45 m around the sensor from above, with a dashed square for the close-up window and a 10 m scale bar.
- **Drawing.** Use the Agg backend and one axes filling the figure: `plt.figure(figsize=(px / 200, px / 200 * aspect), dpi=200)`, `fig.add_axes([0, 0, 1, 1])`, `ax.scatter(x, y, c=rgb, s=s, marker='o', linewidths=0)`, equal aspect, axes off, `fig.savefig(path, facecolor='white')`. White matches Open3D's default background in `view_class_frames.py`. Widths and marker sizes: whole frame 1400 px with s = 0.25, top close-up 1100 px with s = 1.6, 3D close-up 1300 px with s = 1.2. One frame takes 15–20 s on C's login node, and a PNG is 0.5–1.2 MB.
- **Colours.** ID #2CA02C, OOD #1A5FD0, ignored #BDBDBD. Boundary: ID #FF8C00, OOD #D61AD6. Prediction errors: FP #E41A1C, FN #E6AB02. A point is boundary when a point with another label lies within 0.5 m in 3D. The labels are the 24 ID classes, one OOD label and ignored; the distance comes from one `cKDTree` per label.
- **Page.** One HTML page shows the PNGs side by side; clicking one enlarges it, and `[` and `]` flip the colouring. Claude Code's Artifact tool publishes the page with the PNGs as files next to it.
