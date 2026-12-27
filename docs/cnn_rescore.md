# CNN pose rescoring

This optional docking step selects poses within each ligand using the five published gnina 1.0 models
(Apache 2.0, bundled under `unidock_processing/cnn_rescore/weights`). By default the highest raw CNN ensemble score ranks first.
Set `Settings.cnn_ranking: blend` to combine CNN and engine scores.

## Enable

    unidock2 docking ... --cnn_rescore            # or  Settings: cnn_rescore: true  in the YAML

Requirements: `torch` and, for the GPU gridder, `molgrid` in the interpreter that runs the stage. The scorer that a
docking run starts by itself runs on `cuda:<gpu_device_id>`, so it needs a CUDA build of torch and a GPU. The CPU is
used only by a `rescore.py` that you start yourself with `--device cpu`, either on a docked SDF or as a resident scorer
(below), which docking runs then use. `torch` comes with `unidock-agent` (the conda package depends
on `pytorch` in every build; the CPU package pins the CPU build).

The GPU Conda recipe installs Triton, CUDA molgrid 0.5.5 and Open Babel 3.1 automatically.
Open Babel supplies a shared library required by molgrid. Atom types still come from the DMS tables.
On CUDA, the default `auto` gridder tests one small molgrid input at startup and uses
PyTorch if molgrid is missing or the probe fails. CPU scoring uses PyTorch.

An older driver can load molgrid but fail when the first kernel runs. For an unsupported PTX error,
set `UD2_CNN_GRIDDER=torch` before starting the scorer or follow the
[source build instructions](installation.md#4-optional-libmolgrid-source-build)
in a separate environment. To check the CUDA path, use the [single-pose test](installation.md#51-packages-and-start-up).

Two ways to run it:
- **Resident scorer (recommended when docking many ligands or many runs):** start once,
  `python unidock/unidock_processing/cnn_rescore/rescore.py --serve` (from the repository root) in an interpreter that has
  torch. It loads the five networks once and listens on
  `/tmp/ud2_cnn_<user>.sock` (`UD2_CNN_SOCKET` to change). Every docking run then rescores through it. Stop it with Ctrl-C or SIGTERM.
- **Per-run process (fallback):** when no server answers, the runner starts `rescore.py` itself in the current
  interpreter, which has torch (and molgrid, if built); set `UD2_CNN_PYTHON` only to run the stage in
  another interpreter. Every run then pays for interpreter start, CUDA context and
  model loading on top of the scoring.

Precision: fp16 autocast by default. `--precision fp32` on the server, or `UD2_CNN_PRECISION=fp32` for the per-run process, restores the
reference numbers.

### Automatic inference and gridding

The default `--backend auto` tries fused Triton inference for the five bundled
networks on Linux with NVIDIA compute capability 8.0 or newer, cuDNN and FP16.
It uses PyTorch for CPU, FP32, custom weight directories and older GPUs.
Start the resident scorer from the repository root and check the startup log
for the selected gridder and backend.

```bash
python unidock/unidock_processing/cnn_rescore/rescore.py --serve
```

| Component | CLI | Environment | Python argument | Choices |
|---|---|---|---|---|
| Inference | `--backend` | `UD2_CNN_BACKEND` | `Scorer(backend=...)` | `auto`, `torch`, `triton` |
| Density grids | `--gridder` | `UD2_CNN_GRIDDER` | `Scorer(gridder=...)` | `auto`, `torch`, `molgrid` |

The environment sets CLI defaults, including for per-run processes. Restart
an existing server to change either option. Explicit choices require that
implementation to work. For example, `--backend torch --gridder molgrid` keeps
the same gridder when comparing against fused inference.

In auto mode, the scorer compares all five networks' logits with PyTorch at
startup and on the first real batch of each size, using the same density tensor.
If Triton cannot load or compile, or the check differs, the scorer logs a
warning and uses PyTorch for the rest of the process. Batches larger than 693
poses use PyTorch directly to avoid 32-bit indexing overflow. CUDA memory
errors propagate. Leave the batch at 64 for screening. The first use compiles
kernels, so reuse a server for repeated jobs. For a small one-off run,
`--backend torch` avoids compilation.

This path shares input pooling across the five networks and fuses operations
around cuDNN convolutions. It uses cached weights for inference, so leave the
loaded networks in evaluation mode and restart after a weight change.
Ranking and SDF fields are unchanged. Grid generation can shift close scores.
Keep the same gridder, checkpoints, precision and batch sizes when comparing
inference backends. The first-batch check cannot guarantee identical rounding
on every input and CUDA library version.

### Repeated batches on multiple GPUs

Run one resident scorer per GPU. Each server handles one request at a time, so give every
worker its own Unix socket. The following example starts the first server from the repository root.

```bash
export CUDA_VISIBLE_DEVICES=0
export UD2_CNN_SOCKET="${TMPDIR:-/tmp}/ud2_cnn_${USER}_gpu0.sock"
python unidock/unidock_processing/cnn_rescore/rescore.py --serve "$UD2_CNN_SOCKET" --device cuda:0
```

Wait for the server to report that the models are loaded. In a second shell, repeat the two
`export` commands and run the docking batches with `Hardware.gpu_device_id` set to `0`.
For a second worker, change the visible GPU to `1` and the socket suffix to `gpu1.sock`
in both shells. Each process sees only one GPU, so its local device index stays `0`.
The docking log reports `CNN rescoring via server` when the worker uses the resident models.

### Overlap screening batches on one GPU

With a resident server from this checkout running as above, use one command per visible GPU.

```bash
unidock2 screen_batches --retry-pool 48 batch01.yaml batch02.yaml batch03.yaml
```

Each docking YAML needs a prepared receptor DMS, one ligand SDF with unique nonempty titles,
and its own output SDF. Set `task: screen`, `search_mode: free`, `cnn_rescore: true`,
`cnn_ranking: raw`, `num_pose: 1`, `ff_minimize_steps: 0` and local `gpu_device_id: 0`.
Leave docking plugins disabled. Two CPU processes prepare batches and take turns using
the GPU. Allow CPU capacity for both processes during startup.

The raw CNN checks grid coverage before inference. If any pose exceeds the grid,
the worker redocks just the affected ligands together, using their original SDF input
order, seed and clustering cutoff. It requests 48 poses per affected ligand by default.
The retry pool must exceed `rescore_pool`. The worker replaces each affected pool
with the first `rescore_pool` fitting poses in engine index order. Unaffected
poses stay in place. The CNN scores the complete batch once, preserving FP16 batch order.

Each job publishes its output atomically after verifying one raw-CNN winner per input.
A missing winner, insufficient replacements or a lost server stops the job and leaves
its previous output intact. Other jobs already in progress may finish independently.
The regular `unidock2 docking` command retains its existing failure behavior.

### Rescore existing pose pools across different receptors

For a redocking dataset with many small SDFs and prepared DMS files, use
`run_many` from a Python script. CPU workers prepare independent requests while a
single scorer in the parent process evaluates them in input order. This only
rescores existing poses. To dock and rank screening batches, use `screen_batches` above.

Prepare a CSV with one row per request and columns `sdf`, `ligand_dms`,
`receptor_dms` and `out`. Supply the complete pre-CNN pose pool as `sdf` and
the matching enriched DMS files. Use a distinct output path for each row and
keep the inputs independent of all outputs.

```python
import csv

from unidock_processing.cnn_rescore.pipeline import Request, run_many
from unidock_processing.cnn_rescore.rescore import Scorer


def main():
    scorer = Scorer(device="cuda:0")
    with open("requests.csv", newline="") as manifest:
        jobs = (Request(row["sdf"], row["ligand_dms"], row["receptor_dms"], row["out"])
                for row in csv.DictReader(manifest))
        for job, stats in run_many(jobs, scorer, workers=5, prefetch=10, keep=1):
            print(job.out_path, stats["n_written"])


if __name__ == "__main__":
    main()
```

`prefetch` bounds the number of requests in flight, including the current
request. Each holds its input records and typed atoms in host memory. Reduce
it for large SDFs. The GPU batch size is still 64 poses by default. Requests
never share inference batches. Set `keep=None` to write all ranked poses.

By default the first error stops iteration. With `report_outside_grid=True`,
an out-of-grid raw request instead yields a metrics dictionary containing
only `outside_grid`, mapping ligand names to rejected pose indices. Check for
that key before reading `n_written`. That request leaves its output untouched
and later requests continue. Other failures still raise. The iterator does
not run docking retries.

## What it does

1. Types every atom from the enriched DMS files (engine Vina type + aromatic flag -> gnina atom class; receptor
   aromatic carbons from the standard residue templates).
2. Paints each pose into a 28-channel density grid (23.5 A cube, 0.5 A, exactly libmolgrid's Gaussian profile, verified to
   2e-5 against it) and scores it with the five networks; the pose score is the mean probability that the pose is within 2 A.
3. Within each ligand, the default sorts by decreasing raw CNN score. Explicit blend ranking uses
   `-z(vina_pose_score) + 1.5 z(cnn)`. Both modes write the tags `ud2_cnn_pose_score`, `ud2_cnn_blend_score`, `ud2_cnn_rank`. All other tags, including `ud2_pose_index` (the
   engine's order), are kept, so the engine ranking can always be recovered.

## Pose count

The engine keeps a re-ranking pool of `max(rescore_pool, num_pose)` cluster representatives (Advanced.rescore_pool,
default 10), sorts it with its pose pass and writes the first `num_pose`. The CNN stage re-ranks what is written, so
with the stage on the runner has the engine write the whole pool and the stage writes back only the first `num_pose`
of each ligand after the reorder (`rescore.py --keep K`, or `keep` in a server request). By default, asking for one pose yields the
highest-scoring CNN pose with every tag the engine wrote for that pose; the batch files in `unidock2_output/` still hold the
whole shortlist. The affinity label of a promoted pose keeps the engine's definition: it is referenced to the intra
energy of the engine's rank-1 pose, as Vina does for every non-top pose. With the stage off, `num_pose` reaches the
engine unchanged.

For a free-docking screen that should save the highest raw CNN score per ligand, use:

```yaml
Advanced:
  refine_top_k: 32
  num_pose: 1
  rescore_pool: 10
Settings:
  cnn_rescore: true
```

With this configuration, CUDA grid docking clusters at **0.5 Å**, then refines up to 32 representatives
per ligand selected by lowest analytic search energy. After filtering and pose scoring, the runner sends
up to ten candidates to the CNN and writes the top one. A positive `refine_top_k` expands to cover larger
requested pools. The cutoff depends on the requested final count (`num_pose: 1`), even when the engine writes a
larger pool. Requesting multiple poses, using blend ranking, or skipping CNN rescoring keeps the **1.0 Å**
default. Set `Advanced.rmsd_limit` explicitly to override either default.

The scorer reads the engine's temporary batch SDFs, ranks candidates by the ensemble output before rounding
and writes up to `num_pose` records per ligand to the final SDF. Exact ties retain engine file order.
Raw mode raises an error if a ligand cannot be CNN-scored. With `cnn_rescore: false`, ordinary unbiased docking returns the lowest `vina_pose_score`.

## Skips and failures

- Explicitly requesting `cnn_ranking: raw` with CNN enabled raises an error for docking modes that require engine order. Omitting the ranking allows those modes to skip rescoring.
- Template / covalent (constraint) docking runs: skipped, engine order kept.
- Biased runs (an enabled bias plugin: `bias: template_sdf` or `--bias_template_sdf`): skipped, the engine order of the
  bias-aware pose pass is kept and `num_pose` reaches the engine unchanged (`Plugin.keeps_engine_order`).
- In blend mode, a ligand with a pose extending beyond the 11.75 A grid half-edge (about 40+ heavy atoms, stretched): that ligand keeps
  the engine order and gets no CNN tags; a warning names it.
- Failure of the stage (missing torch, no enriched DMS, `molgrid` failing at run time, or `molgrid` missing under
  `UD2_CNN_GRIDDER=molgrid`): the engine SDF is left as written and the error is raised. Under the default `auto` gridder
  a missing or incompatible molgrid falls back to the torch gridder during startup.
