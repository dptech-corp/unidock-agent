# Population search and receptor guidance

Run `ud2 --version` before using a new option. The feature list distinguishes
builds that share a version number. A CPU build supports receptor guidance
during ordinary docking. Population search requires the CUDA grid backend.
The Python launcher requires a compatible `ud2` executable on PATH for these
options. Its Python extension fallback cannot run them.

## Population search

Start with the [launcher example](../examples/receptor_guidance/screen.yaml).
Replace the receptor, ligand library and box center, then run
`unidock2 docking -cf screen.yaml -o poses.sdf`. This example needs no bias
provider. The ordinary Monte Carlo search remains the default.

Set `Settings.task: screen`, `Settings.search_mode: free` and
`Settings.population_search: diverse`. Use randomized, unconstrained starts,
a positive `Advanced.opt_steps` and no torsion library. The launcher uses
`Advanced.use_tor_lib`, while the engine uses `Advanced.tor_lib`.
Do not pass selected poses. Check for the `population_search` feature.

The first generation minimizes one randomized pose per slot with grid BFGS.
`Advanced.exhaustiveness` sets the population width. In population mode,
`Advanced.mc_steps` counts **additional generations** from 1 to 20.
Each local solve has two limits. `opt_steps` limits BFGS iterations and
`population_evaluations` limits joint energy and gradient evaluations
(default 61, range 2–512), including the first evaluation and rejected trials.

| Width | Additional solves per generation |
|---:|---:|
| 512 | 336 |
| 1024 | 624 |
| 2048 | 1200 |

- `diverse` selects up to 48 parents in increasing grid-energy order from
  the last generation. It excludes candidates less than 1.6 Å heavy-atom
  RMSD from a selected parent, using fixed atom correspondence in the receptor
  frame. This separation is independent of final pose clustering.
- `score` selects parents by energy without the separation test.
- `random` uses new starts without parent selection.

With parents available, the next generation reoptimizes the parents,
perturbs copies sampled from them and adds fresh starts. Unfilled parent
slots become random starts. Each new solution competes with a single slot
in a rotating archive. The lower energy wins. The full-width archive goes
through analytic rescoring, clustering, refinement, filtering and final
scoring. The engine log reports solve and evaluation counts, selected
parents, exhausted budgets and nonfinite solutions.

Population mode accepts no bias, atom-only `align`, `receptor_hbond` or
`receptor_cation_pi`. Position bias and template ring rows are unsupported
in this search. A CUDA build must have GPU bias enabled for guided runs.

## Engine input and stages

The [native example](../examples/receptor_guidance/engine.yaml) works with
`ud2 engine.yaml` after you supply the enriched DMS files, pocket center and
corresponding site labels. The residue labels and coordinates are synthetic.
Check protonation and explicit hydrogens. No template molecule is required.
The receptor and ligand annotations must refer to the actual DMS particles.

The high-level launcher can also forward a `bias` block when a compatible
bias provider is installed. Its interface uses `bias_type` and `bias_k`
where native YAML uses `type` and `k`. Use native YAML directly when supplying
your own annotated DMS files. Check the following engine features.

| Feature | Purpose |
|---|---|
| `bias_stages` | Explicit stage switches, including false values |
| `refinement_bias_k` | Independent refinement weight |
| `receptor_hbond` | A single named receptor donor and hydrogen |
| `receptor_hbond_auto` | Automatic donor hydrogens or a receptor acceptor |
| `receptor_hbond_multi` | A list of receptor H-bond sites |
| `receptor_cation_pi` | Receptor cations and ligand rings |

The stage controls apply to the external potential. Native Vina terms remain active.

| Engine bias option | Default | Effect |
|---|---|---|
| `search` | true | Include the potential in global search and its local solves. |
| `rescore` | follows search | Apply the potential in CUDA grid analytic rescoring before clustering. |
| `refinement` | true | Apply the external potential in analytic refinement. |
| `refinement_bias_k` | inherits k | Set an absolute nonnegative weight. Zero removes the external reward while native refinement can still run. A false refinement flag takes precedence. |
| `ranking` | true | Add the base-weight external energy to the native pose sort key. |

Set `ranking: false` to order the surviving pool by `vina_pose_score` alone.
Keep CNN rescoring disabled to retain this order. Biased search, clustering and
filtering can still change which poses survive. The external potential is
reported as `ud2_bias_energy` at the base weight, even with ranking disabled.
It is excluded from the reported Vina pose score and affinity. The written
first pose supplies the intramolecular reference for the affinity calculation.

Both receptor modes support 1–8 distinct sites. Each site contributes
`−120 × k × w`, where `w` is its strongest candidate weight between zero and
one. The default `aggregation: sum` adds the best reward at each site.
`aggregation: max` uses only the strongest site. Exact ties share gradients.
A required candidate table must exist even if empty. Ligands with no eligible
partners for a site receive zero reward there.

## Receptor hydrogen bonds

In `bias.type: receptor_hbond` choose a single `donor`, a single `acceptor`
or a list of `sites` as in the native example. Each list entry names one heavy
atom and role. Use `aggregation` only with a list.

| Receptor selector | Ligand DMS table | Meaning |
|---|---|---|
| `donor: "A:12:SER:OG:HG"` | `ud2_hbond_acceptor` | Pin the named bonded receptor H. |
| `donor: "A:12:SER:OG"` | `ud2_hbond_acceptor` | Consider the donor's bonded hydrogens automatically. |
| `acceptor: "A:14:ASN:OD1"` | `ud2_hbond_donor` | Match a ligand donor to the receptor acceptor. |

Each table has one column, `atom_id INTEGER PRIMARY KEY`, containing global
ligand DMS heavy-atom IDs. Supply chemically eligible acceptors. For ligand
donors provide typed N or O atoms with bonded explicit H. Mixed roles require
both tables. Automatic donors use the native cone approximation for eligible
rotatable groups on either side. Fixed groups use explicit H positions.
Several hydrogens on a donor compete for one reward. Normal final placement
of mobile ligand H remains available with receptor guidance.

The weight multiplies three smooth gates. The donor–acceptor gate is one at
2.7–3.2 Å and zero at or outside 2.2–4.5 Å. The hydrogen–acceptor gate is one
at 1.7–2.2 Å and zero at or outside 1.2–3.5 Å. The angular gate rises from zero
at 100° to one at 145° in the negative cosine of the D–H–A angle.

### Select poses by explicit geometry

For a complete pool of ten native V2000 records per ligand, run the following
from the directory containing your inputs and output folder.

```sh
python -m unidock_processing.cli.select_poses \
  --poses poses/*.sdf --ligand-dms ligands.dms --receptor-dms receptor.dms \
  --sites-yaml engine.yaml --output-dir selected
```

The selector requires a zero box penalty, D–A ≤3.5 Å, H–A ≤2.5 Å and D–H–A
≥140° with the explicit H coordinates. It requires distinct ligand heavy
partners on **one pose**. The soft search potential does not enforce that
assignment. By default all listed sites must qualify, including with `max`.
To accept fewer, put `bias.min_contacts` in a separate selector job with the
same `bias.sites`. This option is invalid in native engine input.

`best_vina.sdf` contains the lowest pose score per ligand. `qualified.sdf`
contains the lowest pose score among qualifying poses, with misses recorded
in `selection.csv`. Ties use the original pose index. Both files retain that
index and record original affinity fields under `ud2_original_*`. Each
selected winner's affinity is recalculated from rounded exported energies
and the DMS torsion count. Use the original engine files for exact native values.
The selector requires all ten original ranks. Fewer poses can survive an
energy window or clustering, so verify pool completeness before selection.

## Receptor cation-pi

Replace the native example's entire bias block with this one for cation–π guidance.

```yaml
bias:
  type: receptor_cation_pi
  sites:
    - cation: "A:10:LYS"
    - cation: "B:25:ARG"
  aggregation: max
  k: 0.04
  refinement_bias_k: 0.01
  ranking: false
```

Use standard cationic LYS or ARG. The center is NZ for LYS and the mean of NE,
NH1 and NH2 for ARG. Supply the ligand table
`ud2_cation_pi_atoms(ring_row INTEGER, pos INTEGER, atom_id INTEGER, PRIMARY KEY(ring_row, pos))`.
Number rings consecutively from zero across the merged DMS. For each neutral
five- or six-membered aromatic ring, list the global atom IDs in cyclic order
with consecutive positions starting at zero.

For centroid distance `d`, lateral offset `b` from the ring normal (both in Å)
and acute angle `θ` to that normal, the weight is
`exp(−0.5 ((d − 4.3)/0.9)² − 0.5 (b/1.5)²) cos² θ`.
Both faces count. Coincident centers and degenerate normals give zero reward.
The H-bond postselector does not evaluate cation–π contacts.
