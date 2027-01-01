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

Population search accepts no bias, atom-only `align`, one receptor term,
or receptor hydrogen bonds plus one receptor ring term. Position bias and
template ring rows are unsupported. A CUDA build must have GPU bias enabled
for guided runs.

## Engine input and stages

The [native example](../examples/receptor_guidance/engine.yaml) works with
`ud2 engine.yaml` after you supply the enriched DMS files, pocket center and
corresponding site labels. The residue labels and coordinates are synthetic.
Check protonation and explicit hydrogens. No template molecule is required.
The receptor and ligand annotations must refer to the actual DMS particles.

For a single term use `bias.type` and `bias.k` in native YAML with annotated DMS files.
The corresponding optional launcher fields are `bias.bias_type` and
`bias.bias_k`. Check `unidock2 docking --help` for launcher options and
`ud2 --version` for engine support.

| Feature | Purpose |
|---|---|
| `bias_stages` | Explicit stage switches, including false values |
| `refinement_bias_k` | Independent refinement weight |
| `receptor_hbond` | A single named receptor donor and hydrogen |
| `receptor_hbond_auto` | Automatic donor hydrogens or a receptor acceptor |
| `receptor_hbond_multi` | A list of receptor H-bond sites |
| `receptor_cation_pi` | Receptor cations and ligand rings |
| `receptor_pi_pi` | Receptor and ligand aromatic rings, including the paired mode |
| `receptor_combined` | Add receptor H-bond and one ring term in one search |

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

Each receptor term supports 1–8 distinct sites. Each site contributes
`−120 × k × w`, where `w` is its strongest candidate weight between zero and
one. The default `aggregation: sum` adds the best reward at each site.
`aggregation: max` uses only the strongest site. Exact ties share gradients.
A required candidate table must exist even if empty. Ligands with no eligible
partners for a site receive zero reward there.

## Combined receptor guidance

Replace the entire `bias` block of the native example with the following
synthetic example. Check for `receptor_combined` in `ud2 --version` first.
Use exactly one `receptor_hbond` term and one `receptor_cation_pi` or
[`receptor_pi_pi`](#receptor-pi-pi) term in either order. The π–π pairing
also requires the `receptor_pi_pi` feature. Each term requires its own
`sites` list and finite nonnegative `k`. The launcher accepts the same
`terms` list with a compatible provider. Omit top-level `type`, `k`, `sites`
and template settings. Duplicate keys and per-term stage switches are errors.

```yaml
bias:
  search: true
  rescore: true
  refinement: true
  ranking: false
  terms:
    - type: receptor_hbond
      sites: [{donor: "A:12:SER:OG"}]
      aggregation: sum
      k: 0.04
      refinement_bias_k: 0.01
    - type: receptor_cation_pi
      sites: [{cation: "A:10:LYS"}, {cation: "B:25:ARG"}]
      aggregation: max
      k: 0.02
      refinement_bias_k: 0.006
```

Each term aggregates its own sites (`sum` by default). The engine always
adds the two energies and their gradients, including on shared ligand atoms.
A term with no eligible partners contributes zero. Supply the required
tables for both terms in the same ligand DMS. The example requires
`ud2_hbond_acceptor` and `ud2_cation_pi_atoms`.

In native engine YAML an omitted `refinement_bias_k` inherits that term's
`k`. A launcher provider may fill in different defaults. To replay a
launcher job, copy its generated engine block including all stage switches
and weights. A zero refinement weight
disables just that term in refinement. Global `refinement: false` disables
both external rewards during refinement. With `ranking: false`, both rewards
are excluded from the final pose sort. Each output pose reports the base-weight
`ud2_hbond_bias_energy` and either `ud2_cation_pi_bias_energy` or
`ud2_pi_pi_bias_energy` along with their sum `ud2_bias_energy`. SDF rounding
can change the displayed sum by 0.001 kcal/mol.
A high reward alone does not establish that both contacts meet a geometric cutoff.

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

## Receptor pi-pi

Check for `receptor_pi_pi` in `ud2 --version`. To guide π–π contacts alone,
replace the native example's `bias` block with this synthetic example.

```yaml
bias:
  type: receptor_pi_pi
  sites:
    - aromatic: "A:11:PHE"
      geometry: auto
  aggregation: sum
  k: 0.02
  refinement_bias_k: 0.006
  ranking: false
```

Each `aromatic` selector names one `CHAIN:RESID:RESNAME` in the enriched
receptor DMS. Use PHE, TYR, TRP or neutral HIS. HIS requires one explicit
ring N–H and one acceptor nitrogen. Both fused TRP rings compete for one
site reward. The engine rejects missing, ambiguous or degenerate sites.
Supply the same [`ud2_cation_pi_atoms`](#receptor-cation-pi) ligand table
as for cation–π. Each row identifies one atom in a neutral five- or
six-membered aromatic cycle. A ligand without a listed ring earns zero
π–π reward. The table itself is required even when empty.

Set `geometry` separately for each residue. The default `auto` keeps
the stronger of `parallel` and `t_shaped` for each ring pair. Restricting
the geometry enables only that component. Both faces are equivalent.
The best ligand ring wins at each site. `sum` adds those site rewards and
`max` keeps only the strongest. The H-bond selector does not test π–π
geometry. Check both contacts on the same exported pose when both matter.

### Contact weight

Let `x` point from the receptor ring centroid to the ligand ring centroid
and let `n` and `m` be their unit normals. With lengths in Å, define
`d = |x|`, `L = (x·n)²`, `R = (x·m)²` and `q = (n·m)²`. The parallel
component favors a 3.95 Å centroid distance with 1 Å of lateral slip.
The T-shaped component favors 5 Å and allows either ring to present its face.

```text
B = d² − (L + R)/2
P = q² exp(−0.5 [((d − 3.95)/0.60)² + ((B − 1)/2.5)²])
T = (1 − q)² exp(−0.5 [((d − 5)/0.65)² + (d² − max(L,R))/1.35² + min(L,R)/1.60²])
t = clamp((d − 2)/1.1, 0, 1)
w = t² (3 − 2t) max(P,T)
```

A disabled component is zero. The overlap factor suppresses reward at
distances of 2 Å or less and reaches one at 3.1 Å. A degenerate ligand
normal gives zero. The engine differentiates both centroid and normal
changes and averages gradients at exact ties. The external reward
`−120 × k × w` guides sampling. Evaluate contact geometry independently
of the energy.

### Pairing with a receptor hydrogen bond

For a joint search use a single `bias` block. This synthetic example
requires `ud2_hbond_acceptor` and `ud2_cation_pi_atoms` in the same ligand
DMS. Check for both `receptor_combined` and `receptor_pi_pi` in the build.

```yaml
bias:
  search: true
  rescore: true
  refinement: true
  ranking: false
  terms:
    - type: receptor_hbond
      sites: [{donor: "A:12:SER:OG"}]
      k: 0.04
      refinement_bias_k: 0.01
    - type: receptor_pi_pi
      sites: [{aromatic: "A:11:PHE", geometry: parallel}]
      k: 0.02
      refinement_bias_k: 0.006
```

Search and analytic rescoring use the two base weights. Refinement uses
the absolute weights set on each term. With CNN disabled the engine orders
the surviving poses by `vina_pose_score`. Guidance can change that pool.
The SDF reports `ud2_hbond_bias_energy` and `ud2_pi_pi_bias_energy` at the
base weights, plus `ud2_bias_energy` for the total.
