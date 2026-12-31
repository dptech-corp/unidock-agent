# Uni-Dock2 features: the engine, the core package and the plugins

This page lists what each layer of Uni-Dock2 supports and which features need something installed besides the
`unidock-agent` conda package. It describes engine version 0.4.6 and the plugin layout of the reorganised tree.

Uni-Dock2 has three layers:

| layer | what it is | how you reach it |
|---|---|---|
| engine | the C++/CUDA docking engine, `unidock/unidock_engine` | the `ud2` binary with a YAML file, or the pybind11 module `unidock_engine.api.python.pipeline` |
| core package | `unidock_processing`: receptor and ligand preparation, the runner, the CNN stage, the CLI | `unidock2 docking`, `unidock2 protein_prep`, `UnidockProtocolRunner` |
| plugins | features that need a second molecule or a chemical annotation: a template pose, a core atom map, a covalent residue | a YAML block named after the plugin, `--<plugin>_*` CLI options (the template plugin also has `--reference_sdf_file_name` and `--core_atom_mapping_dict_list`), or `UnidockProtocolRunner(plugins=[...])` |

## 1. What needs installing

| feature | where it lives | install |
|---|---|---|
| free docking, re-docking, screening, score-only | engine + core | `unidock-agent` |
| CNN rescoring (`--cnn_rescore`) | core | Every build includes PyTorch. The GPU Conda recipe also installs CUDA molgrid 0.5.5 and Open Babel 3.1. A docking run starts the stage on CUDA. For CPU scoring, start a resident scorer with `--device cpu`. |
| energy decomposition (`--decomp`) | engine | included |
| torsion-library sampling ranges | engine + core | included |
| receptor preparation from a PDB | core | included fallback: MDAnalysis + PDBFixer + AmberTools `tleap`. `fepfixer` is used instead when it is on PATH; it is not a declared dependency. |
| FF minimisation (`--ff_minimize_steps` > 0) | engine + core | needs `utop` (unitop) or `tleap` on PATH when the receptor goes through fepfixer; `tleap` comes with `ambertools_stable`, `utop` is not a declared dependency |
| template (constraint) docking | **template plugin**, built into the core | included |
| covalent docking | **covalent plugin**, built into the core | included |
| position bias and aromatic-ring bias (alignment to a template pose) | **external bias plugin = the `ud2align` package** | install `ud2align` separately inside the unidock-agent environment |
| MCS-tree workflow (`tree_align`, `scheduled_docking`) | external `atom_mapper` package; it drives the template plugin | install atom_mapper separately; it also needs `numba` and `rustworkx`, which `unidock-agent` does not depend on |

Only the bias feature needs a plugin package. Template and covalent docking are plugins too, but they ship in the core
wheel and are always registered.

A source install puts `ud2` inside site-packages (`unidock_engine/api/python/bin/ud2`), not on PATH: add that
directory, or a CMake build's `bin/`, to PATH before running `unidock2 docking`. The `unidock-agent` conda package
links `ud2` into `$PREFIX/bin`.

## 2. The engine

### Backends and entry points

- **CPU** (default build, OpenMP) and **CUDA** (`-DUSE_CUDA=ON`). A given pose scores the same on both; the
  searches differ (random streams, receptor maps on CUDA), so the written poses can differ. The CPU engine gives the same output on a re-run only at `ncpu: 1`.
- **`ud2 <config.yaml>`**: the binary reads one YAML file with the blocks below. `ud2 --version` prints the engine
  version.
- **pybind11 pipeline** (`run_docking_pipeline`): keyword arguments for a subset of the binary's parameters. It has no
  `inner_box`, `angular_hbond`, weight blocks, grid settings, `rng_period`, `ncpu`, `tor_prec` / `box_prec`,
  `ligand_dms` / `protein_dms` or ring bias; torsion-library sampling is `use_tor_lib`, and it adds
  `constrained_atom_indices`. It runs the tasks `screen`, `score` and `mc`. Unsupported tasks, search modes,
  bias names and invalid FF modes raise `ValueError`. The binary and pipeline share the search presets and
  constraint policy below. Since 0.4.6 the module reports `__version__`.

### Tasks (`Settings.task`, `ud2` binary)

| task | what it runs |
|---|---|
| `screen` (default) | the full search: Monte Carlo + local optimisation, clustering, the pose pass, output |
| `score` | scores the input pose only (exhaustiveness 1, no search, 1 pose) |
| `optimize` | local optimisation of the input pose when final BFGS is enabled |
| `mc` | Monte Carlo without local optimisation, with clustering |
| `randomize` | random starting poses only, no clustering |

`benchmark_one` is unimplemented and returns a nonzero exit code.

### Search (`Settings.search_mode` and the `Advanced` block)

For randomized CUDA grid screening in free mode, `Settings.population_search`
can replace the default MC loop with generations of local solves. See
[population search and its evaluation budget](population_search.md#population-search).

| `search_mode` | CUDA exhaustiveness / mc_steps | CPU exhaustiveness / mc_steps |
|---|---|---|
| `fast` | 128 / 20 | 64 / 20 |
| `balance` (default) | 256 / 30 | 128 / 30 |
| `detail` | 512 / 40 | 256 / 40 |
| `free` | supplied values | supplied values |

Every mode except `free` overwrites `exhaustiveness` and `mc_steps`. Both routes
honor an explicit nonnegative `opt_steps` in all modes.

| key (`Advanced`) | meaning |
|---|---|
| `seed`, `exhaustiveness`, `randomize`, `mc_steps` | Monte Carlo search |
| `opt_steps` | local optimization steps per Monte Carlo step. The default of −1 uses the largest atom count in each batch. |
| `refine_steps` | local refinement after the search (default 5) |
| `refine_top_k` | Set `0` to skip final BFGS or `-1` to refine every cluster representative. A positive limit (default 32) applies to CUDA grid search and selects the lowest analytic search energies per ligand, expanding to at least `max(num_pose, rescore_pool)`. Setting `refine_steps: 0` always disables final BFGS. |
| `rmsd_limit`, `energy_range`, `num_pose` | clustering and the output window |
| `rescore_pool` | how many clustered poses the pose pass re-ranks before writing `num_pose` (default 10) |
| `tor_lib` | restrict torsion sampling to the torsion-library ranges (`ud2_torsion_ranges`) |
| `use_grid`, `grid_spacing`, `grid_margin` | receptor grid maps for the CUDA search (on by default, 0.375 A, 8 A); the final scores are analytic |
| `ff_minimize_steps`, `ff_minimize_mode`, `ligand_dms`, `protein_dms` | force-field minimisation after the search (0 = off; mode 0 internal coordinates, 1 Cartesian) |
| `cluster_atom_indices` | per-ligand atom subsets for the clustering RMSD |
| `rng_period` | ensemble runs: conformers of one ligand share random subsequences |
| `tor_prec`, `box_prec` | CUDA initialization uses these to discretize torsions (default 0.3 rad) and center coordinates (default 1 Å). Each precision must be finite and positive, and the bin count must fit in a signed 32-bit integer. |

On CPU, the orientation spiral restarts for each ligand. The random seed for
each chain is `(seed + 1000 × slot) mod 2³²`, where `slot` is the zero-based
chain index across the batch. Changing the batch order can therefore change
the random translations, torsions and subsequent Monte Carlo moves.

`Hardware`: `ncpu`, `gpu_device_id`. `Inputs`: `ligand_dms_full`, `receptor_dms_full`. `Outputs`: `dir`.

### Box (`Settings`)

- `center_x/y/z` must be finite. Each `size_x/y/z` must give a finite, positive width at that center.
- `inner_box` is a finite, nonnegative edge length in Å. Zero disables it by default.
  A positive value defines a box for the ligand's heavy-atom centroid, clipped to the docking box.
  For randomized free docking, CPU and CUDA translate each ligand to its sampled centroid
  after torsion and rotation updates. The search penalizes excursions outside this box.
  Filtering keeps only poses inside it if any qualify. The benchmark protocol uses 10 Å.
- Without an inner box, randomized starts leave a margin of one ligand radius of gyration
  on each side. If that leaves no space along an axis, the start uses the midpoint
  on that axis. The usual wall penalty still applies.
- `constraint_docking`: no translation or rotation of the ligand root (set by the template and covalent plugins);
  both routes then turn `randomize` off for `task: screen`.

### Scoring

A Vina-form function with these terms: `gauss1`, `gauss2`, `repulsion`, `hydrophobic`, `hbond`, `intra`, `elec`
(with `elec_charged_scale`), `polar_env`, `arom_contact` and `torsion_strain`.

- **Three weight sets**, each with compiled defaults and each overridable key by key in `Settings`:
  - `score_weights`: the search (fitted set)
  - `rescore_weights`: the pose pass, which orders the output poses (`vina_pose_score`)
  - `affinity_weights`: the reported affinity (`vina_affinity_score`, plain Vina weights)

  All three sets are logged at start.
- **Angular hydrogen bonds** (`Settings.angular_hbond`, on by default): the hbond term is weighted by the D-H...A
  angle.
- **Torsion strain** from the `ud2_torsion_penalties` rows that ligand preparation writes (amides, esters, anilides,
  aryl carbonyls, biaryls, sulfonamides and others).
- **Energy decomposition** (`Settings.decomp`): per-atom and per-residue terms that sum to `vina_pose_inter`, the
  inter part of `vina_pose_score`.

### Bias terms

The native engine accepts prepared DMS annotations and a top-level `bias`
block. See [receptor hydrogen bonds](population_search.md#receptor-hydrogen-bonds)
and [cation–π guidance](population_search.md#receptor-cation-pi) for the
site definitions, required tables and build capabilities.

- **Template block:** `bias: {type: no | pos | align, k: <weight>, ring: {k, s, d0}}`. `Advanced.bias` and `Advanced.bias_k`
  are still read as aliases, with a deprecation warning.
- **Engine requirements:** engine >= 0.4.5 for the block, >= 0.4.6 for ring rows. An older engine ignores the bias
  silently, so the Python side refuses to run a biased job on it.
- **Atom position bias:** Gaussian (`pos`) or alignment (`align`) wells at template positions, read from the
  `ud2_bias` table.
- **Aromatic-ring bias:** parallel stacking of query rings on template rings, from the `ud2_ring_bias` and
  `ud2_ring_bias_atoms` tables. It applies under `align` only. Defaults are k 30, s 3, d0 1.
- **Stages and ranking.** The engine accepts separate search, analytic rescore,
  refinement and ranking controls. With `ranking: false` it sorts by
  `vina_pose_score` alone. The default includes the bias in the sort key.
  The SDF reports the external energy separately as `ud2_bias_energy`.
- **Hydrogens.** With angular scoring enabled, receptor guidance preserves
  normal ligand donor-H placement. Template bias and fixed-root docking
  retain the input hydrogens.

### Inputs and outputs

- **Inputs:** DMS files only.
  - Core tables: `particle`, `bond`, `nonbonded_param`, `ud2_atom_props`, `ud2_molecules`, `ud2_atom_aromatic`,
    `ud2_torsions`, `ud2_root_atoms`, `ud2_torsion_ranges`, `ud2_torsion_penalties`, `ud2_formal_charges`, `ud2_bond_stereo`, `ud2_sdf_properties`,
    `ud2_metadata`, and the FF tables.
  - Extension tables come through a table-reader registry: `ud2_bias`, `ud2_ring_bias`. An extension table that is
    missing switches its feature off.
- **Outputs:** one SDF per batch. The main tags are:
  - scores: `vina_pose_score`, `vina_affinity_score`, `vina_binding_free_energy`, `vina_inter`, `vina_intra`
  - diagnostics: `ud2_pose_index`, `ud2_torsion_strain_raw`, `ud2_polar_env_*`, `ud2_arom_contact_raw`
  - with `decomp`: the `atom_*` and `residue_*` decomposition tags, `vina_pose_inter` / `vina_pose_intra` /
    `vina_pose_penalty` and, with FF parameters, `atom_ff_*`
  - with FF parameters: the `ff_*` energies
  - biased runs: `ud2_bias_energy` and `ud2_ring_bias_raw`

## 3. The core package (`unidock2`)

### Commands

- `unidock2 docking` runs preparation, the engine and the optional CNN stage. It takes options or a YAML file
  (`-cf`).
- `unidock2 protein_prep` prepares a receptor DMS once, for reuse.

### What the runner does

1. **Receptor preparation.**
   - A DMS that already carries `ud2_atom_props` is used as is.
   - A PDB goes through fepfixer, then through utop whenever it is on PATH (without utop, through tleap only when FF
     parameters are needed), or through the PDBFixer + tleap fallback, which always adds FF parameters.
   - A PDB receptor with FF parameters then gets the residue-by-residue analysis (Vina types from connectivity if that
     analysis fails). A DMS receptor, or one without FF parameters, is typed for Vina from connectivity.
   - **Known problem:** on the fepfixer + utop route the residue-by-residue analysis currently writes Vina types onto
     the wrong atoms when a non-protein residue comes before protein atoms in the atom order. Prepare the receptor with
     `unidock2 protein_prep` and dock against the DMS.
   - fepfixer's hydrogen placement is not deterministic. To compare runs, prepare the receptor once and reuse the
     DMS.
2. **Ligand preparation.**
   - Each SDF becomes a DMS, with atom typing, the torsion tree and the torsion-library ranges.
   - Scoring annotations are added: torsion penalties and aromatic atoms.
   - GAFF2 parameters are added only when FF minimisation is on.
3. **The engine run** uses `ud2` on PATH, then a binary in the engine package, then the pybind11 pipeline.
   Plugin YAML blocks merge by field. Conflicting values for the same field are rejected.
   Use the search policy hook for intentional changes to core settings.
   Both routes receive the per-ligand clustering indices and the logical CUDA device ID
   within the visible device set. See [docking flow](docking_flow.md) for search budgets and backend differences.
4. **The CNN rescoring stage** (optional).
   - It ranks the pool by the raw gnina pose-CNN ensemble score. Set `Settings.cnn_ranking: blend` to combine CNN and engine scores.
   - It keeps up to `num_pose` poses per ligand. With CNN enabled, the engine supplies up to `max(num_pose, rescore_pool)` candidates.
   - It is skipped for constraint, template, covalent and biased runs, which keep the engine order.
   - It runs in the current interpreter; `UD2_CNN_PYTHON` selects another.

### `unidock2 docking` options

| option | YAML | meaning |
|---|---|---|
| `-r`, `-l`, `-lb` | `Required: receptor, ligand, ligand_batch` | receptor (PDB or DMS), one ligand (SDF or DMS), a text file of ligand SDFs |
| `-c x y z` | `Required: center` | box centre; without `-c` the YAML centre is used |
| `-o` | `Preprocessing: output_docking_pose_sdf_file_name` | output SDF |
| `-cf` | | the YAML file |
| `--decomp` | | energy decomposition |
| `--cnn_rescore` | `Settings: cnn_rescore` | CNN rescoring stage |
| `--refine_top_k N` | `Advanced: refine_top_k` | CUDA grid refinement limit per ligand (default 32, 0 skips final BFGS, -1 refines all) |
| `--ff_minimize_steps N` | | FF minimisation steps (default 0 = off) |

YAML-only settings:
- `Advanced`: exhaustiveness, randomize, mc_steps, opt_steps, refine_steps, num_pose, rescore_pool, rmsd_limit,
  energy_range, seed, use_tor_lib
- `Hardware`: n_cpu, gpu_device_id
- `Settings`: box_size, task, search_mode, cnn_ranking (`cnn_rescore` also has a CLI flag)
- `Preprocessing`: preserve_receptor_hydrogen, temp_dir_name (`output_receptor_dms_file_name` is read by `protein_prep`;
  docking ignores it)

The CLI and the runner do not expose `inner_box`, `angular_hbond` or the weight blocks. Those exist only in the
engine YAML: runner runs use the compiled weights, angular hbonds on, and no inner box.

## 4. The plugins

Plugins are found through the `unidock2.plugins` entry-point group, a built-in list (template, covalent) and a list of
known external plugins (bias -> `ud2align.plugin:BiasPlugin`).

- **A missing plugin:** if a configuration uses a plugin that is not installed (a `bias:` block or a `--bias_*`
  option without ud2align), the run stops with an error that names the package.
- **Plugin hooks:** each plugin can add a YAML block and CLI options. It can edit the receptor builder before
  preparation and add per-ligand hooks to the ligand builder. It can write extra DMS tables, set engine settings
  (`constraint_docking`) and add an engine YAML block. It can also post-process the output.

### Template plugin (built in): constraint docking on a mapped core

- **What:** the ligand's core, mapped to a reference pose, is placed on the reference coordinates and held there.
  - The ligand root stays where it is placed.
  - The core's rotatable bonds are frozen, and the engine runs with `constraint_docking` on.
  - The core map is either computed (RDKit MCS against the reference) or given per ligand.
  - The box centre defaults to the reference centre when the run gives (0, 0, 0).
- **Enable:**
  - YAML: `template: {template_docking: true, reference_sdf_file_name: ref.sdf, core_atom_mapping_dict_list: [...]}`
  - CLI: `--template_docking --reference_sdf_file_name ref.sdf [--core_atom_mapping_dict_list JSON]`
  - API: `UnidockProtocolRunner(template_docking=True, reference_sdf_file_name=..., core_atom_mapping_dict_list=...)`
  - The old `Preprocessing:` keys still work, with a deprecation warning.
- **atom_mapper** builds an MCS tree over a series and docks it parent by parent through this plugin, with
  `atom_mapper_align=True` for its own rotatable-bond rule. atom_mapper itself is a separate package (section 1).
- **No CNN stage:** template runs keep the engine order.

### Covalent plugin (built in): covalent docking

- **What:** the ligand SDF carries the receptor residue atoms it is bonded to, with the properties
  `covalent_atom_indices`, `covalent_atom_names`, `covalent_residue_names`, `covalent_residue_indices` and
  `covalent_chain_indices`.
  - The plugin removes those dummy atoms and roots the ligand at the anchor.
  - It hands the anchor, bond-start and bond-end receptor atoms to the receptor builder. The receptor-side
    residue edit is reached only by the builder's full receptor analysis, which the runner does not call, so in a
    runner run the receptor is not modified.
  - The engine runs with `constraint_docking` on.
- **Enable:**
  - YAML: `covalent: {covalent_ligand: true, covalent_residue_atom_info_list: [[chain, resname, resid, atom], x3]}`
  - CLI: `--covalent_ligand --covalent_residue_atom_info_list JSON`
  - API: `UnidockProtocolRunner(covalent_ligand=True, covalent_residue_atom_info_list=...)`
  - The old `Preprocessing:` keys still work, with a deprecation warning.
- **No CNN stage:** covalent runs keep the engine order.

### Bias plugin (the `ud2align` package): alignment to a template pose

`ud2align` is external and is not included in this repository. Install it separately inside the unidock-agent
environment.

- **What:** a soft bias that pulls query atoms toward the positions of a template ligand. Unlike template docking,
  the search stays free.
  - **Aligners** pair query and template atoms:
    - `zalign` (default): element, charge, and bond and ring environment
    - `hbond`: hydrogen-bond donors and acceptors
    - `hbond_charge`: H-bond + formal charge
  - **Ring bias** (`ring_bias`, default off): adds the aromatic-ring term, pairing every query aromatic ring with
    every similar template ring.
  - By default each ligand is first moved to the template centroid (`translate`).
  - Each ligand's pose order uses the bias-aware pose pass (section 2), and the CNN stage is skipped.
- **Enable, inside a docking run:**
  - YAML: `bias: {template_sdf: tmpl.sdf, aligner: zalign, bias_k: 0.05, bias_type: align, ref_atom_indices: [...], ring_bias: false, ref_ring_indices: [...], translate: true}`
  - CLI: `--bias_template_sdf`, `--bias_aligner`, `--bias_k`, `--bias_type`, `--bias_ref_atom_indices`,
    `--bias_ring`, `--bias_ref_ring_indices`, `--no_bias_translate`
  - API: `UnidockProtocolRunner(..., plugins=[BiasPlugin(template_sdf=..., aligner_name=..., ...)])`
- **Enable, standalone (one template; one or more queries, all aligned in one engine run):**
  - `ud2align-cli -q query.sdf -t template.sdf [-r receptor] -o out.sdf`, with the options `--aligner`, `--topn`,
    `--exhaustiveness`, `--bias-weight`, `--tor-lib`, `--ring-bias` and `--score-only`
  - Python: `perform_mol_align` (no receptor), `perform_dock_align` (with a receptor) and their `_score` variants
- **Engine:** >= 0.4.5 for the bias block, >= 0.4.6 for ring rows.

## 5. Compatibility kept for one release

These older interfaces still work during the transition and print a deprecation warning where noted:

- the runner keyword arguments `template_docking`, `reference_sdf_file_name`, `core_atom_mapping_dict_list`,
  `atom_mapper_align`, `covalent_ligand` and `covalent_residue_atom_info_list`;
- the same keys under `Preprocessing:` in the YAML (warning);
- the engine keys `Advanced.bias` and `Advanced.bias_k` (warning);
- the module `unidock_processing.unidocktools.unidock_protocol_runner`.
