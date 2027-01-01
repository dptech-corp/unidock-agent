# Uni-Dock2 Docking Flow

A comprehensive reference for the end-to-end molecular docking pipeline,
from raw input files through the C++ engine to final output poses.

---

## Table of Contents

1. [High-Level Overview](#1-high-level-overview)
2. [Input Files](#2-input-files)
3. [Python Preprocessing Layer](#3-python-preprocessing-layer)
   - 3.1 [Classes and Responsibilities](#31-classes-and-responsibilities)
   - 3.2 [Receptor Preparation](#32-receptor-preparation)
   - 3.3 [Ligand Preparation](#33-ligand-preparation)
   - 3.4 [DMS Enrichment Tables](#34-dms-enrichment-tables)
   - 3.5 [Engine Invocation](#35-engine-invocation)
   - 3.6 [Working Directory and Intermediate Files](#36-working-directory-and-intermediate-files)
4. [Intermediate File Formats](#4-intermediate-file-formats)
5. [C++ Engine Entry Points](#5-c-engine-entry-points)
6. [Core Docking Algorithm](#6-core-docking-algorithm)
7. [Scoring Function](#7-scoring-function)
8. [Pose Clustering and Filtering](#8-pose-clustering-and-filtering)
9. [Output Generation](#9-output-generation)
   - 9.1 [SDF Output](#91-sdf-output)
   - 9.2 [Molecule Naming](#92-molecule-naming)
10. [Special Docking Modes](#10-special-docking-modes)
11. [Build System](#11-build-system)
12. [Key Files Reference](#12-key-files-reference)

---

## 1. High-Level Overview

```
┌──────────────────────────────────────────────────────────────────┐
│  USER INPUT                                                      │
│  Receptor: PDB / DMS         Ligands: SDF / DMS                  │
│  Config:   YAML              (box center, size, search_mode …)   │
└───────────────────────────────┬──────────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────────┐
│  PYTHON PREPROCESSING  (unidock_processing)                      │
│                                                                  │
│  1. Receptor topology  →  receptor DMS                           │
│  2. SDF → ligand DMS (antechamber/tleap only for FF minimize)    │
│  3. Ligand topology    →  atom types, torsions                   │
│  4. DMS enrichment: write ud2_* tables                           │
│  5. Generate YAML config for C++ engine                          │
└───────────────────────────────┬──────────────────────────────────┘
                                │
              ┌─────────────────┴──────────────────┐
              ▼                                    ▼
   ┌──────────────────┐               ┌───────────────────┐
   │  ud2 binary       │               │  pipeline.so       │
   │  (subprocess)     │               │  (pybind11)        │
   │  reads YAML →     │               │  direct call →     │
   │  reads DMS        │               │  reads DMS         │
   └────────┬─────────┘               └────────┬──────────┘
            │                                   │
            └────────────────┬──────────────────┘
                             ▼
┌──────────────────────────────────────────────────────────────────┐
│  C++ DOCKING ENGINE                                              │
│                                                                  │
│  run_screening()                                                 │
│    ├── Batch ligands by size / memory                            │
│    └── Per batch: DockTask::run()                                │
│          ├── prepare_vina()      pre-compute vdW radius sums     │
│          ├── run_search()        MC + BFGS  (exhaustiveness N)   │
│          ├── run_cluster()       RMSD-based clustering           │
│          ├── run_refine()        (optional BFGS on clusters)     │
│          ├── run_filter()        top-N by energy_range           │
│          ├── run_place_h()       cone-donor H toward acceptors   │
│          ├── run_score()         rank pool and keep output poses │
│          ├── run_ff_minimize()   optional, on selected poses     │
│          ├── score_final_ff_poses()  final FF and Vina affinity  │
│          └── dump_poses()        write SDF                       │
└───────────────────────────────┬──────────────────────────────────┘
                                │
                                ▼
                   ┌──────────────────────┐
                   │  DMS path output      │
                   │  <name>_N.sdf         │
                   │  (per batch)          │
                   └────────┬─────────────┘
                            │
                            ▼
                   ┌──────────────────────┐
                   │  Python: concatenate  │
                   │  batch SDFs           │
                   │  → unidock2_pose.sdf  │
                   └──────────────────────┘
```

---

## 2. Input Files

### 2.1 Receptor

| Format | Description |
|--------|-------------|
| **PDB** | Standard protein structure. Python layer converts to DMS with `fepfixer` + `utop`/`tleap` when `fepfixer` is on PATH, otherwise via PDBFixer → tleap → msys (Section 3.2). |
| **DMS** | Pre-prepared receptor (SQLite). Skips conversion. Must contain `particle`, `bond` tables. |

### 2.2 Ligands

| Format | Description |
|--------|-------------|
| **SDF** | One or more molecules. RDKit reads them; each gets a unique internal name (`MOL_0`, `MOL_1`, …). Original `_Name` property is preserved for output. |
| **DMS** | Pre-prepared ligand(s) with optional force-field parameters. The engine reads single-ligand or merged multi-ligand DMS (tracked via `ud2_molecules` table). Through the Python layer, a merged DMS given as input is currently converted to a single molecule; the enriched DMS keeps `ud2_molecules`, but its `ud2_atom_props` has no `molecule_id` column, which the engine's merged-DMS reader queries. |

### 2.3 Configuration (YAML)

There are two YAML layers. Users write the **Python-layer YAML**, which
accepts raw PDB/SDF. The Python preprocessing layer then generates the
**C++ engine YAML** internally to invoke the `ud2` binary.

**User-facing YAML** (read by Python `io/yaml.py`):

```yaml
Required:
  receptor: receptor.pdb          # PDB or DMS
  ligand: ligands.sdf             # SDF or DMS
  ligand_batch: null              # text file listing further ligand files, one path per line
  center: [15.0, -3.0, 0.5]

Settings:
  box_size: [22.5, 22.5, 22.5]
  task: screen                    # screen | score | mc
  search_mode: balance            # fast | balance | detail | free
  cnn_rescore: false              # reorder each ligand's poses with the CNN rescorer after docking

Advanced:
  exhaustiveness: 512             # used with search_mode: free (the other modes override it)
  randomize: true
  mc_steps: 40                    # used with search_mode: free (the other modes override it)
  opt_steps: -1                   # -1 = heuristic: (25 + largest atom count in the batch) / 3
  refine_steps: 5
  refine_top_k: 32
  num_pose: 10
  rescore_pool: 10                # cluster representatives re-ranked by the pose pass; num_pose of them are written
  # rmsd_limit: 1.0              # optional override in Å, defaults to 0.5 for raw CNN top 1 and 1.0 otherwise
  energy_range: 5.0
  seed: 1234567
  use_tor_lib: false

Hardware:
  n_cpu: null                     # CPUs for Python preparation (null = all); the engine gets all detected CPUs
  gpu_device_id: 0

Preprocessing:
  preserve_receptor_hydrogen: false   # passed to fepfixer as --custom-protonation-states
  temp_dir_name: /tmp                 # parent of the temporary working directory; kept after the run unless /tmp
  output_docking_pose_sdf_file_name: unidock2_pose.sdf
```

**C++ engine YAML** (read by `ud2`, parsed in `src/config/parse.cpp`; generated by Python layer):

```yaml
Inputs:
  ligand_dms_full: ./ligand.dms       # Enriched DMS input
  receptor_dms_full: ./receptor.dms   # Enriched receptor DMS

Settings:
  center_x: 15.0
  center_y: -3.0
  center_z: 0.5
  size_x: 22.5
  size_y: 22.5
  size_z: 22.5
  task: screen                    # screen | score | mc | randomize | optimize
  search_mode: balance            # fast | balance | detail | free
  constraint_docking: false
  inner_box: 0                    # edge length (Å) of a box the ligand heavy-atom centroid must stay in; 0 = off
  angular_hbond: true
  decomp: false
  # score_weights / rescore_weights / affinity_weights: optional per-term overrides (Section 7.1)

Advanced:
  exhaustiveness: 512             # used with search_mode: free (the other modes override it)
  randomize: true
  mc_steps: 40                    # used with search_mode: free (the other modes override it)
  opt_steps: -1                   # -1 = heuristic: (25 + largest atom count in the batch) / 3
  refine_steps: 5
  refine_top_k: 32
  num_pose: 10
  rescore_pool: 10                # cluster representatives re-ranked by the pose pass; num_pose of them are written
  rmsd_limit: 1.0
  energy_range: 10.0
  seed: 1234567
  tor_lib: false                  # true when the key is absent
  tor_prec: 0.3
  box_prec: 2.0
  cluster_atom_indices: []        # per-ligand custom atom indices
  use_grid: true                  # CUDA receptor maps (Section 7.4)
  grid_spacing: 0.375
  grid_margin: 8.0
  ff_minimize_steps: 0            # 0 = off
  ff_minimize_mode: 0             # 0 = internal | 1 = cartesian
  rng_period: 0                   # 0 = off
  # ligand_dms / protein_dms: override the FF parameter source (default: the two input DMS files)

Hardware:
  ncpu: 10                        # OpenMP threads (default: all detected CPUs)
  gpu_device_id: 0

Outputs:
  dir: ./output

bias:                             # optional template example
  type: "no"                      # "no" disables bias, pos or align selects a template potential
  k: 0.3
  # ring: {k: 30, s: 3, d0: 1}    # template rings under align
```

For [receptor guidance](population_search.md#combined-receptor-guidance),
replace the entire example block. Select `receptor_hbond`,
`receptor_cation_pi` or `receptor_pi_pi` with `bias.type` for one term.
Use `bias.terms` for an H-bond term paired with one receptor ring term.

**Key differences between the two YAMLs:**

| | Python-layer YAML | C++ engine YAML |
|---|---|---|
| Inputs | `Required.receptor` (PDB/DMS), `Required.ligand` (SDF/DMS) | `Inputs.ligand_dms_full` + `Inputs.receptor_dms_full` |
| Center | `Required.center: [x, y, z]` | `Settings.center_x/y/z` (separate keys) |
| Box size | `Settings.box_size: [x, y, z]` | `Settings.size_x/y/z` (separate keys) |
| Torsion lib | `Advanced.use_tor_lib` | `Advanced.tor_lib` |
| Energy range default | 5.0 | 10.0 |
| CPU count | `Hardware.n_cpu` (Python preparation) | `Hardware.ncpu` (the Python layer writes all detected CPUs) |
| Python-only keys | `Required.ligand_batch`, `Settings.cnn_rescore`, `Preprocessing.*` | — |
| Bias | optional launcher `bias` block | top-level `bias:` block (`Advanced.bias` / `Advanced.bias_k` are deprecated aliases) |
| Extra C++ keys | — | `tor_prec`, `box_prec`, `cluster_atom_indices`, `use_grid`, `grid_spacing`, `grid_margin`, `ff_minimize_mode`, `rng_period`, `inner_box`, `angular_hbond`, `*_weights` |

**Search mode presets**

The `ud2` binary and pybind11 pipeline share these presets for each build
backend. A named preset sets the number of trajectories and MC steps.
Every mode preserves an explicit nonnegative `opt_steps`. With the default
`opt_steps: -1`, each batch uses `floor((25 + largest atom count in the batch) / 3)`.

| Mode | exhaustiveness (CPU / CUDA build) | mc_steps |
|------|---------------------|----------|
| fast | 64 / 128 | 20 |
| balance | 128 / 256 | 30 |
| detail | 256 / 512 | 40 |
| free | (user values) | (user values) |

To reproduce a fixed budget, set `search_mode: free` and supply all three
values, for example `exhaustiveness: 512`, `mc_steps: 40`, `opt_steps: 12`.
The Python runner passes these fields through both routes. When calling
the native entry points directly in `free` mode, omitted trajectory and MC
counts default to 128 and 0 in engine YAML and 512 and 40 in pybind11.

Older pybind11 builds used 64 × 30 × 3 for `fast`, 64 × 200 × 5 for
`balance` and 512 × 300 × 5 for `detail`. Use `free` to repeat those
budgets. For constrained searches, the change to initialization is
described in [Constraint docking](#101-constraint-docking).

The Python runner prefers `ud2` on PATH, then checks the engine package for
a binary and finally tries the pybind11 pipeline. Check the `ud2_budget`
log records when comparing builds or backends.
The fallback logs the loaded module path and version. It accepts only
`screen`, `score` and `mc`. Older extensions can terminate the calling
interpreter on native errors. Use the binary for process isolation.

---

## 3. Python Preprocessing Layer

### 3.1 Classes and Responsibilities

| Class | File | Role |
|-------|------|------|
| `UnidockProtocolRunner` | `core/runner.py` (`unidock_protocol_runner.py` is a compatibility shim) | Top-level orchestrator |
| `UnidockReceptorTopologyBuilder` | `unidock_receptor_topology_builder.py` | Receptor preparation and atom-typing (the protocol runner writes the enrichment) |
| `UnidockLigandTopologyBuilder` | `unidock_ligand_topology_builder.py` | Ligand torsion detection, atom-typing, parallel batch processing |
| `UnidockLigandPoseWriter` | `unidock_ligand_pose_writer.py` | Mol-list-based SDF writing: updates coordinates on original RDKit mols for output (used by `unidock_benchmark_runner.py`, not by the protocol runner) |

### 3.2 Receptor Preparation

```
PDB
 ├── fepfixer on PATH:
 │     polymer + water → fepfixer → receptor_structure.dms
 │     utop prm → receptor_parameterized.dms
 │       (without utop: tleap if FF parameters are required, otherwise a
 │        plain copy without FF parameters)
 │     other HETATM residues are rebuilt from the CCD and appended
 │
 └── otherwise:
       strip H and OXT
       PDBFixer (missing atoms/residues), then every CYS is renamed to CYX
       tleap (ff14SB → PRMTOP/INPCRD)
       msys.LoadPrmTop → msys System
       msys.AssignBondOrderAndFormalCharge
       save → receptor_parameterized.dms

receptor_parameterized.dms  (or the user's DMS)
 └── enrich_receptor_dms()  (on a copy: receptor_enriched.dms)
       ├── Assign Vina atom types  (C, N, O, S, H, HD, …)
       └── Write ud2_atom_props table (vina_type per atom)
```

When typing is needed, the runner and `prepare_dms_lightweight` write
`ud2_atom_props` to a new copy in the working directory. They use
`receptor_enriched.dms` when available and a unique name if it already exists.
Use the returned path or `runner.enriched_receptor_dms`.
Full receptor analysis retains particle IDs
when separating protein and cofactor residues. A pre-enriched receptor can
be reused after checking for one compatible Vina type per particle and no
orphan assignments. Use `python scripts/audit_receptor_dms.py FILE.dms`
to inspect an older file. The audit cannot detect same-element swaps or
resolve generic metals.

For fixed-pose scoring with FF minimization disabled, the receptor crop
includes the requested box and every input or selected pose, with an 8 Å
margin. The original box still determines the out-of-box penalty.

### 3.3 Ligand Preparation

```
SDF (one or more molecules)
 │
 ├── RDKit: read molecules, assign _Name
 │
 ├── Per-ligand DMS  (_dms_input_MOL_i.dms)
 │     ├── ff_minimize_steps = 0: build_ligand_dms_minimal()
 │     │     msys + RDKit: coordinates, bonds, Gasteiger charges
 │     │     (FF tables empty; no antechamber, no temp SDF)
 │     └── ff_minimize_steps > 0: temp SDF → build_ligand_dms_from_sdf()
 │           ├── antechamber:  SDF → MOL2 (GAFF2 atom types)
 │           ├── parmchk2:     MOL2 → FRCMOD (missing parameters)
 │           ├── tleap:        MOL2 + FRCMOD → PRMTOP/INPCRD
 │           ├── msys + ParmEd: load PRMTOP → msys System
 │           └── save DMS  (includes FF tables: nonbonded, pair_12_6_es,
 │                          dihedral_trig, exclusion)
 │
 ├── generate_batch_ligand_topology()   [parallel over ligands]
 │     ├── Assign Vina atom types  (internal RDKit-based typer)
 │     ├── Assign FF atom types (GAFF2):
 │     │     • DMS with FF (has_ff: user DMS, or the per-ligand DMS built
 │     │       above): reads GAFF2 types + charges from DMS
 │     │     • no FF DMS, ff_minimize_steps > 0: runs `antechamber -at gaff2`
 │     │     • no FF DMS, ff_minimize_steps = 0 (skip_gaff2): uses placeholder
 │     │       GAFF2 types ('c3') and RDKit Gasteiger charges, skipping
 │     │       antechamber entirely. This ligand step needs no AmberTools in
 │     │       Vina-only docking (the receptor route without fepfixer does).
 │     ├── Identify rotatable bonds → torsion tree
 │     ├── Build root atom set
 │     ├── Match torsion library ranges
 │     └── Aggregate topology summary dict
 │
 └── _produce_enriched_dms()
       ├── single ligand: copy → ligand_enriched.dms, enrich_ligand_dms()
       │   multi-ligand:  merge → ligand_merged.dms, enrich_merged_ligand_dms()
       └── receptor:      copy → receptor_enriched.dms, enrich_receptor_dms()
```

### 3.4 DMS Enrichment Tables

These `ud2_*` tables are written into the DMS SQLite file by Python
and read by the C++ engine:

| Table | Contents |
|-------|----------|
| `ud2_atom_props` | `(atom_id, vina_type, ff_type)` per atom |
| `ud2_torsions` | `(torsion_id, atom_i/j/k/l, dihedral_value, mobile_atoms)` |
| `ud2_torsion_ranges` | `(torsion_id, range_lo, range_hi)` per allowed range |
| `ud2_root_atoms` | `(atom_id)` — root fragment atoms |
| `ud2_metadata` | `(key, value)` — `molecule_name`, `original_name` |
| `ud2_molecules` | `(molecule_id, mol_name, atom_offset, natom)` — merged DMS |
| `ud2_sdf_properties` | `(key, value)` — original SDF tags for round-trip |
| `ud2_formal_charges` | `(atom_id, formal_charge)` — non-zero only |
| `ud2_bond_stereo` | `(bond_p0, bond_p1, stereo)` — V2000 stereo flags; empty in practice (RDKit clears wedge directions on read), and the engine does not write them |
| `ud2_atom_aromatic` | `(atom_id)` — aromatic ligand atoms |
| `ud2_torsion_penalties` | `(atom_i/j/k/l, kind, tolerance, weight_share, class_name)` — torsional-strain quadruples |
| `ud2_bias`, `ud2_ring_bias`, `ud2_ring_bias_atoms` | template position and ring annotations |
| `ud2_hbond_acceptor`, `ud2_hbond_donor` | ligand heavy atoms for receptor hydrogen bonds |
| `ud2_cation_pi_atoms` | cyclic ligand ring atoms for receptor cation–π and π–π guidance |

In a merged DMS the per-ligand tables carry a `molecule_id` column
(`ud2_atom_aromatic`, `ud2_torsion_penalties` and the bias tables are keyed by
global atom ids instead). `ud2_atom_aromatic` and `ud2_torsion_penalties` are
written for a merged DMS and for a single SDF ligand with
`ff_minimize_steps = 0`; for a single SDF ligand with `ff_minimize_steps > 0`
neither is currently written. When they are missing, the corresponding terms
score as zero.

### 3.5 Engine Invocation

`UnidockProtocolRunner._run_engine()` invokes the C++ engine:

1. Write `_ud2_engine_config.yaml` with all parameters + DMS paths
2. `subprocess.run([ud2_bin, _ud2_engine_config.yaml])`
3. `ud2` reads YAML → reads enriched DMS → runs docking → writes SDF per batch
4. Python concatenates `unidock2_output/*.sdf` → `unidock2_pose.sdf`

The pybind11 entry point (`pipeline.so`) also accepts DMS paths directly.

#### Lightweight DMS Preparation (`prepare_dms_lightweight`)

A public helper in `core/dms.py` (also importable from
`unidock_protocol_runner.py`) builds enriched ligand + receptor DMS directly,
without GAFF2 parameterization or throwaway docking.

```python
def prepare_dms_lightweight(sdf_path, receptor_path, working_dir, keep_h_rotors=False) -> (lig_dms, rec_dms)
```

Pipeline:

```
Ligand:
  _build_ligand_dms_minimal()
    → build_molecular_graph(skip_gaff2=True)
    → _enrich_ligand_dms()

Receptor:
  UnidockReceptorTopologyBuilder
    → generate_receptor_topology()
    → analyze_receptor_topology_vina_only()
    → _enrich_receptor_dms()  (in place: a DMS input file is modified;
                               skipped if it is already typed)
```

### 3.6 Working Directory and Intermediate Files

All intermediate files are created under the `working_dir_name` directory
(default: current directory). The exact set of files depends on the input
format and whether force-field minimization is enabled.

#### 3.6.1 DMS Input Path

```
working_dir/
 ├── receptor_enriched.dms        # Copy of the receptor DMS + ud2_atom_props
 │                                  (not written if the input DMS has them already)
 ├── ligand_enriched.dms          # (single ligand) Copy + ud2_* topology tables
 │   OR ligand_merged.dms         # (multi-ligand) Merged DMS + ud2_* tables
 ├── _ud2_engine_config.yaml      # Generated YAML for ud2 binary
 │
 ├── _receptor_atom_info.json     # Temporary: receptor atom types (subprocess; only
 │                                  PDB receptor with FF parameters; deleted after use)
 │
 │   (SDF ligands, per ligand:)
 ├── _dms_input_MOL_0.sdf         # (ff_minimize_steps > 0) temp single-mol SDF
 ├── _dms_build__dms_input_MOL_0/  # Per-ligand DMS build dir:
 │     ├── _dms_input_MOL_0.dms     #   per-ligand DMS
 │     │                            #   with ff_minimize_steps > 0 also:
 │     ├── lig.sdf                  #   input for antechamber
 │     ├── lig.mol2                 #   antechamber output (GAFF2 types)
 │     ├── lig.frcmod               #   parmchk2 output (missing params)
 │     ├── lig.prmtop               #   tleap output (topology)
 │     └── lig.inpcrd               #   tleap output (coordinates)
 │
 └── unidock2_output/             # C++ engine output directory
       ├── <name>_1.sdf             # Batch 1 SDF (direct from C++ engine)
       ├── <name>_2.sdf             # Batch 2 SDF (if multiple batches)
       └── ...

→ Final output: unidock2_pose.sdf   # Python concatenates all batch SDFs
```

**Key points:**
- The C++ engine writes SDF directly via `sdf_writer.cpp`.
  Python just concatenates the per-batch SDF files.
- `<name>` is derived from the ligand DMS filename stem
  (e.g. `ligand_enriched` or `ligand_merged`).

#### 3.6.2 DMS Input via Ligand DMS Only (no receptor DMS)

When the user provides ligand as DMS but receptor as PDB:

```
working_dir/
 ├── receptor_protein_input.pdb   # (fepfixer route) polymer + water of the input PDB
 ├── receptor_hets_input.pdb      #   other HETATM residues
 ├── receptor_structure.dms       #   fepfixer output
 │   (without fepfixer instead: receptor_cleaned.pdb, receptor_fixed.pdb (PDBFixer),
 │    receptor_final.pdb, tleap.in, tleap.log, receptor.prmtop, receptor.inpcrd)
 ├── receptor_parameterized.dms   # utop / tleap output or a copy of receptor_structure.dms
 │                                  (without fepfixer: msys conversion from prmtop)
 ├── receptor_enriched.dms        # copy of receptor_parameterized.dms + ud2_atom_props
 ├── ligand_from_dms_0.sdf        # DMS→SDF via msys for RDKit processing
 ├── ligand_enriched.dms          # enriched ligand DMS
 ├── _ud2_engine_config.yaml
 │
 └── unidock2_output/
       └── <name>_1.sdf           # Direct SDF output
```

#### 3.6.3 Batch Output File Naming

The C++ engine processes ligands in batches (grouped by atom and torsion
count, then split to fit in memory). Each batch produces one output file:

```
<name>_<batch_id>.sdf

  <name>     = ligand input filename stem
               e.g. "ligand_enriched" or "ligand_merged"
  <batch_id> = 1, 2, 3, ...  (one counter over all batches)
```

For example, docking 100 ligands from `ligand_merged.dms` might produce:
```
unidock2_output/
  ├── ligand_merged_1.sdf     # batch 1
  ├── ligand_merged_2.sdf     # batch 2
  └── ligand_merged_3.sdf     # batch 3
```

Python concatenates them in lexicographic file-name order (`_10` comes before
`_2`) to produce the final `unidock2_pose.sdf`.

---

## 4. Intermediate File Formats

### 4.1 DMS (Enriched Input)

SQLite database read by `dms_reader.cpp`. Contains:

- **Core msys tables**: `particle`, `bond`, `nonbonded_param`,
  `exclusion`, `pair_12_6_es_term/param`, `dihedral_trig_term/param`, and,
  read if present, `stretch_harm_term/param`, `angle_harm_term/param`
  (a minimal DMS has empty FF tables; the DMS that the Python layer builds
  from SDF has no `stretch_harm` / `angle_harm` tables)
- **Uni-Dock2 enrichment tables**: `ud2_atom_props`, `ud2_torsions`,
  `ud2_torsion_ranges`, `ud2_root_atoms`, `ud2_metadata`, `ud2_molecules`,
  `ud2_sdf_properties`, `ud2_formal_charges`, `ud2_bond_stereo`,
  `ud2_atom_aromatic`, `ud2_torsion_penalties`, and the bias tables
  (Section 3.4)

---

## 5. C++ Engine Entry Points

### 5.1 Binary Entry (`main.cpp`)

```
main(argc, argv)
 ├── Parse YAML config (yaml-cpp) → DockParam: parse_config() in src/config/parse.cpp
 ├── Read DMS files:
 │     read_ligand_dms_full()   → UDFlexMolList
 │     read_receptor_dms_full() → UDFixMol
 └── run_screening(fix_mol, flex_mol_list, …)
```

### 5.2 Pybind11 Entry (`pipeline.cpp`)

```python
pipeline.run_docking_pipeline(
    ligand_dms_path, receptor_dms_path, output_dir,
    center_x, center_y, center_z,
    size_x, size_y, size_z,
    task="screen", search_mode="balance",
    exhaustiveness=512, randomize=True,
    mc_steps=40, opt_steps=-1,
    refine_steps=5, refine_top_k=32, num_pose=10,
    rescore_pool=10,
    rmsd_limit=1.0, energy_range=5.0,
    seed=1234567,
    constraint_docking=False,
    use_tor_lib=False,
    cluster_atom_indices=[],     # list[list[int]], per-ligand
    constrained_atom_indices=[], # list[list[int]], per-ligand (Cartesian FF mode)
    decomp=False,
    ff_minimize_steps=0,
    ff_minimize_mode=0,          # 0 = internal, 1 = cartesian
    bias="no",
    bias_k=0.0,
    gpu_device_id=0
)
```

Reads DMS via `read_ligand_dms_full()` and `read_receptor_dms_full()`,
then calls `run_screening()`.

---

## 6. Core Docking Algorithm

### 6.1 Screening Loop (`screening.cpp`)

For reproducibility, read the space-separated `key=value` fields following
`ud2_budget` in the native info log. The `stage=preset` line gives the route,
engine version, build backend, mode, seed, requested settings and resolved
search preset. Missing YAML keys read `unspecified`. The pybind request
includes binding defaults because the native function cannot tell which
arguments were omitted. Preset resolution precedes task overrides.

Use `stage=batch` for the effective backend and budget after task overrides.
When optimization steps are inferred, `stage=heuristic` records the batch
number, maximum ligand atom count and resulting step limit. These are
configured limits. They do not measure completed steps, refinement or runtime.

```
run_screening()
 ├── Group ligands by atom and torsion count (small / medium / large / extra / overflow)
 ├── Batch ligands within memory limits
 └── Per batch:
       DockTask task(fix_mol, flex_mol_batch, dock_param, …)
       task.run()
```

### 6.2 DockTask Pipeline (`DockTask.cpp`)

```
DockTask::run()
 ├── prepare_vina()      Pre-compute r1+r2 radius sums for all atom pairs
 ├── alloc_device()      Allocate memory (GPU buffers or CPU arrays)
 │
 ├── run_search()        Monte Carlo + BFGS or optional CUDA population search
 ├── run_rescore()       CUDA with receptor maps only: re-score the search poses pairwise
 ├── run_cluster()       RMSD clustering and selection for CUDA grid refinement
 ├── run_refine()        Optional: BFGS on selected cluster representatives
 │                       (CUDA with receptor maps: at least (25 + natom_max) / 3 steps)
 ├── run_filter()        Keep the re-ranking pool: max(rescore_pool, num_pose) within energy_range
 ├── run_place_h()       Turn cone-donor H (-OH, -NH3+, pyramidal -NH2) toward the credited acceptors (H only)
 ├── run_score()         Vina pose ranking, affinity and optional decomposition
 ├── run_ff_minimize()   Optional GAFF2/ff14SB minimization of selected output poses
 ├── score_final_ff_poses()  FF energies and Vina affinity on the relaxed coordinates
 │
 └── dump_poses()        Write SDF output
```

[Population search](population_search.md) changes the CUDA grid search step.
The same analytic rescoring, clustering and refinement stages follow. An
external site reward can influence these stages even when final ranking uses
the Vina pose score alone.

### 6.3 Monte Carlo Search (`mc_cpu.cpp`)

Parallelized over `nflex × exhaustiveness` poses via OpenMP.

```
mc_cpu()
 └── #pragma omp parallel for
     └── mc_single_pose_cpu(pose_idx)

mc_single_pose_cpu():
 ├── randomize_pose_cpu()          (randomize: true; otherwise the input pose is kept)
 │     ├── Center:      random point in box (adjusted for gyration radius)
 │     ├── Orientation: Super-Fibonacci spiral (quasi-uniform on sphere)
 │     └── Torsions:    random from allowed ranges
 │
 ├── randomize: false → optimize and score the input pose first, so it can be the best pose
 │
 └── MC loop (mc_steps iterations):
       ├── mutate_pose_cpu()
       │     Randomly pick one DOF:
       │       0 → translate (random vector, clamp to box)
       │       1 → rotate (random rotation scaled by amplitude/gyration_radius)
       │       2+ → rotate one torsion
       │
       ├── Quick energy check (large systems only):
       │     if natom ≥ 600 && E > 1000 → skip BFGS
       │
       ├── bfgs_with_memory_cpu() → bfgs_cpu()
       │     BFGS optimization (opt_steps iterations)
       │     └── cal_e_grad_cpu() → cal_e_f_cpu()
       │
       ├── H-bond angle correction (only with angular_hbond: false):
       │     Remove favorable hbond E if D-H…A angle < 100°
       │
       ├── Metropolis acceptance (T = 1.2):
       │     Accept if ΔE < 0, or with probability exp(-ΔE/T)
       │     Always accept first step.
       │
       └── Track best pose (lowest energy seen)
```

### 6.4 BFGS Optimization (`bfgs_cpu.cpp`)

```
bfgs_cpu():
 ├── cal_e_grad_cpu() → initial energy + gradient
 ├── H = Identity matrix (diagonal set to α(y·p)/(y·y) at the first step)
 │
 └── Loop (max_steps):
       ├── Search direction:  p = -H × g
       ├── Line search (Armijo backtracking):
       │     α₀ = 1.0, shrink by 0.5 until sufficient decrease
       ├── Update pose:  x_new = x + α × p
       ├── New gradient:  cal_e_grad_cpu()
       ├── BFGS Hessian update:   (skipped if the curvature α(y·p) < ε)
       │     s = x_new - x,  y = g_new - g
       │     H = (I - s·yᵀ/(yᵀ·s)) H (I - y·sᵀ/(yᵀ·s)) + s·sᵀ/(yᵀ·s)
       ├── Convergence check: ||g|| < 1e-5
       └── Timeout check: abort if > 2s wall-time

After the loop: if the final energy is above the initial one, the initial pose is restored.
```

### 6.5 Safety Mechanisms

| Mechanism | Value | Purpose |
|-----------|-------|---------|
| `ENERGY_CEILING` | 1000.0 kcal/mol | Skip BFGS for badly clashing poses (only when `natom ≥ 600`; CPU backend) |
| `POSE_TIMEOUT_SEC` | 2.0 s | Per-pose wall-time limit; aborts MC loop (CPU backend) |
| `curl()` | v = 10.0 (CUDA rescore and refinement: 1000) | Caps repulsive energies and squashes gradients to smooth landscape (search and refinement) |
| `normalize_angle_cpu` | uses `fmod` + `isfinite` | Prevents infinite loops from Inf/NaN angles |
| `axis_norm` epsilon guard | `std::numeric_limits<Real>::epsilon()` | Prevents division-by-zero in gradient computation |

---

## 7. Scoring Function

### 7.1 Vina Scoring Terms (`score_cpu.cpp`)

All pairwise terms are distance-dependent, evaluated between ligand and
receptor atoms (inter) and within the ligand (intra).

| Term | Description | Distance dependence | Activation condition |
|------|-------------|-------------------|---------------------|
| **gauss1** | Attractive | exp(−(d/0.5)²) | Always |
| **gauss2** | Attractive | exp(−((d−3)/2)²) | Always |
| **repulsion** | Repulsive | d² if d < 0 | Always |
| **hydrophobic** | Hydrophobic contact | 1 if d < 0.5, linear ramp to 0 at 1.5 | Both atoms `is_hydrophobic` |
| **hbond** | H-bond (donor-acceptor) | 1 if d < −0.7, linear ramp to 0 at 0 | One `is_donor` AND other `is_acceptor` |
| **elec** | Screened Coulomb | 332 q_i q_j / (4 r²), switched off between 6 and 8 Å | `elec` weight ≠ 0 (default 0) |
| **polar_env** | Apolar-environment credit for weakly polar ligand atoms | 1 − exp(−n_a/cap), n_a = soft count of nearby receptor C_H | Non-zero by default only in the pose weights |
| **arom_contact** | Extra hydrophobic credit | hydrophobic ramp | Ligand aromatic C × receptor ring C; non-zero by default only in the pose weights |
| **torsion_strain** | Ligand torsional strain | per matched rotatable-bond class | `ud2_torsion_penalties` rows; non-zero by default in the search and pose weights |

Where `d = |r₁−r₂| − (R_vdw1 + R_vdw2)` (surface distance).

**Weight sets:** a run uses three sets (defaults in `model/model.h`; single
keys can be overridden in the engine YAML). `intra` in a set scales the
intramolecular pair energy.

| Set | YAML key | Used for |
|-----|----------|----------|
| search | `Settings.score_weights` | Monte Carlo and local optimization |
| pose | `Settings.rescore_weights` | Final re-ranking (`vina_pose_score`) |
| affinity | `Settings.affinity_weights` | Reported `vina_affinity_score` / `vina_binding_free_energy`; default = AutoDock Vina 1.1.2 |

**Atom type parameters:** VDW radii and boolean properties (is_hydrogen,
is_hydrophobic, is_donor, is_acceptor) come from the built-in tables in
`constants.h`; `main.cpp` / `pipeline.cpp` copy them into `AtomTypeProps`
+ `vdw_radii[]` at start-up. The DMS supplies each atom's `vina_type` ID.
Standard Vina types use IDs 0–20. See Section 10.6.

**H-bond angle correction:** Only with `Settings.angular_hbond: false`, the
CPU Monte Carlo search removes the favorable hbond energy after BFGS if the
D-H...A angle is below 100 degrees. The CUDA kernels and the final scoring
have no such step.

**Angular HBond scoring** (modulating HBond energy by the D-H...A angle) is
on by default (`Settings.angular_hbond: true`) in the CPU and CUDA search
code and in the final scoring. The weight ramps linearly in cos(angle) from
0 at 90° to 1 at 140°. See `docs/hbond_angular_scoring.md` for details.

### 7.2 Energy Capping — `curl()`

```cpp
// Applied to pairwise evaluations (inter- and intra-molecular) in the search
// and refinement code; the final scoring passes do not cap
if (e > 0) {           // Only positive (repulsive) energies
    tmp = v / (v + e);  // v = 10.0 (CUDA rescore and refinement kernels: 1000)
    e *= tmp;           // Caps energy at v
    f *= tmp * tmp;     // Squashes gradient quadratically
}
```

This prevents extreme gradients from stalling BFGS optimization
when atoms clash heavily.

### 7.3 Additional Energy Components

| Component | When active | Description |
|-----------|-------------|-------------|
| **Box penalty** | Always | Linear penalty for heavy atoms outside the docking box: E = slope × distance. Slope = 10 in the search (and CPU refinement), 100 in CUDA refinement, 1e6 in the final scoring. Only a temporary copy of the coordinates is clamped to evaluate it. |
| **Torsion library penalty** | `tor_lib: true` (C++ YAML) / `use_tor_lib: true` (Python YAML) | CPU: soft harmonic penalty E = k × dist², k = 5.0. CUDA: dihedrals are clamped to the allowed ranges |
| **Position bias** | `bias: {type: pos}` | Attractive spring to reference atom positions |
| **Alignment bias** | `bias: {type: align}` | Similarity-matrix-weighted alignment potential |
| **Receptor hydrogen bonds** | `bias.type: receptor_hbond` | Best directional donor–hydrogen–acceptor match per site |
| **Receptor cation–π** | `bias.type: receptor_cation_pi` | Best ring geometry per receptor cation |
| **Receptor π–π** | `bias.type: receptor_pi_pi` | Best permitted parallel or T-shaped contact per aromatic residue |
| **Combined receptor guidance** | `bias.terms` | Sum of H-bond and one ring term, each with its own strengths and site aggregation |
| **FF scoring** | When DMS with FF loaded | LJ 12-6 + Coulomb + GAFF2 torsions, plus harmonic bonds and angles when the DMS has them |

### 7.4 Spatial Grid for Receptor

The receptor is pre-binned into a 3D grid (cell size = 8.0 Å) for
O(N_lig × ~27) neighbor lookups instead of O(N_lig × N_rec).

```
Build:
  1. Count atoms per cell
  2. Prefix-sum → cell_start array
  3. Place atoms into flat array sorted by cell

Query (per ligand atom):
  1. Compute cell index from ligand atom position
  2. Loop over 27 neighboring cells (3×3×3)
  3. Evaluate pairwise terms for atoms in those cells
```

The CUDA search by default evaluates the receptor part on precomputed maps
(`use_grid: true`, `grid_spacing: 0.375`, `grid_margin: 8.0`). The maps are
not built when, for example, the search `elec` weight is non-zero. The
rescore and refinement stages that follow use the pairwise terms.

---

## 8. Pose Clustering and Filtering

### 8.1 Clustering (`cluster_cpu.cpp`)

Per-ligand greedy clustering (CPU backend):

```
1. Sort all exhaustiveness poses by energy (ascending)
2. For the best-energy pose:
     a. Mark it as a cluster center
     b. Compute RMSD to all remaining poses
     c. Mark poses with RMSD < rmsd_limit as belonging to this cluster
3. Repeat step 2 for the next-best unclustered pose
4. Continue until all poses are assigned
```

**RMSD calculation (CPU backend):**
- Default: over all heavy atoms (non-hydrogen)
- Custom: over user-specified atom indices (`cluster_atom_indices`)
  - Per-ligand `vector<int>`, 0-indexed
  - Useful for PROTAC / multi-component systems where only the
    pharmacophore atoms should be compared

**CPU cutoff arithmetic.** For a nonempty selection, `cal_rmsd_pair_cpu`
subtracts corresponding coordinates, sums the squared components over the
selected atoms, divides by the selected count and takes the square root.
Clustering compares the resulting `Real` value using strict `< rmsd_limit`.
At equality the pair remains separate. The default build uses float and
`USE_DOUBLE=ON` uses double.

For example, let the limit be 8 Å and let `q` be one quarter of the gap
from 8 to the next representable value below it. For a single selected
atom at x coordinates 8 and `q` with equal y and z, the exact separation
is below 8. Subtraction rounded to nearest in the build precision gives
8, so the poses can remain separate. Squaring an already rounded difference
cannot recover the lost offset. Accumulation across axes can also round a
near tie to the threshold. Precision and contraction settings can affect
such decisions.

The Catch2 filter `[rmsd_boundary]` exercises 1 and 8 Å, their immediate
neighbors, two selected atoms and near ties in both precisions when run in
each CPU build. It checks clustering against the computed RMSD.

Host rescoring and decomposition in `score/score.h` admit a ligand–receptor
pair when its computed squared distance is strictly below 64 Å². The
`[contact_boundary]` test checks both paths using a single carbon pair.
Under round-to-nearest evaluation in the build precision, the offset above
and a two-axis example both give 64 Å² despite exact separations below
8 Å. These are arithmetic fixtures for the host pair loop. They do not
measure how often near ties occur in a docking run.

**CUDA backend (`cluster.cu`):** for every pair of poses with RMSD <
`rmsd_limit` the higher-energy one is dropped (also when the other pose of
the pair is itself dropped by a third one). A nonempty
`cluster_atom_indices` row selects the zero-based atom indices for that
ligand. With no selection or an empty row, CUDA uses all ligand atoms,
including hydrogens. The CPU default remains heavy atoms only.

### 8.2 Optional refinement

CUDA grid docking recomputes the analytic pairwise search energy of each pose
before clustering. After clustering, it selects the representatives with the
lowest pre-refinement energies per ligand for analytic BFGS refinement.
Only the selected poses proceed to filtering.

| `Advanced.refine_top_k` | Final analytic BFGS after clustering |
|---|---|
| `0` | Skip refinement and send every representative to filtering. |
| `-1` | Refine every representative before filtering. |
| Positive integer (default `32`) | On CUDA grid searches, refine up to `max(refine_top_k, num_pose, rescore_pool)` representatives per ligand. CPU and non-grid searches refine all representatives. |

`refine_steps: 0` always skips final refinement and passes all representatives
to filtering, even with `refine_top_k: -1`. These options leave the local BFGS
steps inside Monte Carlo search unchanged.

### 8.3 Filtering and ranking

1. Sort representatives by search energy, using the updated energies if refinement ran.
2. With `inner_box`, drop poses whose heavy-atom centroid left it (all are kept if none is inside).
3. Keep up to `max(rescore_pool, num_pose)` poses within `energy_range` kcal/mol of the best remaining pose.
4. `run_score()` ranks this pool by `vina_pose_score`. A configured bias
   contributes to the ordering when `bias.ranking` is true (the engine
   default). The reported Vina score excludes the external reward.
5. The engine writes up to `num_pose` poses. With [CNN rescoring](cnn_rescore.md) enabled,
   the runner requests the entire pool from the engine and applies the final `num_pose` limit after CNN ranking.

---

## 9. Output Generation

The C++ engine always writes SDF output. Python concatenates per-batch
SDF files into the final output.

```
DockTask::dump_poses()
 └── write_poses_to_sdf()  →  <name>_<batch>.sdf

Python post-processing (run_unidock_protocol):
 ├── concatenate batch SDFs → unidock2_pose.sdf
 ├── CNN rescoring (if cnn_rescore; skipped for constraint docking and biased runs)
 └── each plugin's post_process()
```

### 9.1 SDF Output

**Writer:** `sdf_writer.cpp` via `write_poses_to_sdf()`.

**Process:**
1. C++ engine writes one `.sdf` file per batch into `unidock2_output/`
2. Each SDF record = one pose with docked coordinates from the engine
   + bond/charge data from the original DMS (bond stereo column always 0)
3. Python detects `.sdf` files in the output directory
4. Python concatenates all batch SDF files (sorted by name) into the
   final `unidock2_pose.sdf`

```
C++ engine                           Python post-processing
───────────                          ──────────────────────
SDFMolData (from DMS)
  ├── anum[]           ─┐
  ├── formal_charge[]   │
  ├── bonds[] (order)   ├── write_poses_to_sdf()
  │                     │     → unidock2_output/<name>_1.sdf
  ├── properties[]      │     → unidock2_output/<name>_2.sdf
  └── mol_name         ─┘     → ...
                                      │
Docked coords from engine ────────────┘  cat *.sdf → unidock2_pose.sdf
```

**SDF data sources per field:**

| SDF Field | Source |
|-----------|--------|
| Atom coordinates | Docking engine pose results |
| Atom element symbols | `SDFMolData.anum[]` (from DMS `particle.anum`) |
| Bond orders | `SDFMolData.bonds[].order` (from DMS `bond.order`) |
| Bond stereo flags | Always 0: DMS `ud2_bond_stereo` wedges describe the input orientation, not the docked pose; readers take chirality from the 3D coordinates |
| Formal charges (M  CHG) | `SDFMolData.formal_charge[]` (from DMS `ud2_formal_charges`) |
| User properties | `SDFMolData.properties[]` (from DMS `ud2_sdf_properties`) |
| Energy properties | Computed by engine (Vina + FF scoring) |

Each SDF record contains these properties (as `> <tag>` lines):

| Property | Description |
|----------|-------------|
| `ud2_molecule_name` | Original molecule name from input |
| `ud2_pose_index` | Original engine pose rank (0-based), retained after CNN selection |
| `vina_pose_score` | Score of the pose pass (pose weights), used to order the poses |
| `vina_affinity_score` | Vina affinity before optional FF minimization (kcal/mol) |
| `opt_ff_vina_affinity_score` | Vina affinity after FF minimization, when run (kcal/mol) |
| `vina_binding_free_energy` | Legacy alias of `vina_affinity_score` |
| `vina_intra_inter` | Inter + intra + box penalty (this tag and the next three use the affinity weights) |
| `vina_inter` | Ligand-receptor interaction |
| `vina_intra` | Ligand internal strain |
| `vina_box_penalty` | Box boundary penalty |
| `vina_torsion_number_energy` | Entropic torsion count term |
| `ff_total_energy` | Total force-field energy (if FF loaded) |
| `ff_interaction_energy` | FF intermolecular |
| `ff_intra_ligand_energy` | FF intramolecular |
| `atom_inter_energy` | Per-atom Vina decomposition array (if `decomp=true`) |
| `atom_gauss1` | Per-atom gauss1 term (if `decomp=true`) |
| `atom_gauss2` | Per-atom gauss2 term (if `decomp=true`) |
| `atom_repulsion` | Per-atom repulsion term (if `decomp=true`) |
| `atom_hydrophobic` | Per-atom hydrophobic term (if `decomp=true`) |
| `atom_hbond` | Per-atom hbond term (if `decomp=true`) |
| `atom_ff_total` | Per-atom FF decomposition (if FF + `decomp=true`) |
| `atom_ff_inter_lj` | Per-atom FF inter LJ (if FF + `decomp=true`) |
| `atom_ff_inter_coulomb` | Per-atom FF inter Coulomb (if FF + `decomp=true`) |
| `atom_ff_intra_lj` | Per-atom FF intra LJ (if FF + `decomp=true`) |
| `atom_ff_intra_coulomb` | Per-atom FF intra Coulomb (if FF + `decomp=true`) |
| `atom_ff_torsion` | Per-atom FF torsion (if FF + `decomp=true`) |
| `atom_ff_bond`, `atom_ff_angle` | Per-atom FF bond / angle (if FF + `decomp=true`, when non-zero) |
| `ud2_polar_env_raw`, `ud2_arom_contact_raw`, `ud2_torsion_strain_raw`, `ud2_elec_neutral`, `ud2_elec_charged`, `ud2_polar_env_burial`, `ud2_polar_env_hbond_sat` | Raw (unweighted) accumulators of the extra terms |
| `ud2_n_class`, `ud2_n_heavy`, `ud2_heavy_type`, `ud2_heavy_class`, `ud2_heavy_apolar`, `ud2_heavy_polar`, `ud2_heavy_hbond` | Atom counts and per-heavy-atom diagnostics |
| `ud2_ring_bias_raw`, `ud2_bias_energy` | Ring-bias energy (ligands with ring-bias rows) and bias energy (biased runs) |
| `ud2_hbond_bias_energy` and either `ud2_cation_pi_bias_energy` or `ud2_pi_pi_bias_energy` | Combined guidance contributions to `ud2_bias_energy` at the base weights |
| `vina_pose_inter`, `vina_pose_intra`, `vina_pose_penalty` | Components of the pose pass (if `decomp=true`) |
| `atom_elec`, `atom_arom_contact`, `atom_polar_env` | Per-atom extra terms (if `decomp=true` and the pose weight is non-zero) |
| `residue_labels`, `residue_inter_energy`, `residue_gauss1`, `residue_gauss2`, `residue_repulsion`, `residue_hydrophobic`, `residue_hbond` (and `residue_elec`, `residue_arom_contact`, `residue_polar_env`) | Per-residue decomposition (if `decomp=true`) |
| `decomp_unwritten_*` | Sum over flex-system atoms that are not in the written molecule (if `decomp=true`) |

### 9.2 Molecule Naming

| Context | Name used |
|---------|-----------|
| Internal C++ processing | Single-ligand DMS: `ud2_metadata.molecule_name` (`MOL_0` when the runner built it from SDF), else the file stem. Merged DMS: `original_name`, else `molecule_name`, else `ud2_molecules.mol_name` |
| SDF `_Name` property | Original input `_Name` from SDF (via `SDFMolData`) |
| SDF `ud2_molecule_name` tag | Original input `_Name` |

Multiple ligands with the same input name are supported; the C++ engine
uses unique internal IDs but always writes the original name to output.

---

## 10. Special Docking Modes

### 10.1 Constraint Docking

- **Activation:** `constraint_docking: true`
- **Initialization** for `task: screen` uses the supplied conformation on both
  routes. Constraint docking forces `randomize` to `false`. Older pybind11
  builds could randomize the starting torsions.
- **MC mutations** change only torsion angles. The root center and
  orientation stay fixed.
- **Use case:** Template docking with core atom constraints

### 10.2 Template bias and receptor guidance

The native `bias` block selects the potential for prepared ligand DMS annotations.

| Native `bias.type` | Geometric input |
|---|---|
| `pos` | Atom positions relative to reference points |
| `align` | Atom positions and optional ring geometry relative to a template |
| `receptor_hbond` | Receptor donors or acceptors and compatible ligand atoms |
| `receptor_cation_pi` | Receptor cations and ligand aromatic rings |
| `receptor_pi_pi` | Receptor aromatic rings and ligand aromatic rings |

For population search, template alignment supports atom rows only and
`pos` is unavailable. Each receptor term supports up to eight sites.
Use [`bias.terms`](population_search.md#combined-receptor-guidance) in place
of `bias.type` to combine H-bond guidance with one of the two ring terms.
See [the stage settings](population_search.md#engine-input-and-stages)
to guide sampling while keeping Vina pose ordering.

### 10.3 Torsion Library

- **Activation:** `tor_lib: true` (binary YAML; true when the key is absent) /
  `use_tor_lib: true` (Python YAML, default false) / `use_tor_lib=True` (pybind)
- **Source:** the Python layer matches the XML library
  (`torsion_library_2020.xml`, loaded from its pickle `torsion_library.pkl`)
  and stores the ranges in the DMS (`ud2_torsion_ranges`), which the engine reads
- **Effect:** Restricts dihedral angles to preferred ranges. CPU: soft
  harmonic penalty `E = k × dist²`, where `k = 5.0` and `dist` is the
  shortest distance to any allowed range boundary. CUDA: dihedrals are
  clamped to the ranges
- **Applied in:** randomization (sample from ranges) and BFGS (CPU: penalty
  gradient; CUDA: clamping)

### 10.4 Force-Field Minimization

- **Activation:** `ff_minimize_steps > 0` and DMS files with FF parameters
- The engine ranks poses after donor-hydrogen placement. With CNN ranking, the runner sends only the
  CNN-selected SDF coordinates back to the engine using the same enriched DMS topology.
  `num_pose` caps the poses minimized per ligand. Their selected order is preserved.
- `vina_affinity_score` records the original affinity. `opt_ff_vina_affinity_score` scores the written
  coordinates with the same affinity weights. The intramolecular reference is the first selected
  pose for that ligand after the FF stage, even if that pose could not move. A skipped ligand
  or a failed first Cartesian step retains only the original affinity. A pose already at
  convergence has both scores, even with zero accepted steps.
- CUDA builds minimize the selected poses in parallel. Both
  internal and Cartesian BFGS use the full FF receptor and a 12 Å nonbonded cutoff.
  CPU builds run the host BFGS implementation.
- **Hydrogen-only torsions** (-OH, -NH2, -NH3+, -SH rotors) are left out of the Vina search at DMS
  read (`ff_only_torsions`; a one-H fixed donor such as S-N(-)H stays) and are rotated here only
- **Modes** (`ff_minimize_mode`): `0` internal (default) / `1` Cartesian, which needs
  `stretch_harm` and `angle_harm` tables in the ligand DMS; without them the ligand's poses
  are left unminimized
- Missing, empty or incomplete receptor nonbonded parameters disable complex FF scoring and
  minimization. The reader checks each ligand against its covalent graph, including parameter
  references, harmonic coverage, exclusions, 1–4 pairs and proper torsions. If any check fails,
  FF is disabled for that ligand. Valid neighbors in a merged file can still be minimized.

- For Cartesian minimization, set `Advanced.ff_minimize_mode` to `cartesian` and
  `Advanced.ff_minimize_steps` to a positive limit in the docking YAML. SDF preparation
  writes the GAFF2 bond and angle terms. Cartesian minimization and FF energy reporting
  apply the same quintic switch to intermolecular LJ and Coulomb terms from 10 to 12 Å.
- Template preparation writes the placed coordinates and the plugin's core atom IDs to
  the working DMS. In static-root docking, Cartesian FF fixes those atoms at their
  **pre-FF** positions. Template alignment can already have displaced them from the
  reference during restrained MMFF preparation. Unmapped atoms, including hydrogens
  in the same root fragment, remain mobile unless explicitly constrained.
  Explicit `constrained_atom_indices` in the Python binding follow the input ligand
  through batch sorting and add to the core mask.
- Use `ud2` 0.4.8 or newer for Cartesian FF with a template. Regenerate older enriched
  DMS files through template preparation to include `ud2_template_core`. The engine
  cannot infer which atoms were mapped from the rigid root alone.
- The Cartesian line search tries up to 24 step lengths, stops when the coordinates
  round back to the current pose and checks the actual displacement after bond
  projection. A failed BFGS direction can be retried with a scaled negative gradient.
  At a box face, the minimizer uses the minimum-norm subgradient of the linear
  penalty. The box remains soft, so a sufficiently strong force can move an atom outside.
- Cartesian minimization computes valence angles with atan2 and a plane normal to avoid
  cancellation near 180°. Exactly collinear atoms have no preferred bending plane.
  Both backends recheck apparent convergence and exhausted, geometrically feasible
  steepest-descent searches using double precision for the individual potentials. If a
  BFGS direction fails below 0.5 kcal/mol/Å, the solver retries it in double precision
  before resetting the inverse Hessian. The CUDA continuation retains the pose, inverse
  Hessian and remaining iteration budget on device.
  The convergence threshold remains 0.1 kcal/mol/Å.
- Each accepted Cartesian trial keeps bonds with at least one mobile atom within 20% of
  their equilibrium lengths. A bond between two frozen atoms retains its input length and
  does not block motion elsewhere.
- Each attempted Cartesian pose reports its stopping reason in `ff_minimize_status`, its
  accepted step count in `ff_minimize_steps` and its final mobile gradient norm in
  `ff_minimize_gradient_norm` (kcal/mol/Å, omitted when nonfinite). Check for
  `gradient converged` when filtering for convergence. A finite pose with accepted steps
  can have an optimized affinity even if it stopped at a step or bond limit or the line
  search stalled. The CNN output preserves these diagnostics for the same selected rank.

**Data source:** All FF parameters are read from the DMS file.
The C++ engine populates an `FFMinData` struct:

```
FFMinData {
    FFAtomParams lig_atoms;         // per-atom: sigma, epsilon, charge, anum, x/y/z
    FFAtomParams rec_atoms;         // per-atom: sigma, epsilon, charge, anum, x/y/z
    vector<FFPair14> lig_pairs_14;  // pre-scaled 1-4 LJ (aij, bij) + Coulomb (qij)
    vector<FFTorsion> lig_torsions; // dihedral params: phi0, fc0..fc6
    vector<FFExclusion> lig_exclusions;  // 1-2/1-3 bonded exclusions
    vector<FFBond> lig_bonds;       // harmonic bond params: r0, fc
    vector<FFAngle> lig_angles;     // harmonic angle params: theta0, fc
}
```

**DMS tables used:**

| FF Component | DMS Table(s) | Key Columns |
|-------------|-------------|-------------|
| LJ sigma/epsilon | `particle` JOIN `nonbonded_param` | `charge`, `sigma`, `epsilon` |
| 1-4 pairs | `pair_12_6_es_term` + `pair_12_6_es_param` | `p0`, `p1`, `aij`, `bij`, `qij` |
| Torsions | `dihedral_trig_term` + `dihedral_trig_param` | `p0..p3`, `phi0`, `fc0..fc6` |
| Exclusions | `exclusion` | `p0`, `p1` |
| Bonds (if present) | `stretch_harm_term` + `stretch_harm_param` | `p0`, `p1`, `r0`, `fc` |
| Angles (if present) | `angle_harm_term` + `angle_harm_param` | `p0..p2`, `theta0`, `fc` |
| Template core (optional) | `ud2_template_core` | `atom_id` in the DMS particle order |

The CPU evaluator in `score_ff_cpu.cpp` and the CUDA evaluator in `ff_minimize.cu` compute the following energy terms.

1. **Intra-molecular LJ:** Lorentz-Berthelot combining rules:
   `σ_ij = (σ_i + σ_j)/2`, `ε_ij = √(ε_i × ε_j)`,
   `E = 4ε_ij[(σ_ij/r)¹² − (σ_ij/r)⁶]`
2. **Intra-molecular Coulomb** (distance-dependent dielectric):
   `E = 332.0637 × q_i × q_j / (4 × r²)`
3. **1-4 pair interactions** (pre-scaled by SCNB=2.0 and SCEE=1.2):
   `E = a_ij/r¹² − b_ij/r⁶ + 332.0637 × q_ij/(4r²)`
4. **Torsion energy** (as coded in `gaff2.h`):
   `E = fc₀ + Σ_{n=1..6} fc_n × (1 + cos(nφ − φ₀))`.
   `build_ligand_dms_from_sdf()` stores `fc₀ = Σ phi_k` and
   `fc_n = Σ phi_k × cos(phase)` (the `fc₀ + Σ fc_n cos(nφ)` form), so for
   such a DMS this value differs from the AMBER torsion energy by the
   constant `Σ fc_n`; the gradient is the same
5. **Inter-molecular LJ + Coulomb** (ligand-receptor, 12 Å cutoff)
6. **Bond and angle** (harmonic, when present):
   `E = fc × (r − r₀)²`, `E = fc × (θ − θ₀)²`
7. **Box penalty** (linear, slope 10, applied to every ligand atom)

**Data-driven design:** The FF scoring engine reads all parameters
(sigma, epsilon, charges, torsion force constants, 1-4 pair coefficients)
directly from the DMS at runtime.  No GAFF2 atom type IDs are stored or
used by the C++ engine — only the raw numerical parameters matter.
See Section 10.6 for how to inject custom FF parameters.

### 10.5 Task Types

| Task | Entry point | Behavior |
|------|-------------|----------|
| `screen` | binary + pybind | Full docking: randomize → MC → BFGS → cluster → refine → output |
| `score` | binary + pybind | Single-point scoring: no randomization, no search, no clustering. exhaustiveness=1, num_pose=1 |
| `mc` | binary + pybind | MC random walk: randomize → MC (no BFGS, no refine). Clustering still runs. |
| `randomize` | binary only | Randomize only: generate `exhaustiveness` random poses, no MC, no BFGS, no refine, no clustering (rmsd_limit=0) |
| `optimize` | binary only | Apply final BFGS to the single input pose without randomization or MC. Setting `refine_top_k: 0` or `refine_steps: 0` skips this optimization. `exhaustiveness=1`, `num_pose=1` |

### 10.6 Custom Atom Type / FF Parameter Injection

The FF minimization engine is data-driven: it reads its parameters from the
input DMS at runtime, so FF parameters can be overridden **without modifying
any C++ code**. The Vina atom type parameters are not read from the DMS.

#### Vina Custom Types

Standard Vina types use IDs 0–20 (`MAX_VN_TYPES = 32`).

Custom Vina types cannot currently be added through the DMS:
`ud2_atom_props.vina_type` selects a type ID, while `main.cpp` /
`pipeline.cpp` fill `AtomTypeProps` and the 21-entry `vdw_radii` from the
defaults in `constants.h`. For an ID of 21 or higher, `prepare_vina()` logs a
warning (`... exceeds vdw_radii size ...`) and then reads past the end of the
radius array.

The VDW radius controls the surface distance `d` in all 5 scoring terms.
The boolean properties control which conditional terms (hydrophobic,
hbond) are activated.

No example script ships for this.
`unidock_engine/test/unit/cpu/test_custom_atom_type.cpp` exercises custom radii
and boolean props that it writes into the in-memory constants (not read from a
DMS): spatial grid, `eval_ef`, `cal_e_f_cpu` and the hbond correction.

#### GAFF2/FF Custom Parameters (via DMS)

FF minimization parameters are stored in DMS SQLite tables.  To inject
custom parameters, modify the DMS file directly using `sqlite3`:

| What to change | DMS table | Column(s) |
|---------------|-----------|-----------|
| LJ sigma/epsilon | `nonbonded_param` | `sigma`, `epsilon` |
| Partial charges | `particle` | `charge` |
| 1-4 pair coefficients | `pair_12_6_es_param` | `aij`, `bij`, `qij` |
| Torsion force constants | `dihedral_trig_param` | `fc0`..`fc6` |

**Three integration approaches:**

1. **Direct DMS edit** (simplest): Build DMS via standard pipeline, then
   modify specific values with `sqlite3` before running the engine
2. **Custom frcmod**: Edit the GAFF2 frcmod file before running `tleap`,
   so the resulting prmtop contains the custom parameters
3. **Programmatic msys**: Build the DMS programmatically using `msys` +
   `parmed`, setting all parameter values directly

No example script ships for this. Approach 1 is exercised by the `[dms]` cases of
`unidock_engine/test/unit/cpu/test_custom_ff_param.cpp`, which perturb sigma, epsilon,
charge and the torsion force constants on a real DMS and check that the energy moves.

#### Test Coverage

| Layer | Test file | What it verifies |
|-------|-----------|-----------------|
| C++ Vina types | `test/unit/cpu/test_custom_atom_type.cpp` | Custom VDW radii, boolean props, spatial grid, eval_ef, cal_e_f_cpu, hbond angle correction |
| C++ FF params | `test/unit/cpu/test_custom_ff_param.cpp` | Custom sigma/epsilon/charge/torsion/1-4 pairs change FF scoring energy |
| Python ↔ C++ | `test/scripts/test_atom_type_props.py` | Python VINA_ATOM_TYPE_PROPERTIES matches C++ defaults |

---

## 11. Build System

### 11.1 Build Targets

| Target | CMake option | Output | Description |
|--------|-------------|--------|-------------|
| `ud2` | `BUILD_BIN=ON` | Binary executable | CLI docking, reads YAML |
| `pipeline` | `BUILD_API=ON` | `pipeline.cpython-*.so` | Pybind11 Python module |
| `unit_test` | `BUILD_TEST=ON` | Test binary | C++ unit tests |

### 11.2 Backend Selection

| Option | Default | Description |
|--------|---------|-------------|
| `USE_CUDA` | OFF | Enable CUDA GPU backend |
| `USE_OPENMP` | ON | Enable OpenMP CPU parallelization |
| `USE_DOUBLE` | OFF | Float (OFF) vs double (ON) precision |

### 11.3 Build Directories

```
unidock/unidock_engine/
  ├── build_cpu/    → ud2 binary + unit_test + pipeline.so
  │                   (BUILD_BIN=ON, BUILD_TEST=ON, BUILD_API=ON)
  └── rebuild.sh    → rebuilds build_cpu in one shot
```

Configure once with all targets enabled:
```bash
cmake -B build_cpu -S . -DUSE_CUDA=OFF -DUSE_OPENMP=ON \
  -DBUILD_TEST=ON -DBUILD_API=ON -DBUILD_BIN=ON \
  -DCMAKE_BUILD_TYPE=Release
```

---

## 12. Key Files Reference

### Python Layer

| File | Purpose |
|------|---------|
| `unidock_processing/main.py` | CLI entry point |
| `unidock_processing/cli/docking.py` | Docking CLI command |
| `unidock_processing/io/yaml.py` | YAML config parser (Pydantic) |
| `unidock_processing/core/runner.py` | Orchestrator (`unidocktools/unidock_protocol_runner.py` is a compatibility shim) |
| `unidock_processing/core/dms.py` | DMS building and enrichment; `prepare_dms_lightweight()` (no GAFF2/docking) |
| `unidock_processing/unidocktools/unidock_receptor_topology_builder.py` | Receptor prep |
| `unidock_processing/unidocktools/unidock_ligand_topology_builder.py` | Ligand prep |
| `unidock_processing/unidocktools/unidock_ligand_pose_writer.py` | Mol-list-based SDF writing |

### C++ Engine

| File | Purpose |
|------|---------|
| `unidock_engine/bin/unidock/main.cpp` | Binary entry |
| `unidock_engine/src/config/parse.cpp` | YAML parsing and pybind11 parameter setup |
| `unidock_engine/api/python/pipeline.cpp` | Pybind11 entry |
| `unidock_engine/src/screening/screening.cpp` | Batch orchestration |
| `unidock_engine/src/task/DockTask.cpp` | Per-batch pipeline |
| `unidock_engine/src/cpu/mc_cpu.cpp` | Monte Carlo search |
| `unidock_engine/src/cpu/bfgs_cpu.cpp` | BFGS optimization |
| `unidock_engine/src/cpu/score_cpu.cpp` | Vina scoring + forces |
| `unidock_engine/src/cpu/score_ff_cpu.cpp` | FF scoring + forces (GAFF2/ff14SB) |
| `unidock_engine/src/cpu/cluster_cpu.cpp` | RMSD clustering |
| `unidock_engine/src/cpu/spatial_grid.h` | Receptor neighbor grid |
| `unidock_engine/src/score/vina.h` | Vina term evaluation (eval_ef) |
| `unidock_engine/src/score/gaff2.h` | FF energy functions (ff_lj, ff_coulomb, ff_torsion, ff_pair14) |
| `unidock_engine/src/constants/constants.h` | Atom type defaults, VDW radii, MAX_VN_TYPES |
| `unidock_engine/src/format/dms_reader.cpp` | DMS reader (topology + FF params) |
| `unidock_engine/src/format/dms_reader.h` | FFMinData, FFAtomParams, FFTorsion structs |
| `unidock_engine/src/format/sdf_writer.cpp` | SDF writer |
| `unidock_engine/src/model/model.h` | Core data structures (UDFlexMol, UDFixMol) |

### Key Tests

| File | Purpose |
|------|---------|
| `unidock_engine/test/unit/cpu/test_custom_atom_type.cpp` | C++ tests: custom Vina types in scoring pipeline |
| `unidock_engine/test/unit/cpu/test_custom_ff_param.cpp` | C++ tests: custom FF params in FF scoring pipeline |
| `unidock_engine/test/unit/cpu/test_score_ff_cpu.cpp` | C++ tests: FF scoring on real DMS data |
| `unidock_processing/test/scripts/test_atom_type_props.py` | Python↔C++ atom type consistency |
