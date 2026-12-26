# Uni-Dock2 Testing Guide

A practical guide for testing the Uni-Dock2 molecular docking engine, grounded in
the actual codebase, its architecture, and its existing test infrastructure.

---

## If You Only Do 5 Things

1. **Lock re-docking golden cases** (TYK2, 1G9V, 7SJ3) with RMSD thresholds and
   score snapshots — these catch regressions in scoring, sampling, and geometry
   simultaneously
2. **Test scoring function invariants** — translation/rotation invariance, symmetry,
   boundedness, angular HBond monotonicity
3. **Control all randomness with `seed=42`** — MC search and pose randomization make
   tests flaky without deterministic replay
4. **Validate DMS enrichment contracts** — a silently misparsed `ud2_atom_props` or
   missing `ud2_torsions` table produces wrong results with no error
5. **Finite-difference gradient checks** — every new scoring term must have FD
   validation against its analytic gradient

---

## Risk Assessment

| Component | Probability | Impact | Detectability | Risk | Current Coverage |
|---|---|---|---|---|---|
| **Vina scoring terms** | High | Critical | Low | **Critical** | Good (test_vina.cpp) |
| **Angular HBond** | High | High | Low | **Critical** | Excellent (36 cases, FD checks) |
| **MC search** | High | Critical | Low | **Critical** | Good (test_mc_cpu.cpp) |
| **BFGS optimizer** | High | High | Low | **High** | Good (convergence + idempotency in test_cpu_bfgs.cpp) |
| **DMS reader/writer** | Medium | High | Medium | **High** | Good (17 cases in test_dms_reader.cpp) |
| **Spatial grid** | Medium | High | Low | **High** | Good (test_spatial_grid.cpp) |
| **Quaternion/rotation** | High | High | Low | **High** | Good (7 cases) |
| **SDF output** | Low | Medium | High | **Low** | Good (10 cases) |
| **Clustering** | Medium | Medium | Medium | **Medium** | Good (10 cases) |

---

## Table of Contents

1. [Existing Test Infrastructure](#1-existing-test-infrastructure)
2. [Golden File Tests — Re-docking References](#2-golden-file-tests--re-docking-references)
3. [C++ Unit Tests — Scoring Terms](#3-c-unit-tests--scoring-terms)
4. [Property-Based Tests — Invariants](#4-property-based-tests--invariants)
5. [Gradient Validation — Finite Difference](#5-gradient-validation--finite-difference)
6. [Contract Tests — DMS Enrichment](#6-contract-tests--dms-enrichment)
7. [Nondeterminism Control](#7-nondeterminism-control)
8. [Performance Budget Tests](#8-performance-budget-tests)
9. [CPU vs GPU Consistency](#9-cpu-vs-gpu-consistency)
10. [Test Data and Organization](#10-test-data-and-organization)
11. [Test Tiers and Execution](#11-test-tiers-and-execution)
12. [Coverage Gaps and Priorities](#12-coverage-gaps-and-priorities)
13. [Anti-Patterns](#13-anti-patterns)

---

## 1. Existing Test Infrastructure

### Layout

```
Uni-Dock2/
├── tests/                         # Python integration tests (5 test files)
│   ├── conftest.py                # Session fixtures: TYK2, BACE, CDK4, 1EWL, PROTAC
│   └── helpers.py                 # compute_rmsd(), run_docking_protocol()
├── unidock/
│   ├── unidock_engine/test/       # C++ engine tests
│   │   ├── unit/                  # Catch2 unit tests (44 .cpp files)
│   │   │   ├── cpu/               # CPU backend: score, bfgs, cluster, angular, mc, spatial_grid, custom types
│   │   │   ├── cuda/              # CUDA backend tests
│   │   │   ├── score/             # Scoring terms: vina, gaff2, bias, rescore
│   │   │   ├── search/            # MC search tests
│   │   │   ├── format/            # DMS reader, SDF writer
│   │   │   ├── geometry/          # Quaternion, rotation
│   │   │   ├── config/            # Config parsing
│   │   │   ├── ext/               # Bias and ring-bias terms
│   │   │   └── myutils/           # Math, matrix
│   │   ├── component/             # Component integration (1 file, not built)
│   │   └── data/                  # Test DMS/SDF/PDB files
│   └── unidock_processing/
│       ├── test/                  # Processing pipeline tests (17 test files)
│       │   ├── core/              # Engine config tests, golden YAML in core/data/
│       │   └── scripts/           # Topology, protocol, CLI, YAML, CNN rescoring
│       └── plugins/{template,covalent}/tests/  # Plugin suites (5 test files)
```

`tests/helpers.py` has no `run_docking()`. Where the snippets below call it (and
read `.score`, `.poses` or `.coords` from the result), it is a placeholder. The
existing helper is
`run_docking_protocol(receptor, ligand_list, center, output_sdf, work_dir, **kwargs)`,
which returns the output SDF path; read the poses with `read_sdf_poses()`.

### Frameworks

| Layer | Framework | Assertions |
|---|---|---|
| C++ unit | Catch2 | `REQUIRE`, `REQUIRE_THAT(val, WithinAbs(expected, tol))` |
| Python integration | pytest | `pytest.approx(expected, abs=tol)`, `np.allclose` |
| Alignment cases (external ud2align) | pytest + JSON fixtures | `compare_sdf_rmsd(actual, expected, threshold)` |
| Golden files | pytest, YAML references in `unidock_processing/test/core/data/` | exact string equality (`test_engine_config.py`) |

### Running Tests

```bash
# C++ unit tests (requires build; configure once with
#   cmake -S unidock/unidock_engine -B unidock/unidock_engine/build_cpu)
cd unidock/unidock_engine/build_cpu && cmake --build . --target unit_test
./test/unit/unit_test                          # all C++ tests
./test/unit/unit_test "[angular_hbond]"        # by tag
./test/unit/unit_test "vina computes*"         # Vina scoring terms only (by name)

# Python — processing pipeline (pytest.ini passes --cov, so pytest-cov is needed)
python -m pytest unidock/unidock_processing/test/ -v
python -m pytest                               # also the template / covalent plugin suites

# Python — integration (slow tests need AmberTools + engine binary)
python -m pytest tests/ -v
python -m pytest tests/ -m "not slow"          # skip slow-marked tests (PROTAC docking still runs)

# Golden file regression (engine YAML)
python -m pytest unidock/unidock_processing/test/core/ -v
```

---

## 2. Golden File Tests — Re-docking References

The most valuable pattern. Dock a known system, lock the result.

### Existing test systems

| System | Use case | Data location |
|---|---|---|
| TYK2 (ejm42) | FF minimization, scoring, DMS workflow | `unidock_engine/test/data/ff_minimize/tyk2/` |
| 1G9V | Free docking, search modes | `unidock_processing/test/data/free_docking/` |
| 7SJ3 (CDK4) | external ud2align, HBond alignment | external ud2align test data |
| 1E9 (ERα) | external ud2align, ZAligner | external ud2align test data |
| 1EWL | Covalent docking | `unidock_processing/test/data/covalent_docking/` |
| BACE | Constraint docking | `examples/constraint_docking/` |

No Python docking test in this repository locks an RMSD or score against a stored
reference yet: the 1G9V, 1EWL and BACE docking tests assert that a non-empty
output SDF is written, and the TYK2 decomposition tests assert internal
consistency. The ud2align bias tests (`tests/test_ud2align_bias.py`: PLK4, 7SJ3)
check HBond distances and need `UD2ALIGN_DATA`.

### Score reproducibility pattern

```python
# proposed pattern — no such test exists yet
@pytest.mark.slow
def test_same_seed_same_coordinates(tyk2_result_seed42_a, tyk2_result_seed42_b):
    """Identical seeds must produce identical coordinates."""
    rmsd = compute_rmsd(coords_a, coords_b)
    assert rmsd < 1e-6

def test_same_seed_same_score(tyk2_result_seed42_a, tyk2_result_seed42_b):
    """Identical seeds must produce identical scores."""
    assert score_a == pytest.approx(score_b, abs=1e-8)
```

### RMSD threshold conventions

| Context | Threshold | Rationale |
|---|---|---|
| Reproducibility (same seed) | `< 1e-6 Å` | Bit-level determinism |
| Score-only (no search) | `< 0.01 Å` | Coordinate preservation |
| ud2align facade | `< 0.1 Å` | Alignment accuracy |
| Re-docking vs crystal | `< 2.0 Å` | Standard success criterion |

The `< 0.1 Å` alignment value is the default of `compare_sdf_rmsd` in the
external ud2align tests. The offline comparison below uses strict `< 2.0 Å`.

### Comparing paired redocking results offline

`tests/redocking_quality.py` aggregates already annotated, ranked poses using
the Python standard library. Compute symmetry-aware heavy-atom RMSD in Å in
the receptor frame **without ligand fitting** and evaluate each physical check
on that same pose before using it. Archive the input hashes, equivalent-atom
mapping, receptor frame, evaluator versions, build and search settings with
the source records. Keep `helpers.compute_rmsd` for known atom correspondence.

Freeze the ordered systems, docking seeds, required check names, bootstrap
seed and draw count before comparing arms. For example, save this synthetic
panel as `panel.json`:

```json
{
  "systems": ["A"], "seeds": [42], "checks": ["geometry"],
  "results": [
    {"arm": "reference", "system": "A", "seed": 42, "status": "failed"},
    {"arm": "candidate", "system": "A", "seed": 42, "status": "ok", "poses": [
      {"id": "p1", "rmsd": 1.5, "checks": {"geometry": false}},
      {"id": "p2", "rmsd": 2.5, "checks": {"geometry": true}},
      {"id": "p3", "rmsd": 1.9, "checks": {"geometry": true}}
    ]}
  ]
}
```

```sh
python tests/redocking_quality.py panel.json --bootstrap-seed 314159 --draws 10000
python -m pytest -q tests/test_redocking_quality.py
```

The denominator for each arm is systems × seeds. Missing requests, explicit
failures and empty lists contribute zero hits. Short lists use the available
ranks in array order. A missing or null RMSD fails distance, and any missing
or null required check fails validity. The request table counts affected poses
separately. Duplicate IDs within a request, repeated JSON keys, duplicate
requests and unplanned requests are errors.

At ranks 1, 5 and 10, `distance`, `valid` and `joint` are request counts.
Only a single pose satisfying both criteria can contribute a joint hit.
In this example both marginal criteria are met within two poses, but the
first joint hit is rank 3. The paired joint summary counts gains and losses
per system across seeds. Its `delta` is the candidate minus reference hit
rate. The two-sided 95% percentile interval uses nearest-rank quantiles of
bootstrap draws, each sampling as many systems as in the panel with replacement
and keeping both arms and every seed together. One system gives a degenerate
interval. Scientific conclusions require a held-out panel and a prespecified
decision rule. The synthetic tests exercise aggregation only.

### Adding a new golden system

1. Choose a well-resolved crystal (< 2.0 Å) with clear ligand density
2. Prepare enriched DMS: receptor + ligand
3. Run docking with `seed=42`, `search_mode=balance`
4. Record the top-ranked pose's RMSD and score together. Report best-of-k separately
5. Commit reference SDF + expected values to `tests/data/`
6. Write test asserting RMSD and score within tolerance

```python
# Template for new golden test
@pytest.mark.slow
def test_redocking_XXXX_reproduces_crystal(dock_result_XXXX):
    """Re-dock XXXX; rank-one RMSD to crystal < 2.0 Å."""
    best = dock_result_XXXX.poses[0]
    rmsd = compute_rmsd(best.coords, crystal_coords)
    assert rmsd < 2.0, f"RMSD={rmsd:.2f} Å"
    # Also lock score to detect scoring drift
    assert best.score == pytest.approx(EXPECTED_SCORE, abs=0.1)
```

**Golden value updates** should be treated like schema migrations — intentional,
reviewed, with a clear reason in the commit message.

---

## 3. C++ Unit Tests — Scoring Terms

### Existing coverage (test_vina.cpp)

All five Vina terms have energy + force assertions at 3–4 distances:

```cpp
// test_vina.cpp — existing pattern (excerpt)
TEST_CASE("vina computes gaussian1", "[vina_gaussian1]") {
    Vina vina;
    Real e;
    Real f;

    e = vina.vina_gaussian1(0, &f);
    REQUIRE_THAT(e, Catch::Matchers::WithinAbs(1.0, 1e-4));
    REQUIRE_THAT(f, Catch::Matchers::WithinAbs(0.0, 1e-4));
}
```

### What to add: multi-type parametrized tests

The existing tests cover one atom type combination. Each term should be tested
across diverse atom type pairs:

```cpp
// Proposed: parametrize across HBond-capable type pairs
TEST_CASE("eval_ef hbond active for donor-acceptor pairs", "[vina][hbond]") {
    Vina vina;
    AtomTypeProps atp;
    init_default_atom_type_props(atp);
    Real f = 0;

    // N_D donor + O_A acceptor → should produce hbond energy
    // (first argument of eval_ef is the surface distance)
    Real e = vina.eval_ef(-0.5, VN_TYPE_N_D, VN_TYPE_O_A, &f, atp);
    REQUIRE(e < 0);  // favorable

    // C_H + C_H → no hbond
    Real e2 = vina.eval_ef(-0.5, VN_TYPE_C_H, VN_TYPE_C_H, &f, atp);
    // hbond component should be zero
}

TEST_CASE("eval_ef hydrophobic only for hydrophobic atoms", "[vina][hydrophobic]") {
    Vina vina;
    AtomTypeProps atp;
    init_default_atom_type_props(atp);
    Real f = 0;

    // C_H + C_H → hydrophobic active
    Real e1 = vina.eval_ef(0.2, VN_TYPE_C_H, VN_TYPE_C_H, &f, atp);
    REQUIRE(e1 < 0);

    // N_D + O_A → hydrophobic inactive
    Real e2 = vina.eval_ef(0.2, VN_TYPE_N_D, VN_TYPE_O_A, &f, atp);
    // hydrophobic component should be zero
}
```

### Angular HBond — existing excellent coverage

The angular HBond tests (`test_angular_hbond.cpp`, `test_hbond_angle.cpp`,
`test_rescore_hbond.cpp`) are the gold standard in this codebase:

- Weight function at known angles with derivative checks
- Finite-difference gradient validation at 3 geometries per direction
- Cross-validation: angle correction == eval_ef_decomp hbond energy
- BondedHTopo construction with edge cases (no H, too far, multiple H)
- RecDonorHTopo manual construction
- rescore_hbond boundary cases (angle just above/below 100°)

**These 36 test cases should be the model for any new scoring term.**

---

## 4. Property-Based Tests — Invariants

### Translation invariance

Tested in `cpu/test_invariants.cpp` (translation and rotation). Catches
absolute-coordinate bugs. Sketch of the idea:

```cpp
TEST_CASE("scoring invariant to system translation", "[invariant]") {
    // Score original system (aux_f: a natom*3 Real buffer)
    Real e1 = cal_e_f_cpu(&pose, topo, fix_mol, flex_param, fix_param, aux_f);

    // Translate everything by (100, 100, 100)
    translate_system(pose, fix_mol, 100.0, 100.0, 100.0);
    shift_box(100.0, 100.0, 100.0);
    rebuild_spatial_grid();
    Real e2 = cal_e_f_cpu(&pose, topo, fix_mol, flex_param, fix_param, aux_f);

    REQUIRE_THAT(e1, Catch::Matchers::WithinAbs(e2, 1e-4));
}
```

### Rotation invariance

```cpp
TEST_CASE("scoring invariant to system rotation", "[invariant]") {
    Real e1 = cal_e_f_cpu(original_system...);

    // Rotate entire system by 90° around Z
    rotate_system(original_system, axis_z, 90.0);
    rebuild_spatial_grid();
    Real e2 = cal_e_f_cpu(rotated_system...);

    REQUIRE_THAT(e1, WithinAbs(e2, 1e-4));
}
```

### Pairwise symmetry (already implicit in eval_ef)

```cpp
TEST_CASE("eval_ef symmetric in atom types", "[invariant][vina]") {
    Vina vina;
    AtomTypeProps atp;
    init_default_atom_type_props(atp);
    Real f1 = 0, f2 = 0;
    Real e1 = vina.eval_ef(1.0, VN_TYPE_N_D, VN_TYPE_O_A, &f1, atp);
    Real e2 = vina.eval_ef(1.0, VN_TYPE_O_A, VN_TYPE_N_D, &f2, atp);
    REQUIRE_THAT(e1, Catch::Matchers::WithinAbs(e2, 1e-10));
}
```

### Boundedness

```cpp
TEST_CASE("no NaN or Inf for valid distances", "[invariant]") {
    Vina vina;
    AtomTypeProps atp;
    init_default_atom_type_props(atp);
    const Real r1_plus_r2 = VN_VDW_RADII[VN_TYPE_C_H] + VN_VDW_RADII[VN_TYPE_O_A];
    for (Real d = 0.1; d < 20.0; d += 0.1) {
        Real f = 0;
        Real e = vina.eval_ef(d - r1_plus_r2, VN_TYPE_C_H, VN_TYPE_O_A, &f, atp);
        REQUIRE(std::isfinite(e));
        REQUIRE(std::isfinite(f));
    }
}
```

### Monotonicity: angular HBond weight

```cpp
TEST_CASE("angular weight monotonically increases toward 180°", "[invariant][angular]") {
    Real prev_w = 0;
    for (Real angle_deg = 100; angle_deg <= 180; angle_deg += 5) {
        Real cos_dha = std::cos(angle_deg * M_PI / 180.0);
        Real dw;
        Real w = angular_hbond_weight(cos_dha, &dw);
        REQUIRE(w >= prev_w);
        prev_w = w;
    }
}
```

### Idempotency: re-minimizing a minimized pose

```python
# Python integration
def test_reminimize_is_idempotent(minimized_pose):
    """BFGS on an already-converged pose should change nothing."""
    result = optimize(minimized_pose, opt_steps=15)
    rmsd = compute_rmsd(result.coords, minimized_pose.coords)
    assert rmsd < 0.01, f"Re-minimization moved pose by {rmsd:.3f} Å"
    assert abs(result.score - minimized_pose.score) < 0.01
```

---

## 5. Gradient Validation — Finite Difference

The standard pattern in this codebase. Every scoring term must pass FD checks.

### Existing pattern (from test_angular_hbond.cpp)

```cpp
// "cal_e_f_cpu: FD gradient for angular HBond direction 1 (lig donor)",
// condensed (setup of pose, topo, fix, params and coords omitted)

// cal_e_f_cpu zeroes aux_f and fills it with the gradient dE/dx (not the force)
std::vector<Real> aux_f(natom * 3, 0);
Real e0 = cal_e_f_cpu(&pose, topo, fix, mfp.param, fixparam, aux_f.data());

const Real delta = Real(5e-4);
for (int idx = 0; idx < 6; ++idx) {            // the donor and its H
    const Real orig = coords[idx];
    // compute_energy() calls cal_e_f_cpu with a throwaway aux_f buffer
    coords[idx] = orig + delta;
    Real e_plus = compute_energy(pose, topo, fix, mfp.param, fixparam, natom);
    coords[idx] = orig - delta;
    Real e_minus = compute_energy(pose, topo, fix, mfp.param, fixparam, natom);
    coords[idx] = orig;

    const Real fd = (e_plus - e_minus) / (2 * delta);
    const Real g = aux_f[idx];
    if (std::abs(g) < Real(0.05) && std::abs(fd) < Real(0.05)) continue;  // float noise
    REQUIRE(g * fd >= 0);                      // same sign
    const Real diff = std::abs(g - fd);
    const Real scale = std::max(Real(0.01), std::max(std::abs(g), std::abs(fd)));
    REQUIRE((diff / scale < Real(0.1) || diff < Real(0.05)));
}
```

### Where FD checks exist

| Component | File | Status |
|---|---|---|
| Angular HBond (direction 1) | test_angular_hbond.cpp | 3 geometries |
| Angular HBond (direction 2) | test_angular_hbond.cpp | 3 geometries |
| Angular weight function | test_angular_hbond.cpp | Analytic vs FD |
| FF LJ | test_gaff2.cpp | Single case |
| FF Coulomb | test_gaff2.cpp | Single case |
| FF Pair14 | test_gaff2.cpp | Single case |
| FF Torsion | test_gaff2.cpp | Single case |
| Dihedral forces | test_score_ff_cpu_detailed.cpp | Synthetic geometry |
| FF scorer, full (`cal_e_f_ff_cpu`) | test_score_ff_cpu_detailed.cpp | Real DMS data (ejm42, small1) |
| cal_e_f_cpu (full) | test_cal_e_f_gradient.cpp, test_angular_hbond.cpp | Toy systems only; **gap** on real DMS data |
| Bias (pos/align) | test_bias.cpp | Per-coordinate FD |

### What to add: full cal_e_f_cpu gradient check

```cpp
TEST_CASE("cal_e_f_cpu full gradient FD check on ejm42", "[cpu][gradient]") {
    // Load TYK2 + ejm42 from DMS. load_test_system() and set_pose_at_crystal()
    // are not written yet; sys holds the arguments cal_e_f_cpu takes.
    auto sys = load_test_system("tyk2", "ejm42");   // pose, topo, fix, flex_param, fix_param
    // Place ligand at a reasonable pose
    set_pose_at_crystal(sys);
    const int n = sys.topo.natom * 3;

    // Analytic gradient dE/dx. aux_f must be a real buffer: cal_e_f_cpu zeroes it
    std::vector<Real> grad(n, 0), scratch(n, 0);
    cal_e_f_cpu(&sys.pose, sys.topo, sys.fix, sys.flex_param, sys.fix_param, grad.data());

    // FD per coordinate
    const Real h = 1e-4;
    for (int i = 0; i < n; ++i) {
        const Real orig = sys.pose.coords[i];
        sys.pose.coords[i] = orig + h;
        Real ep = cal_e_f_cpu(&sys.pose, sys.topo, sys.fix, sys.flex_param, sys.fix_param, scratch.data());
        sys.pose.coords[i] = orig - h;
        Real em = cal_e_f_cpu(&sys.pose, sys.topo, sys.fix, sys.flex_param, sys.fix_param, scratch.data());
        sys.pose.coords[i] = orig;

        Real fd = (ep - em) / (2 * h);
        REQUIRE_THAT(grad[i], Catch::Matchers::WithinAbs(fd, 5e-3));
    }
}
```

---

## 6. Contract Tests — DMS Enrichment

The DMS file is the single data interface between Python and C++. Silent
mis-enrichment is the most dangerous bug class.

### Existing coverage

- `test_dms_reader.cpp`: reads ligand + receptor DMS, validates atom counts, LJ
  params, charges, 1-4 pairs, torsions, exclusions
- `tests/test_protac_docking.py` (`test_required_tables_exist`): presence of the
  `ud2_*` and force-field tables in the PROTAC ligand DMS

### Schema contract: required tables and columns

```python
# Single-ligand schema (core/dms.py). A merged multi-ligand DMS adds ud2_molecules
# and a molecule_id column in the tables below. DMS building also adds
# ud2_atom_aromatic and ud2_torsion_penalties on a best-effort basis.
REQUIRED_LIGAND_TABLES = {
    "ud2_atom_props":     ["atom_id", "vina_type", "ff_type"],
    "ud2_torsions":       ["torsion_id", "atom_i", "atom_j", "atom_k", "atom_l",
                           "dihedral_value", "mobile_atoms"],
    "ud2_torsion_ranges": ["torsion_id", "range_lo", "range_hi"],
    "ud2_root_atoms":     ["atom_id"],
    "ud2_metadata":       ["key", "value"],
    # the next three are written when an RDKit mol is passed to enrich_ligand_dms
    "ud2_sdf_properties": ["key", "value"],
    "ud2_formal_charges": ["atom_id", "formal_charge"],
    "ud2_bond_stereo":    ["bond_p0", "bond_p1", "stereo"],
}

REQUIRED_RECEPTOR_TABLES = {
    "ud2_atom_props": ["atom_id", "vina_type", "ff_type"],
}

# table_exists(), table_columns() and row_count() (below) are helpers still to be written
def test_enriched_dms_has_required_tables(enriched_lig_dms, enriched_rec_dms):
    """All ud2_* enrichment tables must exist with correct schema."""
    for table, columns in REQUIRED_LIGAND_TABLES.items():
        assert table_exists(enriched_lig_dms, table)
        assert table_columns(enriched_lig_dms, table) == columns
```

### Vina type consistency: Python == C++

```python
# unidock_processing/test/scripts/test_atom_type_props.py — existing
class TestAtomTypePropsConsistency:
    """VINA_ATOM_TYPE_PROPERTIES in Python must match the C++ defaults."""
    # test_*_matches_cpp compare VDW radii and boolean properties across all 21
    # standard types. The C++ side is a copy transcribed from constants.h into the
    # test file, not read from the header: update it together with
    # init_default_atom_type_props().
```

### prepare_dms_lightweight contract

```python
def test_lightweight_dms_has_all_enrichment_tables():
    """prepare_dms_lightweight must produce fully enriched DMS."""
    from unidock_processing.unidocktools.unidock_protocol_runner import (
        prepare_dms_lightweight,
    )
    lig_dms, rec_dms = prepare_dms_lightweight(sdf_path, receptor_path, tmp_dir)

    # Ligand DMS
    assert table_exists(lig_dms, "ud2_atom_props")
    assert table_exists(lig_dms, "ud2_torsions")
    assert table_exists(lig_dms, "ud2_root_atoms")
    assert row_count(lig_dms, "ud2_atom_props") > 0

    # Receptor DMS (enriched in-place on receptor_parameterized.dms)
    assert table_exists(rec_dms, "ud2_atom_props")
    assert row_count(rec_dms, "ud2_atom_props") > 0
```

### SDF output roundtrip

```python
# proposed pattern — no such test file exists yet
def test_output_sdf_parseable_by_rdkit(docking_result_sdf):
    """Output SDF must be valid — parseable by RDKit."""
    suppl = Chem.SDMolSupplier(str(docking_result_sdf), removeHs=False)
    mols = [m for m in suppl if m is not None]
    assert len(mols) > 0
    for mol in mols:
        assert mol.GetNumAtoms() > 0
        assert mol.HasProp("vina_binding_free_energy")
        val = float(mol.GetProp("vina_binding_free_energy"))
        assert np.isfinite(val)
```

### Bond order and stereo preservation

```python
def test_sdf_output_preserves_bond_orders(dock_aromatic_ligand):
    """Bond orders from input SDF must survive DMS roundtrip."""
    input_mol = Chem.SDMolSupplier(INPUT_SDF, removeHs=False)[0]
    output_mol = Chem.SDMolSupplier(OUTPUT_SDF, removeHs=False)[0]
    for bond_in, bond_out in zip(input_mol.GetBonds(), output_mol.GetBonds()):
        assert bond_in.GetBondTypeAsDouble() == bond_out.GetBondTypeAsDouble()
```

---

## 7. Nondeterminism Control

### Seed convention

Use `seed=42` in new stochastic tests. Existing tests do not all do so: the free,
covalent and constraint docking tests set no seed and get the runner default
(`1234567`), and others use `181129` or `12345`. The FF-gating tests share:

```python
FAST_PARAMS = dict(
    search_mode="free",
    exhaustiveness=4,
    mc_steps=1,
    opt_steps=0,
    refine_steps=1,
    num_pose=1,
    seed=42,
)
```

### Deterministic replay (proposed)

The CPU MC kernel has a same-seed test (`test_mc_cpu.cpp`); the Python pipeline
has none yet.

```python
def test_same_seed_produces_same_results():
    r1 = run_docking(**params, seed=42)
    r2 = run_docking(**params, seed=42)
    assert r1.score == pytest.approx(r2.score, abs=1e-8)
    assert np.allclose(r1.coords, r2.coords)
```

### Cross-seed convergence

```python
def test_different_seeds_converge():
    """Different seeds should find similar best scores for an easy system."""
    scores = []
    for seed in [1, 2, 3, 4, 5]:
        result = run_docking(**params, seed=seed, exhaustiveness=32)
        scores.append(result.poses[0].score)
    spread = max(scores) - min(scores)
    assert spread < 2.0, f"Score spread={spread:.2f} kcal/mol"
```

### RDKit molecule fixtures

The ud2align unit fixtures (`conftest.py`) create molecules via
`AllChem.EmbedMolecule()` without explicit seeds. For reproducibility:

```python
@pytest.fixture
def simple_mol():
    mol = Chem.MolFromSmiles("CCO")
    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol, randomSeed=42)  # fix seed
    return mol
```

---

## 8. Performance Budget Tests

No performance budgets are asserted yet; the one wall-clock assertion found is the
MC deadline test in `cpu/test_mc_cpu.cpp` (`elapsed < 1.0`). The
`@pytest.mark.slow` marker separates expensive tests but does not enforce time
limits.

### Proposed: add time budgets to key operations

```python
import time

@pytest.mark.slow
def test_single_ligand_docking_under_budget():
    """TYK2 ejm42 (35 atoms) must dock in < 30s on CPU."""
    start = time.perf_counter()
    run_docking(
        receptor=TYK2_RECEPTOR, ligand=TYK2_LIGAND,
        search_mode="balance", seed=42,
    )
    elapsed = time.perf_counter() - start
    assert elapsed < 30.0, f"Took {elapsed:.1f}s, budget is 30s"

def test_score_only_under_budget():
    """Score-only mode must complete in < 2s."""
    start = time.perf_counter()
    run_docking(
        receptor=TYK2_RECEPTOR, ligand=TYK2_LIGAND,
        task="score", seed=42,
    )
    elapsed = time.perf_counter() - start
    assert elapsed < 2.0, f"Took {elapsed:.1f}s, budget is 2s"
```

### Scaling tests

```python
def test_scoring_scales_linearly_with_ligand_atoms():
    """Scoring time should not grow worse than O(n) with ligand size."""
    times = {}
    for ligand, natom in [("small1.dms", 17), ("ejm42.dms", 35)]:
        start = time.perf_counter()
        run_docking(receptor=TYK2_RECEPTOR, ligand=ligand, task="score")
        times[natom] = time.perf_counter() - start

    ratio = times[35] / times[17]
    # Should scale roughly linearly (allow 3x for overhead)
    assert ratio < 3.0 * (35 / 17), f"Time ratio {ratio:.1f} suggests superlinear scaling"
```

---

## 9. CPU vs GPU Consistency

Angular HBond scoring is implemented in both backends: the CUDA search kernels
(`cuda/bfgs.cuh`, `hbond_angular_pair_warp`) apply the same angular weight as
`cal_e_f_cpu`, and `run_score()` rescoring runs on the host. The engine YAML key
`Settings.angular_hbond: false` turns the weight off, leaving distance-only HBond
(the CPU MC search then also applies the legacy binary 100° correction to each
candidate pose). Kernel parity is covered by
`unit/cuda/test_score_gpu_vs_cpu.cpp` (CUDA build only).

### Final score consistency

`backend=` in these sketches is a placeholder: the runner has no such argument, the
backend is fixed when `ud2` is built. The two backends' searches differ, so the poses
written by independent runs, and with them the scores, can differ.

```python
def test_cpu_gpu_scores_agree_for_non_hbond_system():
    """For a system with no H-bonds, CPU and GPU scores must match."""
    cpu_result = run_docking(receptor=R, ligand=HYDROPHOBIC_LIG, backend="cpu", seed=42)
    gpu_result = run_docking(receptor=R, ligand=HYDROPHOBIC_LIG, backend="gpu", seed=42)
    # run_score is on the CPU in both, but it scores whatever pose each search wrote
    assert cpu_result.score == pytest.approx(gpu_result.score, abs=0.01)

def test_cpu_gpu_run_score_uses_angular_hbond():
    """run_score() should apply angular HBond regardless of sampling backend."""
    result = run_docking(receptor=R, ligand=HBOND_LIG, backend="gpu", seed=42)
    # The atom_hbond decomposition should show angular modulation
    hbond_energies = parse_atom_hbond(result.poses[0])
    # At least some atoms should have modified (not full) hbond credit
    # if angular scoring is active
```

---

## 10. Test Data and Organization

### Existing test data

```
unidock_engine/test/data/
├── ff_minimize/tyk2/              # TYK2: protein + 4 ligands (DMS, SDF, PDB)
│   ├── protein.dms, protein.pdb
│   ├── ligand_ejm42.dms, ligand_ejm42.sdf
│   ├── ligand_ejm31.dms, ligand_small1.dms, ligand_small2.dms
│   └── *_enriched.dms             # Pre-enriched variants
├── dev1/                          # Development test case
├── ff/                            # Force field parameters
└── hrotor/                        # Hydrogen-only rotor cases

unidock_processing/test/data/
├── free_docking/molecular_docking/  # 1G9V: receptor + ligand
├── free_docking/virtual_screening/  # 5WIU: virtual screening set
├── constraint_docking/              # Template docking data
├── covalent_docking/1EWL/           # Covalent bond docking
├── receptor_topology/               # Receptor prep test data
├── ligand_topology/                 # Ligand prep test data
├── batch_ligand/                    # Multi-ligand SDF (CDK4)
└── yaml_configurations/             # YAML parsing input

```

### Naming conventions

- **Name files for intent**: `ligand_ejm42.sdf` not `lig_003.sdf`
- **Golden outputs use `_old` suffix**: `res_zalign_old.sdf` (locked reference, in
  the external ud2align test data; its JSON cases use `_ref_cpu`)
- **New outputs use `_new` suffix**: `res_zalign_new.sdf` (generated at test time)

### Test molecule fixtures (external ud2align)

```python
# In the external ud2align package
@pytest.fixture
def simple_mol():      # Ethanol — minimal HBond donor/acceptor
def benzene_mol():     # Aromatic, no HBond
def charged_mol():     # Carboxylate — formal charge
def amine_mol():       # Methylamine — HBond donor
def ketone_mol():      # Acetone — HBond acceptor
```

### Adding new test data

1. Keep test systems **small** — 50 residue binding site, not full 500 residue protein
2. Include both DMS (for C++ tests) and PDB/SDF (for Python tests)
3. Commit expected outputs to version control
4. Document the source (PDB ID, resolution, preparation steps)

---

## 11. Test Tiers and Execution

### Current markers

| Marker | Meaning | Usage |
|---|---|---|
| `@pytest.mark.slow` | Marked as slow (registered in `tests/conftest.py`) | Integration tests in `tests/` |
| (no marker) | Not necessarily fast: `test_protac_docking.py`, `test_free_docking.py` and the plugin docking tests dock | Unit, schema, parsing, some docking |

### Proposed tier system

| Tier | Budget | What | When |
|---|---|---|---|
| **Unit** | < 10s total | C++ Catch2 + Python unit tests | Every build / save |
| **Component** | < 60s | DMS roundtrip, score-only, seed determinism | Pre-commit |
| **Integration** | < 10min | Re-docking golden cases, RMSD checks, output validation | CI / PR |
| **Benchmark** | < 1hr | Multi-system enrichment, cross-seed convergence, performance budgets | Nightly |

### Execution commands

```bash
# Tier 1: Unit (fast)
./build_cpu/test/unit/unit_test                    # C++ unit

# Tier 2: Component
python -m pytest tests/ -m "not slow" -v           # Unmarked integration (PROTAC docking included)
python -m pytest unidock/unidock_processing/test/core/ -v  # Golden engine YAML

# Tier 3: Integration
python -m pytest tests/ -v                         # All integration

# Tier 4: Benchmark
python -m pytest tests/ -m "slow" -v               # Slow integration only
```

### Fixture scoping strategy

Expensive docking runs are session- or module-scoped to amortize cost:

```python
@pytest.fixture(scope="module")
def tyk2_docking_result():
    """Run TYK2 docking once, reuse across all tests in module."""
    return run_docking(receptor=TYK2_REC, ligand=TYK2_LIG, seed=42)
```

Multiple tests then assert different properties of the same result:

```python
def test_score_is_finite(tyk2_docking_result):
    assert np.isfinite(tyk2_docking_result.score)

def test_atom_count_preserved(tyk2_docking_result):
    assert tyk2_docking_result.natom == EXPECTED_NATOM

def test_coordinates_inside_box(tyk2_docking_result):
    assert all_coords_inside_box(tyk2_docking_result.coords, BOX)
```

---

## 12. Coverage Gaps and Priorities

### Critical gaps (should be addressed first)

| Gap | Current state | What to add |
|---|---|---|
| **cal_e_f_cpu full FD** | Individual terms and toy systems only | Full-system FD gradient check on real DMS data (TYK2 ejm42) |

**Recently addressed:**
- **MC search** — `test_mc_cpu.cpp`: energy decrease, timeout, invariants
- **BFGS convergence** — `test_cpu_bfgs.cpp`: never-increase, idempotency, restore-on-failure
- **Spatial grid** — `test_spatial_grid.cpp`: construction, neighbor query, boundary atoms
- **Custom atom types** — `test_custom_atom_type.cpp`: VDW radii, boolean props, scoring
- **Custom FF params** — `test_custom_ff_param.cpp`: sigma/epsilon/charge/torsion/1-4 pairs
- **FD gradients** — `test_cal_e_f_gradient.cpp`: coordinate and dihedral FD on 2- and 3-atom ligands
- **Invariants** — `test_invariants.cpp`: translation/rotation invariance, box penalty FD

### High priority gaps

| Gap | What to add |
|---|---|
| ~~Translation invariance~~ | ~~Addressed in test_invariants.cpp~~ |
| ~~Rotation invariance~~ | ~~Addressed in test_invariants.cpp~~ |
| ~~Box penalty gradient~~ | ~~Addressed in test_invariants.cpp~~ |
| **DockTask run() sequencing** | Test that stages run in correct order |
| **Multi-ligand batching** | Verify batch boundaries don't affect scores |

### Medium priority gaps

| Gap | What to add |
|---|---|
| **Torsion library ranges** | Random angle falls within allowed ranges |
| **Ligand size classes** | Small/medium/large/extra classification is correct |
| ~~PROTAC clustering~~ | ~~Custom cluster atom subset addressed in test_cpu_cluster.cpp~~ |
| **DMS merge** | ud2_molecules table correct after merging N ligands (the check in tests/test_ff_minimize_gating.py skips: its CDK4 receptor is not in the repo) |
| **Error handling** | Corrupt DMS, empty SDF, missing receptor — graceful failures |

---

## 13. Anti-Patterns

### Testing only the happy path

```python
# Incomplete — only tests ideal input
def test_dock():
    result = run_docking(receptor=NICE_REC, ligand=NICE_LIG, seed=42)
    assert result.poses[0].score < 0

# Missing: What about empty SDF? Ligand outside box? Clashing initial pose?
```

### Asserting "not None" instead of correctness

```python
# Bad — passes even if score is completely wrong
def test_scoring():
    result = run_docking(...)
    assert result is not None

# Good — asserts against locked reference
def test_scoring():
    result = run_docking(receptor=TYK2_REC, ligand=TYK2_LIG, seed=42)
    assert result.poses[0].score == pytest.approx(-8.34, abs=0.1)
```

### Tolerance too loose

```python
# Bad — accepts 50% error
assert energy == pytest.approx(expected, rel=0.5)

# Good — appropriate for the quantity
assert energy == pytest.approx(expected, abs=0.01)    # kcal/mol
assert rmsd == pytest.approx(expected, abs=0.001)      # sub-mÅ for reproducibility
```

### Seed left implicit

```python
# Bad — silently depends on the runner's default seed (1234567)
def test_dock():
    result = run_docking(receptor=R, ligand=L)  # no seed!
    assert result.poses[0].score < -5.0

# Good — seed stated in the test
def test_dock():
    result = run_docking(receptor=R, ligand=L, seed=42)
    assert result.poses[0].score < -5.0
```

### AI-generated expected values without ground truth

```python
# Dangerous — where did -7.23 come from?
assert score == pytest.approx(-7.23)

# Safe — value from prior validated run, documented
# Expected: -8.34 from v2.1 validated against crystal RMSD < 1.5 Å
assert score == pytest.approx(-8.34, abs=0.1)
```

### Duplicating work in fixtures

```python
# Bad — runs docking 10 times for 10 tests
def test_score(run_docking_fresh):  ...
def test_rmsd(run_docking_fresh):   ...
def test_atoms(run_docking_fresh):  ...

# Good — run once, assert many properties
@pytest.fixture(scope="module")
def docking_result():
    return run_docking(...)

def test_score(docking_result):  ...
def test_rmsd(docking_result):   ...
def test_atoms(docking_result):  ...
```

---

## Summary

| Principle | Action | Priority |
|---|---|---|
| Lock golden results | RMSD + score snapshots for TYK2, 1G9V, 7SJ3, 1E9 | **Critical** |
| FD gradient checks | Every scoring term: Vina, angular HBond, FF, bias, box | **Critical** |
| Verify invariants | Translation/rotation invariance, symmetry, boundedness | **Critical** |
| Control randomness | `seed=42` everywhere; test deterministic replay | **Critical** |
| Validate DMS contracts | Schema checks, table existence, column types | **High** |
| Keep MC/BFGS coverage | Search and optimizer convergence (test_mc_cpu.cpp, test_cpu_bfgs.cpp) | **Maintained** |
| Guard coordinate math | Quaternion, rotation, RMSD unit tests (already good) | **Maintained** |
| CPU/GPU consistency | Run the CUDA parity tests; test final-score equivalence | **High** |
| Set time budgets | Score-only < 2s, single docking < 30s | **Medium** |
| Keep data small and named | 50-residue pockets, intent-named files | **Ongoing** |

> **Ground truth ownership**: Crystal structures, experimental binding data, and
> physics invariants define correctness. Golden values come from validated runs
> against those references — not from the code itself. When values change,
> the commit message must explain why.
