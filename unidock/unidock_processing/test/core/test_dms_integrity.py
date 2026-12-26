"""Regression tests for DMS metadata. No docking engine or receptor is required."""
from contextlib import closing
import sqlite3
from types import SimpleNamespace

import pytest
from rdkit import Chem

from unidock_processing.core import dms


def _molecule(smiles="C[NH3+]"):
    mol = Chem.MolFromSmiles(smiles)
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(i, (i * 1.23549, 0, 0))
    mol.AddConformer(conf)
    return mol


def _particles(db, rows):
    cur = db.cursor()
    cur.execute("CREATE TABLE particle(id INTEGER PRIMARY KEY, anum INTEGER, x REAL, y REAL, z REAL)")
    cur.executemany("INSERT INTO particle VALUES(?,?,?,0,0)", rows)
    return cur


@pytest.mark.parametrize("x", [1.23549, 1.2355])
@pytest.mark.parametrize("reverse", [False, True])
def test_merged_charge_survives_rounding_and_reordering(x, reverse):
    with closing(sqlite3.connect(":memory:")) as db:
        n, c = (5, 6) if reverse else (6, 5)
        cur = _particles(db, [(4, 7, x), (c, 6, 0), (n, 7, x)])
        dms.create_merged_enrichment_tables(cur)
        dms.write_sdf_tables_merged(cur, "example", _molecule(), 1, 5)
        assert cur.execute("SELECT * FROM ud2_formal_charges").fetchall() == [(n, 1, 1)]


@pytest.mark.parametrize("direction, code", [
    (Chem.BondDir.NONE, None), (Chem.BondDir.BEGINWEDGE, 1),
    (Chem.BondDir.BEGINDASH, 6), (Chem.BondDir.UNKNOWN, None),
])
@pytest.mark.parametrize("merged", [False, True])
def test_bond_direction_and_order(direction, code, merged):
    mol = _molecule()
    mol.GetBondWithIdx(0).SetBondDir(direction)
    with closing(sqlite3.connect(":memory:")) as db:
        if merged:
            cur = _particles(db, [(5, 7, 1.2355), (6, 6, 0)])
            dms.create_merged_enrichment_tables(cur)
            dms.write_sdf_tables_merged(cur, "example", mol, 1, 5)
            expected = (1, 6, 5, code)
        else:
            cur = _particles(db, [(0, 6, 0), (1, 7, 1.2355)])
            dms.write_sdf_tables_from_mol(cur, "example", mol)
            expected = (0, 1, code)
        assert cur.execute("SELECT * FROM ud2_bond_stereo").fetchall() == (
            [] if code is None else [expected]
        )


def _builder(mol):
    atoms = [[0, 0, 0, 5 if a.GetAtomicNum() == 7 else 2, 0] for a in mol.GetAtoms()]
    data = {"atoms": atoms, "torsions": [], "root_atoms": [0]}
    return SimpleNamespace(total_ligand_info_summary_dict={"MOL_1": data}, ligand_mol_list=[mol])


def test_merged_scoring_uses_same_correspondence_as_charge(tmp_path):
    path = tmp_path / "merged.dms"
    mol = _molecule("[NH3+]c1ccccc1")
    with closing(sqlite3.connect(path)) as db, db:
        rows = [(11 - i, a.GetAtomicNum(), 1.2355 if i == 1 else i * 1.23549)
                for i, a in enumerate(mol.GetAtoms())]
        _particles(db, rows)
        db.execute("CREATE TABLE ud2_molecules(molecule_id, mol_name, atom_offset, natom)")
        db.execute("INSERT INTO ud2_molecules VALUES(1, 'MOL_1', 5, 7)")
    dms.enrich_merged_ligand_dms(path, _builder(mol))
    assert dms.dms_has_ud2_atom_props(path)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT * FROM ud2_formal_charges").fetchall() == [(11, 1, 1)]
        assert db.execute("SELECT * FROM ud2_atom_aromatic ORDER BY atom_id").fetchall() == [
            (i,) for i in range(5, 11)
        ]


@pytest.mark.parametrize("second_x", [0.0001, 1.4])
def test_non_bijective_or_distant_mapping_rolls_back(tmp_path, second_x):
    path = tmp_path / "invalid.dms"
    with closing(sqlite3.connect(path)) as db, db:
        _particles(db, [(5, 6, 0), (6, 6, second_x)])
        db.execute("CREATE TABLE ud2_molecules(molecule_id, mol_name, atom_offset, natom)")
        db.execute("INSERT INTO ud2_molecules VALUES(1, 'MOL_1', 5, 2)")
        db.execute("CREATE TABLE ud2_metadata(previous TEXT)")
        db.execute("INSERT INTO ud2_metadata VALUES('keep')")
    with pytest.raises(ValueError, match="molecule 1 at offset 5"):
        dms.enrich_merged_ligand_dms(path, _builder(_molecule("CC")))
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT previous FROM ud2_metadata").fetchall() == [("keep",)]


def test_ambiguous_same_element_matches_are_rejected():
    mol = _molecule("CC")
    mol.GetConformer().SetAtomPosition(1, (0.01, 0, 0))
    with closing(sqlite3.connect(":memory:")) as db:
        cur = _particles(db, [(5, 6, 0), (6, 6, 0.01)])
        dms.create_merged_enrichment_tables(cur)
        with pytest.raises(ValueError, match="ambiguous"):
            dms.write_sdf_tables_merged(cur, "example", mol, 1, 5)


@pytest.mark.parametrize("rows, valid", [
    ([(0, 2), (1, 2)], True),
    ([(0, 2), (0, 2)], False),
    ([(0, None), (1, 2)], False),
    ([(0, 2)], False),
    ([(0, 2), (1, 2), (2, 2)], False),
    ([(0, 2), (1, -1)], False),
    ([(0, 2), (1, 999)], False),
    ([(0, 2), (1, 2.5)], False),
])
def test_external_vina_assignments(tmp_path, rows, valid):
    path = tmp_path / "external.dms"
    with closing(sqlite3.connect(path)) as db, db:
        _particles(db, [(0, 6, 0), (1, 6, 1)])
        db.execute("CREATE TABLE ud2_atom_props(atom_id INTEGER, vina_type INTEGER)")
        db.executemany("INSERT INTO ud2_atom_props VALUES(?,?)", rows)
    assert dms.dms_has_ud2_atom_props(path) is valid


def test_probe_does_not_create_missing_file(tmp_path):
    path = tmp_path / "missing.dms"
    assert not dms.dms_has_ud2_atom_props(path)
    assert not path.exists()


@pytest.mark.parametrize("element, code, valid", [
    (1, 0, True), (6, 3, True), (6, 5, False), (7, 0, False), (6, 20, False),
    (30, 20, True), (34, 20, True), (5, 20, True), (85, 20, True), (None, 20, False),
])
def test_external_types_check_elements_and_metal_fallback(tmp_path, element, code, valid):
    path = tmp_path / "external.dms"
    with closing(sqlite3.connect(path)) as db, db:
        _particles(db, [(4, element, 0)])
        db.execute("CREATE TABLE ud2_atom_props(atom_id INTEGER, vina_type INTEGER)")
        db.execute("INSERT INTO ud2_atom_props VALUES(4, ?)", (code,))
    assert dms.dms_has_ud2_atom_props(path) is valid


def test_receptor_maps_by_real_particle_ids(tmp_path):
    path = tmp_path / "receptor.dms"
    with closing(sqlite3.connect(path)) as db, db:
        _particles(db, [(4, 6, 0), (9, 7, 1)])
    legacy = [[0, 0, 0, 3, 0.1], [1, 0, 0, 5, -0.1]]
    for rows in (legacy, [legacy[1] + [9], legacy[0] + [4]]):
        dms.enrich_receptor_dms(path, rows)
        assert dms.dms_has_ud2_atom_props(path)
        with closing(sqlite3.connect(path)) as db:
            assert db.execute("SELECT * FROM ud2_atom_props ORDER BY atom_id").fetchall() == [
                (4, 3, 0.1), (9, 5, -0.1),
            ]


@pytest.mark.parametrize("change", [
    "missing", "duplicate", "orphan", "mixed", "coordinates", "element", "null", "insert",
])
def test_receptor_failure_preserves_original_assignments(tmp_path, change):
    path = tmp_path / "receptor.dms"
    with closing(sqlite3.connect(path)) as db, db:
        _particles(db, [(0, 6, 0), (1, 7, 1)])
        db.execute("CREATE TABLE ud2_atom_props(previous TEXT)")
        db.execute("INSERT INTO ud2_atom_props VALUES('keep')")
    rows = [[0, 0, 0, 2, 0, 0], [1, 0, 0, 5, 0, 1]]
    if change == "missing":
        rows.pop()
    elif change == "mixed":
        rows[1].pop()
    else:
        index, value = {
            "duplicate": (5, 0), "orphan": (5, 2), "coordinates": (0, 0.0),
            "element": (3, 3), "null": (3, None), "insert": (4, object()),
        }[change]
        rows[1][index] = value
    with pytest.raises((ValueError, sqlite3.Error)):
        dms.enrich_receptor_dms(path, rows)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT previous FROM ud2_atom_props").fetchall() == [("keep",)]


@pytest.mark.parametrize("merged", [False, True])
def test_reordered_ligand_uses_one_map_for_every_table(tmp_path, merged):
    from unidock_processing.ligand_topology.scoring_annotations import torsion_penalty_rows
    mol = _molecule("CCC[NH3+]")
    mol.GetBondWithIdx(0).SetBondDir(Chem.BondDir.BEGINDASH)
    off = 5 if merged else 0
    order = [3, 2, 0, 1]
    ids = {idx: off + pid for pid, idx in enumerate(order)}
    path = tmp_path / "ligand.dms"
    with closing(sqlite3.connect(path)) as db, db:
        _particles(db, [(ids[i], a.GetAtomicNum(), i * 1.23549) for i, a in enumerate(mol.GetAtoms())])
        if merged:
            db.execute("CREATE TABLE ud2_molecules(molecule_id, mol_name, atom_offset, natom)")
            db.execute("INSERT INTO ud2_molecules VALUES(1, 'MOL_1', 5, 4)")
    builder = _builder(mol)
    info = builder.total_ligand_info_summary_dict["MOL_1"]
    info["atoms"] = [[i * 1.23549, 0, 0, code, i + 1] for i, code in enumerate([2, 2, 3, 5])]
    info["torsions"] = [[[0, 1, 2, 3], 24., [[-90, 90]], [2, 3]]]
    if merged:
        dms.enrich_merged_ligand_dms(path, builder)
    else:
        dms.enrich_ligand_dms(path, info["atoms"], info["torsions"], [0], rdkit_mol=mol)
    assert dms.dms_has_ud2_atom_props(path)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT vina_type, ff_type FROM ud2_atom_props ORDER BY atom_id").fetchall() == [
            (5, 4), (3, 3), (2, 1), (2, 2),
        ]
        assert db.execute("SELECT atom_id FROM ud2_root_atoms").fetchall() == [(ids[0],)]
        assert db.execute("SELECT atom_i, atom_j, atom_k, atom_l, mobile_atoms FROM ud2_torsions").fetchone() == (
            ids[0], ids[1], ids[2], ids[3], f"{ids[2]},{ids[3]}",
        )
        assert db.execute("SELECT atom_id, formal_charge FROM ud2_formal_charges").fetchall() == [(ids[3], 1)]
        assert db.execute("SELECT bond_p0, bond_p1, stereo FROM ud2_bond_stereo").fetchall() == [
            (ids[0], ids[1], 6),
        ]
        penalties = torsion_penalty_rows(mol)
        assert penalties
        assert db.execute("SELECT atom_i, atom_j, atom_k, atom_l FROM ud2_torsion_penalties").fetchall() == [
            tuple(ids[i] for i in row[:4]) for row in penalties
        ]


def test_single_rolls_back_placement_and_existing_tables(tmp_path):
    path = tmp_path / "ligand.dms"
    with closing(sqlite3.connect(path)) as db, db:
        _particles(db, [(0, 6, 0), (1, 7, 1.23549)])
        db.execute("CREATE TABLE ud2_atom_props(previous TEXT)")
        db.execute("INSERT INTO ud2_atom_props VALUES('keep')")
    # Trigger a late INSERT error, after the template has moved the coordinates.
    with pytest.raises(sqlite3.Error):
        dms.enrich_ligand_dms(path, [[2, 0, 0, 2, 0], [3, 0, 0, 5, object()]], [], [0],
                              rdkit_mol=_molecule(), template_core_atoms=[0])
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT x FROM particle ORDER BY id").fetchall() == [(0.,), (1.23549,)]
        assert db.execute("SELECT previous FROM ud2_atom_props").fetchall() == [("keep",)]


@pytest.mark.parametrize("alter", [
    "DELETE FROM ud2_molecules WHERE molecule_id=1",
    "UPDATE ud2_molecules SET molecule_id=0",
    "UPDATE ud2_molecules SET mol_name='MOL_0'",
    "UPDATE ud2_molecules SET mol_name='MOL_2' WHERE molecule_id=1",
    "UPDATE ud2_molecules SET atom_offset=1 WHERE molecule_id=1",
    "UPDATE ud2_molecules SET natom=1 WHERE molecule_id=1",
    "UPDATE particle SET anum=7 WHERE id=2",
])
def test_merged_boundary_failure_preserves_previous_tables(tmp_path, alter):
    path = tmp_path / "merged.dms"
    with closing(sqlite3.connect(path)) as db, db:
        _particles(db, [(0, 6, 0), (1, 7, 1.23549), (2, 6, 0), (3, 7, 1.23549)])
        db.execute("CREATE TABLE ud2_molecules(molecule_id, mol_name, atom_offset, natom)")
        db.execute("INSERT INTO ud2_molecules VALUES(0, 'MOL_0', 0, 2),(1, 'MOL_1', 2, 2)")
        db.execute("CREATE TABLE ud2_metadata(previous TEXT)")
        db.execute("INSERT INTO ud2_metadata VALUES('keep')")
        db.execute(alter)
    builder = _builder(_molecule())
    builder.total_ligand_info_summary_dict["MOL_0"] = builder.total_ligand_info_summary_dict["MOL_1"]
    builder.ligand_mol_list.append(_molecule())
    with pytest.raises(ValueError):
        dms.enrich_merged_ligand_dms(path, builder)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT previous FROM ud2_metadata").fetchall() == [("keep",)]


def test_prepared_ff_types_follow_reversed_sdf_order():
    pytest.importorskip("msys")
    from pathlib import Path

    data = Path(__file__).resolve().parents[3] / "unidock_engine/test/data/ff_minimize/tyk2"
    path = str(data / "ligand_ejm42_enriched.dms")
    mol = Chem.SDMolSupplier(str(data / "ligand_ejm42.sdf"), removeHs=False)[0]
    assert mol is not None
    assert dms.dms_has_ud2_atom_props(path)
    original_types, original_charges = dms.read_gaff2_types_from_dms(path)
    reversed_mol = Chem.RenumberAtoms(mol, list(reversed(range(mol.GetNumAtoms()))))
    types, charges = dms.read_gaff2_types_from_dms(path, reversed_mol)
    assert types == original_types[::-1]
    assert charges == original_charges[::-1]


def test_msys_merge_preserves_previous_output_on_failed_save(tmp_path, monkeypatch):
    msys = pytest.importorskip("msys")
    mols = [_molecule(), _molecule()]
    paths = {f"MOL_{i}": dms.build_ligand_dms_minimal(f"lig{i}.sdf", str(tmp_path), mol)
             for i, mol in enumerate(mols)}
    path = tmp_path / "merged.dms"
    dms.merge_ligand_dms_files(paths, str(path))
    builder = _builder(mols[1])
    builder.ligand_mol_list = mols
    builder.total_ligand_info_summary_dict["MOL_0"] = builder.total_ligand_info_summary_dict["MOL_1"]
    dms.enrich_merged_ligand_dms(path, builder)
    assert dms.dms_has_ud2_atom_props(path)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT * FROM ud2_formal_charges ORDER BY atom_id").fetchall() == [
            (1, 0, 1), (3, 1, 1),
        ]
    previous = path.read_bytes()
    save_dms = msys.SaveDMS

    def interrupted_save(system, filename):
        save_dms(system, filename)
        raise OSError("write failed")

    monkeypatch.setattr(msys, "SaveDMS", interrupted_save)
    with pytest.raises(OSError, match="write failed"):
        dms.merge_ligand_dms_files(paths, str(path))
    assert path.read_bytes() == previous
