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
    data = {"atoms": [[0, 0, 0, 2, 0]] * mol.GetNumAtoms(), "torsions": [], "root_atoms": [0]}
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
