"""Identity and per-run output checks for the protocol runner."""
from contextlib import closing
from pathlib import Path
import sqlite3

import pytest
from rdkit import Chem


def test_full_receptor_retains_particle_ids_across_residue_groups(tmp_path, monkeypatch):
    from unidock_processing.unidocktools import unidock_receptor_topology_builder as receptor
    from unidock_processing.core.dms import enrich_receptor_dms

    # Grouping a cofactor last swaps two carbons. An element check alone misses this.
    path = tmp_path / "test.dms"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE particle(id INTEGER PRIMARY KEY, anum INTEGER, x REAL, y REAL, z REAL)")
        db.executemany("INSERT INTO particle VALUES (?,6,?,0,0)", [(5, 0), (7, 1), (8, 2)])

    def residue(idx, vina_type):
        mol = Chem.MolFromSmiles('C')
        atom = mol.GetAtomWithIdx(0)
        atom.SetIntProp('internal_atom_idx', idx)
        atom.SetProp('vina_atom_type', vina_type)
        for key, value in [('x', idx), ('y', 0), ('z', 0), ('atom_charge', 0)]:
            atom.SetDoubleProp(key, float(value))
        return mol

    protein = [residue(0, 'C_H'), residue(2, 'C_H')]
    cofactors = [residue(1, 'C_P')]
    monkeypatch.setattr(receptor.msys, 'LoadDMS', lambda p: None)
    monkeypatch.setattr(receptor, 'prepare_receptor_residue_mol_list', lambda s: (None, protein, cofactors))
    builder = receptor.UnidockReceptorTopologyBuilder(str(path), working_dir_name=str(tmp_path))
    builder.generate_receptor_topology()
    builder.analyze_receptor_topology()
    assert [row[-1] for row in builder.atom_info_nested_list] == [5, 7, 8]
    enrich_receptor_dms(str(path), builder.atom_info_nested_list)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT atom_id,vina_type FROM ud2_atom_props ORDER BY atom_id").fetchall() == [
            (5, 2), (7, 3), (8, 2)]
    cofactors[0] = residue(2, 'C_P')
    with pytest.raises(ValueError, match="duplicate receptor atom"):
        builder.analyze_receptor_topology()


def test_reusing_a_working_directory_isolates_previous_batches(tmp_path, monkeypatch):
    from unidock_processing.core import runner
    monkeypatch.setattr(runner, 'load_plugins', lambda: [])
    result = tmp_path / "out.sdf"
    protocol = runner.UnidockProtocolRunner("r.pdb", ["l.sdf"], (0.0, 0.0, 0.0), working_dir_name=str(tmp_path),
                                            docking_pose_sdf_file_name=str(result))
    old = Path(protocol.unidock2_output_dir_name) / "ligand_2.sdf"
    old.write_text("older batch\n")

    def run():
        (Path(protocol.unidock2_output_dir_name) / "ligand_1.sdf").write_text("current batch\n")

    monkeypatch.setattr(protocol, "_run_engine", run)
    protocol._dock_prepared(None, False)
    assert result.read_text() == "current batch\n"
    assert old.read_text() == "older batch\n"
    monkeypatch.setattr(protocol, "_run_engine", lambda: None)
    with pytest.raises(FileNotFoundError, match="no SDF"):
        protocol._dock_prepared(None, False)


@pytest.mark.parametrize("existing", ["free", "input", "other", "symlink", "hardlink"])
def test_enrichment_preserves_receptor_and_previous_output(tmp_path, existing):
    from unidock_processing.core.dms import dms_has_ud2_atom_props, enrich_receptor_copy

    default = tmp_path / "receptor_enriched.dms"
    source = default if existing == "input" else tmp_path / "input.dms"
    with closing(sqlite3.connect(source)) as db, db:
        db.execute("CREATE TABLE particle(id INTEGER PRIMARY KEY, anum INTEGER, x REAL, y REAL, z REAL)")
        db.execute("INSERT INTO particle VALUES (5, 6, 0, 0, 0)")
    source.chmod(0o444)
    if existing == "other":
        default.write_bytes(b"previous result")
    elif existing == "symlink":
        default.symlink_to(source)
    elif existing == "hardlink":
        import os
        os.link(source, default)
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    copy = Path(enrich_receptor_copy(str(source), str(tmp_path), [[0, 0, 0, 2, 0, 5]]))
    assert dms_has_ud2_atom_props(copy)
    assert (copy == default) == (existing == "free")
    assert not copy.samefile(source)
    assert all(p.read_bytes() == data for p, data in before.items())
    with pytest.raises(ValueError, match="count mismatch"):
        enrich_receptor_copy(str(source), str(tmp_path), [])
    assert set(tmp_path.iterdir()) == set(before) | {copy}
