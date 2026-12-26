"""Exercise the command as a standalone source-tree audit using synthetic DMS files."""
from contextlib import closing
import json
from pathlib import Path
import runpy
import sqlite3
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "audit_receptor_dms.py"


def test_audit_uses_current_vina_type_ids():
    table = ROOT / "unidock/unidock_processing/unidocktools/unidock_vina_atom_types.py"
    types = runpy.run_path(str(SCRIPT))["VINA_TYPES"]
    assert {name: code for code, (name, _) in types.items()} == runpy.run_path(str(table))["VINA_ATOM_TYPE_DICT"]


def _fixture(path, assignments):
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE particle(id INTEGER PRIMARY KEY, anum INTEGER, resname TEXT)")
        db.executemany("INSERT INTO particle VALUES(?,?,?)", [
            (7, 6, "ALA"), (12, 7, "HIS"), (15, 1, "HIE"), (22, 8, "LIG"),
        ])
        db.execute("CREATE TABLE ud2_atom_props(atom_id, vina_type INTEGER)")
        db.executemany("INSERT INTO ud2_atom_props VALUES(?,?)", assignments)


def _run(path, *args):
    return subprocess.run([sys.executable, "-I", str(SCRIPT), str(path), *args],
                          text=True, capture_output=True)


def test_shuffled_sparse_keys_are_valid(tmp_path):
    path = tmp_path / "receptor #1.dms"
    _fixture(path, [(15, 0), (7, 3), (22, 10), (12, 5)])
    result = _run(path)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["checked"] == 4


def test_permuted_assignments_are_identified_without_rewriting(tmp_path):
    path = tmp_path / "receptor.dms"
    _fixture(path, [(7, 3), (12, 0), (15, 5), (22, 10)])
    original = path.read_bytes()
    result = _run(path, "--limit", "1")
    assert result.returncode == 1
    report = json.loads(result.stdout)
    assert report["mismatch_count"] == report["hydrogen_mismatch_count"] == 2
    assert report["mismatches"] == [
        dict(atom_id=12, anum=7, vina_type=0, type_name="H", expected_anum=1),
    ]
    assert path.read_bytes() == original


def test_unsupported_classes_are_reported_separately(tmp_path):
    path = tmp_path / "unsupported.dms"
    _fixture(path, [(7, 20), (12, 999), (15, 0), (22, 10)])
    result = _run(path)
    assert result.returncode == 1
    report = json.loads(result.stdout)
    assert (report["checked"], report["mismatch_count"], report["unsupported_count"]) == (2, 0, 2)
    assert [item["type_name"] for item in report["unsupported"]] == ["Met_D", None]


def test_missing_duplicate_null_and_orphan_keys_do_not_cancel(tmp_path):
    path = tmp_path / "invalid.dms"
    _fixture(path, [(7, 3), (7, 3), (15, None), (22, 10), (35, 0)])
    report = json.loads(_run(path).stdout)
    assert report["checked"] == 1
    assert [item["atom_id"] for item in report["invalid_ids"]] == [7, 12, 15, 35]


def test_missing_database_is_not_created(tmp_path):
    path = tmp_path / "missing.dms"
    assert _run(path).returncode == 2
    assert not path.exists()


def test_noninteger_ids_do_not_match_integer_particle_keys(tmp_path):
    path = tmp_path / "wrong-storage.dms"
    _fixture(path, [(7.0, 3), (12, 5), (15, 0), (22, 10)])
    result = _run(path)
    assert result.returncode == 1
    report = json.loads(result.stdout)
    assert report["checked"] == 3
    assert report["invalid_id_count"] == 2
