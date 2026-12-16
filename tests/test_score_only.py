"""Exercise the real ud2 score task with no CUDA devices visible."""
import os
from pathlib import Path
import sqlite3
import subprocess

import numpy as np
import pytest
from rdkit import Chem

from tests.conftest import FF_DATA_DIR
from tests.helpers import find_ud2_binary


@pytest.mark.parametrize("selected", [False, True], ids=["input", "selected"])
def test_fixed_pose_score_without_gpu(tmp_path, selected):
    binary = find_ud2_binary()
    if binary is None:
        pytest.skip("ud2 binary not found")

    ligand = Path(FF_DATA_DIR) / "ligand_ejm42_enriched.dms"
    with sqlite3.connect(f"{ligand.as_uri()}?mode=ro", uri=True) as db:
        xyz = np.array(db.execute("SELECT x, y, z FROM particle ORDER BY id").fetchall())

    # Reference Vina scores from the original single-pose and selected-pose paths.
    expected = [(xyz, -2.758, -2.764)]
    if selected:
        # The less favorable pose comes first to catch unintended sorting.
        expected.insert(0, (xyz + [1.0, 0, 0], 3.072, 2.085))
        with sqlite3.connect(tmp_path / "selected.sqlite") as db:
            db.execute("CREATE TABLE selected_poses (name TEXT, rank INTEGER, xyz TEXT)")
            for rank, (coords, _, _) in enumerate(expected):
                # The bundled TYK2 DMS has no molecule name.
                db.execute("INSERT INTO selected_poses VALUES ('', ?, ?)",
                           (rank, " ".join(map(str, coords.ravel()))))

    config = tmp_path / "score.yaml"
    config.write_text(f"""\
Advanced: {{seed: 9996, num_pose: 2, tor_lib: false, ff_minimize_steps: 0}}
Hardware: {{ncpu: 1}}
Settings:
  task: score
  decomp: true
  center_x: -4.5569
  center_y: 25.1376
  center_z: -30.5847
  size_x: 30
  size_y: 30
  size_z: 30
Outputs: {{dir: poses}}
Inputs:
  ligand_dms_full: {ligand}
  receptor_dms_full: {FF_DATA_DIR}/receptor_enriched.dms
""" + ("  selected_poses: selected.sqlite\n" if selected else ""))
    result = subprocess.run(
        [binary, str(config)], cwd=tmp_path, capture_output=True, text=True,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), timeout=30,
    )
    log = result.stdout + result.stderr
    assert result.returncode == 0, log
    assert "Scoring fixed poses on CPU" in log
    assert "Global Search (MC)" not in log
    assert "Memory Allocation on GPU" not in log

    sdf, = (tmp_path / "poses").glob("*.sdf")
    molecules = list(Chem.SDMolSupplier(str(sdf), removeHs=False))
    assert len(molecules) == len(expected)
    for rank, (coords, pose, affinity) in enumerate(expected):
        mol = molecules[rank]
        assert mol is not None, f"Cannot parse SDF record {rank}"
        assert int(mol.GetProp("ud2_pose_index")) == rank
        np.testing.assert_allclose(mol.GetConformer().GetPositions(), coords, atol=1e-4, rtol=0)
        assert float(mol.GetProp("vina_pose_score")) == pytest.approx(pose, abs=0.001)
        assert float(mol.GetProp("vina_affinity_score")) == pytest.approx(affinity, abs=0.001)
        assert not mol.HasProp("opt_ff_vina_affinity_score")
        for key in ("atom_inter_energy", "atom_ff_total"):
            assert len(mol.GetProp(key).split()) == len(coords)
