"""Compare fixed-pose inter terms with a full-receptor control (issue #6).

Run `python tests/validate_fixed_pose_extents.py --binary build/bin/ud2` or
use `--pipeline` with the matching pybind module on PYTHONPATH. Exit 3
means the inter term changed. Compare the terms separately because enlarging
the box also removes its penalty. The pair IDs below are computed from the
stored Vina types and coordinates, not extracted from the engine. The TYK2
fixture has known typing discrepancies (#4) and is not a chemistry standard.

The CLI and pybind both crop before DockTask loads selected ranks. To support
outlying fixed sites, extend receptor selection to cover every supplied rank
plus 8 Å, preserving the original penalty box and directional topology.
Alternatively reject the molecule, rank and site explicitly before scoring.
Neither policy is assumed for minimization or search.
"""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import tempfile

import numpy as np
from rdkit import Chem
import yaml


DATA = Path(__file__).resolve().parents[1] / "unidock/unidock_engine/test/data/ff_minimize/tyk2"
LIGAND = DATA / "ligand_ejm42_enriched.dms"
RECEPTOR = DATA / "receptor_enriched.dms"
CENTER = (-4.5569, 25.1376, -30.5847)
FULL = (80, 80, 80)


def sites(path):
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute(
            "SELECT p.id, p.x, p.y, p.z, a.vina_type FROM particle p "
            "JOIN ud2_atom_props a ON a.atom_id=p.id ORDER BY p.id"
        ).fetchall()
    values = np.array(rows)
    return values[:, 0].astype(int), values[:, 1:4], values[:, 4] != 0


def score(args, directory, size, poses, selected):
    directory.mkdir()
    output = directory / "poses"
    inputs = dict(ligand_dms_full=str(LIGAND), receptor_dms_full=str(RECEPTOR))
    if selected:
        path = directory / "selected.sqlite"
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("CREATE TABLE selected_poses (name TEXT, rank INTEGER, xyz TEXT)")
            for rank, xyz in enumerate(poses):
                db.execute("INSERT INTO selected_poses VALUES ('', ?, ?)",
                           (rank, " ".join(map(str, xyz.ravel()))))
        inputs["selected_poses"] = str(path)

    if args.pipeline:
        import pipeline
        pipeline.run_docking_pipeline(
            str(LIGAND), str(RECEPTOR), str(output), *CENTER, *size,
            task="score", decomp=True, ff_minimize_steps=0, num_pose=2, seed=9996,
            selected_poses=inputs.get("selected_poses", ""),
        )
    else:
        config = dict(
            Advanced=dict(seed=9996, num_pose=2, tor_lib=False, ff_minimize_steps=0),
            Hardware=dict(ncpu=1),
            Settings=dict(task="score", decomp=True,
                          center_x=CENTER[0], center_y=CENTER[1], center_z=CENTER[2],
                          size_x=size[0], size_y=size[1], size_z=size[2]),
            Outputs=dict(dir=str(output)), Inputs=inputs,
        )
        cfg = directory / "score.yaml"
        cfg.write_text(yaml.safe_dump(config))
        run = subprocess.run([str(args.binary), str(cfg)], cwd=directory, text=True,
                             capture_output=True, timeout=30, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        if run.returncode:
            raise RuntimeError(run.stdout + run.stderr)

    sdf, = output.glob("*.sdf")
    molecules = list(Chem.SDMolSupplier(str(sdf), removeHs=False))
    if len(molecules) != len(poses):
        raise ValueError("Unexpected number of output poses")
    for rank, mol in enumerate(molecules):
        if mol is None or int(mol.GetProp("ud2_pose_index")) != rank:
            raise ValueError(f"Invalid SDF at rank {rank}")
        np.testing.assert_allclose(mol.GetConformer().GetPositions(), poses[rank], atol=1e-4, rtol=0)
    return [{k: float(m.GetProp("vina_pose_" + k)) for k in ("inter", "intra", "penalty")}
            for m in molecules]


def compare(args, root):
    lids, xyz, active = sites(LIGAND)
    rids, receptor, keep = sites(RECEPTOR)
    rids, receptor = rids[keep], receptor[keep]
    if not np.all(np.abs(receptor - CENTER) <= np.array(FULL) / 2):
        raise ValueError("Full-receptor control no longer covers the fixture")

    changed = False
    # Only the second selected rank extends beyond the z faces.
    for name, size, poses in [
        ("input", (4, 30, 30), [xyz]),
        ("selected", (30, 30, 9), [xyz, xyz - [0, 0, 4.4]]),
    ]:
        wide = score(args, root / (name + "-full"), FULL, poses, name == "selected")
        narrow = score(args, root / name, size, poses, name == "selected")
        half = np.array(size) / 2
        cropped = np.any(np.abs(receptor - CENTER) > half + 8, axis=1)
        for rank, (pose, ref, observed) in enumerate(zip(poses, wide, narrow)):
            lig = pose[active]
            distances2 = np.sum((lig[:, None] - receptor) ** 2, axis=2)
            contacts = distances2 < 64
            lost = np.argwhere(contacts & cropped)
            pairs = [(int(lids[active][i]), int(rids[j])) for i, j in lost]
            penalty = 1e6 * np.maximum(np.abs(lig - CENTER) - half, 0).sum()
            np.testing.assert_allclose(ref["penalty"], 0)
            np.testing.assert_allclose(observed["penalty"], penalty, atol=0, rtol=1e-5)
            np.testing.assert_allclose(observed["intra"], ref["intra"], atol=0.001, rtol=0)
            if not np.all(np.abs(lig.mean(axis=0) - CENTER) <= half):
                raise ValueError("Expected centroid to remain inside the box")
            if bool(pairs) != (name == "input" or rank == 1):
                raise ValueError("Fixture no longer isolates the intended crop boundary")
            differs = not np.isclose(observed["inter"], ref["inter"], atol=0.001, rtol=0)
            changed |= differs
            print(json.dumps(dict(case=name, rank=rank, size=size, full=ref, narrow=observed,
                                  contacts=int(contacts.sum()), omitted_count=len(pairs),
                                  omitted_pairs=pairs, changed=differs)))
    return 3 if changed else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--binary", type=lambda p: Path(p).resolve())
    mode.add_argument("--pipeline", action="store_true")
    with tempfile.TemporaryDirectory() as tmp:
        raise SystemExit(compare(parser.parse_args(), Path(tmp)))
