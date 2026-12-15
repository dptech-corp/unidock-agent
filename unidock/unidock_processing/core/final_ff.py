"""Pass the CNN-selected coordinates to native FF minimization, preserving their SDF order and ranking tags."""
from collections import Counter
from contextlib import closing
from pathlib import Path
import os
import re
import sqlite3
import tempfile

from unidock_processing.cnn_rescore.atom_types import iter_records


# Only these properties describe the relaxed coordinates. Other properties come
# verbatim from the selected SDF record, including its original Vina and CNN ranks.
_FF_PROPERTY = re.compile(
    r"^>\s*<(?:opt_ff_vina_affinity_score|ff_(?:total_energy|interaction_energy|intra_ligand_energy)"
    r"|ff_minimize_(?:status|steps|gradient_norm)"
    r"|(?:atom_|decomp_unwritten_)ff_\w+)>[^\n]*\n[^\n]*\n\n", re.M
)


def minimize_selected_sdf(selected_sdf, final_sdf, workdir, run_selected):
    """Run the native engine on selected coordinates using the existing enriched DMS topology."""
    with tempfile.TemporaryDirectory(dir=workdir, prefix="final_ff_") as tmp:
        db_path = Path(tmp) / "selected.sqlite"
        output_dir = Path(tmp) / "poses"
        output_dir.mkdir()
        ranks = Counter()
        with closing(sqlite3.connect(db_path)) as db:
            db.execute("CREATE TABLE selected_poses (name TEXT, rank INTEGER, xyz TEXT, "
                       "PRIMARY KEY(name, rank))")
            for name, _, xyz, _ in iter_records(selected_sdf):
                coords = " ".join(str(value) for atom in xyz for value in atom)
                db.execute("INSERT INTO selected_poses VALUES (?, ?, ?)", (name, ranks[name], coords))
                ranks[name] += 1
            db.commit()

        run_selected(selected_poses=str(db_path), output_dir=str(output_dir))
        optimized = {}
        for batch in sorted(output_dir.glob("*.sdf")):
            for name, props, _, record in iter_records(batch):
                rank = int(props["ud2_pose_index"])
                key = name, rank
                if key in optimized or not 0 <= rank < ranks[name]:
                    raise RuntimeError(f"Unexpected FF output for {name!r} at selected rank {rank}")
                optimized[key] = record
        if len(optimized) != sum(ranks.values()):
            raise RuntimeError(f"FF returned {len(optimized)} of {sum(ranks.values())} selected poses")

        ranks.clear()
        # Publish only after every selected record has a matching engine result.
        with tempfile.NamedTemporaryFile(mode="w", dir=Path(final_sdf).parent, delete=False) as out:
            try:
                for name, _, _, original in iter_records(selected_sdf):
                    relaxed = optimized.pop((name, ranks[name]))
                    ranks[name] += 1
                    structure, relaxed_tags = relaxed.split("M  END\n", 1)
                    original_tags = original.split("M  END\n", 1)[1]
                    ff_tags = "".join(_FF_PROPERTY.findall(relaxed_tags))
                    out.write(structure + "M  END\n" + ff_tags + _FF_PROPERTY.sub("", original_tags))
                out.close()
                os.replace(out.name, final_sdf)
            finally:
                if os.path.exists(out.name):
                    os.unlink(out.name)
