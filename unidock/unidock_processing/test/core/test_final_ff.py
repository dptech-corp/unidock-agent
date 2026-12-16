import sqlite3
from pathlib import Path

import pytest

from unidock_processing.cnn_rescore.atom_types import add_properties, iter_records
from unidock_processing.core.final_ff import minimize_selected_sdf


def record(name, x, **tags):
    mol = (f"{name}\n  UniDock2\n\n  1  0  0  0  0  0  0  0  0  0999 V2000\n"
           f"{x:10.4f}{0:10.4f}{0:10.4f} C   0  0  0\nM  END\n$$$$\n")
    return add_properties(mol, tags.items())


def test_selected_coordinates_and_ranks_survive_batch_reordering(tmp_path):
    chosen = tmp_path / "cnn.sdf"
    final = tmp_path / "final.sdf"
    chosen.write_text(record("B", 1, ud2_pose_index=8, ud2_cnn_rank=0, vina_affinity_score="-3.251",
                             ff_total_energy=11, annotation="line one\nline two")
                      + record("A", 2, ud2_pose_index=5, ud2_cnn_rank=0, vina_affinity_score="-5.200")
                      + record("A", 3, ud2_pose_index=2, ud2_cnn_rank=1, vina_affinity_score="-4.320"))

    def engine(selected_poses, output_dir):
        with sqlite3.connect(selected_poses) as db:
            rows = db.execute("SELECT name, rank, xyz FROM selected_poses ORDER BY name, rank").fetchall()
        assert [(n, r, float(x.split()[0])) for n, r, x in rows] == [("A", 0, 2), ("A", 1, 3), ("B", 0, 1)]
        optimized = (record("A", 4, ud2_pose_index=0, opt_ff_vina_affinity_score="-4.500")
                     + record("A", 5, ud2_pose_index=1, opt_ff_vina_affinity_score="-4.000"))
        Path(output_dir, "1.sdf").write_text(optimized)
        Path(output_dir, "2.sdf").write_text(record("B", 1, ud2_pose_index=0))  # FF unavailable

    minimize_selected_sdf(chosen, final, tmp_path, engine)
    result = [(n, p["ud2_pose_index"], xyz[0][0], p["vina_affinity_score"], p.get("opt_ff_vina_affinity_score"))
              for n, p, xyz, _ in iter_records(final)]
    assert result == [("B", "8", 1, "-3.251", None), ("A", "5", 4, "-5.200", "-4.500"),
                      ("A", "2", 5, "-4.320", "-4.000")]
    assert "line one\nline two" in final.read_text()
    assert "<ff_total_energy>" not in final.read_text()

    previous = final.read_bytes()
    with pytest.raises(RuntimeError, match="0 of 3"):
        minimize_selected_sdf(chosen, final, tmp_path, lambda **kwargs: None)
    assert final.read_bytes() == previous


def test_cartesian_status_follows_selected_rank_and_clears_old_values(tmp_path):
    selected = tmp_path / 'selected.sdf'
    final = tmp_path / 'final.sdf'
    stale = dict(ff_minimize_status='stale', ff_minimize_steps=99, ff_minimize_gradient_norm=99,
                 opt_ff_vina_affinity_score='stale')
    selected.write_text(record('A', 1, ud2_pose_index=7, ud2_cnn_rank=0, vina_affinity_score=-3, **stale)
                        + record('A', 2, ud2_pose_index=1, ud2_cnn_rank=1, vina_affinity_score=-4, **stale))

    def engine(selected_poses, output_dir):
        Path(output_dir, 'poses.sdf').write_text(
            record('A', 3, ud2_pose_index=1, vina_affinity_score=100, opt_ff_vina_affinity_score=-5,
                   ff_minimize_status='step limit', ff_minimize_steps=20, ff_minimize_gradient_norm=1.25)
            + record('A', 1, ud2_pose_index=0, vina_affinity_score=101,
                     ff_minimize_status='nonfinite energy or gradient', ff_minimize_steps=0))

    minimize_selected_sdf(selected, final, tmp_path, engine)
    failed, success = list(iter_records(final))
    assert failed[1] == dict(ud2_pose_index='7', ud2_cnn_rank='0', vina_affinity_score='-3',
                             ff_minimize_status='nonfinite energy or gradient', ff_minimize_steps='0')
    assert success[1] == dict(ud2_pose_index='1', ud2_cnn_rank='1', vina_affinity_score='-4',
                              ff_minimize_status='step limit', ff_minimize_steps='20',
                              ff_minimize_gradient_norm='1.25', opt_ff_vina_affinity_score='-5')
    assert [failed[2][0][0], success[2][0][0]] == [1., 3.]
    assert final.read_text().count('<ff_minimize_status>') == 2
