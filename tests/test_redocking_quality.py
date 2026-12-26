"""Synthetic annotations only. No docking or chemistry evaluator is run here."""

import json

import pytest

from tests.redocking_quality import _annotate, compare, hits, unique_object


def pose(pid, rmsd, valid=True):
    return {"id": str(pid), "rmsd": rmsd, "checks": {"geometry": valid}}


def row(arm, system, seed, *poses):
    return {"arm": arm, "system": system, "seed": seed, "status": "ok", "poses": list(poses)}


def panel(*results):
    return {"systems": ["A", "B"], "seeds": [10, 20], "checks": ["geometry"],
            "results": list(results)}


def test_joint_requires_the_same_pose():
    poses = [pose(1, 1.5, False), pose(2, 2.5), pose(3, 1.9)]
    ranked = list(_annotate(poses, {"geometry"}))
    assert hits(ranked, 1) == {"distance": True, "valid": False, "joint": False}
    assert hits(ranked, 2) == {"distance": True, "valid": True, "joint": False}
    assert hits(ranked, 3)["joint"]


def test_rank_boundary_missing_checks_and_failed_denominator():
    failed = {"arm": "reference", "system": "A", "seed": 10, "status": "failed"}
    ranked = [pose(i, 2.0) for i in range(1, 11)]
    ranked[9] = pose(10, 1.99)
    data = panel(failed, row("reference", "A", 20, pose(1, 1.0, None), pose(2, None)),
                 row("candidate", "A", 10, *ranked),
                 row("candidate", "A", 20, pose(1, 2.0), pose(2, 1.9)))
    report = compare(data, 42, draws=200)
    assert report["n_requests_per_arm"] == 4
    assert [r["status"] for r in report["requests"][:4]] == ["failed", "ok", "missing", "missing"]
    assert report["requests"][1]["missing_rmsd"] == report["requests"][1]["incomplete_checks"] == 1
    assert report["requests"][5]["returned"] == 2
    top = report["top"]
    assert top["1"]["candidate"] == {"distance": 0, "valid": 2, "joint": 0}
    assert top["5"]["reference"] == {"distance": 1, "valid": 1, "joint": 0}
    assert top["5"]["candidate"]["joint"] == 1
    assert top["10"]["candidate"]["joint"] == 2
    assert top["10"]["paired_joint"]["delta"] == 0.5
    assert top["10"]["paired_joint"]["ci95"] == [0, 1]


def test_bootstrap_keeps_opposite_seed_effects_together():
    # Paired seed changes cancel within each system. Sampling individual
    # requests would give a spurious nonzero interval width.
    data = panel(row("reference", "A", 10, pose(1, 1)), row("candidate", "A", 20, pose(1, 1)),
                 row("reference", "B", 20, pose(1, 1)), row("candidate", "B", 10, pose(1, 1)))
    result = compare(data, 99, draws=100)
    assert result == compare(data, 99, draws=100)
    paired = result["top"]["1"]["paired_joint"]
    assert paired["gains"] == paired["losses"] == 2
    assert paired["by_system"]["A"] == {"gains": 1, "losses": 1}
    assert paired["delta"] == 0
    assert paired["ci95"] == [0, 0]


@pytest.mark.parametrize("bad", [pose(1, -1), pose(1, float("nan")), pose(1, True),
                                 pose(1, 1, "false"), pose(1, 1, 1)])
def test_invalid_annotations(bad):
    with pytest.raises(ValueError):
        compare(panel(row("reference", "A", 10, bad)), 42)


def test_duplicates_and_unplanned_requests_fail_closed():
    record = row("reference", "A", 10, pose(1, 1))
    with pytest.raises(ValueError):
        compare(panel(record, record), 42)
    with pytest.raises(ValueError):
        compare(panel(row("reference", "C", 10)), 42)
    with pytest.raises(ValueError):
        compare(panel(row("reference", "A", 10, pose(1, 1), pose(1, 2))), 42)
    with pytest.raises(ValueError):
        json.loads('{"checks":{"geometry":false,"geometry":true}}', object_pairs_hook=unique_object)
