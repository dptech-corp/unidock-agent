"""Ordered rescoring with CPU readers and a deterministic scorer in the caller."""
import pytest

from unidock_processing.cnn_rescore.pipeline import Request, run_many
from unidock_processing.cnn_rescore.rescore import _OutsideGrid, run
from .test_cnn_rescore import RECORD, _LastPoseScorer, _minimal_dms_pair


def _inputs(tmp_path):
    lig, rec = _minimal_dms_pair(tmp_path)
    valid = RECORD.format(k=0, score=-7.0) + RECORD.format(k=1, score=-6.0)
    outside = RECORD.format(k=4, score=-6.0).replace("    1.5000", "   31.5000")
    requests = []
    for name, text in (("a", valid), ("outside", outside), ("b", RECORD.format(k=2, score=-8.0))):
        src = tmp_path / f"{name}.sdf"
        src.write_text(text)
        requests.append(Request(src, lig, rec, tmp_path / f"{name}.out.sdf"))
    requests[1].out_path.write_text("previous results")
    return requests


def test_bounded_ordered_prefetch(tmp_path):
    requests = _inputs(tmp_path)
    seen = []
    scorer = _LastPoseScorer()

    def stream():
        for request in requests:
            seen.append(request)
            yield request

    it = run_many(stream(), scorer, workers=2, prefetch=2, keep=1, report_outside_grid=True)
    first, report = next(it)
    assert seen == requests[:2] and first == requests[0]
    assert report["n_written"] == 1 and report["n_poses"] == 2
    (rejected, error), (last, report) = it
    assert rejected == requests[1] and error == {"outside_grid": {"lig": [4]}}
    assert rejected.out_path.read_text() == "previous results"
    assert last == requests[2] and report["n_written"] == report["n_poses"] == 1
    for request in (first, last):
        expected = tmp_path / "reference.sdf"
        run(*request[:3], str(expected), scorer, keep=1)
        assert request.out_path.read_bytes() == expected.read_bytes()


def test_strict_grid_rejection_stops_before_later_writes(tmp_path):
    _, bad, later = _inputs(tmp_path)
    with pytest.raises(_OutsideGrid) as exc:
        list(run_many([bad, later], _LastPoseScorer(), workers=1))
    assert exc.value.outside_grid == {"lig": [4]}
    assert bad.out_path.read_text() == "previous results" and not later.out_path.exists()


def test_prefetch_propagates_invalid_inputs(tmp_path):
    bad, _, later = _inputs(tmp_path)
    bad.sdf_path.write_text("")
    with pytest.raises(RuntimeError, match="no poses"):
        list(run_many([bad, later], _LastPoseScorer(), workers=1, report_outside_grid=True))
    assert not bad.out_path.exists() and not later.out_path.exists()


@pytest.mark.parametrize("name", ("workers", "prefetch", "batch", "keep"))
def test_invalid_limits(name):
    with pytest.raises(ValueError, match=name):
        list(run_many([], _LastPoseScorer(), **{name: 0}))


def test_blend_preserves_engine_order_for_outside_ligands(tmp_path):
    _, bad, later = _inputs(tmp_path)
    results = list(run_many([bad, later], _LastPoseScorer(), ranking="blend", workers=1))
    assert results[0][1]["n_skipped"] == 1
    assert bad.out_path.read_bytes() == bad.sdf_path.read_bytes()
    assert results[1][1]["n_skipped"] == 0 and later.out_path.exists()


def test_closing_the_iterator_leaves_prefetched_outputs_untouched(tmp_path):
    first, _, later = _inputs(tmp_path)
    it = run_many([first, later], _LastPoseScorer(), workers=1)
    assert next(it)[0] == first
    it.close()
    assert first.out_path.exists() and not later.out_path.exists()


@pytest.mark.parametrize("name", ("workers", "prefetch", "batch", "keep"))
def test_fractional_limits_rejected_before_consuming_input(name):
    def stream():
        pytest.fail("Invalid limits must fail before prefetching any requests")
        yield

    with pytest.raises(TypeError, match=name):
        list(run_many(stream(), _LastPoseScorer(), **{name: 2.5}))
