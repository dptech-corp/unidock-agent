"""Run against the extension built with BUILD_API=ON and its directory on PYTHONPATH."""

from importlib.util import find_spec
from pathlib import Path
import subprocess
import sys

import pytest


def test_pipeline_errors_are_catchable(tmp_path):
    # An exit() regression must fail this test even if the native process returns 0.
    if find_spec("pipeline") is None:
        pytest.skip("pipeline extension is unavailable")
    child = subprocess.run(
        [sys.executable, __file__, str(tmp_path)],
        capture_output=True, text=True, timeout=60,
    )
    assert child.returncode == 0, child.stdout + child.stderr
    assert "score after errors succeeded" in child.stdout


def exercise_pipeline(out):
    from pipeline import run_docking_pipeline

    data = Path(__file__).resolve().parents[1] / "unidock/unidock_engine/test/data/ff_minimize/tyk2"
    args = (str(data / "ligand_ejm42_enriched.dms"), str(data / "receptor_enriched.dms"),
            str(out), -4.5569, 25.1376, -30.5847, 30., 30., 30.)
    for width in (0., -1., float("inf"), float("nan")):
        with pytest.raises(ValueError, match="size_z"):
            run_docking_pipeline(*args[:-1], width)
    for invalid in (
        dict(task="optimize"), dict(task="randomize"), dict(task="benchmark_one"),
        dict(bias="missing"), dict(search_mode="missing"),
        dict(ff_minimize_mode=2), dict(ff_minimize_mode=1, ff_minimize_steps=0),
    ):
        with pytest.raises(ValueError):
            run_docking_pipeline(*args, **invalid)

    blocked = out / "file"
    blocked.write_text("existing file")
    with pytest.raises(RuntimeError):
        run_docking_pipeline(*args[:2], str(blocked / "subdir"), *args[3:], task="score")
    assert not list(out.glob("*.sdf"))
    run_docking_pipeline(*args, task="score")
    assert next(out.glob("*.sdf")).read_text().rstrip().endswith("$$$$")
    print("score after errors succeeded")


if __name__ == "__main__":
    exercise_pipeline(Path(sys.argv[1]))
