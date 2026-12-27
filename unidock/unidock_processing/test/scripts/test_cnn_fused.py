"""Check automatic backend selection and the five-network reference."""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from unidock_processing.cnn_rescore import rescore


@pytest.mark.parametrize("device, precision, backend, error", [
    ("cpu", "fp16", "triton", "requires CUDA"),
    ("cuda", "fp32", "triton", "requires CUDA"),
    ("cpu", "fp32", "unknown", "Unknown CNN backend"),
])
def test_backend_validation(device, precision, backend, error):
    pytest.importorskip("torch")
    with pytest.raises(ValueError, match=error):
        rescore.Scorer(device=device, precision=precision, backend=backend)


def test_backend_selection(monkeypatch):
    pytest.importorskip("torch")
    choices = []
    monkeypatch.setattr(rescore, "Scorer", lambda *args, **kw: choices.append(kw["backend"]))
    monkeypatch.setattr(rescore, "serve", lambda *args: None)
    monkeypatch.delenv("UD2_CNN_BACKEND", raising=False)
    rescore.main(["--serve", "unused"])
    monkeypatch.setenv("UD2_CNN_BACKEND", "triton")
    rescore.main(["--serve", "unused"])
    rescore.main(["--serve", "unused", "--backend", "torch"])
    assert choices == ["auto", "triton", "torch"]


def test_auto_cpu_never_imports_triton(monkeypatch):
    pytest.importorskip("torch")
    from unidock_processing.cnn_rescore import models

    monkeypatch.setattr(rescore, "_load_triton", lambda _: pytest.fail("CPU tried to load Triton"))
    monkeypatch.setattr(models, "load_ensemble", lambda _: [])
    scorer = rescore.Scorer("cpu")
    assert (scorer.backend, scorer.gridder_name) == ("torch", "torch")
    for batch in (0, -1):
        with pytest.raises(ValueError, match="batch must be positive"):
            scorer.score([], [], [], batch=batch)


def test_auto_probes_molgrid_before_selection(monkeypatch):
    torch = pytest.importorskip("torch")
    from unidock_processing.cnn_rescore import grid

    def invalid_ptx(*args):
        raise RuntimeError("unsupported toolchain")

    monkeypatch.setattr(grid, "MolgridGridder", lambda _: invalid_ptx)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    device = torch.device("cuda")
    assert grid.make_gridder(device, "auto")[1] == "torch"
    forced, name = grid.make_gridder(device, "molgrid")
    assert name == "molgrid"
    with pytest.raises(RuntimeError, match="unsupported toolchain"):
        forced()


def _test_scorer(fast, reference):
    sc = rescore.Scorer.__new__(rescore.Scorer)
    sc.torch = pytest.importorskip("torch")
    sc.models = []
    sc._models = SimpleNamespace(ensemble_pose_logits=reference)
    sc._fast = fast
    sc._auto_backend = True
    sc._checked_batches = set()
    return sc


def test_auto_checks_shapes_once_and_disables_on_drift():
    torch = pytest.importorskip("torch")
    tested = []

    def reference(models, grids):
        tested.append(len(grids))
        return [grids] * 5

    def fast(grids):
        return [grids] * 4 + [grids + int(len(grids) == 2)]

    sc = _test_scorer(fast, reference)
    x = torch.zeros(3, 2)
    sc._pose_logits(x)
    sc._pose_logits(x)
    assert tested == [3] and sc.backend == "triton"
    assert torch.equal(sc._pose_logits(x[:2])[-1], x[:2])
    assert sc.backend == "torch"
    sc._pose_logits(x)
    assert tested == [3, 2, 3]


def test_auto_compiler_failure_and_strict_override():
    torch = pytest.importorskip("torch")

    def broken(grids):
        raise PermissionError("compiler cache is read-only")

    x = torch.zeros(2, 2)
    sc = _test_scorer(broken, lambda models, grids: [grids] * 5)
    assert sc._pose_logits(x)[0] is x and sc.backend == "torch"
    sc._fast, sc._auto_backend = broken, False
    with pytest.raises(PermissionError):
        sc._pose_logits(x)
    sc._auto_backend = True
    with pytest.raises(torch.cuda.OutOfMemoryError):
        sc._fallback(torch.cuda.OutOfMemoryError())
    large = torch.empty((694, 28, 48, 48, 48), device="meta")
    assert sc._pose_logits(large)[0] is large and sc.backend == "triton"


def test_auto_missing_triton_and_forced_backend(monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    def unavailable(models):
        raise ImportError("missing Triton")

    monkeypatch.setattr(rescore, "_supports_triton", lambda *args: True)
    monkeypatch.setattr(rescore, "_load_triton", unavailable)
    assert rescore.Scorer(gridder="torch").backend == "torch"
    with pytest.raises(ImportError, match="missing Triton"):
        rescore.Scorer(gridder="torch", backend="triton")
    assert rescore.Scorer(gridder="torch", precision="fp32").backend == "torch"


def test_fused_pose_logits_and_tail():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or not rescore._supports_triton(torch, torch.device("cuda")):
        pytest.skip("requires a supported CUDA device")
    pytest.importorskip("triton")
    from unidock_processing.cnn_rescore import models

    scorer = rescore.Scorer(gridder="torch", backend="triton")
    rng = np.random.default_rng(9996)
    xyz = rng.uniform(-10, 10, size=(140, 3)).tolist()
    types = rng.choice([2, 3, 6, 7, 10, 11, 13], size=len(xyz)).tolist()
    poses = [(rng.uniform(-5, 5, size=(n, 3)).tolist(), [2, 7, 11] * (n // 3)) for n in (12, 21, 9)]
    expected, batches = [], []
    with torch.no_grad(), scorer._autocast():
        for group in (poses[:2], poses[2:]):
            grids = scorer.gridder(xyz, types, group)
            batches.append(grids)
            reference = models.ensemble_pose_logits(scorer.models, grids)
            candidate = scorer._pose_logits(grids)
            assert len(candidate) == len(reference) == 5
            for actual, wanted in zip(candidate, reference):
                torch.testing.assert_close(actual, wanted, atol=0, rtol=0)
            expected.append(torch.stack([x.float().softmax(1)[:, 1] for x in reference], 1).cpu().numpy())
    # Avoid a second CUDA index_add_ reduction when comparing unrounded probabilities.
    inputs = iter(batches)
    scorer.gridder = lambda *args: next(inputs)
    np.testing.assert_array_equal(scorer.score(xyz, types, poses, batch=2), np.concatenate(expected).mean(1))
