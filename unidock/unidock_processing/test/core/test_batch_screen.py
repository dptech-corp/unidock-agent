"""CPU checks for raw-CNN screening and selective grid recovery."""
import json
import pickle
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

import pytest
import yaml

from unidock_processing.cnn_rescore import client
from unidock_processing.cnn_rescore.atom_types import add_properties
from unidock_processing.core import batch_screen as screen


def test_grid_error_survives_worker_transport():
    error = screen.CNNGridError("still outside", {"ligand": [2]})
    restored = pickle.loads(pickle.dumps(error))
    assert str(restored) == str(error)
    assert restored.outside_grid == error.outside_grid


def record(name, index=0, span=2, **tags):
    # A carbon pair spanning more than 23.5 Å cannot fit the centred grid.
    mol = (f"{name}\n  UniDock2\n\n  2  0  0  0  0  0  0  0  0  0999 V2000\n"
           f"{0:10.4f}{0:10.4f}{0:10.4f} C   0  0  0\n"
           f"{span:10.4f}{0:10.4f}{0:10.4f} C   0  0  0\nM  END\n$$$$\n")
    return add_properties(mol, dict(ud2_pose_index=index, **tags).items())


@pytest.fixture
def config(tmp_path):
    sdf = tmp_path / "input.sdf"
    sdf.write_text(record("C", source="first\nrecord") + record("A") + record("B"))
    path = tmp_path / "job.yaml"
    path.write_text(yaml.safe_dump({
        "Required": {"ligand": str(sdf), "receptor": str(tmp_path / "protein.dms")},
        "Settings": {"task": "screen", "search_mode": "free", "cnn_rescore": True, "cnn_ranking": "raw"},
        "Advanced": {"seed": 123, "mc_steps": 20, "num_pose": 1, "rescore_pool": 2, "rmsd_limit": 0.8},
        "Preprocessing": {"temp_dir_name": str(tmp_path / "work"),
                          "output_docking_pose_sdf_file_name": str(tmp_path / "best.sdf")},
    }))
    return path


@pytest.mark.parametrize("text", ["", record(""), record("A") * 2, record("A") + "unfinished\n"])
def test_bad_input_identity_or_truncation(tmp_path, text):
    path = tmp_path / "input.sdf"
    path.write_text(text)
    with pytest.raises(ValueError):
        screen._input_records(path)


@pytest.mark.parametrize("poses, retry_types, reason", [
    (record("A"), {"B": [2, 2]}, "names"),
    (record("B"), {"A": [2, 2]}, "identity"),
    (record("A"), {"A": [2, 3]}, "atom types"),
    (record("A") * 2, {"A": [2, 2]}, "Duplicate"),
    (record("A", span=24), {"A": [2, 2]}, "only 0 fitting"),
])
def test_bad_replacement_pool(tmp_path, poses, retry_types, reason):
    path = tmp_path / "expanded.sdf"
    path.write_text(poses)
    with pytest.raises(ValueError, match=reason):
        screen._replacement_pools(path, {"A": [0]}, {"A": [2, 2]}, retry_types, 1)


@pytest.mark.parametrize("top_k", [0, -1])
def test_recover_only_rejected_ligands_in_input_order(config, monkeypatch, top_k):
    params = yaml.safe_load(config.read_text())
    params["Advanced"]["refine_top_k"] = top_k
    config.write_text(yaml.safe_dump(params))
    job = screen._job(config, 4)
    _, output, work, _ = job
    gate = Lock()
    monkeypatch.setattr(screen, "_gpu_gate", gate, raising=False)
    untouched = record("A", 0, annotation="exact\ntext") + record("A", 1)
    winners = "".join(record(n, i, ud2_cnn_rank=0, ud2_cnn_pose_score=0.8)
                      for n, i in [("B", 2), ("A", 0), ("C", 1)])
    calls = []

    def prepare(self):
        assert not gate.locked()
        self.enriched_ligand_dms = "original.dms"
        self.enriched_receptor_dms = "enriched.dms"
        return SimpleNamespace(ligand_mol_list=[]), True

    def engine(self, **kwargs):
        assert gate.locked()
        assert self.refine_top_k == top_k
        directory = Path(self.unidock2_output_dir_name)
        (directory / "2.sdf").write_text(record("C", 1, span=25) + record("C", 0))
        (directory / "1.sdf").write_text(record("B", 0, span=25) + record("B", 1) + untouched)

    def retry(self):
        assert gate.locked() and not self.cnn_rescore
        assert (self.seed, self.mc_steps, self.rmsd_limit) == (123, 20, 0.8)
        assert self.num_pose == self.rescore_pool == 4
        assert self.refine_top_k == top_k
        subset, = self.ligand_sdf_file_name_list
        assert Path(subset).read_text() == record("C", source="first\nrecord") + record("B")
        self.enriched_ligand_dms = "retry.dms"
        Path(self.docking_pose_sdf_file_name).write_text("".join(
            record(n, i, span=24 if i == 0 else 3) for n in ("C", "B") for i in (3, 0, 2, 1)))

    def request(socket, payload):
        assert gate.locked()
        if payload.get("ping"):
            return dict(ok=True, rankings=["raw"])
        calls.append(payload)
        if len(calls) == 1:
            return dict(ok=False, error="grid", outside_grid={"B": [0], "C": [1]})
        # The original engine order controls inference, independent of subset order.
        assert Path(payload["sdf"]).read_text() == (
            record("B", 1, 3) + record("B", 2, 3) + untouched + record("C", 1, 3) + record("C", 2, 3))
        assert payload["ligand_dms"] == "original.dms"
        Path(payload["out"]).write_text(winners)
        return dict(ok=True, n_poses=6, n_ligands=3, n_skipped=0, n_written=3, scoring_s=0)

    monkeypatch.setattr(screen._ScreenRunner, "_prepare_docking", prepare)
    monkeypatch.setattr(screen._ScreenRunner, "_run_engine", engine)
    monkeypatch.setattr(screen.UnidockProtocolRunner, "run_unidock_protocol", retry)
    monkeypatch.setattr(client, "rescore_via_server", request)
    monkeypatch.setattr(screen, "ligand_types", lambda dms: {
        name: [2, 2] for name in ("ABC" if dms == "original.dms" else "BC")})
    stats = screen._screen(job)
    assert (stats["ligands"], stats["recovered"], len(calls)) == (3, 2, 2)
    assert output.read_text() == winners
    report, = work.glob("*/recovery/grid_report.json")
    assert json.loads(report.read_text())["C"] == dict(
        original_outside_grid_indices=[1], expanded_pool=4, valid_candidates=3, used_engine_indices=[1, 2])


@pytest.mark.parametrize("names, rank", [("AB", 0), ("AAC", 0), ("ABD", 0), ("ABC", 1)])
def test_invalid_winners_leave_existing_output_unchanged(config, monkeypatch, names, rank):
    job = screen._job(config, 4)
    output = job[1]
    output.write_text("previous result")

    def dock(self, *args):
        Path(self.docking_pose_sdf_file_name).write_text("".join(record(n, ud2_cnn_rank=rank) for n in names))

    monkeypatch.setattr(screen, "_gpu_gate", Lock(), raising=False)
    monkeypatch.setattr(screen._ScreenRunner, "_prepare_docking", lambda self: (None, True))
    monkeypatch.setattr(screen._ScreenRunner, "_dock_prepared", dock)
    with pytest.raises(ValueError, match="winner"):
        screen._screen(job)
    assert output.read_text() == "previous result"


@pytest.mark.parametrize("reply, error, reason", [
    (None, RuntimeError, "Resident CNN server unavailable"),
    (dict(ok=False, error="model failure"), RuntimeError, "model failure"),
    (dict(ok=False, error="grid", outside_grid={"unknown": [1]}), ValueError, "Unknown rejected"),
])
def test_unrecoverable_server_errors_do_not_trigger_redocking(config, monkeypatch, reply, error, reason):
    options, output, work, retry_pool = screen._job(config, 4)
    output.write_text("previous result")
    records = screen._input_records(options["ligand_sdf_file_name_list"][0])
    options.update(working_dir_name=str(work), docking_pose_sdf_file_name=str(output))
    runner = screen._ScreenRunner(options, retry_pool, records)
    runner.enriched_ligand_dms = "ligand.dms"
    runner.enriched_receptor_dms = "receptor.dms"
    monkeypatch.setattr(client, "rescore_via_server", lambda socket, req:
                        {"ok": True, "rankings": ["raw"]} if req.get("ping") else reply)
    with pytest.raises(error, match=reason):
        runner._run_cnn_rescore()
    assert not (work / "recovery").exists()
    assert output.read_text() == "previous result"


def test_reject_output_collisions_before_starting_workers(config):
    with pytest.raises(ValueError, match="distinct output"):
        list(screen.screen_batches([config, config]))
    data = yaml.safe_load(config.read_text())
    data["Preprocessing"]["output_docking_pose_sdf_file_name"] = data["Required"]["ligand"]
    config.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="distinct output"):
        list(screen.screen_batches([config]))
    data["Preprocessing"]["output_docking_pose_sdf_file_name"] = str(config)
    config.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="distinct output"):
        list(screen.screen_batches([config]))


def test_reject_ambiguous_gpu(config):
    data = yaml.safe_load(config.read_text())
    data["Hardware"] = {"gpu_device_id": 1}
    config.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES"):
        screen._job(config, 4)
