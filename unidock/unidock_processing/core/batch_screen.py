"""Pipelined screening of independent raw-CNN jobs on one GPU."""
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import islice
import json
import logging
import multiprocessing
import os
from pathlib import Path
import tempfile
import time

from unidock_processing.cnn_rescore.atom_types import fits_grid, iter_records, ligand_types
from unidock_processing.cnn_rescore.client import default_socket, rescore_via_server
from unidock_processing.core.rescore import CNNGridError
from unidock_processing.core.runner import UnidockProtocolRunner
from unidock_processing.io.tempfile import TemporaryDirectory
from unidock_processing.io.yaml import read_unidock_params_from_yaml

logger = logging.getLogger(__name__)


def _input_records(path):
    """Use original SDF titles as keys, retaining every input tag and the input order."""
    records = {}
    lines = []
    with open(path) as stream:
        for line in stream:
            lines.append(line)
            if line.rstrip() != "$$$$":
                continue
            name = lines[0].strip()
            if not name or name in records:
                raise ValueError(f"Expected a unique nonempty SDF title, got {name!r} in {path}")
            records[name] = "".join(lines)
            lines = []
    if not records or any(line.strip() for line in lines):
        raise ValueError(f"Empty or incomplete input SDF: {path}")
    return records


def _replacement_pools(sdf, outside, types, retry_types, count):
    """Keep the first fitting poses in engine index order from the expanded run only."""
    if outside.keys() != retry_types.keys():
        raise ValueError("Retry DMS ligand names differ from the rejected subset")
    pools = defaultdict(dict)
    for name, props, xyz, record in iter_records(sdf):
        if name not in outside or types[name] != retry_types[name] or len(xyz) != len(types[name]):
            raise ValueError(f"Inconsistent retry identity or atom types for {name!r}")
        index = int(props["ud2_pose_index"])
        if index in pools[name]:
            raise ValueError(f"Duplicate retry pose {index} for {name!r}")
        pools[name][index] = record if fits_grid(xyz, types[name]) else None
    chosen, report = {}, {}
    for name, indices in outside.items():
        pool = pools[name]
        valid = sorted(idx for idx, record in pool.items() if record is not None)
        if len(valid) < count:
            raise ValueError(f"{name!r} has only {len(valid)} fitting poses after retry, need {count}")
        chosen[name] = [pool[i] for i in valid[:count]]
        report[name] = dict(original_outside_grid_indices=indices, expanded_pool=len(pool),
                            valid_candidates=len(valid), used_engine_indices=valid[:count])
    return chosen, report


def _merge_pools(directory, chosen, destination):
    # The resident scorer groups poses by first appearance across sorted engine files.
    # Keep that order and each untouched record so FP16 inference sees the same batches.
    written = set()
    with destination.open("w") as out:
        for path in sorted(Path(directory).glob("*.sdf")):
            for name, _, _, record in iter_records(path):
                if name not in chosen:
                    out.write(record)
                elif name not in written:
                    out.writelines(chosen[name])
                    written.add(name)
    if written != chosen.keys():
        raise ValueError("Missing rejected ligand in engine output")


class _ScreenRunner(UnidockProtocolRunner):
    def __init__(self, options, retry_pool, records):
        super().__init__(**options)
        self.options = options
        self.retry_pool = retry_pool
        self.records = records
        self.recovered = 0

    def _run_cnn_rescore(self, source=None, output=None):
        try:
            super()._run_cnn_rescore(source, output, require_resident=True)
            return
        except CNNGridError as exc:
            outside = exc.outside_grid
        if not outside or not outside.keys() <= self.records.keys():
            raise ValueError("Unknown rejected ligand in CNN response")

        # Preserve the retry batch composition, input order, seed and resolved cutoff.
        # Changing any of them can change the MC trajectories and local step limits.
        work = Path(self.working_dir_name)
        retry = work / "recovery"
        retry.mkdir()
        subset = retry / "ligands.sdf"
        subset.write_text("".join(record for name, record in self.records.items() if name in outside))
        expanded = retry / "candidate_pool.sdf"
        cutoff = self._engine_rmsd_limit() if self.rmsd_limit is None else self.rmsd_limit
        options = dict(self.options, ligand_sdf_file_name_list=[str(subset)], working_dir_name=str(retry),
                       receptor_file_name=self.enriched_receptor_dms, docking_pose_sdf_file_name=str(expanded),
                       cnn_rescore=False, cnn_ranking=None, num_pose=self.retry_pool,
                       rescore_pool=self.retry_pool, rmsd_limit=cutoff)
        extra = UnidockProtocolRunner(**options)
        extra.run_unidock_protocol()
        chosen, report = _replacement_pools(expanded, outside, ligand_types(self.enriched_ligand_dms),
                                            ligand_types(extra.enriched_ligand_dms), self._engine_num_pose())
        (retry / "grid_report.json").write_text(json.dumps(report, indent=2))
        effective = work / "effective.sdf"
        _merge_pools(self.unidock2_output_dir_name, chosen, effective)
        self.recovered = len(chosen)
        super()._run_cnn_rescore(str(effective), output, require_resident=True)


def _job(config, retry_pool):
    kw = read_unidock_params_from_yaml(config).to_protocol_kwargs()
    ligand = kw.pop("ligand")
    receptor = kw.pop("receptor")
    if not (ligand and ligand.lower().endswith(".sdf") and receptor and receptor.lower().endswith(".dms")):
        raise ValueError("Batch screening requires an input SDF and a prepared receptor DMS")
    if kw["gpu_device_id"] != 0:
        raise ValueError("Select the GPU with CUDA_VISIBLE_DEVICES and use local gpu_device_id 0")
    plugin_options = ("plugins", "template_docking", "covalent_ligand", "core_atom_mapping_dict_list",
                      "covalent_residue_atom_info_list", "reference_sdf_file_name", "atom_mapper_align")
    if (kw.pop("ligand_batch") or any(kw.get(k) for k in plugin_options)
            or kw["task"] != "screen" or kw["search_mode"] != "free"
            or not kw["cnn_rescore"] or kw.get("cnn_ranking", "raw") != "raw" or kw["ff_minimize_steps"]
            or kw["num_pose"] != 1 or kw["rescore_pool"] < 1 or retry_pool <= kw["rescore_pool"]):
        raise ValueError("Expected free raw-CNN top-1 screening without plugins or FF, with a larger retry pool")
    output = Path(kw.pop("output_docking_pose_sdf_file_name")).absolute()
    temp = Path(kw.pop("temp_dir_name")).absolute()
    kw.pop("output_receptor_dms_file_name", None)
    kw.update(receptor_file_name=os.path.abspath(receptor), ligand_sdf_file_name_list=[os.path.abspath(ligand)],
              target_center=kw.pop("center"), cnn_ranking="raw")
    return kw, output, temp, retry_pool


def _init_worker(gate):
    global _gpu_gate
    _gpu_gate = gate
    os.environ["UD2_CNN_SOCKET"] = os.path.abspath(default_socket())


def _screen(job):
    kw, output, temp, retry_pool = job
    start = time.time()
    records = _input_records(kw["ligand_sdf_file_name_list"][0])
    temp.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=str(temp / "docking_"), delete=temp == Path("/tmp")) as work, \
            tempfile.TemporaryDirectory(dir=output.parent) as staging:
        staged = Path(staging) / "winners.sdf"
        runner = _ScreenRunner(dict(kw, working_dir_name=work, docking_pose_sdf_file_name=str(staged)),
                               retry_pool, records)
        prepared = runner._prepare_docking()
        if prepared is None or not prepared[1]:
            raise ValueError(f"No raw-CNN screening job prepared for {output}")
        ready = time.time()
        with _gpu_gate:
            acquired = time.time()
            # The engine writes ud.log relative to the caller. Only this spawned
            # worker changes directory, so two runs cannot overwrite that log.
            previous = Path.cwd()
            try:
                os.chdir(work)
                runner._dock_prepared(*prepared)
            finally:
                os.chdir(previous)
        finished = time.time()
        seen = set()
        for name, props, _, _ in iter_records(staged):
            if (name in seen or name not in records or props.get("ud2_cnn_rank") != "0"
                    or not 0 <= float(props.get("ud2_cnn_pose_score", "nan")) <= 1):
                raise ValueError(f"Invalid CNN winner for {name!r}")
            seen.add(name)
        if seen != records.keys():
            raise ValueError(f"Missing winners for {len(records) - len(seen)} input ligands in {output}")
        os.replace(staged, output)
        return dict(output=str(output), ligands=len(seen), recovered=runner.recovered,
                    start=start, ready=ready, acquired=acquired, finished=finished, published=time.time())


def screen_batches(configs, retry_pool=48):
    """Yield completed job statistics. Two isolated CPU workers share one serialized engine and CNN."""
    configs = list(configs)
    jobs = [_job(path, retry_pool) for path in configs]
    if not jobs:
        raise ValueError("Supply at least one screening configuration")
    targets = [output.resolve() for _, output, *_ in jobs]
    inputs = {Path(path).resolve() for kw, *_ in jobs for path in
              [kw["receptor_file_name"], *kw["ligand_sdf_file_name_list"]]}
    inputs.update(Path(config).resolve() for config in configs)
    if len(set(targets)) != len(jobs) or inputs.intersection(targets):
        raise ValueError("Each job needs a distinct output separate from all inputs")
    caps = rescore_via_server(default_socket(), {"ping": True})
    if not caps or "raw" not in caps.get("rankings", []):
        raise RuntimeError("Start a raw CNN server on the screening GPU and set UD2_CNN_SOCKET")
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=2, mp_context=context, initializer=_init_worker,
                             initargs=(context.Lock(),)) as workers:
        queue = iter(jobs)
        pending = {workers.submit(_screen, job) for job in islice(queue, 2)}
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            completed = [result.result() for result in done]
            for stats in completed:
                job = next(queue, None)
                if job:
                    pending.add(workers.submit(_screen, job))
                logger.info("Screened %d ligands, recovered %d in %s",
                            stats["ligands"], stats["recovered"], stats["output"])
                yield stats
