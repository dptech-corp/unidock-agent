"""Exercise the opt-in GPU modes on one prepared free-screening engine YAML.

Run with python tests/validate_population.py /path/to/ud2 config.yaml.
The YAML should contain absolute input paths for one ligand and one receptor.
"""
import argparse
import copy
import hashlib
import logging
import re
import subprocess
import tempfile
from pathlib import Path

import yaml


def validate(binary, config, root):
    def run(label, mode=None, limit=61, rounds=3, width=512):
        path = root / label
        path.mkdir()
        cfg = copy.deepcopy(config)
        cfg["Outputs"]["dir"] = str(path / "poses")
        cfg["Advanced"].update(
            seed=42, exhaustiveness=width, opt_steps=max(60, limit - 1) if mode and mode != "off" else 12,
            mc_steps=rounds if mode and mode != "off" else 20, randomize=True, tor_lib=False,
            population_evaluations=limit, ff_minimize_steps=0,
        )
        if mode:
            cfg["Settings"]["population_search"] = mode
        else:
            cfg["Settings"].pop("population_search", None)
        (path / "input.yaml").write_text(yaml.safe_dump(cfg))
        out = subprocess.run([str(binary), "input.yaml"], cwd=path, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True)
        if out.returncode:
            raise RuntimeError(out.stdout[-3000:])
        records = re.findall(
            r"Population search: mode=(\d+) rounds=(\d+) solves=(\d+) evaluations=(\d+) "
            r"limit=(\d+) parents=(\d+) limited=(\d+) invalid=(\d+)", out.stdout)
        if mode in (None, "off"):
            assert not records
        else:
            record, = records
            arm, n, solves, count, cap, parents, limited, invalid = map(int, record)
            assert arm == ("diverse", "score", "random").index(mode) + 1
            generation = {512: 336, 1024: 624, 2048: 1200}[width]
            assert n == rounds and solves == width + generation * rounds and limit == cap
            assert solves <= count <= solves * limit and invalid == 0
            assert 0 <= limited <= solves
            assert (0 < parents <= 48 * rounds) if arm != 3 else parents == 0
            if limit == 2:
                assert count == 2 * solves and limited == solves
        sdf, = (path / "poses").glob("*.sdf")
        poses = sdf.read_bytes()
        assert b"$$$$" in poses
        digest = hashlib.sha256(poses).hexdigest()
        logging.info("%s %s %s", label, digest, records)
        return digest, records

    assert run("baseline") == run("off", "off")
    first = run("diverse", "diverse")
    run("score", "score")
    run("random", "random")
    run("tight", "diverse", limit=2, rounds=1)
    assert first == run("repeat", "diverse")
    run("medium", "diverse", limit=121, width=1024)
    wide = run("wide", "diverse", limit=121, width=2048)
    assert wide == run("wide_repeat", "diverse", limit=121, width=2048)
    run("wide_tight", "diverse", limit=2, rounds=1, width=2048)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    with tempfile.TemporaryDirectory() as tmp:
        validate(args.binary.resolve(), yaml.safe_load(args.config.read_text()), Path(tmp))
