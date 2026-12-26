"""Compare ranked redocking results annotated by a pinned external evaluator."""

import argparse
import json
import math
import random
from pathlib import Path
from typing import NamedTuple

ARMS = ("reference", "candidate")
RANKS = (1, 5, 10)


class Annotation(NamedTuple):
    distance: bool
    valid: bool
    missing_rmsd: bool
    incomplete_checks: bool


def unique_object(pairs):
    """Reject duplicate JSON keys before a repeated check can hide a failure."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key: {key!r}")
        result[key] = value
    return result


def _validate_list(values, kind, name):
    if (not isinstance(values, list) or not values
            or any(type(v) is not kind or v == "" for v in values)
            or len(set(values)) != len(values)):
        raise ValueError(f"expected nonempty unique {name}")


def _annotate(poses, checks):
    seen = set()
    for pose in poses:
        pid = pose["id"]
        if not isinstance(pid, str) or not pid or pid in seen:
            raise ValueError(f"invalid or duplicate pose ID: {pid!r}")
        seen.add(pid)
        rmsd = pose.get("rmsd")
        if rmsd is not None and (type(rmsd) not in (int, float)
                                 or not math.isfinite(rmsd) or rmsd < 0):
            raise ValueError(f"invalid RMSD for {pid}")
        flags = pose.get("checks", {})
        if not isinstance(flags, dict) or flags.keys() - checks:
            raise ValueError(f"unexpected checks for {pid}")
        if any(v is not None and type(v) is not bool for v in flags.values()):
            raise ValueError(f"checks must be boolean or null for {pid}")
        yield Annotation(rmsd is not None and rmsd < 2.0,
                         all(flags.get(key) is True for key in checks),
                         rmsd is None,
                         any(flags.get(key) is None for key in checks))


def hits(annotations, k):
    """Marginal and joint hits for one request, in returned rank order."""
    top = annotations[:k]
    return {
        "distance": any(p.distance for p in top),
        "valid": any(p.valid for p in top),
        "joint": any(p.distance and p.valid for p in top),
    }


def _interval(net_by_system, nrequests, seed, draws):
    # Each net already includes every seed in both arms. The balanced panel
    # keeps the denominator constant when sampling whole systems with replacement.
    rng = random.Random(seed)
    samples = sorted(sum(rng.choices(net_by_system, k=len(net_by_system))) / nrequests
                     for _ in range(draws))
    return [samples[math.ceil(q * draws) - 1] for q in (0.025, 0.975)]


def compare(panel, bootstrap_seed, draws=10000):
    systems, seeds, checks = panel["systems"], panel["seeds"], panel["checks"]
    _validate_list(systems, str, "systems")
    _validate_list(seeds, int, "seeds")
    _validate_list(checks, str, "checks")
    if type(draws) is not int or draws < 1 or type(bootstrap_seed) is not int:
        raise ValueError("specify an integer bootstrap seed and positive draw count")
    keys = [(system, seed) for system in systems for seed in seeds]
    results = {(arm, *key): ("missing", []) for arm in ARMS for key in keys}
    if not isinstance(panel["results"], list):
        raise ValueError("results must be a list")
    for row in panel["results"]:
        key = row["arm"], row["system"], row["seed"]
        if type(row["seed"]) is not int or key not in results or results[key][0] != "missing":
            raise ValueError(f"unexpected or duplicate request: {key!r}")
        status, poses = row["status"], row.get("poses", [])
        if (status not in ("ok", "failed") or not isinstance(poses, list)
                or (status == "failed" and poses) or (status == "ok" and "poses" not in row)):
            raise ValueError(f"invalid request status or poses for {key!r}")
        results[key] = status, list(_annotate(poses, set(checks)))

    requests = []
    report = {"n_requests_per_arm": len(keys), "bootstrap_seed": bootstrap_seed,
              "draws": draws, "requests": requests, "top": {}}
    for arm in ARMS:
        for system, seed in keys:
            status, poses = results[arm, system, seed]
            requests.append({"arm": arm, "system": system, "seed": seed, "status": status,
                             "returned": len(poses), "missing_rmsd": sum(p.missing_rmsd for p in poses),
                             "incomplete_checks": sum(p.incomplete_checks for p in poses)})

    for k in RANKS:
        totals, by_system = {}, {s: {"gains": 0, "losses": 0} for s in systems}
        joint = {}
        for arm in ARMS:
            scores = [hits(results[arm, system, seed][1], k) for system, seed in keys]
            totals[arm] = {metric: sum(row[metric] for row in scores) for metric in scores[0]}
            joint[arm] = [row["joint"] for row in scores]
        for (system, _), ref, cand in zip(keys, joint["reference"], joint["candidate"]):
            if ref != cand:
                by_system[system]["gains" if cand else "losses"] += 1
        gains = sum(v["gains"] for v in by_system.values())
        losses = sum(v["losses"] for v in by_system.values())
        net = [v["gains"] - v["losses"] for v in by_system.values()]
        totals["paired_joint"] = {
            "by_system": by_system, "gains": gains, "losses": losses,
            "delta": (gains - losses) / len(keys),
            "ci95": _interval(net, len(keys), bootstrap_seed, draws),
        }
        report["top"][str(k)] = totals
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("--bootstrap-seed", required=True, type=int)
    parser.add_argument("--draws", type=int, default=10000)
    args = parser.parse_args()
    data = json.loads(args.panel.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    print(json.dumps(compare(data, args.bootstrap_seed, args.draws), indent=2))
