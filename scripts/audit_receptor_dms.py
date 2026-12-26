"""Read-only element audit for an enriched receptor DMS (Python standard library).

Run from a source checkout with
    python scripts/audit_receptor_dms.py receptor_enriched.dms --limit 10

Exit 0 means every ID has a single element-compatible assignment. Exit 1
indicates contradictions, invalid rows or unsupported types. Exit 2 means
the input could not be read. This cannot establish subtype, protonation or
identity among atoms of the same element. No permutation is inferred.
"""
import argparse
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3


# See unidocktools/vina_atom_type.py for the element rules. Met_D covers
# multiple elements. Tests check the numeric IDs against the engine
# configuration source without importing the processing package here.
VINA_TYPES = {
    0: ("H", 1), 1: ("B", 5),
    2: ("C_H", 6), 3: ("C_P", 6),
    4: ("N_P", 7), 5: ("N_D", 7), 6: ("N_A", 7), 7: ("N_DA", 7),
    8: ("O_P", 8), 9: ("O_D", 8), 10: ("O_A", 8), 11: ("O_DA", 8),
    12: ("F_H", 9), 13: ("Si", 14), 14: ("P_P", 15), 15: ("S_P", 16),
    16: ("Cl_H", 17), 17: ("Br_H", 35), 18: ("I_H", 53), 19: ("At", 85),
    20: ("Met_D", None),
}


def audit(path):
    """Read both tables in one snapshot. Never join by enumeration order."""
    particles = defaultdict(list)
    assignments = defaultdict(list)
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("BEGIN")
        for key, anum in db.execute("SELECT id, anum FROM particle ORDER BY id"):
            particles[type(key), key].append(anum)
        for key, code in db.execute("SELECT atom_id, vina_type FROM ud2_atom_props ORDER BY atom_id"):
            assignments[type(key), key].append(code)

    mismatches, unsupported, invalid = [], [], []
    checked = hydrogen_mismatches = 0
    # Include the storage type so malformed REAL keys cannot alias integers.
    for typed_key, numbers in particles.items():
        key = typed_key[1]
        codes = assignments.pop(typed_key, [])
        if (not isinstance(key, int) or len(numbers) != 1 or len(codes) != 1
                or not isinstance(numbers[0], int) or not isinstance(codes[0], int)):
            invalid.append(dict(atom_id=key, anums=numbers, vina_types=codes))
            continue
        number, code = numbers[0], codes[0]
        name, expected = VINA_TYPES.get(code, (None, None))
        record = dict(atom_id=key, anum=number, vina_type=code, type_name=name, expected_anum=expected)
        if expected is None:
            unsupported.append(record)
            continue
        checked += 1
        if number != expected:
            mismatches.append(record)
            if number == 1 or expected == 1:
                hydrogen_mismatches += 1
    for (_, key), codes in assignments.items():
        invalid.append(dict(atom_id=key, anums=[], vina_types=codes))

    return dict(
        particles=sum(map(len, particles.values())), checked=checked,
        mismatch_count=len(mismatches), hydrogen_mismatch_count=hydrogen_mismatches,
        unsupported_count=len(unsupported), invalid_id_count=len(invalid),
        mismatches=mismatches, unsupported=unsupported, invalid_ids=invalid,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dms", type=Path)
    parser.add_argument("--limit", type=int, help="Limit examples per category, keeping full counts")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be nonnegative")
    try:
        report = audit(args.dms)
    except (sqlite3.Error, OSError) as exc:
        parser.error(str(exc))
    clean = report["particles"] > 0 and not (
        report["mismatch_count"] or report["unsupported_count"] or report["invalid_id_count"]
    )
    for category in ("mismatches", "unsupported", "invalid_ids"):
        report[category] = report[category][:args.limit]
    print(json.dumps(report, indent=2, default=repr))
    return 0 if clean else 1


if __name__ == "__main__":
    raise SystemExit(main())
