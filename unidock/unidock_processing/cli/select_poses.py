"""Select two independent winners from each ten-pose engine SDF pool.

best_vina.sdf minimizes exported vina_pose_score. qualified.sdf minimizes the
same score with the requested explicit D-H to acceptor contacts and zero
exported box penalty. Multi-site contacts must occur on the same pose with
distinct ligand heavy atoms. Ties use the original pose index. No fallback on misses.
Output retains that index and the raw atom block. Affinity is estimated from
rounded exported energies as if each selected pose were its own rank one.
"""
import argparse
import csv
from contextlib import closing
from dataclasses import dataclass, field
import json
import logging
import math
from pathlib import Path
import re
import sqlite3

import yaml
from rdkit import Chem
from rdkit.Chem import Lipinski

NPOSE = 10
MAX_SITES = 8
NROT_SCALE = 0.05846
DA_MAX, HA_MAX, DHA_MIN = 3.5, 2.5, 140.0
REBASE = ("vina_affinity_score", "vina_binding_free_energy", "vina_torsion_number_energy")
SCORES = ("vina_pose_score", "vina_inter", "vina_intra", "vina_intra_inter", "vina_box_penalty", *REBASE)
TAG = re.compile(r"^>[ \t]*<([^>\n]+)>[^\n]*\n([^\n]*)", re.M)
COLUMNS = ["id", "nrot", "best_rank", "qualified_rank", "miss_reason", "acceptor_index", "da_A", "ha_A", "dha_deg"]
COLUMNS += [f"{kind}_{key}" for kind in ("best", "qualified")
            for key in ("pose", "bias", "original_affinity", "affinity", "torsion_number_energy")]
MULTI_COLUMNS = ["eligible", "required_contacts", "best_box_penalty", "best_contacts",
                 "qualified_contacts", "best_contacts_json", "qualified_contacts_json"]


@dataclass
class Pose:
    rank: int
    scores: dict
    contacts: tuple
    record: str

    @property
    def order(self):
        return self.scores["vina_pose_score"], self.rank

    def write(self, stream, row, kind):
        # Using this winner's own intra as reference cancels its intra exactly.
        energy = self.scores["vina_inter"] + self.scores["vina_box_penalty"]
        affinity = energy / (1.0 + NROT_SCALE * row["nrot"])
        torsion = affinity - energy
        if not math.isfinite(affinity):
            raise ValueError(f"Nonfinite rebased affinity for {row['id']}")
        replacements = dict(zip(REBASE, (affinity, affinity, torsion)))

        def replace(match):
            key, value = match.groups()
            if key not in replacements:
                return match.group()
            return f">  <ud2_original_{key}>\n{value}\n\n>  <{key}>\n{replacements[key]:.9f}"

        stream.write(TAG.sub(replace, self.record))
        row[kind + "_rank"] = self.rank
        row[kind + "_pose"] = self.order[0]
        row[kind + "_bias"] = self.scores.get("ud2_bias_energy", 0.0)
        row[kind + "_original_affinity"] = self.scores["vina_affinity_score"]
        row[kind + "_affinity"] = affinity
        row[kind + "_torsion_number_energy"] = torsion


@dataclass
class Pool:
    nrot: int
    elements: tuple
    bonds: set
    topology: tuple = ()
    acceptors: tuple = None
    donor_pairs: tuple = ()
    ranks: set = field(default_factory=set)
    best: Pose = None
    qualified: Pose = None
    any_contact: bool = False

    def add(self, rank, block, scores, sites):
        if rank not in range(1, NPOSE + 1) or rank in self.ranks:
            raise ValueError(f"Invalid or duplicate original rank {rank}")
        self.ranks.add(rank)
        # The engine writes V2000 with a fixed graph. Type the first record once
        # and verify the non-coordinate part of every subsequent atom/bond block.
        molblock, end, _ = block.partition("M  END\n")
        lines = molblock.splitlines()
        n = len(self.elements)
        if not end or len(lines) < 4 + n or "V2000" not in lines[3] or int(lines[3][:3]) != n:
            raise ValueError("Invalid V2000 record or atom count mismatch with DMS")
        atoms = lines[4:4+n]
        topology = (lines[3], [a[30:] for a in atoms], lines[4+n:])
        if not self.topology:
            mol = Chem.MolFromMolBlock(molblock + end, removeHs=False)
            if mol is None:
                raise ValueError("RDKit rejected the ligand")
            bonds = {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in mol.GetBonds()}
            if tuple(a.GetAtomicNum() for a in mol.GetAtoms()) != self.elements or bonds != self.bonds:
                raise ValueError("SDF atom order or connectivity disagrees with DMS")
            if self.acceptors is None and sites.items[0].hydrogens:
                self.acceptors = tuple(match[0] for match in Lipinski._HAcceptors(mol))
            self.topology = topology
        elif topology != self.topology:
            raise ValueError("Atom or bond block changed between poses")

        xyz = [(float(a[:10]), float(a[10:20]), float(a[20:30])) for a in atoms]
        if not all(math.isfinite(v) for point in xyz for v in point):
            raise ValueError("Nonfinite coordinates")
        contacts = sites.contacts(xyz, self.acceptors, self.donor_pairs)
        pose = Pose(rank, scores, contacts, block)
        if self.best is None or pose.order < self.best.order:
            self.best = pose
        if len(contacts) >= sites.required:
            self.any_contact = True
            if scores["vina_box_penalty"] == 0 and (not self.qualified or pose.order < self.qualified.order):
                self.qualified = pose


@dataclass(frozen=True)
class Site:
    atom_id: int
    xyz: tuple
    hydrogens: tuple  # (receptor particle ID, xyz) pairs, empty for receptor acceptors

    def hits(self, xyz, acceptors, donor_pairs):
        # Compare explicit coordinates after placement. Break equal H-A distances
        # by ligand heavy atom index, then H index, independent of DMS order.
        if self.hydrogens:
            triplets = ((i, self.atom_id, j, i, self.xyz, h, xyz[i])
                        for i in acceptors for j, h in self.hydrogens)
        else:
            triplets = ((i, i, j, self.atom_id, xyz[i], xyz[j], self.xyz) for i, j in donor_pairs)
        for ligand, d_id, h_id, a_id, d, h, a in triplets:
            dh = math.dist(d, h)
            if not 0.5 <= dh <= 1.5:
                raise ValueError(f"Invalid D-H length at donor {d_id}, H {h_id}")
            da, ha = math.dist(d, a), math.dist(h, a)
            if da > DA_MAX or not 0 < ha <= HA_MAX:
                continue
            cosine = (dh**2 + ha**2 - da**2) / (2 * dh * ha)
            angle = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
            if angle >= DHA_MIN:
                yield (ha, ligand, h_id, d_id, a_id, da, angle)

    def contact(self, xyz, acceptors, donor_pairs):
        return min(self.hits(xyz, acceptors, donor_pairs), default=None)


def _matching(edges):
    """Maximum cardinality matching from receptor sites to ligand heavy indices."""
    owner = {}

    def assign(site, visited):
        for atom in edges[site]:
            if atom in visited:
                continue
            visited.add(atom)
            # An earlier site may need to move to its second-best partner.
            if atom not in owner or assign(owner[atom], visited):
                owner[atom] = site
                return True
        return False

    for i in range(len(edges)):
        assign(i, set())
    return sorted((i, atom) for atom, i in owner.items())


@dataclass(frozen=True)
class Sites:
    items: tuple
    required: int

    def eligible(self, pool):
        """Can the mapped atom types satisfy the request, ignoring geometry?"""
        donors = sorted({d for d, _ in pool.donor_pairs})
        edges = [pool.acceptors if site.hydrogens else donors for site in self.items]
        return len(_matching(edges)) >= self.required

    def contacts(self, xyz, acceptors, donor_pairs):
        if len(self.items) == 1:
            hit = self.items[0].contact(xyz, acceptors, donor_pairs)
            return ((0, hit),) if hit else ()
        # Keep one (shortest H-A) triplet per site/partner edge. A ligand
        # atom that is both donor and acceptor may appear only once per pose.
        edges = []
        for site in self.items:
            by_atom = {}
            for hit in sorted(site.hits(xyz, acceptors, donor_pairs)):
                by_atom.setdefault(hit[1], hit)
            edges.append(by_atom)
        return tuple((i, edges[i][atom]) for i, atom in _matching(edges))


def _contact_json(contacts):
    return json.dumps([
        dict(site=i+1, ligand_index=atom, donor_index=d, hydrogen_index=h,
             acceptor_index=a, da_A=da, ha_A=ha, dha_deg=angle)
        for i, (ha, atom, h, d, a, da, angle) in contacts
    ], separators=(",", ":"))


def _db(path):
    return closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True))


def _site(path, donor, acceptor):
    if (donor is None) == (acceptor is None):
        raise ValueError("Choose exactly one receptor donor or acceptor")
    spec = donor if donor is not None else acceptor
    fields = spec.split(":")
    if (len(fields) not in ((4, 5) if donor is not None else (4,))
            or any(not part or re.search(r"[\s\x00]", part) for part in fields)
            or not re.fullmatch(r"-?[0-9]+", fields[1]) or not -(2**31) <= int(fields[1]) < 2**31):
        raise ValueError(f"Invalid receptor site {spec!r}")
    chain, resid, residue, heavy = fields[:4]
    with _db(path) as db:
        rows = db.execute("""
            SELECT id,anum,x,y,z FROM particle WHERE chain=? AND resid=? AND resname=? AND name=?
            """, (chain, int(resid), residue, heavy)).fetchall()
        if len(rows) != 1 or rows[0][1] not in (7, 8):
            raise ValueError(f"Missing, invalid or ambiguous receptor site {spec}")
        atom, _, *coord = rows[0]
        if not all(v is not None and math.isfinite(v) for v in coord):
            raise ValueError(f"Invalid receptor coordinates for {spec}")
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='ud2_atom_props'").fetchone():
            types = db.execute("SELECT vina_type FROM ud2_atom_props WHERE atom_id=?", (atom,)).fetchall()
            valid = (5, 7, 9, 11) if donor else (6, 7, 10, 11)
            if len(types) != 1 or types[0][0] not in valid:
                raise ValueError(f"Incompatible receptor atom type for {spec}")
        if acceptor:
            return Site(atom, tuple(coord), ())
        if len(fields) == 5:
            matches = db.execute("""
                SELECT id FROM particle WHERE chain=? AND resid=? AND resname=? AND name=? AND anum=1
                """, (chain, int(resid), residue, fields[4])).fetchall()
            if len(matches) != 1:
                raise ValueError(f"Missing or ambiguous receptor H for {spec}")
        bonded = db.execute("""
            SELECT h.id,h.chain,h.resid,h.resname,h.x,h.y,h.z FROM bond b
            JOIN particle h ON h.id=CASE WHEN b.p0=?1 THEN b.p1 ELSE b.p0 END
            WHERE (b.p0=?1 OR b.p1=?1) AND h.anum=1 ORDER BY h.id
            """, (atom,)).fetchall()
        if len(fields) == 5:
            bonded = [r for r in bonded if r[0] == matches[0][0]]
        if not 1 <= len(bonded) <= 3 or (len(fields) == 5 and len(bonded) != 1):
            raise ValueError(f"Expected a bonded donor pair for {spec}")
        hydrogens = []
        for h_id, h_chain, h_resid, h_residue, *h in bonded:
            n, = db.execute("SELECT count(*) FROM bond WHERE p0=? OR p1=?", (h_id, h_id)).fetchone()
            if (n != 1 or (h_chain, h_resid, h_residue) != (chain, int(resid), residue)
                    or not all(v is not None and math.isfinite(v) for v in h)
                    or not 0.5 <= math.dist(coord, h) <= 1.5):
                raise ValueError(f"Invalid bonded donor pair for {spec}, H {h_id}")
            hydrogens.append((h_id, tuple(h)))
        return Site(atom, tuple(coord), tuple(hydrogens))


class _JobLoader(yaml.SafeLoader):
    """Reject duplicate mapping keys before a later entry can overwrite a selector."""

    def construct_mapping(self, node, deep=False):
        keys = set()
        for key, _ in node.value:
            if isinstance(key, yaml.ScalarNode):
                if (key.tag, key.value) in keys:
                    raise ValueError(f"Duplicate job YAML key {key.value!r}")
                keys.add((key.tag, key.value))
        return super().construct_mapping(node, deep=deep)


def _sites_yaml(path, receptor_dms):
    try:
        with Path(path).open() as stream:
            job = yaml.load(stream, Loader=_JobLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid sites YAML: {exc}") from exc
    bias = job.get("bias") if isinstance(job, dict) else None
    if not isinstance(bias, dict) or "donor" in bias or "acceptor" in bias:
        raise ValueError("Expected bias.sites without bias.donor or bias.acceptor")
    if bias.get("aggregation", "sum") not in ("sum", "max"):
        raise ValueError("Expected bias.aggregation sum or max")
    specs = bias.get("sites")
    if not isinstance(specs, list) or not 1 <= len(specs) <= MAX_SITES:
        raise ValueError(f"Expected a list of 1 to {MAX_SITES} bias.sites")
    required = bias.get("min_contacts", len(specs))
    if type(required) is not int or not 1 <= required <= len(specs):
        raise ValueError("bias.min_contacts must be an integer between 1 and the number of sites")
    items = []
    for spec in specs:
        if (not isinstance(spec, dict) or len(spec) != 1 or not set(spec) <= {"donor", "acceptor"}
                or not isinstance(next(iter(spec.values())), str)):
            raise ValueError("Each bias.sites entry must have exactly one donor or acceptor string")
        items.append(_site(receptor_dms, spec.get("donor"), spec.get("acceptor")))
    if len({site.atom_id for site in items}) != len(items):
        raise ValueError("bias.sites must refer to distinct receptor heavy atoms")
    return Sites(tuple(items), required)


def _pools(path, id_property, candidate_tables=()):
    with _db(path) as db:
        if id_property:
            rows = db.execute("""
                SELECT m.molecule_id,m.atom_offset,m.natom,p.value
                FROM ud2_molecules m LEFT JOIN ud2_sdf_properties p
                  ON p.molecule_id=m.molecule_id AND p.key=? ORDER BY m.molecule_id
                """, (id_property,)).fetchall()
        else:
            rows = db.execute("""
                SELECT m.molecule_id,m.atom_offset,m.natom,
                       COALESCE(NULLIF(p.value,''),NULLIF(q.value,''),m.mol_name)
                FROM ud2_molecules m LEFT JOIN ud2_metadata p
                  ON m.molecule_id=p.molecule_id AND p.key='original_name'
                LEFT JOIN ud2_metadata q ON m.molecule_id=q.molecule_id AND q.key='molecule_name'
                ORDER BY m.molecule_id
                """).fetchall()
        # Include FF-only torsions, as in the engine's Vina affinity denominator.
        nrot = dict(db.execute("SELECT molecule_id,count(*) FROM ud2_torsions GROUP BY molecule_id"))
        atoms = dict(db.execute("SELECT id,anum FROM particle"))
        adjacency = {}
        for a, b in db.execute("SELECT p0,p1 FROM bond"):
            adjacency.setdefault(min(a, b), []).append(max(a, b))

        candidates = {table: set() for table in candidate_tables}
        for candidate_table, indices in candidates.items():
            for i, in db.execute(f"SELECT atom_id FROM {candidate_table}"):
                if type(i) is not int or i in indices or atoms.get(i, 0) <= 1:
                    raise ValueError(f"Invalid {candidate_table} candidate {i}")
                indices.add(i)

    pools = {}
    if not rows or len({r[0] for r in rows}) != len(rows):
        raise ValueError("No ligand records or ambiguous DMS property")
    for mid, offset, count, name in rows:
        if not name or not name.strip() or name in pools:
            raise ValueError(f"Missing or duplicate DMS ligand ID {name!r} for molecule {mid}")
        indices = range(offset, offset + count)
        if count <= 0 or any(i not in atoms for i in indices):
            raise ValueError(f"Invalid DMS particle range for {name}")
        bonds = {(i-offset, j-offset) for i in indices for j in adjacency.get(i, ())}
        pools[name] = Pool(nrot.get(mid, 0), tuple(atoms[i] for i in indices), bonds)
        for candidate_table, available in candidates.items():
            local = [i-offset for i in indices if i in available]
            available.difference_update(indices)
            if candidate_table == "ud2_hbond_acceptor":
                pools[name].acceptors = tuple(local)
            else:
                pairs = []
                for d in local:
                    hydrogens = sorted(j for pair in bonds if d in pair for j in pair
                                       if pools[name].elements[j] == 1)
                    if (pools[name].elements[d] not in (7, 8) or not 1 <= len(hydrogens) <= 3
                            or any(sum(h in pair for pair in bonds) != 1 for h in hydrogens)):
                        raise ValueError(f"Invalid ligand donor {name}:{d} or missing explicit H")
                    pairs.extend((d, h) for h in hydrogens)
                pools[name].donor_pairs = tuple(pairs)
    for candidate_table, available in candidates.items():
        if available:
            raise ValueError(f"Unmapped {candidate_table} candidates")
    return pools


def _read(path, pools, id_property, sites):
    relevant = set(SCORES) | {"ud2_bias_energy", "ud2_pose_index", id_property or "ud2_molecule_name"}
    with Path(path).open() as f:
        tail = ""
        index = 0
        while chunk := f.read(1024 * 1024):
            *blocks, tail = (tail + chunk).split("$$$$\n")
            for block in blocks:
                index += 1
                try:
                    props = {}
                    for key, value in TAG.findall(block):
                        if key in relevant:
                            if key in props:
                                raise ValueError(f"Duplicate tag {key}")
                            props[key] = value
                        elif key.startswith("ud2_original_vina_"):
                            raise ValueError("Already rebased, supply original engine poses")
                    name = props[id_property] if id_property else props.get("ud2_molecule_name") or block.partition("\n")[0]
                    if name not in pools:
                        raise ValueError(f"Unknown ligand ID {name!r}")
                    rank = 1 + int(props["ud2_pose_index"])
                    scores = {key: float(props[key]) for key in SCORES}
                    if "ud2_bias_energy" in props:
                        scores["ud2_bias_energy"] = float(props["ud2_bias_energy"])
                    if not all(map(math.isfinite, scores.values())) or scores["vina_box_penalty"] < 0:
                        raise ValueError("Nonfinite score or negative box penalty")
                    pools[name].add(rank, block + "$$$$\n", scores, sites)
                except (KeyError, ValueError, RuntimeError) as exc:
                    raise ValueError(f"{path} record {index}: {exc}") from exc
        if tail.strip() or not index:
            raise ValueError(f"Empty or unterminated SDF {path} after {index} records")


def select_poses(poses, ligand_dms, receptor_dms, donor=None, output_dir=None, id_property=None, *,
                 acceptor=None, candidate_dms=None, sites_yaml=None):
    """Read all saved poses before writing. Missing ranks or duplicate IDs are fatal."""
    out = Path(output_dir)
    paths = [out / filename for filename in ("best_vina.sdf", "qualified.sdf", "selection.csv")]
    for path in paths:
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
    multi = sites_yaml is not None
    if multi:
        if donor is not None or acceptor is not None:
            raise ValueError("Choose exactly one of sites_yaml, donor or acceptor")
        sites = _sites_yaml(sites_yaml, receptor_dms)
    else:
        sites = Sites((_site(receptor_dms, donor, acceptor),), 1)
    # Only the legacy five-field selector without candidate DMS uses Lipinski.
    mapped = bool(multi or candidate_dms or acceptor or donor.count(":") == 3)
    tables = {"ud2_hbond_acceptor" if s.hydrogens else "ud2_hbond_donor"
              for s in sites.items} if mapped else set()
    pools = _pools(candidate_dms or ligand_dms, id_property, sorted(tables))
    if candidate_dms and Path(candidate_dms).resolve() != Path(ligand_dms).resolve():
        actual = _pools(ligand_dms, id_property)
        if pools.keys() != actual.keys() or any(
                (p.nrot, p.elements, p.bonds) != (actual[k].nrot, actual[k].elements, actual[k].bonds)
                for k, p in pools.items()):
            raise ValueError("Candidate DMS does not match the ligand DMS")
    for path in poses:
        _read(path, pools, id_property, sites)
    for name, pool in pools.items():
        if len(pool.ranks) != NPOSE:
            raise ValueError(f"Expected {NPOSE} records for {name}, got ranks {sorted(pool.ranks)}")
    out.mkdir(exist_ok=True, parents=True)
    with paths[0].open("x") as best, paths[1].open("x") as qualified, paths[2].open("x", newline="") as table:
        columns = COLUMNS + (["donor_index", "hydrogen_index"] if mapped else [])
        if multi:
            columns += MULTI_COLUMNS
        writer = csv.DictWriter(table, fieldnames=columns)
        writer.writeheader()
        for name, pool in pools.items():
            row = {"id": name, "nrot": pool.nrot}
            pool.best.write(best, row, "best")
            if pool.qualified:
                pool.qualified.write(qualified, row, "qualified")
                if len(sites.items) == 1:
                    ha, _, h, d, a, da, angle = pool.qualified.contacts[0][1]
                    row.update(ha_A=ha, acceptor_index=a, da_A=da, dha_deg=angle)
                    if mapped:
                        row.update(donor_index=d, hydrogen_index=h)
            else:
                row["miss_reason"] = "positive_box_only" if pool.any_contact else "no_geometry"
            if multi:
                row.update(eligible=int(sites.eligible(pool)), required_contacts=sites.required,
                           best_box_penalty=pool.best.scores["vina_box_penalty"])
                for kind, pose in (("best", pool.best), ("qualified", pool.qualified)):
                    if pose:
                        row[kind + "_contacts"] = len(pose.contacts)
                        row[kind + "_contacts_json"] = _contact_json(pose.contacts)
            writer.writerow(row)
    hits = sum(pool.qualified is not None for pool in pools.values())
    logging.info("%d poses, %d best, %d qualified, %d misses", NPOSE * len(pools), len(pools), hits, len(pools) - hits)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poses", nargs="+", required=True, type=Path, help="Original V2000 SDFs, ten poses per ligand")
    parser.add_argument("--ligand-dms", required=True, type=Path, help="Merged DMS matching the saved ligands")
    parser.add_argument("--receptor-dms", required=True, type=Path, help="Receptor in the docking frame with explicit H on donor sites")
    site = parser.add_mutually_exclusive_group(required=True)
    site.add_argument("--donor", metavar="CHAIN:RESID:RESNAME:D[:H]",
                      help="Omit H for all bonded H and mapped acceptors. A named H uses Lipinski acceptors unless --candidate-dms is given")
    site.add_argument("--acceptor", metavar="CHAIN:RESID:RESNAME:A", help="Use ligand D-H pairs from ud2_hbond_donor")
    site.add_argument("--sites-yaml", type=Path, metavar="JOB",
                      help="Read bias.sites and mapped ligand partners. Selector-only bias.min_contacts defaults to all sites "
                           "for both sum (default) and max. Set it to 1 to accept either contact")
    parser.add_argument("--candidate-dms", type=Path, help="Use mapped candidates from a matching ligand DMS for control comparisons")
    parser.add_argument("--id-property", help="SDF tag in ud2_sdf_properties, default ud2_molecule_name or title")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        select_poses(**vars(args))
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
