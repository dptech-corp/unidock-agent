"""Ligand and receptor DMS preparation: the ud2_* enrichment tables, the minimal and GAFF2 ligand DMS
builders, the multi-ligand merge and the lightweight (no GAFF2, no docking) preparation entry point.

Moved verbatim from unidocktools/unidock_protocol_runner.py; that module re-exports the old underscore names.
"""
from contextlib import closing, contextmanager
from math import dist
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import List, Optional, Tuple, Dict, TYPE_CHECKING
import os
import logging
import sqlite3
import shutil

import numpy as np

logger = logging.getLogger(__name__)

from rdkit import Chem

from unidock_processing.unidocktools.unidock_vina_atom_types import VINA_ATOM_TYPE_DICT
from unidock_processing.ligand_topology import utils

# V2000 up/down codes do not share RDKit's enum values. Omit unspecified directions.
_BONDDIR_TO_SDF = {Chem.BondDir.BEGINWEDGE: 1, Chem.BondDir.BEGINDASH: 6}

if TYPE_CHECKING:
    from unidock_processing.unidocktools.unidock_ligand_topology_builder import (
        UnidockLigandTopologyBuilder,
    )


def dms_has_ff_params(dms_path: str) -> bool:
    """Check if a DMS file contains force field parameters.

    Returns True if the tables nonbonded_param, pair_12_6_es_term,
    dihedral_trig_term, and exclusion all exist and have at least 1 row.
    """
    required_tables = [
        'nonbonded_param',
        'pair_12_6_es_term',
        'dihedral_trig_term',
        'exclusion',
    ]
    try:
        conn = sqlite3.connect(dms_path)
        cur = conn.cursor()
        for table in required_tables:
            cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
                (table,),
            )
            if cur.fetchone() is None:
                conn.close()
                return False
            cur.execute(f"SELECT COUNT(*) FROM [{table}]")
            count = cur.fetchone()[0]
            if count == 0:
                conn.close()
                return False
        conn.close()
        return True
    except Exception:
        return False


# Vina labels start with their element symbol, except for the catch-all Met_D.
_VINA_ELEMENTS = {
    code: Chem.GetPeriodicTable().GetAtomicNumber(label.split('_')[0])
    for label, code in VINA_ATOM_TYPE_DICT.items() if label != "Met_D"
}
# Connectivity-only receptor typing also falls back to Met_D for B and At.
_EXPLICIT_ELEMENTS = set(_VINA_ELEMENTS.values())
_VINA_CODES = set(VINA_ATOM_TYPE_DICT.values())
_POSITION_TOLERANCE = 0.05  # Å, for coordinates rounded during SDF/Amber conversion


def _compatible_type(code, element, *, receptor):
    if type(code) is not int or type(element) is not int or not 1 <= element <= 118:
        return False
    if code == VINA_ATOM_TYPE_DICT["Met_D"]:
        return element not in _EXPLICIT_ELEMENTS or (receptor and element in (5, 85))
    return _VINA_ELEMENTS.get(code) == element


def dms_has_ud2_atom_props(dms_path: str) -> bool:
    """Check assignment coverage and element agreement without modifying the input."""
    try:
        uri = Path(dms_path).resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            conn.execute("BEGIN")
            if not conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ud2_atom_props'"
            ).fetchone():
                return False
            columns = {info[1] for info in conn.execute("PRAGMA table_info(particle)")}
            element = "p.anum" if "anum" in columns else "NULL"
            is_receptor = not conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name IN ('ud2_molecules','ud2_root_atoms')"
            ).fetchone()
            rows = conn.execute(
                f"SELECT p.id, {element}, a.atom_id, a.vina_type "
                "FROM particle p LEFT JOIN ud2_atom_props a ON a.atom_id=p.id ORDER BY p.id"
            )
            previous = None
            count = 0
            for pid, anum, aid, code in rows:
                if (type(pid) is not int or pid < 0 or pid == previous or type(aid) is not int
                        or type(code) is not int or code not in _VINA_CODES
                        or ("anum" in columns and not _compatible_type(code, anum, receptor=is_receptor))):
                    logger.warning("Invalid Vina type assignment for particle %s in %s", pid, dms_path)
                    return False
                previous = pid
                count += 1
            orphan = conn.execute(
                "SELECT a.atom_id FROM ud2_atom_props a LEFT JOIN particle p ON p.id=a.atom_id "
                "WHERE p.id IS NULL LIMIT 1"
            ).fetchone()
            if orphan:
                logger.warning("Orphan Vina type for particle %s in %s", orphan[0], dms_path)
                return False
            return count > 0
    except (OSError, sqlite3.Error) as exc:
        logger.debug("Cannot validate atom properties in %s: %s", dms_path, exc)
        return False


@contextmanager
def _enrichment_cursor(dms_path):
    """Explicit BEGIN includes DROP and CREATE in rollback, even on the first write."""
    uri = Path(dms_path).resolve().as_uri() + "?mode=rw"
    with closing(sqlite3.connect(uri, uri=True)) as conn, conn:
        conn.execute("BEGIN")
        yield conn.cursor()


def dms_has_nonbonded_params(dms_path: str) -> bool:
    """Check if a DMS file has the nonbonded_param table that the full receptor analysis reads."""
    try:
        conn = sqlite3.connect(dms_path)
        found = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='nonbonded_param'"
        ).fetchone() is not None
        conn.close()
        return found
    except Exception:
        return False


def read_gaff2_types_from_dms(dms_path: str, rdkit_mol=None) -> Tuple[List[str], List[float]]:
    """Read GAFF2 atom type names and partial charges from a DMS file.

    Returns (atom_type_list, partial_charge_list) in particle order or specified RDKit order.
    Uses msys to read the nonbonded TermTable (sigma, epsilon, type).
    """
    import msys as _msys
    mol = _msys.Load(dms_path)
    nb = mol.table('nonbonded')
    # Build atom_id -> GAFF2 type mapping from nonbonded terms
    atom_type_map: Dict[int, str] = {}
    for term in nb.terms:
        atom_type_map[term.atoms[0].id] = term['type']
    atom_type_list = []
    partial_charge_list = []
    for atom in mol.atoms:
        atom_type_list.append(atom_type_map.get(atom.id, ''))
        partial_charge_list.append(float(atom.charge))
    if rdkit_mol is not None:
        rows = [(a.id, a.atomic_number, *a.pos) for a in mol.atoms]
        ids = _match_dms_positions(rdkit_mol, rows)
        atom_type_list = [atom_type_list[ids[i]] for i in range(len(ids))]
        partial_charge_list = [partial_charge_list[ids[i]] for i in range(len(ids))]
    return atom_type_list, partial_charge_list


def _match_dms_positions(rdkit_mol, rows, offset=0, molecule_id=None):
    """Return RDKit index -> DMS id, requiring a unique same-element match in both directions."""
    n = rdkit_mol.GetNumAtoms()
    message = f"Missing or ambiguous atom mapping for molecule {molecule_id} at offset {offset}"
    if not n or len(rows) != n or not rdkit_mol.GetNumConformers():
        raise ValueError(message)
    xyz = rdkit_mol.GetConformer().GetPositions()
    elements = np.array([a.GetAtomicNum() for a in rdkit_mol.GetAtoms()])
    ids = {}
    for i, (atom_id, element, x, y, z) in enumerate(rows):
        if atom_id != offset + i or type(atom_id) is not int or None in (x, y, z):
            raise ValueError(message)
        delta = xyz - (x, y, z)
        matches = np.flatnonzero((elements == element) &
                                 (np.einsum('ij,ij->i', delta, delta) < _POSITION_TOLERANCE**2))
        if len(matches) != 1 or int(matches[0]) in ids:
            raise ValueError(message)
        ids[int(matches[0])] = atom_id
    return ids


def _ligand_atom_ids(cur, mol, offset=0, molecule_id=None):
    n = mol.GetNumAtoms()
    rows = cur.execute(
        "SELECT id, anum, x, y, z FROM particle WHERE id >= ? AND id < ? ORDER BY id",
        (offset, offset + n),
    ).fetchall()
    return _match_dms_positions(mol, rows, offset, molecule_id)


def _prepare_ligand(cur, mol, atoms, core, offset=0, molecule_id=None):
    """Map once, before a template moves the atoms. All annotations use these same IDs."""
    n = len(atoms)

    if mol is None:
        if core is not None:
            raise ValueError("Template placement requires the original molecule")
        rows = cur.execute(
            "SELECT id, anum, x, y, z FROM particle WHERE id >= ? AND id < ? ORDER BY id",
            (offset, offset + n),
        ).fetchall()
        if len(rows) != n:
            raise ValueError("Ligand particle count mismatch")
        ids = {}
        for i, (pid, anum, *xyz) in enumerate(rows):
            if (pid != offset + i or not _compatible_type(atoms[i][3], anum, receptor=False)
                    or not dist(xyz, atoms[i][:3]) < _POSITION_TOLERANCE):
                raise ValueError(f"Cannot verify ligand particle {pid} without an input molecule")
            ids[i] = pid
        return ids
    if mol.GetNumAtoms() != n:
        raise ValueError(f"Ligand atom count mismatch at offset {offset}")
    ids = _ligand_atom_ids(cur, mol, offset, molecule_id)
    for atom in mol.GetAtoms():
        i = atom.GetIdx()
        if not _compatible_type(atoms[i][3], atom.GetAtomicNum(), receptor=False):
            raise ValueError(f"Invalid Vina type for ligand particle {ids[i]}")
    if core is not None:
        if not core:
            raise ValueError(f"Missing template core at offset {offset}")
        cur.execute("CREATE TABLE IF NOT EXISTS ud2_template_core (atom_id INTEGER PRIMARY KEY)")
        cur.executemany("INSERT INTO ud2_template_core VALUES (?)", [(ids[i],) for i in core])
        cur.executemany("UPDATE particle SET x=?, y=?, z=? WHERE id=?",
                        [(*atom[:3], ids[i]) for i, atom in enumerate(atoms)])
    return ids


def write_sdf_tables_from_mol(cur, dms_path: str, rdkit_mol, *, match_by_position=False) -> None:
    """Write SDF annotations. Coordinates are always checked, including same-element swaps."""
    _write_single_sdf(cur, rdkit_mol, _ligand_atom_ids(cur, rdkit_mol))


def _write_single_sdf(cur, rdkit_mol, rdkit_to_dms):

    # -- ud2_sdf_properties: user-defined SDF tags --
    cur.execute(
        "CREATE TABLE ud2_sdf_properties (key TEXT, value TEXT)"
    )
    SKIP_PREFIXES = ('_', 'ud2_', 'source_sdf_file_name', 'source_mol_idx')
    for key in rdkit_mol.GetPropsAsDict():
        if any(key.startswith(p) for p in SKIP_PREFIXES):
            continue
        # Use GetProp (returns raw string) to avoid float precision loss
        val = rdkit_mol.GetProp(key)
        cur.execute(
            "INSERT INTO ud2_sdf_properties VALUES (?, ?)",
            (key, val),
        )

    # -- ud2_formal_charges: only non-zero entries --
    cur.execute(
        "CREATE TABLE ud2_formal_charges "
        "(atom_id INTEGER, formal_charge INTEGER)"
    )
    cur.executemany("INSERT INTO ud2_formal_charges VALUES (?, ?)",
                    [(rdkit_to_dms[a.GetIdx()], a.GetFormalCharge())
                     for a in rdkit_mol.GetAtoms() if a.GetFormalCharge()])
    cur.execute(
        "CREATE TABLE ud2_bond_stereo "
        "(bond_p0 INTEGER, bond_p1 INTEGER, stereo INTEGER)"
    )
    cur.executemany("INSERT INTO ud2_bond_stereo VALUES (?, ?, ?)",
                    [(rdkit_to_dms[b.GetBeginAtomIdx()], rdkit_to_dms[b.GetEndAtomIdx()],
                      _BONDDIR_TO_SDF[b.GetBondDir()])
                     for b in rdkit_mol.GetBonds() if b.GetBondDir() in _BONDDIR_TO_SDF])

    # -- Store original SDF _Name for C++ SDF output header --
    if rdkit_mol.HasProp('_Name'):
        cur.execute(
            "INSERT OR REPLACE INTO ud2_metadata VALUES ('original_name', ?)",
            (rdkit_mol.GetProp('_Name'),),
        )


def enrich_ligand_dms(
    dms_path: str,
    atom_info_nested_list: list,
    torsion_info_nested_list: list,
    root_atom_idx_list: list,
    molecule_name: str = '',
    rdkit_mol=None,
    template_core_atoms=None,
) -> None:
    """Write ud2 topology tables into a ligand DMS file (modified in place).

    Tables written:
      - ud2_atom_props (atom_id, vina_type, ff_type)
      - ud2_torsions (torsion_id, atom_i, atom_j, atom_k, atom_l,
                       dihedral_value, mobile_atoms)
      - ud2_torsion_ranges (torsion_id, range_lo, range_hi)
      - ud2_root_atoms (atom_id)
      - ud2_template_core (atom_id) -- optional, mapped atoms only
      - ud2_metadata (key, value) -- molecule_name for C++ output keying
      - ud2_sdf_properties (key, value) -- original SDF tags for C++ SDF output
      - ud2_formal_charges (atom_id, formal_charge) -- for M CHG in SDF
      - ud2_bond_stereo (bond_p0, bond_p1, stereo) -- for SDF bond stereo column
    """
    with _enrichment_cursor(dms_path) as cur:
        _enrich_single_tables(cur, atom_info_nested_list, torsion_info_nested_list,
                              root_atom_idx_list, molecule_name, rdkit_mol, template_core_atoms)


def _enrich_single_tables(cur, atom_info_nested_list, torsion_info_nested_list,
                          root_atom_idx_list, molecule_name, rdkit_mol, template_core_atoms):
    particle_count = cur.execute("SELECT COUNT(*) FROM particle").fetchone()[0]
    if not particle_count or particle_count != len(atom_info_nested_list):
        raise ValueError("Ligand particle count mismatch")
    for tbl in ['ud2_atom_props', 'ud2_torsions', 'ud2_torsion_ranges',
                'ud2_root_atoms', 'ud2_metadata', 'ud2_template_core',
                'ud2_sdf_properties', 'ud2_formal_charges', 'ud2_bond_stereo']:
        cur.execute(f"DROP TABLE IF EXISTS [{tbl}]")

    ids = _prepare_ligand(cur, rdkit_mol, atom_info_nested_list, template_core_atoms)

    # ud2_atom_props
    cur.execute(
        "CREATE TABLE ud2_atom_props ("
        "atom_id INTEGER PRIMARY KEY, vina_type INTEGER NOT NULL, ff_type INTEGER)"
    )
    for atom_id, atom_info in enumerate(atom_info_nested_list):
        vina_type = atom_info[3]
        ff_type = atom_info[4]
        cur.execute(
            "INSERT INTO ud2_atom_props VALUES (?, ?, ?)",
            (ids[atom_id], vina_type, ff_type),
        )

    # ud2_torsions
    cur.execute(
        "CREATE TABLE ud2_torsions ("
        "torsion_id INTEGER PRIMARY KEY, "
        "atom_i INTEGER, atom_j INTEGER, atom_k INTEGER, atom_l INTEGER, "
        "dihedral_value REAL, mobile_atoms TEXT)"
    )
    for tor_id, tor_info in enumerate(torsion_info_nested_list):
        atoms = tor_info[0]  # [i, j, k, l]
        dihedral_value = tor_info[1]  # degrees
        mobile_atoms_list = tor_info[3]
        mobile_atoms_str = ','.join(str(ids[a]) for a in mobile_atoms_list)
        cur.execute(
            "INSERT INTO ud2_torsions VALUES (?, ?, ?, ?, ?, ?, ?)",
            (tor_id, ids[atoms[0]], ids[atoms[1]], ids[atoms[2]], ids[atoms[3]],
             dihedral_value, mobile_atoms_str),
        )

    # ud2_torsion_ranges
    cur.execute(
        "CREATE TABLE ud2_torsion_ranges ("
        "torsion_id INTEGER, range_lo REAL, range_hi REAL)"
    )
    for tor_id, tor_info in enumerate(torsion_info_nested_list):
        range_list = tor_info[2]  # list of [lo, hi] pairs
        for lo, hi in range_list:
            cur.execute(
                "INSERT INTO ud2_torsion_ranges VALUES (?, ?, ?)",
                (tor_id, lo, hi),
            )

    # ud2_root_atoms
    cur.execute(
        "CREATE TABLE ud2_root_atoms (atom_id INTEGER)"
    )
    for atom_id in root_atom_idx_list:
        cur.execute("INSERT INTO ud2_root_atoms VALUES (?)", (ids[atom_id],))

    # ud2_metadata -- stores molecule_name so C++ output JSON uses the right key
    cur.execute(
        "CREATE TABLE ud2_metadata (key TEXT PRIMARY KEY, value TEXT)"
    )
    if molecule_name:
        cur.execute(
            "INSERT INTO ud2_metadata VALUES ('molecule_name', ?)",
            (molecule_name,),
        )

    # --- SDF-output tables (populated from RDKit mol when available) ---
    if rdkit_mol is not None:
        _write_single_sdf(cur, rdkit_mol, ids)
        _replace_scoring(cur, rdkit_mol, ids)


def enrich_receptor_dms(dms_path: str, receptor_atom_info: list) -> None:
    """Write [x, y, z, vina_type, charge, optional particle ID] rows atomically.

    Legacy five-field rows must be in particle-ID order. Explicit IDs allow
    protein and cofactor rows to be interleaved or grouped in any order.
    """
    with _enrichment_cursor(dms_path) as cur:
        particles = cur.execute("SELECT id, anum, x, y, z FROM particle ORDER BY id").fetchall()
        if not particles or len(particles) != len(receptor_atom_info):
            raise ValueError("Receptor particle count mismatch")
        widths = {len(row) for row in receptor_atom_info}
        if widths == {6}:
            by_id = {row[5]: row for row in receptor_atom_info}
            if len(by_id) != len(particles) or any(type(i) is not int for i in by_id):
                raise ValueError("Duplicate or invalid receptor particle ID")
        elif widths == {5}:
            by_id = {p[0]: row for p, row in zip(particles, receptor_atom_info)}
        else:
            raise ValueError("Expected five receptor fields with an optional particle ID on every row")
        assignments = []
        for pid, anum, *xyz in particles:
            if type(pid) is not int or pid < 0 or pid not in by_id:
                raise ValueError(f"Missing or invalid receptor particle ID {pid}")
            row = by_id[pid]
            if not _compatible_type(row[3], anum, receptor=True):
                raise ValueError(f"Invalid Vina type {row[3]} for receptor particle {pid} (Z={anum})")
            if None in xyz or None in row[:3] or not dist(row[:3], xyz) < _POSITION_TOLERANCE:
                raise ValueError(f"Coordinate mismatch for receptor particle {pid}")
            assignments.append((pid, row[3], row[4]))
        cur.execute("DROP TABLE IF EXISTS ud2_atom_props")
        cur.execute("CREATE TABLE ud2_atom_props ("
                    "atom_id INTEGER PRIMARY KEY, vina_type INTEGER NOT NULL, ff_type INTEGER)")
        cur.executemany("INSERT INTO ud2_atom_props VALUES (?,?,?)", assignments)


def enrich_receptor_copy(source: str, working_dir: str, atom_info: list) -> str:
    """Enrich a new, writable DMS without replacing inputs or previous results."""
    try:
        output = (Path(working_dir) / "receptor_enriched.dms").open("xb")
    except FileExistsError:
        output = NamedTemporaryFile(dir=working_dir, prefix="receptor_enriched_", suffix=".dms",
                                    delete=False)
    try:
        with output, open(source, "rb") as original:
            shutil.copyfileobj(original, output)
        enrich_receptor_dms(output.name, atom_info)
    except BaseException:
        Path(output.name).unlink(missing_ok=True)
        raise
    return output.name


def prepare_dms_lightweight(
    sdf_path: str,
    receptor_path: str,
    working_dir: str,
    keep_h_rotors: bool = False,
) -> Tuple[str, str]:
    """Build enriched ligand + receptor DMS without GAFF2 or throwaway docking.

    Ligand:   SDF -> build_ligand_dms_minimal (msys+RDKit)
              -> build_molecular_graph (RDKit, skip_gaff2=True)
              -> enrich_ligand_dms (sqlite3)
    Receptor: PDB/DMS -> UnidockReceptorTopologyBuilder
              -> analyze_receptor_topology_vina_only
              -> enrich_receptor_dms (sqlite3)

    Returns (ligand_dms_path, receptor_dms_path).
    """
    os.makedirs(working_dir, exist_ok=True)

    # --- Ligand side ---
    dms_path = build_ligand_dms_minimal(sdf_path, working_dir)
    if dms_path is None:
        raise RuntimeError(f"Failed to build minimal DMS from {sdf_path}")

    mol = Chem.SDMolSupplier(sdf_path, removeHs=False)[0]
    if mol is None:
        raise RuntimeError(f"Cannot read molecule from {sdf_path}")

    from unidock_processing.unidocktools.unidock_ligand_topology_builder import (
        build_molecular_graph,
        load_torsion_library,
    )
    torsion_dict = load_torsion_library()
    atom_info, torsion_info, root_atoms, _frag = build_molecular_graph(
        mol, torsion_dict, skip_gaff2=True, keep_h_rotors=keep_h_rotors,
    )

    mol_name = mol.GetProp('_Name') if mol.HasProp('_Name') else 'MOL_0'
    enrich_ligand_dms(dms_path, atom_info, torsion_info, root_atoms,
                       molecule_name=mol_name, rdkit_mol=mol)
    logger.info("Lightweight ligand DMS ready: %s", dms_path)

    # --- Receptor side ---
    from unidock_processing.unidocktools.unidock_receptor_topology_builder import (
        UnidockReceptorTopologyBuilder,
    )
    builder = UnidockReceptorTopologyBuilder(
        receptor_path, working_dir_name=working_dir,
    )
    builder.generate_receptor_topology()
    rec_dms = builder.receptor_parameterized_dms_file_name
    if dms_has_ud2_atom_props(rec_dms):
        logger.info("Receptor DMS already has Vina atom types, skipping typing: %s", rec_dms)
        return dms_path, rec_dms

    builder.analyze_receptor_topology_vina_only()
    builder.get_summary_receptor_info_dict()
    rec_dms = enrich_receptor_copy(rec_dms, working_dir, builder.atom_info_nested_list)
    logger.info("Lightweight receptor DMS ready: %s", rec_dms)

    return dms_path, rec_dms


def merge_ligand_dms_files(
    dms_dict: Dict[str, str], output_path: str
) -> str:
    """Merge N per-ligand DMS files into one using msys.

    Appends all ligand systems into a single msys System and writes a
    ``ud2_molecules`` tracking table so the C++ reader can split atoms
    back into per-ligand groups.

    Parameters
    ----------
    dms_dict : dict
        Mapping of mol_name -> per-ligand DMS file path.
    output_path : str
        Where to write the merged DMS.

    Returns
    -------
    str
        *output_path* (for chaining).
    """
    import msys

    mol_info: list = []  # (mol_name, atom_offset, natom)
    bias_rows: list = []  # ud2align position-bias rows, atom ids shifted to the merged system
    merged = None

    for mol_name in sorted(dms_dict, key=lambda x: int(x.split('_')[1])):
        mol = msys.Load(dms_dict[mol_name])
        atom_offset = merged.natoms if merged else 0
        natom = mol.natoms
        if 'ud2_bias' in mol.auxtable_names:
            bias_rows.extend(
                (p['atom_id'] + atom_offset, p['ref_x'], p['ref_y'], p['ref_z'],
                 p['v_set'], p['r'])
                for p in mol.auxtable('ud2_bias').params
            )
        if merged is None:
            merged = mol
        else:
            merged.append(mol)
        mol_info.append((mol_name, atom_offset, natom))

    # MSYS writes the entire file. Publish it only after the extra tables commit.
    with TemporaryDirectory(dir=Path(output_path).parent) as tmp:
        staged = os.path.join(tmp, 'merged.dms')
        msys.SaveDMS(merged, staged)
        with _enrichment_cursor(staged) as cur:
            cur.execute(
                "CREATE TABLE ud2_molecules ("
                "molecule_id INTEGER PRIMARY KEY, mol_name TEXT, "
                "atom_offset INTEGER, natom INTEGER)"
            )
            for i, (name, off, na) in enumerate(mol_info):
                cur.execute(
                    "INSERT INTO ud2_molecules VALUES (?,?,?,?)", (i, name, off, na)
                )
            # msys keeps only the first ligand's ud2_bias table through append, with per-ligand atom
            # ids; rebuild it from every ligand with merged ids (per-ligand row order kept: the engine
            # expects one atom's rows to be contiguous) and index it, since the engine queries it once
            # per ligand (an unindexed 45k-row table cost 9 s of reads on a 7316-ligand screen).
            cur.execute("DROP TABLE IF EXISTS ud2_bias")
            if bias_rows:
                cur.execute(
                    "CREATE TABLE ud2_bias ("
                    "atom_id INTEGER, ref_x REAL, ref_y REAL, ref_z REAL, "
                    "v_set REAL, r REAL)"
                )
                cur.executemany("INSERT INTO ud2_bias VALUES (?,?,?,?,?,?)", bias_rows)
                cur.execute("CREATE INDEX ix_bias_atom ON ud2_bias(atom_id)")
        os.replace(staged, output_path)
    logger.info(
        "Merged %d ligand DMS files into %s (%d bias rows)",
        len(mol_info), output_path, len(bias_rows),
    )
    return output_path


def create_merged_enrichment_tables(cur) -> None:
    """Drop and recreate the ud2_* enrichment tables with molecule_id columns.

    ``ud2_atom_aromatic`` and ``ud2_torsion_penalties`` are keyed by global atom id
    only (the engine filters them by atom range), so they keep their single-ligand
    schema. They must still be rebuilt here: msys copies the per-ligand rows into
    the merged system verbatim, without shifting the atom ids.
    """
    for tbl in [
        'ud2_atom_props', 'ud2_torsions', 'ud2_torsion_ranges',
        'ud2_root_atoms', 'ud2_metadata', 'ud2_template_core',
        'ud2_sdf_properties', 'ud2_formal_charges', 'ud2_bond_stereo',
        'ud2_atom_aromatic', 'ud2_torsion_penalties',
    ]:
        cur.execute(f"DROP TABLE IF EXISTS [{tbl}]")

    cur.execute(
        "CREATE TABLE ud2_atom_props ("
        "atom_id INTEGER PRIMARY KEY, molecule_id INTEGER, "
        "vina_type INTEGER NOT NULL, ff_type INTEGER)"
    )
    cur.execute(
        "CREATE TABLE ud2_torsions ("
        "torsion_id INTEGER, molecule_id INTEGER, "
        "atom_i INTEGER, atom_j INTEGER, atom_k INTEGER, atom_l INTEGER, "
        "dihedral_value REAL, mobile_atoms TEXT)"
    )
    cur.execute(
        "CREATE TABLE ud2_torsion_ranges ("
        "torsion_id INTEGER, molecule_id INTEGER, "
        "range_lo REAL, range_hi REAL)"
    )
    cur.execute(
        "CREATE TABLE ud2_root_atoms (atom_id INTEGER, molecule_id INTEGER)"
    )
    cur.execute(
        "CREATE TABLE ud2_metadata (molecule_id INTEGER, key TEXT, value TEXT)"
    )
    cur.execute(
        "CREATE TABLE ud2_sdf_properties ("
        "molecule_id INTEGER, key TEXT, value TEXT)"
    )
    cur.execute(
        "CREATE TABLE ud2_formal_charges ("
        "atom_id INTEGER, molecule_id INTEGER, formal_charge INTEGER)"
    )
    cur.execute(
        "CREATE TABLE ud2_bond_stereo ("
        "molecule_id INTEGER, bond_p0 INTEGER, bond_p1 INTEGER, "
        "stereo INTEGER)"
    )
    _create_scoring_tables(cur)


def _replace_scoring(cur, mol, ids):
    cur.execute("DROP TABLE IF EXISTS ud2_atom_aromatic")
    cur.execute("DROP TABLE IF EXISTS ud2_torsion_penalties")
    _create_scoring_tables(cur)
    _write_scoring(cur, mol, ids)


def _create_scoring_tables(cur):
    cur.execute(
        "CREATE TABLE ud2_atom_aromatic (atom_id INTEGER)"
    )
    cur.execute(
        "CREATE TABLE ud2_torsion_penalties ("
        "atom_i INTEGER, atom_j INTEGER, atom_k INTEGER, atom_l INTEGER, "
        "kind INTEGER, tolerance REAL, weight_share REAL, class_name TEXT)"
    )


def insert_merged_ligand_data(
    cur, dms_path: str, mol_id: int, atom_offset: int,
    lig_name: str, lig_data: dict, rdkit_mol, global_torsion_id: int,
) -> int:
    """Insert one ligand's topology data into the merged enrichment tables.

    Returns the updated ``global_torsion_id``.
    """
    atom_info_list, torsions, roots = lig_data['atoms'], lig_data['torsions'], lig_data['root_atoms']
    atom_ids = _prepare_ligand(cur, rdkit_mol, atom_info_list, lig_data.get('template_core_atoms'),
                               atom_offset, mol_id)
    for local_id, atom_info in enumerate(atom_info_list):
        vina_type = atom_info[3]
        ff_type = atom_info[4]
        cur.execute(
            "INSERT INTO ud2_atom_props VALUES (?,?,?,?)",
            (atom_ids[local_id], mol_id, vina_type, ff_type),
        )

    for tor_info in torsions:
        atoms = tor_info[0]  # [i, j, k, l]
        dihedral_value = tor_info[1]
        mobile_atoms_list = tor_info[3]
        mobile_atoms_str = ','.join(
            str(atom_ids[a]) for a in mobile_atoms_list
        )
        cur.execute(
            "INSERT INTO ud2_torsions VALUES (?,?,?,?,?,?,?,?)",
            (
                global_torsion_id, mol_id,
                atom_ids[atoms[0]],
                atom_ids[atoms[1]],
                atom_ids[atoms[2]],
                atom_ids[atoms[3]],
                dihedral_value,
                mobile_atoms_str,
            ),
        )

        range_list = tor_info[2]  # list of [lo, hi] pairs
        for lo, hi in range_list:
            cur.execute(
                "INSERT INTO ud2_torsion_ranges VALUES (?,?,?,?)",
                (global_torsion_id, mol_id, lo, hi),
            )

        global_torsion_id += 1

    for atom_id in roots:
        cur.execute(
            "INSERT INTO ud2_root_atoms VALUES (?,?)",
            (atom_ids[atom_id], mol_id),
        )

    cur.execute(
        "INSERT INTO ud2_metadata VALUES (?,?,?)",
        (mol_id, 'molecule_name', lig_name),
    )

    if rdkit_mol is not None:
        _write_merged_sdf(cur, rdkit_mol, mol_id, atom_ids)
        _write_scoring(cur, rdkit_mol, atom_ids)

    return global_torsion_id


def write_scoring_annotations_merged(cur, rdkit_mol, atom_offset: int) -> None:
    """Write aromatic flags and torsion-strain quadruples for one merged ligand.

    Atom ids are the merged (global) ones, mapped from RDKit order by coordinate
    just as ``write_sdf_tables_merged`` does.
    """
    _write_scoring(cur, rdkit_mol, _ligand_atom_ids(cur, rdkit_mol, atom_offset))


def _write_scoring(cur, rdkit_mol, rdkit_to_dms):
    from unidock_processing.ligand_topology.scoring_annotations import (
        aromatic_atom_ids, torsion_penalty_rows,
    )

    cur.executemany(
        "INSERT INTO ud2_atom_aromatic VALUES (?)",
        [(rdkit_to_dms[i],) for i in aromatic_atom_ids(rdkit_mol)],
    )
    cur.executemany(
        "INSERT INTO ud2_torsion_penalties VALUES (?,?,?,?,?,?,?,?)",
        [
            (rdkit_to_dms[i], rdkit_to_dms[j], rdkit_to_dms[k], rdkit_to_dms[l],
             kind, tol, share, name)
            for i, j, k, l, kind, tol, share, name in torsion_penalty_rows(rdkit_mol)
        ],
    )


def enrich_merged_ligand_dms(
    dms_path: str,
    ligand_builder: 'UnidockLigandTopologyBuilder',
) -> None:
    """Write ud2_* topology tables for ALL ligands into a merged DMS.

    Each table includes a ``molecule_id`` column and atom IDs are offset
    to global (merged) indices using the ``ud2_molecules`` table.

    Parameters
    ----------
    dms_path : str
        Path to the merged DMS (already contains ``ud2_molecules``).
    ligand_builder : UnidockLigandTopologyBuilder
        Provides topology data via ``total_ligand_info_summary_dict``
        and ``ligand_mol_list``.
    """
    with _enrichment_cursor(dms_path) as cur:
        _enrich_merged_tables(cur, dms_path, ligand_builder)
    logger.info("Enriched merged ligand DMS with %d ligands",
                len(ligand_builder.total_ligand_info_summary_dict))


def _enrich_merged_tables(cur, dms_path, ligand_builder):
    boundaries = cur.execute(
        "SELECT molecule_id, mol_name, atom_offset, natom FROM ud2_molecules ORDER BY atom_offset"
    ).fetchall()
    summary = ligand_builder.total_ligand_info_summary_dict
    mols = ligand_builder.ligand_mol_list
    if (not summary or len(boundaries) != len(summary) or len(mols) != len(summary)
            or {row[1] for row in boundaries} != set(summary)
            or len({row[0] for row in boundaries}) != len(summary)):
        raise ValueError("Mismatched or duplicate ligand names or IDs in ud2_molecules")
    # Prefer the builder's stable names. Legacy callers supply molecules in MOL_n order.
    if any(mol is None for mol in mols):
        raise ValueError("Missing ligand molecule")
    if any(mol.HasProp("ud2_molecule_name") for mol in mols):
        if not all(mol.HasProp("ud2_molecule_name") for mol in mols):
            raise ValueError("Missing ligand name")
        by_name = {mol.GetProp("ud2_molecule_name"): mol for mol in mols}
        if set(by_name) != set(summary):
            raise ValueError("Mismatched or duplicate ligand molecule names")
    else:
        if any(not isinstance(name, str) or not name.startswith("MOL_") or not name[4:].isdigit()
               for name in summary):
            raise ValueError("Unnamed molecules require MOL_n topology keys")
        names = sorted(summary, key=lambda name: int(name[4:]))
        by_name = dict(zip(names, mols))

    start, count = cur.execute("SELECT MIN(id), COUNT(*) FROM particle").fetchone()
    expected = start
    for mol_id, name, offset, n in boundaries:
        if (type(mol_id) is not int or mol_id < 0 or type(offset) is not int or offset < 0
                or offset != expected or type(n) is not int or n <= 0
                or n != len(summary[name]['atoms']) or n != by_name[name].GetNumAtoms()):
            raise ValueError(f"Invalid boundary for molecule {mol_id} at offset {offset}")
        expected += n
    if expected - start != count:
        raise ValueError("Ligand boundaries do not cover every particle")

    create_merged_enrichment_tables(cur)
    global_torsion_id = 0
    for mol_id, name, offset, _ in boundaries:
        global_torsion_id = insert_merged_ligand_data(
            cur, dms_path, mol_id, offset, name, summary[name], by_name[name], global_torsion_id,
        )

    # The engine reads a merged DMS one ligand at a time, restricted to that ligand's atom range.
    # Without these the per-ligand queries scan the whole table, which is quadratic in the ligand
    # count: on a 7316-ligand file the loader took 324 s of a 1740 s run.
    for stmt in (
        "CREATE INDEX IF NOT EXISTS ix_bond_p0 ON bond(p0)",
        "CREATE INDEX IF NOT EXISTS ix_arom_atom ON ud2_atom_aromatic(atom_id)",
        "CREATE INDEX IF NOT EXISTS ix_pen_atom ON ud2_torsion_penalties(atom_j)",
        "CREATE INDEX IF NOT EXISTS ix_fcharge_atom ON ud2_formal_charges(atom_id)",
        "CREATE INDEX IF NOT EXISTS ix_root_atom ON ud2_root_atoms(atom_id)",
        "CREATE INDEX IF NOT EXISTS ix_meta_mol ON ud2_metadata(molecule_id, key)",
    ):
        try:
            cur.execute(stmt)
        except sqlite3.Error as e:      # a table may be absent in a minimal build
            logger.debug("index skipped: %s (%s)", stmt, e)


def write_sdf_tables_merged(
    cur, dms_path: str, rdkit_mol, molecule_id: int, atom_offset: int
) -> None:
    """Write SDF output tables for one ligand into a merged DMS.

    Like ``write_sdf_tables_from_mol`` but adds ``molecule_id`` and
    offsets atom indices by *atom_offset*.
    """
    atom_ids = _ligand_atom_ids(cur, rdkit_mol, atom_offset, molecule_id)
    _write_merged_sdf(cur, rdkit_mol, molecule_id, atom_ids)


def _write_merged_sdf(cur, rdkit_mol, molecule_id, rdkit_to_dms):
    # ud2_sdf_properties
    SKIP_PREFIXES = ('_', 'ud2_', 'source_sdf_file_name', 'source_mol_idx')
    for key in rdkit_mol.GetPropsAsDict():
        if any(key.startswith(p) for p in SKIP_PREFIXES):
            continue
        val = rdkit_mol.GetProp(key)
        cur.execute(
            "INSERT INTO ud2_sdf_properties VALUES (?,?,?)",
            (molecule_id, key, val),
        )

    for atom in rdkit_mol.GetAtoms():
        fc = atom.GetFormalCharge()
        if fc:
            cur.execute(
                "INSERT INTO ud2_formal_charges VALUES (?,?,?)",
                (rdkit_to_dms[atom.GetIdx()], molecule_id, fc),
            )

    for bond in rdkit_mol.GetBonds():
        stereo = _BONDDIR_TO_SDF.get(bond.GetBondDir())
        if stereo is not None:
            di = rdkit_to_dms[bond.GetBeginAtomIdx()]
            dj = rdkit_to_dms[bond.GetEndAtomIdx()]
            cur.execute(
                "INSERT INTO ud2_bond_stereo VALUES (?,?,?,?)",
                (molecule_id, di, dj, stereo),
            )

    # Store original SDF _Name
    if rdkit_mol.HasProp('_Name'):
        cur.execute(
            "INSERT INTO ud2_metadata VALUES (?,?,?)",
            (molecule_id, 'original_name', rdkit_mol.GetProp('_Name')),
        )


def write_scoring_annotations_safe(dms_path: str, mol) -> None:
    """Aromatic flags and torsion-strain quadruples for the engine's rescoring terms."""
    try:
        with _enrichment_cursor(dms_path) as cur:
            _replace_scoring(cur, mol, _ligand_atom_ids(cur, mol))
    except Exception as e:  # annotations are optional; the engine scores those terms as zero
        logger.warning("Could not write scoring annotations for %s: %s", dms_path, e)


def build_ligand_dms_minimal(
    sdf_path: str, working_dir: str, mol=None, write_annotations: bool = True
) -> Optional[str]:
    """Build a minimal DMS from an SDF file without antechamber/GAFF2.

    Creates a DMS with coordinates, bonds, and Gasteiger charges only.
    No FF TermTables (nonbonded, exclusion, pair_12_6_es, dihedral_trig).
    Used as fallback when antechamber fails (e.g. covalent ligands).

    ``mol`` is the already-parsed ligand; when given, ``sdf_path`` is not read and
    only names the output files. ``write_annotations=False`` leaves the scoring
    annotation tables to the caller (the merged-DMS path rebuilds them anyway).

    Returns the DMS path on success, None on failure.
    """
    import math
    from copy import deepcopy

    try:
        import msys
    except ImportError as e:
        logger.warning("Cannot build minimal DMS (missing msys): %s", e)
        return None

    if mol is None:
        mol = Chem.SDMolSupplier(sdf_path, removeHs=False)[0]
    if mol is None:
        logger.warning("Cannot read SDF: %s", sdf_path)
        return None

    num_atoms = mol.GetNumAtoms()
    basename = os.path.splitext(os.path.basename(sdf_path))[0]
    dms_dir = os.path.join(working_dir, f'_dms_build_{basename}')
    os.makedirs(dms_dir, exist_ok=True)

    # Compute Gasteiger charges
    from rdkit.Chem import AllChem
    AllChem.ComputeGasteigerCharges(mol)

    # Kekulize for bond orders
    kek_mol = deepcopy(mol)
    try:
        Chem.Kekulize(kek_mol, clearAromaticFlags=False)
    except Exception:
        kek_mol = mol

    # Build msys system
    sys_mol = msys.CreateSystem()
    ct = sys_mol.addCt()
    chain = ct.addChain()
    res = chain.addResidue()
    res.name = 'LIG'

    conf = mol.GetConformer()
    for i in range(num_atoms):
        atom = mol.GetAtomWithIdx(i)
        a = res.addAtom()
        a.atomic_number = atom.GetAtomicNum()
        a.name = atom.GetSymbol() + str(i)
        pos = conf.GetAtomPosition(i)
        a.x = pos.x
        a.y = pos.y
        a.z = pos.z
        try:
            q = atom.GetDoubleProp('_GasteigerCharge')
            if not math.isfinite(q):
                q = 0.0
        except (KeyError, RuntimeError):
            q = 0.0
        a.charge = q
        a.formal_charge = atom.GetFormalCharge()

    # Add bonds with orders from Kekulized mol
    for bond in kek_mol.GetBonds():
        b = sys_mol.atom(bond.GetBeginAtomIdx()).addBond(
            sys_mol.atom(bond.GetEndAtomIdx()))
        b.order = int(bond.GetBondTypeAsDouble())

    dms_path = os.path.join(dms_dir, f'{basename}.dms')
    msys.SaveDMS(sys_mol, dms_path)

    # Create empty FF tables so the C++ engine reader doesn't crash.
    # These tables have zero rows, so no FF scoring occurs.
    with closing(sqlite3.connect(dms_path)) as conn, conn:
        # This is a scratch file rebuilt on every run.
        conn.execute("PRAGMA synchronous=OFF")
        conn.execute("PRAGMA journal_mode=MEMORY")
        conn.execute("BEGIN")
        cur = conn.cursor()
        cur.execute(
            "CREATE TABLE IF NOT EXISTS nonbonded_param "
            "(id INTEGER PRIMARY KEY, sigma REAL, epsilon REAL, type TEXT)"
        )
        cur.execute(
            "CREATE TABLE IF NOT EXISTS pair_12_6_es_param "
            "(id INTEGER PRIMARY KEY, aij REAL, bij REAL, qij REAL)"
        )
        cur.execute(
            "CREATE TABLE IF NOT EXISTS pair_12_6_es_term "
            "(p0 INTEGER, p1 INTEGER, param INTEGER)"
        )
        cur.execute(
            "CREATE TABLE IF NOT EXISTS dihedral_trig_param "
            "(id INTEGER PRIMARY KEY, phi0 REAL, "
            "fc0 REAL, fc1 REAL, fc2 REAL, fc3 REAL, fc4 REAL, fc5 REAL, fc6 REAL)"
        )
        cur.execute(
            "CREATE TABLE IF NOT EXISTS dihedral_trig_term "
            "(p0 INTEGER, p1 INTEGER, p2 INTEGER, p3 INTEGER, param INTEGER)"
        )
        cur.execute(
            "CREATE TABLE IF NOT EXISTS exclusion (p0 INTEGER, p1 INTEGER)"
        )
        # Add nbtype column to particle if missing (engine JOINs on it)
        try:
            cur.execute("ALTER TABLE particle ADD COLUMN nbtype INTEGER DEFAULT 0")
        except Exception:
            pass  # column already exists


    if write_annotations:
        write_scoring_annotations_safe(dms_path, mol)

    logger.info(
        "Built minimal ligand DMS (no FF) from SDF: %s (%d atoms)",
        dms_path, num_atoms,
    )
    return dms_path


def build_ligand_dms_from_sdf(sdf_path: str, working_dir: str, *, cartesian: bool = False) -> Optional[str]:
    """Build a DMS file with GAFF2 FF parameters from an SDF file.

    Pipeline: SDF -> antechamber -> mol2 -> parmchk2 -> frcmod
              -> tleap -> prmtop/inpcrd -> msys + parmed -> SaveDMS.

    Coordinates, bond orders, charges, and all FF TermTables (nonbonded,
    exclusion, pair_12_6_es, dihedral_trig) are built on the msys system
    object and saved in a single msys.SaveDMS call.

    Returns the DMS path on success, None on failure.
    """
    import math

    try:
        import parmed
        import msys
    except ImportError as e:
        logger.warning("Cannot build DMS from SDF (missing dep): %s", e)
        return None

    basename = os.path.splitext(os.path.basename(sdf_path))[0]
    dms_dir = os.path.join(working_dir, f'_dms_build_{basename}')
    os.makedirs(dms_dir, exist_ok=True)

    # --- 1. Read SDF and compute formal charge ---
    mol = Chem.SDMolSupplier(sdf_path, removeHs=False)[0]
    if mol is None:
        logger.warning("Cannot read SDF: %s", sdf_path)
        return None
    num_atoms = mol.GetNumAtoms()
    formal_charge = Chem.GetFormalCharge(mol)

    temp_sdf = os.path.join(dms_dir, 'lig.sdf')
    utils.convert_v3000_mol_to_v2000_sdf(mol, temp_sdf)

    # --- 2. Run antechamber (-dr no handles sulfonamide/tetrazole) + parmchk2 + tleap ---
    mol2 = os.path.join(dms_dir, 'lig.mol2')
    frcmod = os.path.join(dms_dir, 'lig.frcmod')
    prmtop = os.path.join(dms_dir, 'lig.prmtop')
    inpcrd = os.path.join(dms_dir, 'lig.inpcrd')

    ante_cmd = (
        f'cd {dms_dir} && '
        f'antechamber -i {temp_sdf} -fi sdf -o {mol2} -fo mol2 '
        f'-at gaff2 -c gas -nc {formal_charge} -eq 2 -pf y -dr no '
        f'> ante.log 2>&1'
    )
    os.system(ante_cmd)
    if not os.path.isfile(mol2):
        logger.warning("antechamber failed for %s", sdf_path)
        return None

    parmchk_cmd = (
        f'cd {dms_dir} && '
        f'parmchk2 -i {mol2} -f mol2 -a Y -s 2 -o {frcmod}'
    )
    os.system(parmchk_cmd)
    if not os.path.isfile(frcmod):
        logger.warning("parmchk2 failed for %s", sdf_path)
        return None

    tleap_in = os.path.join(dms_dir, 'tleap.in')
    with open(tleap_in, 'w') as f:
        f.write(
            f'source leaprc.gaff2\n'
            f'MOL = loadmol2 {mol2}\n'
            f'loadamberparams {frcmod}\n'
            f'saveamberparm MOL {prmtop} {inpcrd}\n'
            f'quit\n'
        )
    os.system(f'cd {dms_dir} && tleap -f {tleap_in} > tleap.log 2>&1')
    if not os.path.isfile(prmtop) or not os.path.isfile(inpcrd):
        logger.warning("tleap failed for %s", sdf_path)
        return None

    # --- 3. Create msys system and load parmed for FF parameters ---
    try:
        sys_mol = msys.LoadPrmTop(prmtop, inpcrd)
    except Exception as e:
        logger.warning("msys.LoadPrmTop failed: %s", e)
        return None

    try:
        parm = parmed.load_file(prmtop, inpcrd)
    except Exception as e:
        logger.warning("parmed.load_file failed: %s", e)
        return None

    # --- 4. Build topology + FF on msys system (single SaveDMS at end) ---
    import numpy as np
    from copy import deepcopy
    from collections import defaultdict

    # 4a. Fix coordinates (msys.LoadPrmTop doesn't read inpcrd coords)
    positions = np.array([[a.xx, a.xy, a.xz] for a in parm.atoms])
    sys_mol.setPositions(positions)

    # 4b. Copy Kekulized bond orders from original SDF via coordinate matching
    kek_mol = deepcopy(mol)
    try:
        Chem.Kekulize(kek_mol, clearAromaticFlags=False)
    except Exception:
        kek_mol = mol

    # Amber can reorder atoms and round the SDF coordinates during conversion.
    sdf_xyz = kek_mol.GetConformer().GetPositions()
    elements = np.array([a.GetAtomicNum() for a in mol.GetAtoms()])
    order = []
    for atom, pos in zip(parm.atoms, positions):
        matches = np.flatnonzero((elements == atom.atomic_number) &
                                 (np.linalg.norm(sdf_xyz - pos, axis=1) < 0.02))
        if len(matches) != 1:
            break
        order.append(int(matches[0]))
    mapped = len(order) == len(parm.atoms) == num_atoms and len(set(order)) == num_atoms
    if mapped:
        for bond in sys_mol.bonds:
            rb = kek_mol.GetBondBetweenAtoms(order[bond.first.id], order[bond.second.id])
            if rb is not None:
                bond.order = int(rb.GetBondTypeAsDouble())
    else:
        logger.warning("Could not uniquely map all Amber atoms to the input SDF for %s", basename)

    # 4c. Set charges from parmed
    for i, a in enumerate(parm.atoms):
        sys_mol.atom(i).charge = a.charge

    # 4d. nonbonded TermTable (1-atom: sigma, epsilon, type)
    nb = sys_mol.addTable('nonbonded', 1)
    nb.category = 'nonbonded'
    nb.params.addProp('sigma', float)
    nb.params.addProp('epsilon', float)
    nb.params.addProp('type', str)
    type_to_param = {}
    for i, a in enumerate(parm.atoms):
        if a.type not in type_to_param:
            type_to_param[a.type] = nb.params.addParam(
                sigma=a.sigma, epsilon=a.epsilon, type=a.type)
        nb.addTerm([sys_mol.atom(i)], type_to_param[a.type])

    # 4e. exclusion TermTable (2-atom, 1-2 + 1-3 + 1-4 pairs)
    excl = sys_mol.addTableFromSchema('exclusion')
    all_excl = set()
    for a in parm.atoms:
        for p in a.bond_partners:
            all_excl.add((min(a.idx, p.idx), max(a.idx, p.idx)))
        for p in a.angle_partners:
            all_excl.add((min(a.idx, p.idx), max(a.idx, p.idx)))
        for p in a.dihedral_partners:
            all_excl.add((min(a.idx, p.idx), max(a.idx, p.idx)))
    for i, j in sorted(all_excl):
        excl.addTerm([sys_mol.atom(i), sys_mol.atom(j)])

    # 4f. pair_12_6_es TermTable (2-atom, 1-4 pairs)
    pair = sys_mol.addTableFromSchema('pair_12_6_es')
    pairs_14 = set()
    for a in parm.atoms:
        for p in a.dihedral_partners:
            pairs_14.add((min(a.idx, p.idx), max(a.idx, p.idx)))
    SCNB = 2.0  # AMBER/GAFF2 standard 1-4 LJ scaling
    SCEE = 1.2  # AMBER/GAFF2 standard 1-4 EEL scaling
    pp_map = {}
    for i, j in sorted(pairs_14):
        ai, aj = parm.atoms[i], parm.atoms[j]
        sig_ij = (ai.sigma + aj.sigma) / 2.0
        eps_ij = math.sqrt(ai.epsilon * aj.epsilon)
        sig6 = sig_ij ** 6
        sig12 = sig6 * sig6
        a_ij = 4.0 * eps_ij * sig12 / SCNB
        b_ij = 4.0 * eps_ij * sig6 / SCNB
        q_ij = ai.charge * aj.charge / SCEE
        key = (round(a_ij, 6), round(b_ij, 6), round(q_ij, 6))
        if key not in pp_map:
            pp_map[key] = pair.params.addParam(aij=a_ij, bij=b_ij, qij=q_ij)
        pair.addTerm([sys_mol.atom(i), sys_mol.atom(j)], pp_map[key])

    # 4g. dihedral_trig TermTable (4-atom, merged periodicities)
    dihe = sys_mol.addTableFromSchema('dihedral_trig')
    dihedral_groups = defaultdict(list)
    for d in parm.dihedrals:
        dihedral_groups[
            (d.atom1.idx, d.atom2.idx, d.atom3.idx, d.atom4.idx)
        ].append(d)
    dp_map = {}
    for quad, terms in dihedral_groups.items():
        fc = [0.0] * 7  # fc0..fc6
        for d in terms:
            n = int(d.type.per)
            phi_k = d.type.phi_k
            phase_rad = d.type.phase * math.pi / 180.0
            fc[0] += phi_k
            if 0 <= n <= 6:
                fc[n] += phi_k * math.cos(phase_rad)
        key = tuple(round(v, 6) for v in fc)
        if key not in dp_map:
            dp_map[key] = dihe.params.addParam(
                phi0=0.0, fc0=fc[0], fc1=fc[1], fc2=fc[2],
                fc3=fc[3], fc4=fc[4], fc5=fc[5], fc6=fc[6])
        dihe.addTerm([sys_mol.atom(q) for q in quad], dp_map[key])

    # --- 5. Save DMS with all topology and FF data ---
    if cartesian:
        if not mapped:
            raise ValueError(f"Cannot assign Cartesian FF topology to SDF atoms in {sdf_path}")
        from unidock_processing.ligand_topology.amber_params import add_harmonic_tables
        add_harmonic_tables(sys_mol, parm)
    dms_path = os.path.join(dms_dir, f'{basename}.dms')
    msys.SaveDMS(sys_mol, dms_path)
    if cartesian:
        write_scoring_annotations_safe(dms_path, mol)

    # --- 6. Verify the DMS has all required FF tables ---
    if not dms_has_ff_params(dms_path):
        logger.warning("Built DMS missing FF tables: %s", dms_path)
        return None

    logger.info("Built ligand DMS from SDF: %s (%d atoms)", dms_path, num_atoms)
    return dms_path


def ligand_atom_offsets(dms_path: str) -> Dict[str, int]:
    """Atom offset of every ligand in an enriched DMS, keyed by molecule name (0 for a single-ligand file)."""
    conn = sqlite3.connect(dms_path)
    try:
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='ud2_molecules'")
        if cur.fetchone() is not None:
            return {
                name: offset
                for name, offset in cur.execute(
                    "SELECT mol_name, atom_offset FROM ud2_molecules ORDER BY molecule_id"
                )
            }
        row = cur.execute("SELECT value FROM ud2_metadata WHERE key='molecule_name'").fetchone()
        return {row[0] if row else 'MOL_0': 0}
    finally:
        conn.close()
