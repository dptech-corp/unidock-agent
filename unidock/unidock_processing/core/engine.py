"""The ud2 engine run: the YAML configuration the runner writes and the subprocess / pybind11 call.

``render_yaml`` is the template that ``UnidockProtocolRunner._run_engine_subprocess`` carried; the core blocks are
rendered from an ``EngineConfig`` and the plugins' blocks follow them verbatim, except that a plugin block named
after a core block (``CORE_BLOCKS``) is merged into it (``{"Advanced": {"seed": 7}}`` puts the key where the ud2
binary reads it, and the pybind11 call passes the merged keys as keyword arguments). The engine's own top-level
``bias`` block (``{"bias": {"type": "align", "k": 0.05}}``, the bias plugin's) is rendered as such for the binary and
mapped onto the pipeline's ``bias`` / ``bias_k`` arguments by ``run_engine_pybind11``. A ud2 binary ignores a
top-level block it does not know, so the subprocess route checks the binary's version against the one that
introduced each such block (``ENGINE_BLOCK_MIN_VERSION``, ``require_engine_blocks``) instead of running the plain
docking; the same holds for the aromatic-ring bias (the bias block's ``ring:`` sub-block and the ring-bias tables of
the ligand DMS, ``RING_BIAS_MIN_VERSION``), which an older binary ignores the same way. The pybind11 route refuses
the ring tables against a pipeline module older than that version (its ``__version__``, absent before 0.4.6).
"""
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass, field, fields
from numbers import Integral, Real
from typing import Any, Dict, List, Optional, Tuple
import importlib
import json
import logging
import math
import os
import re
import sqlite3
import subprocess
from shutil import which

import yaml

# The blocks of the core YAML, in the order render_yaml writes them; a plugin block of one of these names is merged
# into the core block (its keys after the core keys), any other name is a new top-level block after them.
CORE_BLOCKS = ('Advanced', 'Hardware', 'Settings', 'Outputs', 'Inputs')


@dataclass
class EngineConfig:
    """The values one engine run is rendered from (the keys of the core YAML blocks)."""
    seed: int
    exhaustiveness: int
    randomize: bool
    mc_steps: int
    opt_steps: int
    refine_steps: int
    rmsd_limit: float
    num_pose: int
    rescore_pool: int
    energy_range: float
    use_tor_lib: bool
    ff_minimize_steps: int
    ligand_dms: Optional[str]
    protein_dms: Optional[str]
    cluster_atom_indices_list: Optional[List[Optional[List[int]]]]
    ncpu: int
    task: str
    search_mode: str
    constraint_docking: bool
    decomp: bool
    center: Tuple[float, float, float]
    box_size: Tuple[float, float, float]
    output_dir: str
    inputs: Dict[str, str] = field(default_factory=dict)
    working_dir: str = '.'
    gpu_device_id: int = 0
    refine_top_k: int = 32
    population_search: str = 'off'
    population_evaluations: int = 61

    def update(self, policy: Dict[str, Any]) -> None:
        """Apply a plugin search policy; every key must be a field of this configuration."""
        known = {f.name for f in fields(self)}
        unknown = sorted(set(policy) - known)
        if unknown:
            raise KeyError(f"search policy keys that are not engine settings: {unknown}")
        for key, value in policy.items():
            setattr(self, key, value)


def _yaml_scalar(value: Any) -> str:
    if isinstance(value, (str, os.PathLike)):
        text = os.fspath(value)
        # Quote line breaks so a scalar cannot introduce another block or key.
        style = '"' if len(text.splitlines()) > 1 or text.endswith(('\r', '\n')) else None
        scalar = yaml.safe_dump(text, allow_unicode=True, default_style=style, width=2**31 - 1)
        return scalar.removesuffix('\n...\n').removesuffix('\n')
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (list, tuple)):
        return json.dumps(list(value))
    if isinstance(value, dict):
        return json.dumps(value)            # a sub-block (bias: ring: {k, s, d0}) as a YAML flow mapping
    return str(value)


def _block_lines(block: Dict[str, Any]) -> str:
    return "".join(f"  {_yaml_scalar(key)}: {_yaml_scalar(value)}\n" for key, value in block.items())


def _index(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value <= 2**31 - 1:
        raise ValueError(f"{field_name} requires a non-negative 32-bit integer, got {value!r}")
    return int(value)


def _bias_weight(value: Any, name: str) -> float:
    if isinstance(value, Real) and not isinstance(value, bool):
        try:
            weight = float(value)
        except OverflowError:
            pass
        else:
            if math.isfinite(weight) and weight >= 0:
                return weight
    raise ValueError(f"bias.{name} requires a finite nonnegative number")


def _merge_field(block, name, key, value):
    if key in block and (type(block[key]) is not type(value) or block[key] != value):
        raise ValueError(f"Conflicting values for {name}.{key}")
    block[key] = value


def merge_engine_blocks(target: Dict[str, Dict[str, Any]], incoming: Dict[str, Dict[str, Any]]) -> None:
    """Merge plugin and engine fields by block. Never modify plugin-owned mappings."""
    for name, fields in incoming.items():
        if name == 'bias' and not isinstance(fields, Mapping):
            raise ValueError("bias requires a mapping")
        block = target.setdefault(name, {})
        for key, value in fields.items():
            if (name, key) == ('Advanced', 'cluster_atom_indices'):
                if value is None:
                    continue
                value = [[] if row is None else [_index(i, key) for i in row] for row in value]
            elif (name, key) == ('Hardware', 'gpu_device_id'):
                value = _index(value, key)
            elif (name, key) == ('bias', BIAS_REFINEMENT_K_KEY):
                value = _bias_weight(value, key)
            _merge_field(block, name, key, value)


def split_extra_blocks(
    extra_blocks: Optional[Dict[str, Dict[str, Any]]],
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """The plugin blocks merged into a core block (name -> keys, one entry per CORE_BLOCKS name) and the ones that
    become top-level blocks, in their order."""
    merged: Dict[str, Dict[str, Any]] = {name: {} for name in CORE_BLOCKS}
    appended: Dict[str, Dict[str, Any]] = {}
    for name, block in (extra_blocks or {}).items():
        if name in merged:
            merged[name].update(block)
        else:
            appended[name] = block
    return merged, appended


def _resolve_blocks(cfg, extra_blocks):
    """Build the shared engine settings and keep new plugin arguments for pybind11."""
    blocks = {
        'Advanced': {
            'seed': cfg.seed, 'exhaustiveness': cfg.exhaustiveness, 'randomize': cfg.randomize,
            'mc_steps': cfg.mc_steps, 'opt_steps': cfg.opt_steps, 'refine_steps': cfg.refine_steps,
            'refine_top_k': cfg.refine_top_k, 'rmsd_limit': cfg.rmsd_limit, 'num_pose': cfg.num_pose,
            'rescore_pool': cfg.rescore_pool, 'energy_range': cfg.energy_range, 'tor_lib': cfg.use_tor_lib,
        },
        'Hardware': {'ncpu': cfg.ncpu, 'gpu_device_id': _index(cfg.gpu_device_id, 'gpu_device_id')},
        'Settings': {
            'task': cfg.task, 'search_mode': cfg.search_mode, 'constraint_docking': cfg.constraint_docking,
            'decomp': cfg.decomp, 'center_x': cfg.center[0], 'center_y': cfg.center[1], 'center_z': cfg.center[2],
            'size_x': cfg.box_size[0], 'size_y': cfg.box_size[1], 'size_z': cfg.box_size[2],
        },
        'Outputs': {'dir': cfg.output_dir},
        'Inputs': dict(cfg.inputs),
    }
    if cfg.population_search != 'off':
        blocks['Settings']['population_search'] = cfg.population_search
        blocks['Advanced']['population_evaluations'] = cfg.population_evaluations
    core_keys = {name: set(block) for name, block in blocks.items()}
    merge_engine_blocks(blocks, extra_blocks or {})
    bias = blocks.get('bias', {})
    terms = _combined_terms(blocks)
    if terms is not None:
        bias['terms'] = terms
    elif _uses_cation_pi(blocks) or _uses_pi_pi(blocks) or not _MULTI_SITE_KEYS.isdisjoint(bias):
        # Convert read-only mapping rows into plain JSON/YAML flow mappings.
        # Only the pose selector consumes min_contacts. The caller's job stays intact.
        bias['sites'] = _receptor_sites(bias)
        bias.pop('min_contacts', None)
    # FF can use Inputs.*_dms_full directly. Keep the step count a core field
    # whenever supplied, including an explicit zero from a plugin.
    has_ff_paths = bool(cfg.ligand_dms and cfg.protein_dms)
    if has_ff_paths or cfg.ff_minimize_steps or 'ff_minimize_steps' in blocks['Advanced']:
        ff = {'ff_minimize_steps': cfg.ff_minimize_steps}
        if has_ff_paths:
            ff.update(ligand_dms=cfg.ligand_dms, protein_dms=cfg.protein_dms)
        merge_engine_blocks(blocks, {'Advanced': ff})
        core_keys['Advanced'].update(ff)
    merge_engine_blocks(blocks, {'Advanced': {'cluster_atom_indices': cfg.cluster_atom_indices_list}})
    extras = {name: {k: v for k, v in blocks[name].items() if k not in keys}
              for name, keys in core_keys.items()}
    return blocks, extras


def render_yaml(cfg: EngineConfig, extra_blocks: Optional[Dict[str, Dict[str, Any]]] = None) -> str:
    """Render merged engine settings with exactly one entry per field."""
    blocks, _ = _resolve_blocks(cfg, extra_blocks)
    sections = []
    for name, block in blocks.items():
        lines = _block_lines(block)
        if name == 'Advanced' and not (cfg.ligand_dms and cfg.protein_dms):
            lines += '\n'
        if name == 'Inputs' and not block:
            lines += '\n'
        sections.append(f"{_yaml_scalar(name)}:\n{lines}")
    return '\n'.join(sections)


def find_ud2_binary() -> Optional[str]:
    """Prefer PATH, then search each installed or source namespace-package root."""
    ud2_path = which('ud2')
    if ud2_path:
        return ud2_path

    try:
        import unidock_engine
    except ModuleNotFoundError as error:
        if error.name != 'unidock_engine':
            raise
        return None

    for root in unidock_engine.__path__:
        for build_dir in ('build_cpu', 'build', 'api/python'):
            candidate = os.path.join(root, build_dir, 'bin', 'ud2')
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                return candidate
    return None


def run_engine(cfg: EngineConfig, extra_blocks: Optional[Dict[str, Dict[str, Any]]] = None) -> None:
    """Run the ud2 docking engine. Tries the ud2 binary (subprocess) first
    to avoid shared library conflicts (msys vs pybind11), then falls back
    to the pybind11 in-process call.
    """
    ud2_bin = find_ud2_binary()
    if ud2_bin:
        run_engine_subprocess(cfg, ud2_bin, extra_blocks)
    else:
        run_engine_pybind11(cfg, extra_blocks)


# The ud2 version (VERSION_NUMBER in unidock_engine/CMakeLists.txt, printed by `ud2 --version`) that introduced each
# top-level block a plugin may render. An older binary ignores a top-level block it does not know, warns only about
# the keys it does not find and docks without the plugin's term, exit 0: require_engine_blocks refuses that.
ENGINE_BLOCK_MIN_VERSION: Dict[str, Tuple[int, ...]] = {'bias': (0, 4, 5)}

# Public launcher capability for plugins. Every explicit key, even False,
# requires the binary's bias_stages feature in addition to a supported version.
BIAS_STAGE_KEYS = frozenset({'search', 'rescore', 'refinement', 'ranking'})
# A stage-aware engine can still ignore the optional refinement weight.
BIAS_REFINEMENT_K_KEY = 'refinement_bias_k'
# The receptor donor mode is independent of the stage-control features.
RECEPTOR_HBOND_KEY = 'receptor_hbond'
RECEPTOR_HBOND_AUTO_KEY = 'receptor_hbond_auto'
RECEPTOR_HBOND_MULTI_KEY = 'receptor_hbond_multi'
RECEPTOR_CATION_PI_KEY = 'receptor_cation_pi'
RECEPTOR_PI_PI_KEY = 'receptor_pi_pi'
_PI_TYPES = (RECEPTOR_CATION_PI_KEY, RECEPTOR_PI_PI_KEY)
RECEPTOR_COMBINED_KEY = 'receptor_combined'
MAX_RECEPTOR_HBOND_SITES = 8
MAX_RECEPTOR_CATION_PI_SITES = 8
MAX_RECEPTOR_PI_PI_SITES = 8
_MULTI_SITE_KEYS = frozenset({'sites', 'aggregation', 'min_contacts'})
_RECEPTOR_TERM_KEYS = frozenset({'type', 'sites', 'aggregation', 'k', BIAS_REFINEMENT_K_KEY})
_PI_KEYS = BIAS_STAGE_KEYS | _RECEPTOR_TERM_KEYS
_MAX_FLOAT32 = float.fromhex('0x1.fffffep+127')

# The ud2 version that reads the aromatic-ring bias: the bias block's `ring:` sub-block and the ligand DMS tables
# ud2_ring_bias / ud2_ring_bias_atoms (plan step 6). An older binary ignores both, warns about neither and docks
# without the ring term, exit 0: require_engine_blocks refuses that too.
RING_BIAS_MIN_VERSION: Tuple[int, ...] = (0, 4, 6)
RING_BIAS_TABLES = ('ud2_ring_bias', 'ud2_ring_bias_atoms')


def _version_text(version: Tuple[int, ...]) -> str:
    return '.'.join(str(part) for part in version)


def ud2_version(ud2_bin: str, *, require_population: bool = False,
                require_bias_stages: bool = False, require_refinement_bias_k: bool = False,
                require_receptor_hbond: bool = False, require_receptor_hbond_auto: bool = False,
                require_receptor_hbond_multi: bool = False,
                require_receptor_cation_pi: bool = False, require_receptor_pi_pi: bool = False,
                require_receptor_combined: bool = False) -> Tuple[int, ...]:
    """The version `ud2 --version` prints ("UD2 C++ Engine Version: 0.4.5"), as a tuple of ints; RuntimeError when
    the binary cannot be run or prints no version."""
    try:
        result = subprocess.run([ud2_bin, '--version'], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError(f"cannot run `{ud2_bin} --version`: {error}") from error
    output = (result.stdout or '') + (result.stderr or '')
    match = re.search(r'(\d+)\.(\d+)\.(\d+)', output)
    if result.returncode != 0 or match is None:
        raise RuntimeError(
            f"cannot read the version of the ud2 binary {ud2_bin}: `--version` exited {result.returncode} "
            f"with output {output.strip()!r}"
        )
    # The experimental CUDA build and stock 0.4.8 report the same version.
    # Stock binaries silently ignore population_search and run ordinary MC.
    features = {key for line in output.splitlines() if line.startswith('Features:') for key in line.split()[1:]}
    if require_population and 'population_search' not in features:
        raise RuntimeError(f"{ud2_bin} does not advertise population_search. "
                           "Put a CUDA ud2 build with population search first on PATH.")
    if require_receptor_combined and RECEPTOR_COMBINED_KEY not in features:
        raise RuntimeError(f"{ud2_bin} does not advertise {RECEPTOR_COMBINED_KEY}. "
                           "Use a ud2 build supporting additive receptor bias terms.")
    if require_receptor_hbond and RECEPTOR_HBOND_KEY not in features:
        raise RuntimeError(f"{ud2_bin} does not advertise {RECEPTOR_HBOND_KEY}. "
                           "Use a ud2 build with receptor H-bond bias support.")
    if require_receptor_hbond_auto and RECEPTOR_HBOND_AUTO_KEY not in features:
        raise RuntimeError(f"{ud2_bin} does not advertise {RECEPTOR_HBOND_AUTO_KEY}. "
                           "Use a ud2 build supporting automatic donor hydrogens and receptor acceptors.")
    if require_receptor_hbond_multi and RECEPTOR_HBOND_MULTI_KEY not in features:
        raise RuntimeError(f"{ud2_bin} does not advertise {RECEPTOR_HBOND_MULTI_KEY}. "
                           "Use a ud2 build supporting multiple receptor H-bond sites.")
    if require_receptor_cation_pi and RECEPTOR_CATION_PI_KEY not in features:
        raise RuntimeError(f"{ud2_bin} does not advertise {RECEPTOR_CATION_PI_KEY}. "
                           "Use a ud2 build supporting receptor cation-pi bias.")
    if require_receptor_pi_pi and RECEPTOR_PI_PI_KEY not in features:
        raise RuntimeError(f"{ud2_bin} does not advertise {RECEPTOR_PI_PI_KEY}. "
                           "Use a ud2 build supporting receptor pi-pi bias.")
    if require_bias_stages and 'bias_stages' not in features:
        raise RuntimeError(f"{ud2_bin} does not advertise bias_stages. "
                           "Use an engine with configurable bias stages to avoid silently applying legacy bias.")
    if require_refinement_bias_k and BIAS_REFINEMENT_K_KEY not in features:
        raise RuntimeError(f"{ud2_bin} does not advertise {BIAS_REFINEMENT_K_KEY}. "
                           "Use an engine with a separate refinement bias weight.")
    return tuple(int(part) for part in match.groups())


def _dms_has_any_table(dms_path: Optional[str], tables: Tuple[str, ...]) -> bool:
    if not dms_path or not os.path.isfile(dms_path):
        return False
    try:
        with closing(sqlite3.connect(dms_path)) as conn:
            params = ','.join('?' for _ in tables)
            found = conn.execute(
                f"SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name IN ({params})", tables
            ).fetchone()[0]
    except sqlite3.DatabaseError:
        return False                        # not a DMS: the engine reports the file itself
    return found > 0


def dms_has_ring_bias(dms_path: Optional[str]) -> bool:
    return _dms_has_any_table(dms_path, RING_BIAS_TABLES)


def _require_ff_version(cfg: EngineConfig, extra_blocks, version: Tuple[int, ...]) -> None:
    if version < (0, 4, 7):
        raise RuntimeError("Final-pose FF minimization with pre/post Vina affinities requires ud2 >= 0.4.7")
    # Older engines silently ignore the mapped core when switching to Cartesian DOFs.
    mode = (extra_blocks or {}).get('Advanced', {}).get('ff_minimize_mode')
    if (version < (0, 4, 8) and cfg.constraint_docking and mode in (1, 'cartesian')
            and _dms_has_any_table(cfg.inputs.get('ligand_dms_full'), ('ud2_template_core',))):
        raise RuntimeError("Keeping the mapped template core fixed during Cartesian FF requires ud2 >= 0.4.8")


def _receptor_sites(bias: Mapping) -> List[Dict[str, str]]:
    """Validate the low-level site list before rendering or checking a binary."""
    kind = bias.get('type')
    if kind not in (RECEPTOR_HBOND_KEY, *_PI_TYPES) or any(
            field in bias for field in ('donor', 'acceptor', 'cation', 'aromatic', 'geometry')):
        raise ValueError("bias.sites requires a receptor bias type without single-site keys")
    if kind in _PI_TYPES:
        for key, value in bias.items():
            if key not in _PI_KEYS:
                raise ValueError(f"Unsupported bias.{key} for {kind}")
            if key in BIAS_STAGE_KEYS and not isinstance(value, bool):
                raise ValueError(f"bias.{key} requires a boolean")
    sites = bias.get('sites')
    maximum = {RECEPTOR_HBOND_KEY: MAX_RECEPTOR_HBOND_SITES,
               RECEPTOR_CATION_PI_KEY: MAX_RECEPTOR_CATION_PI_SITES,
               RECEPTOR_PI_PI_KEY: MAX_RECEPTOR_PI_PI_SITES}[kind]
    if not isinstance(sites, (list, tuple)) or not 1 <= len(sites) <= maximum:
        raise ValueError(f"bias.sites requires 1 to {maximum} receptor sites")
    if bias.get('aggregation', 'sum') not in ('sum', 'max'):
        raise ValueError("bias.aggregation must be sum or max")
    if 'ring' in bias or 'template_sdf' in bias:
        raise ValueError("bias.sites cannot be combined with a ring or template")
    rewards = 1 if bias.get('aggregation') == 'max' else len(sites)
    # A single term is capped at 120*k. Summation must still fit in float32.
    limit = _MAX_FLOAT32 / (120 * rewards)
    for key in ('k', BIAS_REFINEMENT_K_KEY):
        if key in bias and _bias_weight(bias[key], key) > limit:
            raise ValueError(f"bias.{key} exceeds the {kind} reward range")
    if kind in _PI_TYPES:
        pi_pi = kind == RECEPTOR_PI_PI_KEY
        field = 'aromatic' if pi_pi else 'cation'
        allowed = {field, 'geometry'} if pi_pi else {field}
        names = 'PHE|TYR|TRP|HIS' if pi_pi else 'ARG|LYS'
        residues = set()
        for i, site in enumerate(sites):
            if not isinstance(site, Mapping) or field not in site or not allowed.issuperset(site):
                raise ValueError(f"bias.sites[{i}] requires one {field} selector")
            if pi_pi and site.get('geometry', 'auto') not in ('auto', 'parallel', 't_shaped'):
                raise ValueError(f"bias.sites[{i}].geometry must be auto, parallel or t_shaped")
            spec = site[field]
            match = isinstance(spec, str) and re.fullmatch(rf'([^:\s\x00]+):(-?[0-9]+):({names})', spec)
            if not match or not -(2**31) <= int(match[2]) < 2**31:
                raise ValueError(f"bias.sites[{i}].{field} requires CHAIN:RESID:RESNAME ({names})")
            residue = (match[1], int(match[2]), match[3])
            if residue in residues:
                raise ValueError("bias.sites requires distinct receptor residues")
            residues.add(residue)
        return [dict(site) for site in sites]
    minimum = bias.get('min_contacts', len(sites))
    if isinstance(minimum, bool) or not isinstance(minimum, Integral) or not 1 <= minimum <= len(sites):
        raise ValueError("bias.min_contacts must be an integer between 1 and the number of sites")
    atoms = set()
    for i, site in enumerate(sites):
        if not isinstance(site, Mapping) or len(site) != 1 or not ('donor' in site or 'acceptor' in site):
            raise ValueError(f"bias.sites[{i}] requires exactly one donor or acceptor")
        role, spec = next(iter(site.items()))
        parts = spec.split(':') if isinstance(spec, str) else []
        if len(parts) != 4 and not (role == 'donor' and len(parts) == 5):
            raise ValueError(f"Invalid receptor atom selector in bias.sites[{i}]")
        chain, residue, name, heavy, *hydrogen = parts
        if (any(not part or re.search(r'[\s\x00]', part) for part in parts)
                or not re.fullmatch(r'-?[0-9]+', residue) or not -(2**31) <= int(residue) < 2**31
                or heavy in hydrogen):
            raise ValueError(f"Invalid receptor atom selector in bias.sites[{i}]")
        atom = (chain, int(residue), name, heavy)
        if atom in atoms:
            raise ValueError("bias.sites requires distinct receptor heavy atoms")
        atoms.add(atom)
    return [dict(site) for site in sites]


def _combined_terms(blocks: Mapping) -> Optional[List[Dict[str, Any]]]:
    """Validate additive guidance without mutating the caller's mappings or filling in omitted weights."""
    bias = blocks.get('bias', {})
    advanced = blocks.get('Advanced', {})
    if not isinstance(bias, Mapping):
        raise ValueError("bias requires a mapping")
    if bias.get('type') == RECEPTOR_COMBINED_KEY or advanced.get('bias') == RECEPTOR_COMBINED_KEY:
        raise ValueError("Use bias.terms for combined guidance")
    if 'terms' not in bias:
        if _uses_pi_pi(blocks) and ('bias' in advanced or 'bias_k' in advanced):
            raise ValueError("Use bias.type and bias.k for receptor_pi_pi, not Advanced.bias or Advanced.bias_k")
        return None
    if 'bias' in advanced or 'bias_k' in advanced:
        raise ValueError("bias.terms cannot be combined with Advanced.bias or Advanced.bias_k")
    for key, value in bias.items():
        if key == 'terms':
            continue
        if key not in BIAS_STAGE_KEYS:
            raise ValueError(f"bias.terms cannot be combined with bias.{key}")
        if not isinstance(value, bool):
            raise ValueError(f"bias.{key} requires a boolean")
    terms = bias['terms']
    expected = {RECEPTOR_HBOND_KEY, *_PI_TYPES}
    if not isinstance(terms, (list, tuple)) or len(terms) != 2:
        raise ValueError("bias.terms requires receptor_hbond plus receptor_cation_pi or receptor_pi_pi")
    result = []
    base_bound = refinement_bound = 0.0
    for i, term in enumerate(terms):
        if not isinstance(term, Mapping) or not _RECEPTOR_TERM_KEYS.issuperset(term):
            raise ValueError(f"Invalid bias.terms[{i}] mapping. Stage controls belong on bias.")
        kind = term.get('type')
        if not isinstance(kind, str) or kind not in expected:
            raise ValueError(f"Unknown or repeated bias.terms[{i}].type")
        expected.remove(kind)
        if 'k' not in term:
            raise ValueError(f"bias.terms[{i}] requires k")
        item = dict(term)
        item['sites'] = _receptor_sites(term)
        for field in ('k', BIAS_REFINEMENT_K_KEY):
            if field in item:
                item[field] = _bias_weight(item[field], f"terms[{i}].{field}")
        # Bound the sum in both stages, including inherited refinement weights.
        scale = 120 * (1 if item.get('aggregation') == 'max' else len(item['sites']))
        base_bound += scale * item['k']
        refinement_bound += scale * item.get(BIAS_REFINEMENT_K_KEY, item['k'])
        result.append(item)
    if RECEPTOR_HBOND_KEY in expected:
        raise ValueError("bias.terms requires one receptor_hbond term")
    if max(base_bound, refinement_bound) > _MAX_FLOAT32:
        raise ValueError("bias.terms exceeds the combined reward range")
    return result


def _uses_cation_pi(extra_blocks) -> bool:
    blocks = extra_blocks or {}
    bias = blocks.get('bias', {})
    return (isinstance(bias, Mapping) and (bias.get('type') == RECEPTOR_CATION_PI_KEY or 'cation' in bias)
            or blocks.get('Advanced', {}).get('bias') == RECEPTOR_CATION_PI_KEY)


def _uses_pi_pi(extra_blocks) -> bool:
    blocks = extra_blocks or {}
    bias = blocks.get('bias', {})
    return (isinstance(bias, Mapping) and (bias.get('type') == RECEPTOR_PI_PI_KEY or 'aromatic' in bias)
            or blocks.get('Advanced', {}).get('bias') == RECEPTOR_PI_PI_KEY)


def _uses_receptor_hbond(extra_blocks) -> bool:
    blocks = extra_blocks or {}
    bias = blocks.get('bias', {})
    if isinstance(bias, Mapping) and bias.get('type') in _PI_TYPES:
        return False
    # A site selector on its own must never silently fall back to ordinary atom alignment.
    return (isinstance(bias, Mapping) and ('donor' in bias or 'acceptor' in bias or not _MULTI_SITE_KEYS.isdisjoint(bias)
                                          or bias.get('type') == RECEPTOR_HBOND_KEY)
            or blocks.get('Advanced', {}).get('bias') == RECEPTOR_HBOND_KEY)


def require_engine_blocks(
    ud2_bin: str,
    extra_blocks: Optional[Dict[str, Dict[str, Any]]],
    ligand_dms: Optional[str] = None,
) -> None:
    """Check receptor bias, bias_stages and refinement_bias_k independently when explicitly supplied. Refuse to run
    *extra_blocks* through *ud2_bin* when the binary predates one of their top-level blocks
    (ENGINE_BLOCK_MIN_VERSION), the bias block's ``ring:`` sub-block or, when *ligand_dms* carries them, the
    ring-bias tables (RING_BIAS_MIN_VERSION): it would ignore them and run the plain docking with exit 0. The binary
    is probed (`--version`) only when one of these is present; a plain run, a merge into a core block or a block with
    no entry makes no extra call."""
    _, appended = split_extra_blocks(extra_blocks)
    needed = {name: ENGINE_BLOCK_MIN_VERSION[name] for name in appended if name in ENGINE_BLOCK_MIN_VERSION}
    ring_items = []
    bias = appended.get('bias')
    if isinstance(bias, Mapping) and 'ring' in bias:
        ring_items.append("the `ring:` sub-block of `bias:`")
    if dms_has_ring_bias(ligand_dms):
        ring_items.append(f"the ring-bias tables {' / '.join(RING_BIAS_TABLES)} of {ligand_dms}")
    terms = _combined_terms(extra_blocks or {})
    cation_pi = _uses_cation_pi(extra_blocks)
    pi_pi = _uses_pi_pi(extra_blocks)
    receptor_hbond = _uses_receptor_hbond(extra_blocks)
    if not needed and not ring_items and not receptor_hbond and not cation_pi and not pi_pi:
        return
    staged = isinstance(bias, Mapping) and not BIAS_STAGE_KEYS.isdisjoint(bias)
    has_weight = isinstance(bias, Mapping) and BIAS_REFINEMENT_K_KEY in bias
    if terms is not None:
        has_weight = any(BIAS_REFINEMENT_K_KEY in term for term in terms)
    elif has_weight:
        # Standalone plugin callers can check compatibility before rendering YAML.
        _bias_weight(bias[BIAS_REFINEMENT_K_KEY], BIAS_REFINEMENT_K_KEY)
    auto_site = isinstance(bias, Mapping) and (
        'acceptor' in bias or ('donor' in bias and str(bias['donor']).count(':') != 4))
    multi_site = isinstance(bias, Mapping) and not _MULTI_SITE_KEYS.isdisjoint(bias)
    if multi_site or cation_pi or pi_pi:
        _receptor_sites(bias or {})
    # Earlier combined builds only support H-bond plus cation-pi guidance.
    pi_pi = pi_pi or any(t['type'] == RECEPTOR_PI_PI_KEY for t in terms or ())
    version = ud2_version(ud2_bin, require_bias_stages=staged, require_refinement_bias_k=has_weight,
                          require_receptor_hbond=receptor_hbond, require_receptor_hbond_auto=auto_site,
                          require_receptor_hbond_multi=multi_site and receptor_hbond,
                          require_receptor_cation_pi=cation_pi, require_receptor_pi_pi=pi_pi,
                          require_receptor_combined=terms is not None)
    if receptor_hbond and not multi_site and (not isinstance(bias, Mapping) or ('donor' in bias) == ('acceptor' in bias)):
        raise ValueError("receptor_hbond requires exactly one of bias.donor, bias.acceptor or bias.sites")
    too_old = sorted(name for name, minimum in needed.items() if version < minimum)
    ring_too_old = ring_items if version < RING_BIAS_MIN_VERSION else []
    if not too_old and not ring_too_old:
        return
    parts = []
    if too_old:
        parts.append("the block(s) " + ', '.join(f"`{name}:` (ud2 >= {_version_text(needed[name])})" for name in too_old))
    parts.extend(f"{item} (ud2 >= {_version_text(RING_BIAS_MIN_VERSION)})" for item in ring_too_old)
    raise RuntimeError(
        f"the ud2 binary {ud2_bin} is version {_version_text(version)} and does not read {'; '.join(parts)}: "
        "it would ignore them and run the plain docking. Rebuild the engine or put a newer ud2 first on PATH."
    )


def run_engine_subprocess(
    cfg: EngineConfig, ud2_bin: str, extra_blocks: Optional[Dict[str, Dict[str, Any]]] = None
) -> None:
    """Run engine via ud2 binary as subprocess (avoids msys library conflict). A top-level plugin block the binary
    predates, or ring-bias input it predates (the bias block's ring sub-block, the ring tables of the ligand DMS), is
    refused before anything is written (require_engine_blocks)."""
    text = render_yaml(cfg, extra_blocks)
    if cfg.population_search != 'off' or cfg.ff_minimize_steps > 0:
        version = ud2_version(ud2_bin, require_population=cfg.population_search != 'off')
        if cfg.ff_minimize_steps > 0:
            _require_ff_version(cfg, extra_blocks, version)
    require_engine_blocks(ud2_bin, extra_blocks, cfg.inputs.get('ligand_dms_full'))
    config_yaml_path = os.path.join(cfg.working_dir, '_ud2_engine_config.yaml')
    with open(config_yaml_path, 'w', encoding='utf-8') as f:
        f.write(text)

    result = subprocess.run(
        [ud2_bin, config_yaml_path],
        capture_output=False,
        timeout=3600,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ud2 engine failed with return code {result.returncode}")


# The engine's top-level bias block (bias: {type, k}) and the pipeline arguments its keys map onto
BIAS_BLOCK_ARGS = {'type': 'bias', 'k': 'bias_k'}


def pipeline_version(module: Any) -> Optional[Tuple[int, ...]]:
    """The version a pybind11 pipeline module reports (``__version__``, the engine's VERSION_NUMBER), as a tuple of
    ints; None for a module without one (every module built before ud2 0.4.6) or with no version in it."""
    match = re.search(r'(\d+)\.(\d+)\.(\d+)', str(getattr(module, '__version__', '')))
    if match is None:
        return None
    return tuple(int(part) for part in match.groups())


def run_engine_pybind11(cfg: EngineConfig, extra_blocks: Optional[Dict[str, Dict[str, Any]]] = None) -> None:
    """Run engine via pybind11 in-process call. The keys a plugin merges into a core block (CORE_BLOCKS) are passed
    as keyword arguments of the same name; the pipeline rejects one it has no argument for (TypeError). The
    engine's ``bias`` block is mapped onto the pipeline's ``bias`` / ``bias_k`` arguments (BIAS_BLOCK_ARGS; a key the
    block cannot carry is refused, among them the ring sub-block: the pipeline takes no ring parameters). A plugin
    block the pipeline has no argument for (any other name) is refused: the run is not silently made the plain one.
    A ligand DMS with the ring-bias tables is refused against a pipeline module older than RING_BIAS_MIN_VERSION or
    without a version (pipeline_version; such a module ignores the tables and docks without the ring term, no
    warning); a DMS without them runs on any module."""
    if _combined_terms(extra_blocks or {}) is not None:
        raise RuntimeError("The pybind11 pipeline does not support receptor_combined. "
                           "Use a ud2 binary with additive receptor bias support.")
    if _uses_pi_pi(extra_blocks):
        raise RuntimeError("The pybind11 pipeline does not support receptor_pi_pi. "
                           f"Put a ud2 binary advertising {RECEPTOR_PI_PI_KEY} on PATH.")
    if _uses_cation_pi(extra_blocks):
        raise RuntimeError("The pybind11 pipeline does not support receptor_cation_pi. "
                           f"Put a ud2 binary advertising {RECEPTOR_CATION_PI_KEY} on PATH.")
    if _uses_receptor_hbond(extra_blocks):
        bias = (extra_blocks or {}).get('bias', {})
        feature = RECEPTOR_HBOND_MULTI_KEY if not _MULTI_SITE_KEYS.isdisjoint(bias) else RECEPTOR_HBOND_KEY
        raise RuntimeError("The pybind11 pipeline does not support receptor_hbond. "
                           f"Put a ud2 binary advertising {feature} on PATH.")
    if cfg.population_search != 'off':
        raise RuntimeError("population_search needs a CUDA ud2 binary on PATH. "
                           "The pybind11 pipeline does not support population search.")
    blocks, merged = _resolve_blocks(cfg, extra_blocks)
    _, appended = split_extra_blocks(blocks)
    bias_block = appended.pop('bias', None)
    if appended:
        raise RuntimeError(
            f"the pybind11 engine call has no argument for the plugin blocks {sorted(appended)}; "
            "the ud2 binary is needed for them"
        )
    extra_kwargs = {}
    for block in merged.values():
        for key, value in block.items():
            _merge_field(extra_kwargs, 'pipeline', key, value)
    if bias_block is not None:
        unknown = sorted(set(bias_block) - set(BIAS_BLOCK_ARGS))
        if unknown:
            message = f"the pybind11 engine call has no argument for the bias block keys {unknown}"
            features = []
            if not BIAS_STAGE_KEYS.isdisjoint(unknown):
                features.append('bias_stages')
            if BIAS_REFINEMENT_K_KEY in unknown:
                features.append(BIAS_REFINEMENT_K_KEY)
            if features:
                message += f". Put a ud2 binary advertising {' and '.join(features)} on PATH to use these controls."
            raise RuntimeError(message)
        extra_kwargs.update({BIAS_BLOCK_ARGS[key]: value for key, value in bias_block.items()})
    ligand_dms = cfg.inputs.get('ligand_dms_full')
    receptor_dms = cfg.inputs.get('receptor_dms_full')
    if not ligand_dms or not receptor_dms:
        raise RuntimeError(
            "pybind11 engine requires enriched DMS files. "
            "Ensure DMS enrichment succeeded."
        )
    # Older native modules exit the interpreter for unknown tasks and silently skip benchmark_one.
    if cfg.task not in ('screen', 'score', 'mc'):
        raise ValueError(f"Unsupported pybind11 task {cfg.task!r}. Expected screen, score or mc.")
    try:
        pipeline = importlib.import_module('unidock_engine.api.python.pipeline')
    except ImportError as error:
        raise RuntimeError(
            "Cannot load the ud2 Python pipeline. Install the engine or put a working ud2 binary on PATH."
        ) from error
    logging.getLogger(__name__).warning(
        "Using pybind11 pipeline %s (version %s). Check ud2_budget logs for effective search settings.",
        getattr(pipeline, '__file__', 'unknown'), getattr(pipeline, '__version__', 'unknown'),
    )
    if cfg.ff_minimize_steps > 0:
        _require_ff_version(cfg, extra_blocks, pipeline_version(pipeline) or ())
    if 'selected_poses' in cfg.inputs:
        extra_kwargs['selected_poses'] = cfg.inputs['selected_poses']
    if dms_has_ring_bias(ligand_dms):
        version = pipeline_version(pipeline)
        if version is None or version < RING_BIAS_MIN_VERSION:
            found = 'reports no version' if version is None else f'is version {_version_text(version)}'
            raise RuntimeError(
                f"the pybind11 pipeline module {getattr(pipeline, '__file__', pipeline.__name__)} {found} and does "
                f"not read the ring-bias tables {' / '.join(RING_BIAS_TABLES)} of {ligand_dms} "
                f"(ud2 >= {_version_text(RING_BIAS_MIN_VERSION)}): it would ignore them and dock without the ring "
                "term. Rebuild the engine's Python module or put a newer ud2 first on PATH."
            )
    pipeline.run_docking_pipeline(
        ligand_dms_path=ligand_dms,
        receptor_dms_path=receptor_dms,
        output_dir=cfg.output_dir,
        center_x=cfg.center[0],
        center_y=cfg.center[1],
        center_z=cfg.center[2],
        size_x=cfg.box_size[0],
        size_y=cfg.box_size[1],
        size_z=cfg.box_size[2],
        task=cfg.task,
        search_mode=cfg.search_mode,
        exhaustiveness=cfg.exhaustiveness,
        randomize=cfg.randomize,
        mc_steps=cfg.mc_steps,
        opt_steps=cfg.opt_steps,
        refine_steps=cfg.refine_steps,
        refine_top_k=cfg.refine_top_k,
        num_pose=cfg.num_pose,
        rescore_pool=cfg.rescore_pool,
        rmsd_limit=cfg.rmsd_limit,
        energy_range=cfg.energy_range,
        seed=cfg.seed,
        use_tor_lib=cfg.use_tor_lib,
        constraint_docking=cfg.constraint_docking,
        decomp=cfg.decomp,
        ff_minimize_steps=cfg.ff_minimize_steps,
        gpu_device_id=blocks['Hardware']['gpu_device_id'],
        **extra_kwargs,
    )
