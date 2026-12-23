"""FP64 geometric preconditioners for small CUDA test fixtures.

All atoms, including H, define the pivot. Coordinates are in angstroms.
Torsions are (from_index, to_index, mobile_indices) in active torsion order.
Use the dense Cholesky inverse as an independent oracle for packed CUDA H.
"""
import numpy as np


ARMS = ("A", "D1", "D2", "D3T", "D3R", "D3TR", "D4", "D5")


def jacobian(coords, torsions):
    """Cartesian rows, incremental translation, world rotation and torsion columns."""
    x = np.asarray(coords, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected a finite (N, 3) coordinate array with N > 0")
    j = np.zeros((len(x), 3, 6 + len(torsions)))
    j[:, :, :3] = np.eye(3)
    r = x - x.mean(axis=0)
    for k, e in enumerate(np.eye(3)):
        j[:, :, k + 3] = np.cross(e, r)
    for k, (a, b, atoms) in enumerate(torsions, start=6):
        mobile = list(atoms)
        if (len(set(mobile)) != len(mobile) or
                any(i < 0 or i >= len(x) for i in (a, b, *mobile))):
            raise ValueError("Invalid torsion index or repeated mobile atom")
        axis = x[b] - x[a]
        length = np.linalg.norm(axis)
        # CUDA's degenerate-axis convention uses the precision of Real.
        u = [1., 0., 0.] if length <= np.finfo(np.float32).eps else axis / length
        j[mobile, :, k] = np.cross(u, x[mobile] - x[b])
    return j.reshape(3 * len(x), -1)


def parent_child_pairs(torsions):
    """Greedily match immediate active neighbors, favoring larger mobile overlap."""
    sets = [set(m) for _, _, m in torsions]
    valid = set()
    for i, (a, b, _) in enumerate(torsions):
        s = sets[i]
        # Skip ambiguous memberships such as equal or crossing branches.
        if a not in s and b in s and all(
            i == j or s.isdisjoint(t) or s < t or t < s for j, t in enumerate(sets)
        ):
            valid.add(i)

    edges = []
    for child in valid:
        ancestors = [i for i, s in enumerate(sets) if sets[child] < s]
        if ancestors:
            parent = min(ancestors, key=lambda i: len(sets[i]))
            if parent in valid and torsions[child][0] in sets[parent]:
                edges.append((-len(sets[child]), parent, child))

    pairs = []
    for _, parent, child in sorted(edges):
        if parent in valid and child in valid:
            pairs.append((parent, child))
            valid.difference_update((parent, child))
    return pairs


def metric(gram, arm, strength=0.5, pairs=()):
    """Build the metric to invert, including D3/D4's implied torsion block."""
    if arm not in ARMS or not 0 <= strength < 1:
        raise ValueError("Invalid metric arm or coupling strength")
    g = np.asarray(gram, dtype=np.float64)
    d = np.maximum(1., g.diagonal())
    if arm == "A" or strength == 0:
        return np.diag(d)
    m = strength * g
    np.fill_diagonal(m, d)
    if arm == "D5":
        return m
    if arm != "D2":
        m[:3, 3:6] = m[3:6, :3] = 0.
    if arm in ("D1", "D2"):
        m[:6, 6:] = m[6:, :6] = 0.
        m[6:, 6:] = np.diag(d[6:])
        return m
    if arm == "D3T":
        m[3:6, 6:] = m[6:, 3:6] = 0.
    elif arm == "D3R":
        m[:3, 6:] = m[6:, :3] = 0.

    # Retain off-diagonals mediated by the rigid variables. The residual
    # torsion metric has singleton blocks, plus disjoint pairs in D4.
    c = m[:6, 6:]
    f = c.T @ np.linalg.solve(m[:6, :6], c)
    np.fill_diagonal(f, d[6:])
    if arm == "D4":
        available = set(range(len(f)))
        for j, k in pairs:
            if j == k or j not in available or k not in available:
                raise ValueError("A D4 pair must contain two unused active torsions")
            available.difference_update((j, k))
            f[j, k] = f[k, j] = m[6 + j, 6 + k]
    m[6:, 6:] = f
    return m


def inverse(m):
    """Dense inverse via a Cholesky solve. Fail immediately for a non-SPD input."""
    factor = np.linalg.cholesky(m)
    return np.linalg.solve(factor.T, np.linalg.solve(factor, np.eye(len(m))))
