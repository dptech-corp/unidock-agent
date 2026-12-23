"""Run with python -m unittest discover -s test/reference from unidock_engine."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from metric_reference import ARMS, inverse, jacobian, metric, parent_child_pairs


def gram(x, torsions):
    j = jacobian(x, torsions)
    return j.T @ j / len(x)


def chain(k):
    return [(i, i + 1, range(i + 1, k + 4)) for i in range(k)]


class MetricTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(20261223)
        self.x = self.rng.normal(size=(7, 3)) * 3
        self.t = chain(3)
        self.g = gram(self.x, self.t)

    def test_positive_descent_and_schur_direction(self):
        for k in (0, 1, 13, 31, 32, 33, 36):
            t = chain(k)
            g = gram(self.rng.normal(size=(k + 4, 3)) * 3, t)
            grad = self.rng.normal(size=k + 6)
            pairs = parent_child_pairs(t)
            for arm in ARMS:
                with self.subTest(k=k, arm=arm):
                    m = metric(g, arm, pairs=pairs)
                    h = inverse(m)
                    assert_allclose(h, h.T, atol=1e-12)
                    assert_allclose(m @ h, np.eye(k + 6), atol=1e-11)
                    assert_allclose(m.diagonal(), np.maximum(1, g.diagonal()))
                    self.assertLess(grad @ (-h @ grad), 0)
                    # Independent block solve against the full Cholesky result.
                    b, c = m[:6, :6], m[:6, 6:]
                    p = np.linalg.solve(b, c)
                    s = m[6:, 6:] - c.T @ p
                    if arm.startswith("D3"):
                        assert_allclose(s, np.diag(s.diagonal()), atol=1e-13)
                        self.assertTrue(np.all(s.diagonal() >= 0.5 * m.diagonal()[6:] - 1e-12))
                    v = np.linalg.solve(s, p.T @ grad[:6] - grad[6:])
                    u = -np.linalg.solve(b, grad[:6]) - p @ v
                    assert_allclose(np.r_[u, v], -h @ grad, atol=1e-11)

    def test_reductions_and_limits(self):
        for arm in ARMS:
            assert_allclose(metric(self.g, arm, 0), metric(self.g, "A"))
        assert_allclose(metric(self.g, "D1"), metric(self.g, "D2"), atol=1e-12)
        assert_allclose(metric(self.g, "D3TR"), metric(self.g, "D4"))
        g = self.g[:7, :7]
        assert_allclose(metric(g, "D3TR"), metric(g, "D5"), atol=1e-12)
        g = self.g[:8, :8]
        assert_allclose(metric(g, "D4", pairs=[(0, 1)]), metric(g, "D5"), atol=1e-12)
        assert_allclose(metric(gram([[0, 0, 0]], []), "D5"), np.eye(6))
        x = np.array([[0, 0, 0], [0, 0, 0], [0, 1, 0]])
        assert_allclose(jacobian(x, [(0, 1, [1, 2])])[-3:, 6], [0, 0, 1])

    def test_compensation_and_axis_reversal(self):
        j = jacobian(self.x, self.t)
        grad = np.eye(j.shape[1])[6]
        step = -inverse(metric(self.g, "D3T")) @ grad
        assert_allclose(step[:3], -0.5 * self.g[:3, 6:] @ step[6:], atol=1e-13)
        self.assertGreater(np.linalg.norm(step[:3]), 1e-6)
        assert_allclose(step[3:6], 0, atol=1e-13)
        step = -inverse(metric(self.g, "D3R")) @ grad
        assert_allclose(step[:3], 0, atol=1e-13)
        self.assertGreater(np.linalg.norm(step[3:6]), 1e-6)
        rev = jacobian(self.x, [(1, 0, self.t[0][2]), *self.t[1:]])
        for arm in ARMS:
            h = inverse(metric(self.g, arm))
            flipped = inverse(metric(rev.T @ rev / len(self.x), arm))
            assert_allclose(j @ h @ grad, rev @ flipped @ (-grad), atol=1e-12)

    def test_coordinate_conventions(self):
        assert_allclose(self.g[:3, 3:6], 0, atol=1e-12)
        assert_allclose(gram(self.x + [10, -3, 9], self.t), self.g, atol=1e-12)
        q = np.linalg.qr(self.rng.normal(size=(3, 3)))[0]
        q[:, 0] *= np.linalg.det(q)
        change = np.eye(len(self.g))
        change[:3, :3] = change[3:6, 3:6] = q
        assert_allclose(gram(self.x @ q.T, self.t), change @ self.g @ change.T, atol=1e-12)
        order = self.rng.permutation(len(self.x))
        idx = np.argsort(order)
        remap = [(idx[a], idx[b], idx[list(m)]) for a, b, m in self.t]
        assert_allclose(gram(self.x[order], remap), self.g, atol=1e-12)

    def test_pair_selection(self):
        self.assertEqual(parent_child_pairs(chain(5)), [(0, 1), (2, 3)])
        branches = [(0, 1, range(1, 7)), (1, 2, [2, 3]), (1, 4, [4, 5, 6])]
        self.assertEqual(parent_child_pairs(branches), [(0, 2)])
        self.assertEqual(gram(self.x, branches)[7, 8], 0)
        self.assertEqual(parent_child_pairs([(0, 1, [1, 2]), (0, 2, [2, 3])]), [])
        with self.assertRaises(ValueError):
            metric(self.g, "D4", pairs=[(0, 1), (1, 2)])

    def test_invalid_inputs(self):
        for strength in (-0.5, 1, np.nan):
            with self.assertRaises(ValueError):
                metric(self.g, "D5", strength)
        with self.assertRaises(ValueError):
            jacobian([[np.nan, 0, 0]], [])
        with self.assertRaises(ValueError):
            jacobian(self.x, [(0, 1, [1, 1])])
