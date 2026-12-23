"""Unit tests for the ported :mod:`pyqsw.einsum` public API.

These tests run on any Python 3.9+ host.  When the Sunway native archive is not
present, the contract falls back to the pure-Python planner/executor path; on
the SW compute node the same calls dispatch to ``cpp/einsum``'s slave-array
kernel.
"""
import unittest

import numpy as np

import pyqsw.einsum as pe


class TestPyqswEinsum(unittest.TestCase):
    def test_contract_gemm(self):
        rng = np.random.default_rng(1)
        a = rng.standard_normal((8, 12))
        b = rng.standard_normal((12, 6))
        out = pe.contract("ij,jk->ik", a, b, optimize="greedy")
        np.testing.assert_allclose(out, a @ b, rtol=1e-12, atol=1e-12)

    def test_contract_complex_and_batched(self):
        rng = np.random.default_rng(2)
        a = (rng.standard_normal((3, 4, 5)) + 1j * rng.standard_normal((3, 4, 5)))
        b = (rng.standard_normal((3, 5, 2)) + 1j * rng.standard_normal((3, 5, 2)))
        out = pe.contract("bij,bjk->bik", a, b, optimize="greedy")
        np.testing.assert_allclose(out, np.einsum("bij,bjk->bik", a, b),
                                   rtol=1e-12, atol=1e-12)

    def test_outer_transpose_reduce(self):
        a = np.arange(12.0).reshape(3, 4)
        b = np.array([1.0, 2.0])
        np.testing.assert_allclose(pe.contract("ij,ij->ij", a, a),
                                   a * a)
        np.testing.assert_allclose(pe.contract("ij->ji", a), a.T)
        np.testing.assert_allclose(pe.contract("ij->i", a), a.sum(axis=1))
        np.testing.assert_allclose(pe.contract("i,j->ij", b, b),
                                   np.outer(b, b))

    def test_contract_path_metadata(self):
        a = np.zeros((4, 5))
        b = np.zeros((5, 6))
        path, info = pe.contract_path("ij,jk->ik", a, b, optimize="greedy")
        self.assertEqual(path, [(0, 1)])
        self.assertEqual(info.output_subscript, "ik")
        self.assertEqual(info.input_subscripts, "ij,jk")
        self.assertEqual(info.size_dict, {"i": 4, "j": 5, "k": 6})

    def test_contract_expression(self):
        rng = np.random.default_rng(3)
        a = rng.standard_normal((6, 5))
        b = rng.standard_normal((5, 4))
        expr = pe.contract_expression("ij,jk->ik", a.shape, b.shape,
                                      optimize="greedy")
        np.testing.assert_allclose(expr(a, b), a @ b, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
