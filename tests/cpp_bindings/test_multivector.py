# SPDX-FileCopyrightText: 2026 pyGinkgo authors
#
# SPDX-License-Identifier: MIT

import numpy as np
import pytest

import pyGinkgo as pg
import pyGinkgo.pyGinkgoBindings as pGB

d_precision_map = {
    "half": 1e-2,
    "float": 1e-5,
    "double": 1e-12,
}


@pytest.mark.parametrize("data_type", list(pg.gko_types.ValueType))
class TestMultiVector:
    ref = pGB.ReferenceExecutor()
    values2d = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]

    def np_values(self, data_type):
        return np.array(self.values2d, dtype=data_type.numpy_type)

    def test_create_from_numpy(self, data_type):
        mv_cls = getattr(pGB.matrix, "multivector_" + data_type)
        mv = mv_cls(self.ref, self.np_values(data_type))
        assert mv.shape == (3, 2)
        assert isinstance(mv, pGB.AbstractMultiVector)
        np.testing.assert_array_equal(np.array(mv), self.np_values(data_type))

    def test_fill_and_scale(self, data_type):
        mv_cls = getattr(pGB.matrix, "multivector_" + data_type)
        mv = mv_cls(self.ref, (4, 1))
        mv.fill(2.0)
        mv.scale(3.0)
        np.testing.assert_array_equal(
            np.array(mv), np.full((4, 1), 6.0, dtype=data_type.numpy_type)
        )

    def test_norm2(self, data_type):
        mv_cls = getattr(pGB.matrix, "multivector_" + data_type)
        mv = mv_cls(self.ref, self.np_values(data_type))
        norm = np.array(mv.compute_norm2())
        expected = np.linalg.norm(np.array(self.values2d), axis=0)
        np.testing.assert_allclose(
            norm.ravel(), expected, rtol=d_precision_map[data_type.value]
        )

    def test_dense_view_shares_data(self, data_type):
        dense_cls = getattr(pGB.matrix, "dense_" + data_type)
        dense = dense_cls(self.ref, (3, 1))
        dense.fill(1.0)
        view = dense.as_multivector()
        view.fill(5.0)
        assert dense.at(2, 0) == 5.0

    def test_csr_apply_to_multivector_and_dense(self, data_type):
        csr_cls = getattr(pGB.matrix, f"Csr_{data_type}_int32")
        mv_cls = getattr(pGB.matrix, "multivector_" + data_type)
        dense_cls = getattr(pGB.matrix, "dense_" + data_type)
        data = np.array([2.0, 3.0, 4.0], dtype=data_type.numpy_type)
        cols = np.array([0, 1, 2], dtype=np.int32)
        rows = np.array([0, 1, 2, 3], dtype=np.int32)
        A = csr_cls(self.ref, (3, 3), data, cols, rows)

        b = mv_cls(self.ref, np.ones((3, 1), dtype=data_type.numpy_type))
        x = mv_cls(self.ref, (3, 1))
        A.apply(b, x)
        np.testing.assert_array_equal(np.array(x).ravel(), data)

        # Dense arguments are still accepted and viewed as multi-vectors
        b_dense = dense_cls(self.ref, (3, 1))
        b_dense.fill(1.0)
        x_dense = dense_cls(self.ref, (3, 1))
        A.apply(b_dense, x_dense)
        np.testing.assert_array_equal(np.array(x_dense).ravel(), data)
