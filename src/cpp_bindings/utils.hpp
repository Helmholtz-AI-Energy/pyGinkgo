// SPDX-FileCopyrightText: 2024 - 2026 pyGinkgo authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <ginkgo/core/base/types.hpp>

#include "python.hpp"

template <typename ValueType>
void check_buffer_dtype(const py::buffer_info &info)
{
    if (info.format != py::format_descriptor<ValueType>::format())
        throw std::runtime_error("Incompatible dtypes: " + info.format +
                                 " vs " +
                                 py::format_descriptor<ValueType>::format());
}

/**
 * Returns a NumPy-style dtype string for the given ValueType,
 * used by the __cuda_array_interface__ protocol.
 *
 * For example: float -> "<f4", double -> "<f8", half -> "<f2"
 */
template <typename ValueType>
std::string get_cuda_array_typestr()
{
    auto np = py::module_::import("numpy");
    return np.attr("dtype")(py::format_descriptor<ValueType>::format())
        .attr("str")
        .template cast<std::string>();
}

/**
 * Instantiates a template for each non-complex value type compiled by Ginkgo.
 *
 * @param _macro  A macro which expands the template instantiation
 *                Should take one argument, which is replaced by the
 *                value type.
 */
#if GINKGO_DPCPP_SINGLE_MODE
#define PYGKO_INSTANTIATE_FOR_EACH_NON_COMPLEX_VALUE_TYPE_BASE(_macro) \
    _macro(float)
#else
#define PYGKO_INSTANTIATE_FOR_EACH_NON_COMPLEX_VALUE_TYPE_BASE(_macro) \
    _macro(float);                                                     \
    _macro(double)
#endif

// cuda half operation is supported from arch 5.3
#define PYGKO_HALF_ENABLED \
    GINKGO_ENABLE_HALF && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 530)
#if PYGKO_HALF_ENABLED
#define PYGKO_ADAPT_HF(_macro) _macro
#else
#define PYGKO_ADAPT_HF(_macro)
#endif

#define PYGKO_INSTANTIATE_FOR_EACH_NON_COMPLEX_VALUE_TYPE(_macro) \
    PYGKO_ADAPT_HF(_macro(half));                                 \
    PYGKO_INSTANTIATE_FOR_EACH_NON_COMPLEX_VALUE_TYPE_BASE(_macro)


/**
 * Instantiates a template for each index type compiled by Ginkgo.
 *
 * @param _macro  A macro which expands the template instantiation
 *                (not including the leading `template` specifier).
 *                Should take one argument, which is replaced by the
 *                value type.
 */
#define PYGKO_INSTANTIATE_FOR_EACH_INDEX_TYPE(_macro) \
    _macro(int32);                                    \
    _macro(int64)


/**
 * Instantiates a template for each non-complex value and index type compiled by
 * Ginkgo.
 *
 * @param _macro  A macro which expands the template instantiation
 *                (not including the leading `template` specifier).
 *                Should take two arguments, which are replaced by the
 *                value and index types.
 */
#if GINKGO_DPCPP_SINGLE_MODE
#define PYGKO_INSTANTIATE_FOR_EACH_NON_COMPLEX_VALUE_AND_INDEX_TYPE_BASE( \
    _macro)                                                               \
    _macro(float, int32);                                                 \
    _macro(float, int64)
#else
#define PYGKO_INSTANTIATE_FOR_EACH_NON_COMPLEX_VALUE_AND_INDEX_TYPE_BASE( \
    _macro)                                                               \
    _macro(float, int32);                                                 \
    _macro(double, int32);                                                \
    _macro(float, int64);                                                 \
    _macro(double, int64)
#endif
#define PYGKO_INSTANTIATE_FOR_EACH_NON_COMPLEX_VALUE_AND_INDEX_TYPE(_macro) \
    PYGKO_ADAPT_HF(_macro(half, int32));                                    \
    PYGKO_ADAPT_HF(_macro(half, int64));                                    \
    PYGKO_INSTANTIATE_FOR_EACH_NON_COMPLEX_VALUE_AND_INDEX_TYPE_BASE(_macro)


/**
 * Ginkgo 2.0 separates operators (LinOp) from vectors (AbstractMultiVector):
 * LinOp::apply only accepts AbstractMultiVector arguments. The Python layer
 * still uses `matrix::Dense` objects as vectors, so the helpers below turn a
 * Python-side argument into an AbstractMultiVector:
 *  - an AbstractMultiVector (MultiVector, distributed::Vector) is used as is,
 *  - a matrix::Dense is wrapped in a zero-copy MultiVector view.
 * The returned pointer keeps the view alive; the viewed Dense object must
 * outlive it (it does, since the Python argument is alive for the call).
 */
inline std::shared_ptr<const gko::AbstractMultiVector> as_const_vector(
    std::shared_ptr<gko::PolymorphicObject> obj, const char *name = "argument")
{
    if (!obj) {
        throw py::type_error(std::string(name) + " must not be None");
    }
    if (auto vec = std::dynamic_pointer_cast<gko::AbstractMultiVector>(obj)) {
        return vec;
    }
    std::shared_ptr<const gko::AbstractMultiVector> res;
#define PYGKO_TRY_DENSE_CONST_VIEW(_vtype)                                    \
    if (!res) {                                                               \
        if (auto dense =                                                      \
                std::dynamic_pointer_cast<gko::matrix::Dense<_vtype>>(obj)) { \
            res = gko::share(dense->as_const_multivector_view());             \
        }                                                                     \
    }
    PYGKO_INSTANTIATE_FOR_EACH_NON_COMPLEX_VALUE_TYPE(
        PYGKO_TRY_DENSE_CONST_VIEW);
#undef PYGKO_TRY_DENSE_CONST_VIEW
    if (!res) {
        throw py::type_error(
            std::string(name) +
            " must be a dense matrix or a (multi-)vector; since Ginkgo 2.0 "
            "sparse matrix products use A.multiply(B)");
    }
    return res;
}


inline std::shared_ptr<gko::AbstractMultiVector> as_vector(
    std::shared_ptr<gko::PolymorphicObject> obj, const char *name = "argument")
{
    if (!obj) {
        throw py::type_error(std::string(name) + " must not be None");
    }
    if (auto vec = std::dynamic_pointer_cast<gko::AbstractMultiVector>(obj)) {
        return vec;
    }
    std::shared_ptr<gko::AbstractMultiVector> res;
#define PYGKO_TRY_DENSE_VIEW(_vtype)                                          \
    if (!res) {                                                               \
        if (auto dense =                                                      \
                std::dynamic_pointer_cast<gko::matrix::Dense<_vtype>>(obj)) { \
            res = gko::share(dense->as_multivector_view());                   \
        }                                                                     \
    }
    PYGKO_INSTANTIATE_FOR_EACH_NON_COMPLEX_VALUE_TYPE(PYGKO_TRY_DENSE_VIEW);
#undef PYGKO_TRY_DENSE_VIEW
    if (!res) {
        throw py::type_error(
            std::string(name) +
            " must be a dense matrix or a (multi-)vector; since Ginkgo 2.0 "
            "sparse matrix products use A.multiply(B)");
    }
    return res;
}


/**
 * Applies `op` to `b` and stores the result in `x`, where both `b` and `x`
 * may be Dense matrices or (multi-)vectors (see as_vector).
 */
inline void apply_to_vectors(const gko::LinOp &op,
                             std::shared_ptr<gko::PolymorphicObject> b,
                             std::shared_ptr<gko::PolymorphicObject> x)
{
    auto b_vec = as_const_vector(std::move(b), "b");
    auto x_vec = as_vector(std::move(x), "x");
    op.apply(b_vec, x_vec);
}
