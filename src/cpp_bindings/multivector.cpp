// SPDX-FileCopyrightText: 2026 pyGinkgo authors
//
// SPDX-License-Identifier: MIT

#include "python.hpp"
#include "utils.hpp"

/*
 * Bindings for gko::matrix::MultiVector, the (non-distributed) vector type of
 * Ginkgo 2.0. LinOp::apply only accepts multi-vectors; the Python `dense_*`
 * types are converted on the fly to zero-copy MultiVector views, so this class
 * is mainly useful to hold right-hand sides and solutions explicitly and to
 * access the BLAS-1 operations (norms, dot products, scaling).
 */
template <typename ValueType>
void init_multivector(py::module_ &module_matrix, const std::string typestr)
{
    using mv_type = gko::matrix::MultiVector<ValueType>;
    using norm_type = typename mv_type::norm_type;
    using dim_type = gko::dim<2>::dimension_type;

    std::string pyclass_name = std::string("multivector_") + typestr;

    // Creates an owning multi-vector on `exec` from a 1D or 2D host buffer.
    auto from_buffer = [](std::shared_ptr<gko::Executor> exec, py::buffer b) {
        py::buffer_info info = b.request();
        check_buffer_dtype<ValueType>(info);
        if (info.ndim < 1 || info.ndim > 2) {
            throw py::value_error("buffer must be 1D or 2D");
        }
        const auto rows = static_cast<dim_type>(info.shape[0]);
        const auto cols =
            static_cast<dim_type>((info.ndim == 1) ? 1 : info.shape[1]);
        if (info.strides.back() !=
                static_cast<py::ssize_t>(sizeof(ValueType)) ||
            (info.ndim == 2 &&
             info.strides[0] !=
                 static_cast<py::ssize_t>(cols * sizeof(ValueType)))) {
            throw py::value_error("buffer must be row-major contiguous");
        }
        auto host = exec->get_host();
        auto view = gko::array<ValueType>::view(
            host, rows * cols, static_cast<ValueType *>(info.ptr));
        auto host_vec =
            mv_type::create(host, gko::dim<2>{rows, cols}, view, cols);
        // clone into an owning multi-vector on the target executor
        return gko::share(host_vec->clone(exec));
    };

    auto cls =
        py::class_<mv_type, gko::AbstractMultiVector, std::shared_ptr<mv_type>>(
            module_matrix, pyclass_name.c_str(), py::buffer_protocol())
            .def(py::init([](std::shared_ptr<gko::Executor> exec) {
                     return gko::share(mv_type::create(exec));
                 }),
                 py::arg("exec"))
            .def(py::init(
                     [](std::shared_ptr<gko::Executor> exec, py::tuple dim) {
                         return gko::share(mv_type::create(
                             exec, gko::dim<2>{dim[0].cast<dim_type>(),
                                               dim[1].cast<dim_type>()}));
                     }),
                 py::arg("exec"), py::arg("dim"))
            .def(py::init([from_buffer](std::shared_ptr<gko::Executor> exec,
                                        py::object obj) {
                     auto b =
                         py::array_t<ValueType, py::array::c_style |
                                                    py::array::forcecast>(obj);
                     return from_buffer(exec, b);
                 }),
                 py::arg("exec"), py::arg("data"),
                 "Creates a multi-vector on `exec` holding a copy of a 1D or "
                 "2D array.");

    cls.def("__repr__",
            [=](const mv_type &v) {
                auto size = v.get_size();
                return "pygko.matrix." + pyclass_name + " object of size " +
                       std::to_string(size[0]) + "x" + std::to_string(size[1]);
            })
        .def(
            "copy_to_host",
            [](const mv_type &v) {
                return gko::share(v.clone(v.get_executor()->get_host()));
            },
            "Returns a copy of the multi-vector on the host executor.")
        .def(
            "clone",
            [](const mv_type &v, std::shared_ptr<gko::Executor> exec) {
                return gko::share(exec ? v.clone(exec) : v.clone());
            },
            py::arg("exec") = nullptr,
            "Returns a deep copy, optionally on another executor.")
        .def(
            "as_dense",
            [](mv_type &v) { return gko::share(v.as_dense_view()); },
            py::keep_alive<0, 1>(),
            "Returns a zero-copy Dense matrix view of this multi-vector.")
        .def(
            "at",
            [](const mv_type &v, size_t row, size_t col) {
                if (v.get_executor() != v.get_executor()->get_host()) {
                    throw py::value_error(
                        "at() requires a multi-vector on the host");
                }
                return v.at(row, col);
            },
            py::arg("row"), py::arg("col"))
        .def(
            "fill", [](mv_type &v, ValueType value) { v.fill(value); },
            py::arg("value"), "Fills the multi-vector with a given value")
        .def(
            "scale",
            [](mv_type &v, ValueType s) {
                auto alpha =
                    mv_type::create(v.get_executor(), gko::dim<2>{1, 1});
                alpha->fill(s);
                v.scale(alpha);
            },
            py::arg("alpha"), "Scales all entries by a scalar.")
        .def(
            "inv_scale",
            [](mv_type &v, ValueType s) {
                auto alpha =
                    mv_type::create(v.get_executor(), gko::dim<2>{1, 1});
                alpha->fill(s);
                v.inv_scale(alpha);
            },
            py::arg("alpha"), "Divides all entries by a scalar.")
        .def(
            "add_scaled",
            [](mv_type &v, std::shared_ptr<gko::PolymorphicObject> alpha,
               std::shared_ptr<gko::PolymorphicObject> b) {
                v.add_scaled(as_const_vector(alpha, "alpha"),
                             as_const_vector(b, "b"));
            },
            py::arg("alpha"), py::arg("b"), "self += alpha * b")
        .def(
            "sub_scaled",
            [](mv_type &v, std::shared_ptr<gko::PolymorphicObject> alpha,
               std::shared_ptr<gko::PolymorphicObject> b) {
                v.sub_scaled(as_const_vector(alpha, "alpha"),
                             as_const_vector(b, "b"));
            },
            py::arg("alpha"), py::arg("b"), "self -= alpha * b")
        .def(
            "compute_norm2",
            [](const mv_type &v) {
                auto exec = v.get_executor();
                auto result =
                    norm_type::create(exec, gko::dim<2>{1, v.get_size()[1]});
                v.compute_norm2(result);
                return gko::share(result->clone(exec->get_host()));
            },
            "Returns the column-wise 2-norms as a 1 x ncols multi-vector on "
            "the host.")
        .def(
            "compute_dot",
            [](const mv_type &v, std::shared_ptr<gko::PolymorphicObject> b) {
                auto exec = v.get_executor();
                auto result =
                    mv_type::create(exec, gko::dim<2>{1, v.get_size()[1]});
                v.compute_dot(as_const_vector(b, "b"), result);
                return gko::share(result->clone(exec->get_host()));
            },
            py::arg("b"),
            "Returns the column-wise dot products as a 1 x ncols "
            "multi-vector on the host.")
        .def("get_stride", &mv_type::get_stride)
        .def("get_num_stored_elements", &mv_type::get_num_stored_elements)
        .def_buffer([](mv_type &v) -> py::buffer_info {
            if (v.get_executor() != v.get_executor()->get_host()) {
                throw py::value_error(
                    "the buffer protocol requires a multi-vector on the host, "
                    "use copy_to_host() first");
            }
            const auto size = v.get_size();
            return py::buffer_info(
                v.get_values(), sizeof(ValueType),
                py::format_descriptor<ValueType>::format(), 2,
                {size[0], size[1]},
                {sizeof(ValueType) * v.get_stride(), sizeof(ValueType)});
        });

    std::string read_name = std::string("read_multivector_") + typestr;
    module_matrix.def(
        read_name.c_str(),
        [](const std::string &fn, std::shared_ptr<gko::Executor> exec) {
            return gko::share(gko::read<mv_type>(std::ifstream(fn), exec));
        });
}

void init_multivector_all_types(py::module_ &module)
{
#define DECLARE_MULTIVECTOR_VALUE(ValueType) \
    init_multivector<ValueType>(module, #ValueType)
    PYGKO_INSTANTIATE_FOR_EACH_NON_COMPLEX_VALUE_TYPE(
        DECLARE_MULTIVECTOR_VALUE);
}
