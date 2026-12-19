// SPDX-FileCopyrightText: 2025 - 2026 pyGinkgo authors
//
// SPDX-License-Identifier: MIT

// TODO: might require placement in a separate dedicated folder

#include "python.hpp"

namespace py = pybind11;

void add_dpcpp_queue_property_enum(py::module_ &root_module)
{
#ifdef GINKGO_BUILD_SYCL
    // Ginkgo 2.0 renamed dpcpp_queue_property to sycl_queue_property; the
    // Python enum keeps its old name and is also exported under the new one.
    auto prop =
        py::enum_<sycl_queue_property>(root_module, "dpcpp_queue_property")
            .value("in_order", sycl_queue_property::in_order)
            .value("enable_profiling", sycl_queue_property::enable_profiling);
    root_module.attr("sycl_queue_property") = prop;
#endif
}
