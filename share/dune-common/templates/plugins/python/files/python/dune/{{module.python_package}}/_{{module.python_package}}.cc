#include <vector>

#include <dune/python/pybind11/pybind11.h>
#include <dune/python/pybind11/stl.h>

#include <{{ module.include_dir }}/example.hh>

PYBIND11_MODULE(_{{ module.python_package }}, module)
{
  module.doc() = "Precompiled Python bindings of {{ module.name }}";

  module.def("version", &{{ module.namespace }}::version,
    "Return the version of {{ module.name }}");

  // A function template must be bound for each type separately. Here we
  // choose a list of floats; see __init__.py for just-in-time bindings.
  module.def("sum",
    [](const std::vector<double>& values) { return {{ module.namespace }}::sum(values); },
    pybind11::arg("values"),
    "Return the sum of a list of numbers");
}
