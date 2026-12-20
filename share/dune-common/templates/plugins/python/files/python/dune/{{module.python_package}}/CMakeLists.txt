# Python files of the package dune.{{ module.python_package }}
add_python_targets({{ module.python_package }}
  __init__)

# The precompiled part of the bindings
dune_add_pybind11_module(NAME _{{ module.python_package }}
  SOURCES _{{ module.python_package }}.cc)
target_link_libraries(_{{ module.python_package }} PUBLIC Dune::{{ module.export_name }})

if(SKBUILD)
  install(TARGETS _{{ module.python_package }}
    LIBRARY DESTINATION python/dune/{{ module.python_package }})
endif()
