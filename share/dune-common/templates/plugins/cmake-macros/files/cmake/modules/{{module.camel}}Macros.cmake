# Module specific CMake code of {{ module.name }}.
#
# This file is included by dune_project() in {{ module.name }} and in all
# modules depending on it. Use it to find external packages needed by the
# headers of this module, e.g.
#
#   find_package(Foo)
#   dune_register_package_flags(...)
