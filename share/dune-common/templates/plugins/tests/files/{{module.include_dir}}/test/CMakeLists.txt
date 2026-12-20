# Tests are built with `make build_tests` (or the target build_tests) and
# run with `ctest`.
dune_add_test(SOURCES exampletest.cc
  LINK_LIBRARIES Dune::{{ module.export_name }}
  LABELS quick)
