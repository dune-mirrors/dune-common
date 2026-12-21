# Tests are built with `make build_tests` (or the target build_tests) and
# run with `ctest`.

# Link all tests in this directory against the library of this module
link_libraries(Dune::{{ module.export_name }})

# Each test gets the flags of the external packages it uses, see the
# example below. To add the flags of all found packages to all tests in this
# directory instead, uncomment the following line:
# dune_enable_all_packages()

dune_add_test(SOURCES exampletest.cc
  LABELS quick)

# A test that uses an optional package, e.g. GMP: it is skipped if GMP was not
# found, and gets the flags of GMP otherwise.
#
# dune_add_test(NAME gmptest
#   SOURCES gmptest.cc
#   CMAKE_GUARD GMP_FOUND
#   LABELS quick)
# add_dune_gmp_flags(gmptest)
