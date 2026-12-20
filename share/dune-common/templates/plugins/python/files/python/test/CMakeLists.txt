dune_python_add_test(NAME pytest_{{ module.python_package }}
  SCRIPT test_{{ module.python_package }}.py
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  LABELS quick)
