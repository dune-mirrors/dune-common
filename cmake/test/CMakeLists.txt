# SPDX-FileCopyrightInfo: Copyright © DUNE Project contributors, see file LICENSE.md in module root
# SPDX-License-Identifier: LicenseRef-GPL-2.0-only-with-DUNE-exception

find_package(Python3 COMPONENTS Interpreter)

dune_declare_test_label(LABELS buildsystem)

# test that dune policies are local to a project
add_test(
    NAME dunepolicytest
    COMMAND ${CMAKE_COMMAND}
    -DCMAKE_MODULE_PATH=${PROJECT_SOURCE_DIR}/cmake/modules
    -S ${CMAKE_CURRENT_SOURCE_DIR}/dune_policy
    -B ${CMAKE_CURRENT_BINARY_DIR}/dune_policy
)

# test that a stand alone project depending on dune-common can be configured
add_test(
    NAME dunecommonstandaloneconfiguretest
    COMMAND ${CMAKE_COMMAND}
    -DCMAKE_PREFIX_PATH=${PROJECT_BINARY_DIR}
    -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
    -DCMAKE_CXX_FLAGS=${CMAKE_CXX_FLAGS}
    -S ${CMAKE_CURRENT_SOURCE_DIR}/dune_common_standalone
    -B ${CMAKE_CURRENT_BINARY_DIR}/dune_common_standalone
)
# test that a standalone project depending on dune-common can be built
add_test(
    NAME dunecommonstandalonebuildtest
    COMMAND ${CMAKE_COMMAND}
    --build ${CMAKE_CURRENT_BINARY_DIR}/dune_common_standalone
)

set_tests_properties(dunecommonstandalonebuildtest PROPERTIES DEPENDS dunecommonstandaloneconfiguretest)

# test that dunecontrol reads opts files with Windows (CRLF) line endings
add_test(
    NAME dunecontrolcrlfoptstest
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/dunecontrol_opts/check-crlf-opts.sh
    ${PROJECT_SOURCE_DIR}/bin/dunecontrol
)
set_tests_properties(dunecontrolcrlfoptstest PROPERTIES LABELS buildsystem)

if(Python3_Interpreter_FOUND)
  add_test(
      NAME cmakedocgeneratorextracttest
      COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/cmake_doc_generator/check_extract_cmake_data.py
      --output-root ${CMAKE_CURRENT_BINARY_DIR}/cmake_doc_generator
  )

  add_test(
      NAME cmakedocgeneratorsphinxtest
      COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/cmake_doc_generator/check_sphinx_build.py
      --output-root ${CMAKE_CURRENT_BINARY_DIR}/cmake_doc_generator
  )
  set_tests_properties(cmakedocgeneratorsphinxtest PROPERTIES SKIP_RETURN_CODE 77)
  set_tests_properties(
          dunepolicytest dunecommonstandaloneconfiguretest dunecommonstandalonebuildtest cmakedocgeneratorextracttest cmakedocgeneratorsphinxtest
      PROPERTIES LABELS buildsystem
  )
else()
  set_tests_properties(
          dunepolicytest dunecommonstandaloneconfiguretest dunecommonstandalonebuildtest
      PROPERTIES LABELS buildsystem
  )
endif()

# test bin/duneproject.py: the template engine, and that the generated projects
# configure, build, and pass their tests
if(Python3_Interpreter_FOUND AND Python3_VERSION VERSION_GREATER_EQUAL 3.11)
  set(_duneproject_test ${CMAKE_CURRENT_SOURCE_DIR}/duneproject/check_duneproject.py)
  set(_duneproject_args
    --duneproject ${PROJECT_SOURCE_DIR}/bin/duneproject.py
    --output-root ${CMAKE_CURRENT_BINARY_DIR}/duneproject
    --dune-common-dir ${PROJECT_BINARY_DIR}
    --generator ${CMAKE_GENERATOR}
    --cxx ${CMAKE_CXX_COMPILER}
    --cmake ${CMAKE_COMMAND}
    --ctest ${CMAKE_CTEST_COMMAND})
  if(MPI_C_FOUND)
    list(APPEND _duneproject_args --expect-mpi)
  endif()
  add_test(NAME duneprojectenginetest
    COMMAND ${Python3_EXECUTABLE} ${_duneproject_test} ${_duneproject_args} engine)
  set_tests_properties(duneprojectenginetest PROPERTIES LABELS buildsystem)
  foreach(_variant app lib lib-header-only lib-all lib-license)
    add_test(NAME duneproject-${_variant}-test
      COMMAND ${Python3_EXECUTABLE} ${_duneproject_test} ${_duneproject_args} project ${_variant})
    set_tests_properties(duneproject-${_variant}-test PROPERTIES
      LABELS buildsystem
      TIMEOUT 600)
  endforeach()
endif()
