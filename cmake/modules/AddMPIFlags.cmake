# SPDX-FileCopyrightInfo: Copyright © DUNE Project contributors, see file LICENSE.md in module root
# SPDX-License-Identifier: LicenseRef-GPL-2.0-only-with-DUNE-exception

#[=======================================================================[.rst:
AddMPIFlags
-----------

Helpers for using MPI from DUNE targets.

.. cmake:command:: add_dune_mpi_flags

  Link the given targets against the MPI library and add the compile
  definition ``HAVE_MPI=1`` and the definitions used by DUNE to disable the
  deprecated MPI C++ bindings.

  DUNE intentionally uses the C MPI interface for C++ targets to avoid ABI
  problems with vendor-specific MPI C++ bindings. The targets are linked
  against ``MPI::MPI_C`` if the ``C`` component of MPI was found, as in DUNE
  modules. Otherwise, they are linked against ``MPI::MPI_CXX``, which provides
  the same interface for C++ code and does not need the C language.

  MPI must be searched before this module is included. In a CMake project
  that does not use ``dune_project()``, e.g.:

  .. code-block:: cmake

    find_package(dune-common REQUIRED)
    set(MPI_CXX_SKIP_MPICXX ON)
    find_package(MPI 3.0 COMPONENTS CXX)
    include(AddMPIFlags)
    add_dune_mpi_flags(myapp)

  .. versionchanged:: 2.12
    The module can be included without ``dune_project()``, and
    ``MPI::MPI_CXX`` is used if ``MPI::MPI_C`` is not available.

  .. code-block:: cmake

    add_dune_mpi_flags([SOURCE_ONLY] [OBJECT] <target> [<target>...])

  ``SOURCE_ONLY``
    Accepted for compatibility and ignored.

  ``OBJECT``
    Accepted for compatibility and ignored.

  ``targets``
    One or more existing targets to configure.

#]=======================================================================]

include_guard(GLOBAL)

include(DuneEnableAllPackages)
include(FeatureSummary)

# text for feature summary
set_package_properties("MPI" PROPERTIES
  DESCRIPTION "Message Passing Interface library"
  PURPOSE "Parallel programming on multiple processors")

# The MPI C interface is used from C++. Projects that do not enable the C
# language can provide it through the CXX component.
if(TARGET MPI::MPI_C)
  set(DUNE_MPI_TARGET MPI::MPI_C)
elseif(TARGET MPI::MPI_CXX)
  set(DUNE_MPI_TARGET MPI::MPI_CXX)
endif()

# guards that prevent mpi.h from including the MPI C++ bindings
set(DUNE_MPI_COMPILE_DEFINITIONS
  HAVE_MPI=1 MPICH_SKIP_MPICXX=1 OMPI_SKIP_MPICXX=1 MPI_NO_CPPBIND=1 MPIPP_H _MPICC_H)

if(DUNE_MPI_TARGET)
  set(HAVE_MPI TRUE)

  dune_register_package_flags(
    COMPILE_DEFINITIONS "${DUNE_MPI_COMPILE_DEFINITIONS}"
    LIBRARIES ${DUNE_MPI_TARGET})
endif()

# adds MPI flags to the targets
function(add_dune_mpi_flags)
  cmake_parse_arguments(ADD_MPI "SOURCE_ONLY;OBJECT" "" "" ${ARGN}) # ignored
  set(targets ${ADD_MPI_UNPARSED_ARGUMENTS})

  if(DUNE_MPI_TARGET)
    foreach(target ${targets})
      target_link_libraries(${target} PUBLIC ${DUNE_MPI_TARGET})
      target_compile_definitions(${target} PUBLIC ${DUNE_MPI_COMPILE_DEFINITIONS})
    endforeach(target)
  endif()
endfunction(add_dune_mpi_flags)
