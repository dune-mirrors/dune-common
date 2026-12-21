cmake_minimum_required(VERSION 3.25)

# The version, description, and URL repeat those in dune.module
project({{ module.name }}
{% if cmake_version %}
  VERSION {{ cmake_version }}
{% endif %}
  DESCRIPTION {{ cmake_description }}
{% if url %}
  HOMEPAGE_URL {{ cmake_url }}
{% endif %}
  LANGUAGES CXX)

# Find the Dune modules used by this program. Their own dependencies, e.g.
# other Dune modules, are found automatically.
{% for d in depends_names %}
find_package({{ d }} REQUIRED)
{% endfor %}

# MPI is optional. Dune uses the MPI C library from C++, without the C++
# bindings, so only the CXX component is needed.
set(MPI_CXX_SKIP_MPICXX ON)
find_package(MPI 3.0 COMPONENTS CXX)
include(AddMPIFlags)

# Link against the library targets of the modules, e.g. Dune::Grid. They
# carry the include directories, compile definitions, and libraries.
add_executable({{ module.name }} src/{{ module.name }}.cc)
target_link_libraries({{ module.name }} PRIVATE {{ dep_libraries }})
add_dune_mpi_flags({{ module.name }})
{{ slots.cmake_subdirs }}
