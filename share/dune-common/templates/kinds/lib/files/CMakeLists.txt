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

# Find dune-common and include the Dune build-system macros. All other
# dependencies are read from dune.module and found by dune_project().
find_package(dune-common REQUIRED)
{{ slots.cmake_module_path }}
include(DuneMacros)

# Use the current behavior of the Dune build system
dune_policy(SET DP_DEFAULT_INCLUDE_DIRS NEW)
dune_policy(SET DP_TEST_ADD_ALL_FLAGS NEW)
dune_policy(SET DP_SUGGESTED_MODULE_DEPENDENCIES_REQUIRED_DOWNSTREAM NEW)

# Read dune.module and find all required and suggested dependencies
dune_project()

{% if header_only %}
# The header-only library of this module, exported as Dune::{{ module.export_name }}
dune_add_library({{ module.target }} INTERFACE
  EXPORT_NAME {{ module.export_name }}
  LINK_LIBRARIES {{ dep_libraries }})
dune_default_include_directories({{ module.target }} INTERFACE)
{% else %}
# The library of this module, exported as Dune::{{ module.export_name }}.
# Sources are added with target_sources() in the subdirectories.
dune_add_library({{ module.target }}
  EXPORT_NAME {{ module.export_name }}
  LINK_LIBRARIES {{ dep_libraries }})
dune_default_include_directories({{ module.target }} PUBLIC)
{% endif %}

add_subdirectory({{ module.include_dir }})
add_subdirectory(src)
{{ slots.cmake_subdirs }}

# Generate the config headers and the CMake package configuration files
finalize_dune_project()
