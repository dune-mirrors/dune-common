add_subdirectory(dune)
add_subdirectory(test)

# Install the Python package dune.{{ module.python_package }} into the Dune
# Python environment. A setup.py is generated if none is present.
dune_python_configure_bindings(
  PATH "."
  CMAKE_METADATA_FLAGS DUNE_OPTS_FILE)
