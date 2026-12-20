# An example program using the library of this module
add_executable({{ module.name }}-example example.cc)
target_link_libraries({{ module.name }}-example PRIVATE Dune::{{ module.export_name }})
dune_target_enable_all_packages({{ module.name }}-example)
