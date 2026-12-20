{% if not header_only %}
target_sources({{ module.target }} PRIVATE
  example.cc)

{% endif %}
install(FILES
  example.hh
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/{{ module.include_dir }})
{{ slots.lib_subdirs }}
