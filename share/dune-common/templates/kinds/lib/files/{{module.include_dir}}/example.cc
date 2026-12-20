{% if not header_only %}
#include <{{ module.name }}-config.hh> // {{ module.macro }}_VERSION

#include <{{ module.include_dir }}/example.hh>

namespace {{ module.namespace }} {

std::string version ()
{
  return {{ module.macro }}_VERSION;
}

} // end namespace {{ module.namespace }}
{% endif %}
