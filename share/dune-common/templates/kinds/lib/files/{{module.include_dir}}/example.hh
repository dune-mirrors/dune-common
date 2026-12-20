#ifndef {{ module.macro }}_EXAMPLE_HH
#define {{ module.macro }}_EXAMPLE_HH

#include <string>
{% if header_only %}

#include <{{ module.name }}-config.hh> // {{ module.macro }}_VERSION
{% endif %}

namespace {{ module.namespace }} {

/// \brief Return the version of {{ module.name }}, e.g. "{{ version }}"
{% if header_only %}
inline std::string version ()
{
  return {{ module.macro }}_VERSION;
}
{% else %}
std::string version ();
{% endif %}

/**
 * \brief Return the sum of all entries of a container
 *
 * An example of a function template. It works with any container that
 * provides `begin()`, `end()`, and `value_type`, e.g. `Dune::FieldVector`
 * or `std::vector`.
 */
template <class Container>
typename Container::value_type sum (const Container& container)
{
  typename Container::value_type result = 0;
  for (const auto& entry : container)
    result += entry;
  return result;
}

} // end namespace {{ module.namespace }}

#endif // {{ module.macro }}_EXAMPLE_HH
