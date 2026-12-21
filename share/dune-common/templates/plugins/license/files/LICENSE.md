{% if license not in licenses or not licenses[license].copyright_in_text %}
Copyright © {{ year }} {{ copyright_holder }}, see file AUTHORS.md

{% endif %}
{% if license in licenses %}
{% include "plugins/license/texts/%s.txt" | format(license) %}
{% else %}
{{ module.name }} is licensed under `{{ license }}` (SPDX license identifier).

TODO: add the license text.
{% endif %}
