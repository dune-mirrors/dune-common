# {{ module.name }}

{{ description }}

## Building

{% if kind == "app" %}
{{ module.name }} is a CMake project using the [Dune](https://www.dune-project.org)
modules {{ depends_names | join(", ") }}. It can be built like a Dune module with
dunecontrol, or like any other CMake project.
{% else %}
{{ module.name }} is a [Dune](https://www.dune-project.org) module. It depends on
{{ depends_names | join(", ") }}.
{% endif %}

### With dunecontrol

Put this directory next to the other Dune modules (or add its parent directory
to the `DUNE_CONTROL_PATH` environment variable) and run

```sh
dunecontrol --opts=my.opts --only={{ module.name }} all
```

`my.opts` sets the options for CMake, for example

```sh
CMAKE_FLAGS="-DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++"
```

### With CMake

Tell CMake where to find the build (or install) directories of the
dependencies, e.g.

```sh
cmake -S . -B build -DCMAKE_PREFIX_PATH="/path/to/dune-common/build;..."
cmake --build build
```

{% if kind == "app" %}
Then run the program:

```sh
./build/{{ module.name }}
```
{% else %}
{% if plugins.tests %}
Then build and run the tests:

```sh
cmake --build build --target build_tests
ctest --test-dir build
```
{% endif %}

## Using {{ module.name }} in another module

Add `{{ module.name }}` to the `Depends:` line of the `dune.module` file of your
module, and link your targets against the library target:

```cmake
target_link_libraries(my-target PRIVATE Dune::{{ module.export_name }})
```

Headers are included as `#include <{{ module.include_dir }}/example.hh>`.
{% endif %}
{{ slots.readme }}
