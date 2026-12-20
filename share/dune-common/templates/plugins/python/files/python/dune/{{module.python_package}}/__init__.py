"""Python bindings of {{ module.name }}."""

# precompiled bindings, see _{{ module.python_package }}.cc
from ._{{ module.python_package }} import version, sum


def sum_jit(container):
    """Return the sum of all entries of a container, e.g. dune.common.FieldVector.

    The C++ function template {{ module.namespace }}::sum is instantiated
    for the C++ type of the argument and compiled when it is used for the
    first time ("just-in-time"). The compiled module is cached in dune-py.
    """
    from dune.generator import algorithm
    return algorithm.run("sum", "{{ module.include_dir }}/example.hh", container)
