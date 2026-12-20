import dune.{{ module.python_package }} as m

assert m.version() != ""
assert m.sum([1.0, 2.0, 3.0]) == 6.0
