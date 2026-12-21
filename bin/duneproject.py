#!/usr/bin/env python3
# SPDX-FileCopyrightInfo: Copyright © DUNE Project contributors, see file LICENSE.md in module root
# SPDX-License-Identifier: LicenseRef-GPL-2.0-only-with-DUNE-exception

"""Create a new Dune module from a template.

This script is a stand-alone user tool. It only needs the Python (>= 3.11)
standard library: neither the Dune Python bindings nor any third-party package
must be installed.

A project is composed of a *base template* for the project kind (``app`` or
``lib``) and a set of *plugins* (``tests``, ``python``, ``docs``, ...). Both are
plain directory trees of template files in ``share/dune-common/templates``. The
template files use a small subset of the Jinja2 syntax, see ``Template`` below.

Examples::

    duneproject.py                                    # interactive
    duneproject.py app dune-myapp --depends dune-grid
    duneproject.py lib dune-foo-bar --depends "dune-grid dune-istl" --with python
    duneproject.py lib dune-foo --header-only --without docs --no-input
"""

import argparse
import datetime
import fnmatch
import os
import re
import shutil
import subprocess
import sys

if sys.version_info < (3, 11):
    sys.exit("duneproject.py requires Python >= 3.11")

import tomllib

TEMPLATE_FORMAT = 1
ANSWERS_FILE = ".duneproject.toml"


class TemplateError(Exception):
    pass


# ---------------------------------------------------------------------------
# A minimal Jinja2-compatible template engine
# ---------------------------------------------------------------------------
#
# Supported syntax:
#   {{ expr }}, {{ expr | filter | filter(arg) }}
#   {% if expr %} ... {% elif expr %} ... {% else %} ... {% endif %}
#   {% for name in expr %} ... {% endfor %}     (with loop.first/last/index)
#   {# comment #}
#   {% include expr %}   (a file relative to the template directory)
# Expressions: dotted names, subscripts a[b], string/int literals, (), not,
# and, or, ==, !=, in, not in. Undefined names are an error.
#
# Whitespace control (like Jinja's trim_blocks + lstrip_blocks): a line that
# contains only a {% ... %} tag or a comment is removed completely. A line that
# contains only a {{ ... }} expression is indented as a whole, and removed if
# the expression is empty; this is used for slots.

_NOBRACE = r"(?:(?!%s)[^\n])*?"
_TOKEN_RE = re.compile(
    r"(?P<lineblock>^[ \t]*\{%%\s*(?P<lb>%s)\s*%%\}[ \t]*(?:\n|\Z))"
    r"|(?P<linecomment>^[ \t]*\{#%s#\}[ \t]*(?:\n|\Z))"
    r"|(?P<lineexpr>^(?P<indent>[ \t]*)\{\{\s*(?P<le>%s)\s*\}\}[ \t]*(?:\n|\Z))"
    r"|(?P<block>\{%%\s*(?P<b>%s)\s*%%\})"
    r"|(?P<comment>\{#%s#\})"
    r"|(?P<expr>\{\{\s*(?P<e>%s)\s*\}\})"
    % (_NOBRACE % "%\\}", _NOBRACE % "#\\}", _NOBRACE % "\\}\\}",
       _NOBRACE % "%\\}", _NOBRACE % "#\\}", _NOBRACE % "\\}\\}"),
    re.M)

_EXPR_TOKEN_RE = re.compile(
    r"\s*(?:(?P<str>\"[^\"]*\"|'[^']*')|(?P<num>\d+)"
    r"|(?P<name>[A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_][A-Za-z_0-9]*)*)"
    r"|(?P<op>==|!=|\(|\)|\[|\]|\.|\||,))")


def _filter_join(value, sep=""):
    return sep.join(str(v) for v in value)


TESTS = {
    "in": lambda v, container: v in container,
}


def _filter_select(value, test, *args, negate=False):
    if test not in TESTS:
        raise TemplateError(f"unknown test '{test}'")
    return [v for v in value if bool(TESTS[test](v, *args)) != negate]


FILTERS = {
    "upper": lambda v: str(v).upper(),
    "lower": lambda v: str(v).lower(),
    "join": _filter_join,
    "list": list,
    "format": lambda fmt, *args: str(fmt) % args,
    # select/reject(test, arg): the items for which the test is true/false
    "select": _filter_select,
    "reject": lambda value, test, *args: _filter_select(value, test, *args, negate=True),
}


class _Expr:
    """Parse and evaluate one template expression."""

    def __init__(self, source, where):
        self.where = where
        self.tokens = []
        pos = 0
        source = source.strip()
        while pos < len(source):
            m = _EXPR_TOKEN_RE.match(source, pos)
            if not m or m.end() == pos:
                raise TemplateError(f"{where}: cannot parse expression '{source}'")
            pos = m.end()
            kind = m.lastgroup
            self.tokens.append((kind, m.group(kind)))
        self.pos = 0
        self.tree = self._parse_filtered()
        if self.pos != len(self.tokens):
            raise TemplateError(f"{where}: unexpected tokens in '{source}'")

    # recursive descent parser producing nested tuples
    def _peek(self, *values):
        if self.pos < len(self.tokens):
            kind, value = self.tokens[self.pos]
            if not values or value in values:
                return value
        return None

    def _next(self):
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def _parse_filtered(self):
        node = self._parse_or()
        while self._peek("|"):
            self._next()
            kind, name = self._next()
            if name not in FILTERS:
                raise TemplateError(f"{self.where}: unknown filter '{name}'")
            args = []
            if self._peek("("):
                self._next()
                while not self._peek(")"):
                    args.append(self._parse_or())
                    if self._peek(","):
                        self._next()
                self._next()
            node = ("filter", name, node, args)
        return node

    def _parse_or(self):
        node = self._parse_and()
        while self._peek("or"):
            self._next()
            node = ("or", node, self._parse_and())
        return node

    def _parse_and(self):
        node = self._parse_not()
        while self._peek("and"):
            self._next()
            node = ("and", node, self._parse_not())
        return node

    def _parse_not(self):
        if self._peek("not"):
            self._next()
            return ("not", self._parse_not())
        return self._parse_cmp()

    def _parse_cmp(self):
        node = self._parse_atom()
        if self._peek("==", "!=", "in"):
            op = self._next()[1]
            return (op, node, self._parse_atom())
        if self._peek("not") and self.pos + 1 < len(self.tokens) \
                and self.tokens[self.pos + 1][1] == "in":
            self.pos += 2
            return ("not", ("in", node, self._parse_atom()))
        return node

    def _parse_atom(self):
        node = self._parse_primary()
        while self._peek("[", "."):
            if self._next()[1] == "[":
                node = ("item", node, self._parse_or())
                if not self._peek("]"):
                    raise TemplateError(f"{self.where}: expected ']'")
                self._next()
            else:
                if self.pos >= len(self.tokens) or self.tokens[self.pos][0] != "name":
                    raise TemplateError(f"{self.where}: expected a name after '.'")
                for part in self._next()[1].split("."):
                    node = ("item", node, ("const", part))
        return node

    def _parse_primary(self):
        if self.pos >= len(self.tokens):
            raise TemplateError(f"{self.where}: incomplete expression")
        kind, value = self._next()
        if value == "(":
            node = self._parse_or()
            self._next()
            return node
        if kind == "str":
            return ("const", value[1:-1])
        if kind == "num":
            return ("const", int(value))
        if kind == "name":
            if value in ("true", "True"):
                return ("const", True)
            if value in ("false", "False"):
                return ("const", False)
            return ("name", value)
        raise TemplateError(f"{self.where}: unexpected '{value}'")

    def __call__(self, ctx):
        return self._eval(self.tree, ctx)

    def _eval(self, node, ctx):
        op = node[0]
        if op == "const":
            return node[1]
        if op == "name":
            value = ctx
            for part in node[1].split("."):
                try:
                    value = value[part]
                except (KeyError, TypeError):
                    raise TemplateError(f"{self.where}: undefined variable '{node[1]}'") from None
            return value
        if op == "item":
            container, key = self._eval(node[1], ctx), self._eval(node[2], ctx)
            try:
                return container[key]
            except (KeyError, IndexError, TypeError):
                raise TemplateError(f"{self.where}: no entry '{key}'") from None
        if op == "not":
            return not self._eval(node[1], ctx)
        if op == "and":
            return self._eval(node[1], ctx) and self._eval(node[2], ctx)
        if op == "or":
            return self._eval(node[1], ctx) or self._eval(node[2], ctx)
        if op == "==":
            return self._eval(node[1], ctx) == self._eval(node[2], ctx)
        if op == "!=":
            return self._eval(node[1], ctx) != self._eval(node[2], ctx)
        if op == "in":
            return self._eval(node[1], ctx) in self._eval(node[2], ctx)
        if op == "filter":
            args = [self._eval(a, ctx) for a in node[3]]
            return FILTERS[node[1]](self._eval(node[2], ctx), *args)
        raise AssertionError(op)


class Template:
    """A parsed template that can be rendered with a context dictionary."""

    def __init__(self, source, name="<string>"):
        self.name = name
        self.body = self._parse(source)

    def _where(self, source, pos):
        return f"{self.name}:{source.count(chr(10), 0, pos) + 1}"

    def _parse(self, source):
        root = []
        stack = [("root", root, None)]   # (kind, current body, node)
        pos = 0
        for m in _TOKEN_RE.finditer(source):
            if m.start() > pos:
                stack[-1][1].append(("text", source[pos:m.start()]))
            pos = m.end()
            where = self._where(source, m.start())
            if m.group("lineexpr") is not None:
                stack[-1][1].append(("lineexpr", m.group("indent"), _Expr(m.group("le"), where),
                                     m.group("lineexpr").endswith("\n")))
            elif m.group("expr") is not None:
                stack[-1][1].append(("expr", _Expr(m.group("e"), where)))
            elif m.group("linecomment") is not None or m.group("comment") is not None:
                continue
            else:
                tag = m.group("lb") if m.group("lineblock") is not None else m.group("b")
                self._block(tag.strip(), stack, where)
        if pos < len(source):
            stack[-1][1].append(("text", source[pos:]))
        if len(stack) != 1:
            raise TemplateError(f"{self.name}: unclosed '{{% {stack[-1][0]} %}}'")
        return root

    def _block(self, tag, stack, where):
        word, _, rest = tag.partition(" ")
        if word == "if":
            node = ["if", [(_Expr(rest, where), [])], None]
            stack[-1][1].append(node)
            stack.append(("if", node[1][0][1], node))
        elif word in ("elif", "else"):
            if stack[-1][0] != "if":
                raise TemplateError(f"{where}: '{word}' without 'if'")
            _, _, node = stack.pop()
            if word == "elif":
                node[1].append((_Expr(rest, where), []))
                body = node[1][-1][1]
            else:
                node[2] = []
                body = node[2]
            stack.append(("if", body, node))
        elif word == "endif":
            if stack[-1][0] != "if":
                raise TemplateError(f"{where}: 'endif' without 'if'")
            stack.pop()
        elif word == "for":
            m = re.fullmatch(r"([A-Za-z_][A-Za-z_0-9]*)\s+in\s+(.+)", rest.strip())
            if not m:
                raise TemplateError(f"{where}: invalid for loop '{tag}'")
            node = ["for", m.group(1), _Expr(m.group(2), where), []]
            stack[-1][1].append(node)
            stack.append(("for", node[3], node))
        elif word == "include":
            stack[-1][1].append(("include", _Expr(rest, where), where))
        elif word == "endfor":
            if stack[-1][0] != "for":
                raise TemplateError(f"{where}: 'endfor' without 'for'")
            stack.pop()
        else:
            raise TemplateError(f"{where}: unknown tag '{word}'")

    def render(self, ctx):
        out = []
        self._render(self.body, ctx, out)
        return "".join(out)

    def _render(self, body, ctx, out):
        for node in body:
            kind = node[0]
            if kind == "text":
                out.append(node[1])
            elif kind == "expr":
                out.append(_to_str(node[1](ctx)))
            elif kind == "lineexpr":
                value = _to_str(node[2](ctx)).strip("\n")
                if value.strip():
                    indent = node[1]
                    out.append("\n".join(indent + l if l.strip() else l
                                         for l in value.split("\n")) + "\n" * node[3])
            elif kind == "if":
                for cond, branch in node[1]:
                    if cond(ctx):
                        self._render(branch, ctx, out)
                        break
                else:
                    if node[2] is not None:
                        self._render(node[2], ctx, out)
            elif kind == "for":
                items = list(node[2](ctx))
                for i, item in enumerate(items):
                    local = dict(ctx)
                    local[node[1]] = item
                    local["loop"] = {"index": i + 1, "first": i == 0,
                                     "last": i == len(items) - 1}
                    self._render(node[3], local, out)
            elif kind == "include":
                out.append(include_template(_to_str(node[1](ctx)), ctx, node[2]))


def include_template(name, ctx, where):
    """Render the template file `name`, relative to the template directory
    given by the context entry _template_dir."""
    base = ctx.get("_template_dir")
    if not base:
        raise TemplateError(f"{where}: include without a template directory")
    path = os.path.normpath(os.path.join(base, name))
    if os.path.commonpath([os.path.abspath(base), os.path.abspath(path)]) != os.path.abspath(base):
        raise TemplateError(f"{where}: include '{name}' is outside the template directory")
    if not os.path.isfile(path):
        raise TemplateError(f"{where}: include file '{name}' not found")
    with open(path, encoding="utf-8") as f:
        return Template(f.read(), name).render(ctx)


class Defaulted(dict):
    """A dict whose missing entries have a default value (used for slots and plugins)."""

    def __init__(self, default, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.default = default

    def __missing__(self, key):
        return self.default


def _to_str(value):
    if value is None or value is False:
        return ""
    return str(value)


def render_string(source, ctx, name="<string>"):
    return Template(source, name).render(ctx)


# ---------------------------------------------------------------------------
# Module names and derived identifiers
# ---------------------------------------------------------------------------

NAME_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*")
LAYOUTS = ("split", "joined", "hyphen")


def _cap(s):
    return s[:1].upper() + s[1:]


def module_names(name, layout="split"):
    """Derive all identifiers used by the templates from the module name.

    For the module ``dune-foo-bar`` and the default layout ``split``:
    include dir ``dune/foo/bar``, namespace ``Dune::Foo::Bar``, macro prefix
    ``DUNE_FOO_BAR``, library target ``dunefoobar``, export ``Dune::FooBar``,
    Python package ``dune.foo_bar``.
    """
    if not NAME_RE.fullmatch(name):
        raise ValueError(
            f"Invalid module name '{name}': use letters and digits separated by "
            "single hyphens, starting with a letter (e.g. dune-foo-bar)")
    parts = name.split("-")
    if parts[0].lower() == "dune" and len(parts) > 1:
        prefix, rest = [parts[0].lower()], parts[1:]
    else:
        prefix, rest = [], parts
    if layout == "split":
        include_dir = "/".join(prefix + rest)
        namespace = "::".join(["Dune"] * bool(prefix) + [_cap(p) for p in rest])
    elif layout == "joined":
        include_dir = "/".join(prefix + ["".join(rest)])
        namespace = "::".join(["Dune"] * bool(prefix) + ["".join(_cap(p) for p in rest)])
    elif layout == "hyphen":
        include_dir = "/".join(prefix + ["-".join(rest)])
        namespace = "::".join(["Dune"] * bool(prefix) + ["".join(_cap(p) for p in rest)])
    else:
        raise ValueError(f"Unknown layout '{layout}', use one of {', '.join(LAYOUTS)}")
    macro = name.upper().replace("-", "_")
    return {
        "name": name,
        "short": "-".join(rest),
        "include_dir": include_dir,
        "namespace": namespace,
        "macro": macro,
        "target": name.replace("-", "").lower(),
        "export_name": "".join(_cap(p) for p in rest),
        "camel": "".join(_cap(p) for p in parts),
        "python_package": "_".join(rest).lower(),
    }


# ---------------------------------------------------------------------------
# Discovery of existing Dune modules (DUNE_CONTROL_PATH)
# ---------------------------------------------------------------------------

def parse_dune_module(path):
    """Read the key/value pairs of a dune.module file."""
    data = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if ":" in line:
                key, value = line.split(":", 1)
                data[key.strip().lower()] = value.strip()
    return data


def control_path():
    """The directories searched for modules, as dunecontrol does."""
    env = os.environ.get("DUNE_CONTROL_PATH")
    if env:
        return [p for p in env.split(":") if p]
    paths = ["."]
    here = os.path.dirname(os.path.realpath(__file__))
    for lib in ("lib", "lib64", "lib32"):
        paths.append(os.path.join(here, "..", lib, "dunecontrol"))
    return paths


def own_dune_common():
    """The dune.module of the dune-common this script belongs to (source or installed)."""
    here = os.path.dirname(os.path.realpath(__file__))
    for candidate in (os.path.join(here, "..", "dune.module"),
                      os.path.join(here, "..", "lib", "dunecontrol", "dune-common", "dune.module")):
        if os.path.isfile(candidate):
            return os.path.normpath(candidate)
    return None


def find_modules(paths=None):
    """Return a dict mapping module names to their directory."""
    modules = {}
    if paths is None:
        paths = control_path()
        if own_dune_common():
            paths.append(own_dune_common())
    for base in paths:
        if os.path.isfile(base) and os.path.basename(base) == "dune.module":
            candidates = [base]
        elif os.path.isdir(base):
            candidates = []
            for root, dirs, files in os.walk(base):
                dirs[:] = [d for d in dirs if not d.startswith(".")
                           and not d.startswith("build")]
                if "dune.module" in files:
                    candidates.append(os.path.join(root, "dune.module"))
                    dirs[:] = []
        else:
            continue
        for f in candidates:
            name = parse_dune_module(f).get("module")
            if name and name != "dune-py":
                modules.setdefault(name, os.path.dirname(os.path.abspath(f)))
    return modules


def split_dependencies(text):
    """Split 'dune-grid (>= 2.10) dune-istl' into [(name, constraint), ...]."""
    deps = []
    for m in re.finditer(r"([A-Za-z0-9_-]+)\s*(\([^)]*\))?", text or ""):
        deps.append((m.group(1), (m.group(2) or "").strip()))
    return deps


# ---------------------------------------------------------------------------
# Templates and plugins
# ---------------------------------------------------------------------------

def default_template_dir():
    here = os.path.dirname(os.path.realpath(__file__))
    for candidate in (os.path.join(here, "..", "share", "dune-common", "templates"),):
        if os.path.isfile(os.path.join(candidate, "templates.toml")):
            return os.path.normpath(candidate)
    return None


class Component:
    """A base template or a plugin: a manifest and a tree of template files."""

    def __init__(self, path):
        self.path = path
        manifest = os.path.join(path, "manifest.toml")
        with open(manifest, "rb") as f:
            data = tomllib.load(f)
        self.name = data.get("name", os.path.basename(path))
        self.description = data.get("description", "")
        self.kinds = data.get("kinds", [])
        self.default = data.get("default", [])        # kinds where it is on by default
        self.requires = data.get("requires", [])
        self.slots = data.get("slots", {})
        self.post = data.get("post", [])
        self.context = data.get("context", {})    # data tables added to the context
        self.notes = data.get("notes", [])        # templates of messages shown at the end
        # options of a plugin: [options.<name>] with help, prompt, default (a
        # template), suggestions, and pattern (a regular expression for the value)
        self.options = data.get("options", {})
        self.header = data.get("header")          # license header added to all files
        self.files_dir = os.path.join(path, "files")

    def files(self):
        if not os.path.isdir(self.files_dir):
            return
        for root, dirs, files in os.walk(self.files_dir):
            dirs.sort()
            for f in sorted(files):
                full = os.path.join(root, f)
                yield os.path.relpath(full, self.files_dir), full


class TemplateSet:
    def __init__(self, path):
        self.path = path
        with open(os.path.join(path, "templates.toml"), "rb") as f:
            data = tomllib.load(f)
        if data.get("format", 1) > TEMPLATE_FORMAT:
            raise TemplateError(f"{path}: template format {data['format']} is too new")
        self.version = data.get("version", "")
        self.kinds = {}
        self.plugins = {}
        common = os.path.join(path, "common")
        self.common = Component(common) if os.path.isdir(common) else None
        for d in sorted(os.listdir(os.path.join(path, "kinds"))):
            self.kinds[d] = Component(os.path.join(path, "kinds", d))
        plugin_dir = os.path.join(path, "plugins")
        if os.path.isdir(plugin_dir):
            for d in sorted(os.listdir(plugin_dir)):
                self.plugins[d] = Component(os.path.join(plugin_dir, d))
        seen = {}
        for p, c in self.plugins.items():
            for name in c.options:
                if name in seen:
                    raise TemplateError(f"option '{name}' is defined by the plugins "
                                        f"'{seen[name]}' and '{p}'")
                seen[name] = p
        self.plugin_order = data.get("plugin_order", sorted(self.plugins))

    def select_plugins(self, kind, enable=(), disable=()):
        unknown = (set(enable) | set(disable)) - set(self.plugins)
        if unknown:
            raise ValueError(f"Unknown plugin(s): {', '.join(sorted(unknown))}. "
                             f"Available: {', '.join(self.plugins)}")
        selected = {p for p, c in self.plugins.items() if kind in c.default}
        selected |= set(enable)
        selected -= set(disable)
        for p in sorted(selected):
            c = self.plugins[p]
            if kind not in c.kinds:
                raise ValueError(f"Plugin '{p}' is not available for projects of kind '{kind}'")
            for r in c.requires:
                if r not in selected:
                    raise ValueError(f"Plugin '{p}' requires plugin '{r}'")
        return [p for p in self.plugin_order if p in selected]


# ---------------------------------------------------------------------------
# Rendering a project
# ---------------------------------------------------------------------------

def cmake_string(text):
    """Quote text as a CMake quoted argument (no variable or escape expansion)."""
    return '"' + re.sub(r'([\\"$])', r'\\\1', text) + '"'


def cmake_version(version):
    """The numeric part of a Dune version, e.g. 2.12 for 2.12-git, as accepted by
    project(VERSION). Empty if the version does not start with a number."""
    m = re.match(r"\d+(?:\.\d+){0,3}", version)
    return m.group(0) if m else ""


def dependency_order(names, known):
    """All modules needed to build a module with the direct dependencies `names`,
    in build order: dependencies before the modules that need them.

    The required dependencies of each module are read from the dune.module files
    of the modules found locally (`known` maps names to directories). Modules
    that are not found are kept in the given order, without their dependencies.
    """
    order, visiting = [], set()

    def visit(name):
        if name in order or name in visiting:
            return
        visiting.add(name)
        if name in known:
            info = parse_dune_module(os.path.join(known[name], "dune.module"))
            for dep, _ in split_dependencies(info.get("depends", "")):
                visit(dep)
        visiting.discard(name)
        order.append(name)

    for name in names:
        visit(name)
    return order


def build_context(answers, plugins, known=None):
    names = module_names(answers["name"], answers["layout"])
    depends = split_dependencies(answers["depends"])
    suggests = split_dependencies(answers["suggests"])
    return {
        "kind": answers["kind"],
        "module": names,
        "version": answers["version"],
        "maintainer": answers["maintainer"],
        "author": answers["author"],
        "description": answers["description"] or f"{answers['name']} module",
        "url": answers["url"],
        "header_only": answers["header_only"],
        "year": datetime.date.today().year,
        "depends": [{"name": n, "constraint": c} for n, c in depends],
        "suggests": [{"name": n, "constraint": c} for n, c in suggests],
        "depends_names": [n for n, c in depends],
        "suggests_names": [n for n, c in suggests],
        # all required and suggested modules, with the required dependencies of
        # the modules found locally, in build order
        "dependency_order": dependency_order([n for n, c in depends + suggests], known or {}),
        # helpers that would otherwise clash with CMake's ${...} syntax
        "depends_line": " ".join(f"{n} {c}".strip() for n, c in depends),
        "suggests_line": " ".join(f"{n} {c}".strip() for n, c in suggests),
        "dep_libraries": " ".join(f"${{{n}_LIBRARIES}}" for n, c in depends),
        "cmake_version": cmake_version(answers["version"]),
        "cmake_description": cmake_string(
            answers["description"] or f"{answers['name']} module"),
        "cmake_url": cmake_string(answers["url"]),
        "plugins": Defaulted(False, {p: True for p in plugins}),
        "slots": Defaulted(""),
    }


def join_slot(values):
    """Join the contributions to a slot: blocks of several lines are separated
    by an empty line, single lines (e.g. add_subdirectory calls) are not."""
    out = values[0]
    for prev, value in zip(values, values[1:]):
        out += ("\n\n" if "\n" in prev or "\n" in value else "\n") + value
    return out


def render_project(tset, answers, plugins, known=None):
    """Return a dict mapping relative output paths to file contents."""
    ctx = build_context(answers, plugins, known)
    ctx["_template_dir"] = tset.path
    components = ([tset.common] if tset.common else []) + [tset.kinds[answers["kind"]]] \
        + [tset.plugins[p] for p in plugins]

    # option values, from the answers or the default. The answers are updated,
    # so that the answers file contains the values used.
    for comp in components:
        for name, value in option_values(comp, answers, ctx).items():
            if name in ctx:
                raise TemplateError(f"{comp.name}: option '{name}' is already defined")
            ctx[name] = answers[name] = value

    # data tables of the components, e.g. a list of known module URLs
    for comp in components:
        for key, value in comp.context.items():
            if key in ctx:
                raise TemplateError(f"{comp.name}: context entry '{key}' is already defined")
            ctx[key] = value

    # collect the slot contributions of all plugins first
    slots = {}
    for comp in components:
        for slot, text in comp.slots.items():
            value = render_string(text, ctx, f"{comp.name}:slots.{slot}").strip("\n")
            if value:
                slots.setdefault(slot, []).append(value)
    ctx["slots"] = Defaulted("", {k: join_slot(v) for k, v in slots.items()})

    out = {}
    for comp in components:
        for rel, full in comp.files():
            target = render_string(rel.replace(os.sep, "/"), ctx, f"{comp.name}:{rel}")
            target = os.path.normpath(target)
            # an optional .jinja suffix is removed. It is required for files
            # that must not appear under their real name in the template tree,
            # e.g. dune.module, which dunecontrol would find as a module.
            if target.endswith(".jinja"):
                target = target[:-len(".jinja")]
            if target.startswith("..") or os.path.isabs(target):
                raise TemplateError(f"{comp.name}:{rel}: path leaves the project directory")
            with open(full, encoding="utf-8") as f:
                content = Template(f.read(), f"{comp.name}:{rel}").render(ctx)
            # a template that renders to nothing is not created
            if not content.strip():
                continue
            content = re.sub(r"\n{3,}", "\n\n", content)
            content = content.rstrip("\n") + "\n"
            if target in out:
                raise TemplateError(f"{comp.name}:{rel}: file '{target}' is generated twice")
            out[target] = content
    return out, ctx, components


def add_headers(files, ctx, components):
    """Add the license header of a component to all files.

    The header table of a manifest has the entries text (a template), comments
    (file name pattern -> comment style), and exclude (path patterns of files
    without header). A comment style is either a line prefix, e.g. "#", or a
    table with begin, prefix, and end, e.g. {begin = "<!--", end = "-->"}.
    Patterns without '/' are matched against the file name, the others
    against the path. A file without a comment style is an error.
    """
    headers = [c for c in components if c.header]
    if not headers:
        return files
    if len(headers) > 1:
        raise TemplateError("license headers are defined by more than one plugin: "
                            + ", ".join(c.name for c in headers))
    comp = headers[0]
    text = render_string(comp.header["text"], ctx, f"{comp.name}:header").strip("\n")

    def matches(path, pattern):
        return fnmatch.fnmatchcase(path if "/" in pattern else os.path.basename(path), pattern)

    out = {}
    for path, content in files.items():
        if any(matches(path, p) for p in comp.header.get("exclude", [])):
            out[path] = content
            continue
        style = next((s for p, s in comp.header.get("comments", {}).items()
                      if matches(path, p)), None)
        if style is None:
            raise TemplateError(f"{comp.name}: no comment style for the license header "
                                f"of '{path}'; add one or exclude the file")
        if isinstance(style, str):
            style = {"prefix": style}
        lines = [style.get("prefix", "") + (" " if style.get("prefix") and l else "") + l
                 for l in text.split("\n")]
        if style.get("begin"):
            lines.insert(0, style["begin"])
        if style.get("end"):
            lines.append(style["end"])
        header = "\n".join(lines) + "\n"
        # keep a shebang line first
        first = content.split("\n", 1)[0] + "\n" if content.startswith("#!") else ""
        rest = content[len(first):]
        out[path] = first + header + ("" if rest.startswith("\n") else "\n") + rest
    return out


def option_default(comp, name, ctx):
    opt = comp.options[name]
    return render_string(str(opt.get("default", "")), ctx, f"{comp.name}:options.{name}")


def check_option(comp, name, value):
    """An error message if the value does not match the pattern of the option."""
    pattern = comp.options[name].get("pattern")
    if pattern and not re.fullmatch(pattern, value):
        return f"invalid value '{value}' for option '{name}' of plugin '{comp.name}'"
    return None


def option_values(comp, answers, ctx):
    values = {}
    for name in comp.options:
        value = answers.get(name)
        if value is None or value == "":
            value = option_default(comp, name, ctx)
        err = check_option(comp, name, value)
        if err:
            raise ValueError(err)
        values[name] = value
    return values


def render_notes(components, ctx):
    """The non-empty notes of the components, rendered with the context."""
    notes = []
    for comp in components:
        for i, text in enumerate(comp.notes):
            note = render_string(text, ctx, f"{comp.name}:notes[{i}]").strip()
            if note:
                notes.append(note)
    return notes


def toml_value(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(toml_value(x) for x in v) + "]"
    s = str(v).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{s}"'


def answers_file(tset, answers, plugins):
    lines = ["# Answers used by duneproject.py to create this module.",
             "# Keep this file to allow updating the module from newer templates.",
             f"template_version = {toml_value(tset.version)}",
             f"plugins = {toml_value(plugins)}", "", "[answers]"]
    for k in sorted(answers):
        lines.append(f"{k} = {toml_value(answers[k])}")
    return "\n".join(lines) + "\n"


def run_post_actions(outdir, components, quiet):
    for comp in components:
        for action in comp.post:
            if action == "git-init":
                if shutil.which("git") is None:
                    print("  git not found, skipping 'git init'")
                    continue
                if os.path.isdir(os.path.join(outdir, ".git")):
                    continue
                kwargs = {"cwd": outdir}
                if quiet:
                    kwargs["stdout"] = subprocess.DEVNULL
                subprocess.run(["git", "init", "-q"], check=True, **kwargs)
                subprocess.run(["git", "add", "."], check=True, **kwargs)
                print("  initialized a git repository (files are staged, not committed)")
            else:
                raise TemplateError(f"{comp.name}: unknown post action '{action}'")


# ---------------------------------------------------------------------------
# User interaction
# ---------------------------------------------------------------------------

def user_defaults():
    """Defaults from the user config file and from git."""
    cfg = {}
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    path = os.path.join(base, "dune", "duneproject.toml")
    if os.path.isfile(path):
        with open(path, "rb") as f:
            cfg = tomllib.load(f)
    if shutil.which("git"):
        for key, gitkey in (("maintainer", "user.email"), ("author", "user.name")):
            if key not in cfg:
                r = subprocess.run(["git", "config", "--get", gitkey],
                                   capture_output=True, text=True)
                if r.returncode == 0 and r.stdout.strip():
                    cfg[key] = r.stdout.strip()
    return cfg


def ask(prompt, default=None, validate=None):
    while True:
        suffix = f" [{default}]" if default else ""
        try:
            value = input(f"{prompt}{suffix}: ").strip()
        except EOFError:
            sys.exit("\nAborted.")
        if not value and default is not None:
            value = default
        if validate:
            err = validate(value)
            if err:
                print(f"  {err}")
                continue
        return value


def ask_yes_no(prompt, default=False):
    d = "Y/n" if default else "y/N"
    value = ask(f"{prompt} ({d})", None) or ("y" if default else "n")
    return value.lower().startswith("y")


def validate_name(value):
    try:
        module_names(value)
    except ValueError as e:
        return str(e)
    return None


def check_dependencies(answers, known):
    missing = [n for n, _ in split_dependencies(answers["depends"]) if n not in known]
    return missing


def interactive(args, answers, tset, known):
    print("== Dune project generator ==\n")
    if not answers.get("kind"):
        print("Project kinds:")
        for k, c in tset.kinds.items():
            print(f"  {k:6} {c.description}")
        answers["kind"] = ask("Kind of project", "app",
                              lambda v: None if v in tset.kinds else f"choose one of {', '.join(tset.kinds)}")
    if not answers.get("name"):
        answers["name"] = ask("Name of the new module (e.g. dune-foo)", None, validate_name)
    if answers["name"] in known:
        print(f"  Note: a module '{answers['name']}' already exists in {known[answers['name']]}")
    if args.depends is None:
        if known:
            print("Modules found (DUNE_CONTROL_PATH):\n  " + " ".join(sorted(known)))
        def validate_deps(v):
            missing = [n for n, _ in split_dependencies(v) if known and n not in known]
            return f"unknown module(s): {' '.join(missing)}" if missing else None
        answers["depends"] = ask("Required dependencies (space separated)",
                                 answers["depends"], validate_deps)
    for key, prompt in (("version", "Version"), ("maintainer", "Maintainer e-mail"),
                        ("description", "Short description")):
        if getattr(args, key) is None:
            answers[key] = ask(prompt, answers[key] or None) if key != "description" \
                else ask(prompt, answers[key] or "")
    if args.with_ is None and args.without is None:
        avail = [p for p, c in tset.plugins.items() if answers["kind"] in c.kinds]
        print("Optional features:")
        enable, disable = [], []
        for p in avail:
            c = tset.plugins[p]
            on = ask_yes_no(f"  {p:13} {c.description}", answers["kind"] in c.default)
            (enable if on else disable).append(p)
        args.with_, args.without = ",".join(enable), ",".join(disable)
    if answers["kind"] == "lib" and args.header_only is None:
        answers["header_only"] = ask_yes_no("Header-only library", False)


def ask_options(tset, plugins, answers, args, defaults, known, can_ask):
    """Set the options of the selected plugins in the answers: from the command
    line, the user config file, or asked. Missing values get their default."""
    for p in plugins:
        comp = tset.plugins[p]
        for name, opt in comp.options.items():
            value = getattr(args, "option_" + name, None) or defaults.get(name)
            if value is None and can_ask:
                ctx = build_context(answers, plugins, known)
                if opt.get("suggestions"):
                    print(f"  {opt.get('help', name)}, e.g.: " + ", ".join(opt["suggestions"]))
                value = ask(f"  {opt.get('prompt', name)}", option_default(comp, name, ctx),
                            lambda v: check_option(comp, name, v))
            if value is not None:
                err = check_option(comp, name, value)
                if err:
                    raise ValueError(err)
                answers[name] = value


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def split_list(text):
    return [x for x in re.split(r"[,\s]+", text or "") if x]


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="duneproject.py",
        description="Create a new Dune module from a template.",
        epilog="Without arguments the script asks for all required information.")
    parser.add_argument("kind", nargs="?", help="kind of project: 'app' or 'lib'")
    parser.add_argument("name", nargs="?", help="name of the new module, e.g. dune-foo")
    parser.add_argument("--depends", help="required dependencies, e.g. \"dune-grid dune-istl\"")
    parser.add_argument("--suggests", help="optional dependencies")
    parser.add_argument("--version", help="module version (default: 0.1)")
    parser.add_argument("--maintainer", help="maintainer e-mail (default: from git config)")
    parser.add_argument("--author", help="author (default: from git config)")
    parser.add_argument("--description", help="one line description of the module")
    parser.add_argument("--url", help="project homepage")
    parser.add_argument("--layout", choices=LAYOUTS,
                        help="header directory for dune-foo-bar: dune/foo/bar (split, default), "
                             "dune/foobar (joined), or dune/foo-bar (hyphen)")
    parser.add_argument("--header-only", action="store_const", const=True,
                        help="lib: create an INTERFACE library without compiled sources")
    parser.add_argument("--with", dest="with_", metavar="PLUGINS",
                        help="comma separated plugins to enable in addition to the defaults")
    parser.add_argument("--without", metavar="PLUGINS", help="comma separated plugins to disable")
    parser.add_argument("--template-dir", help="use templates from this directory")
    parser.add_argument("-o", "--output", help="output directory (default: ./<name>)")
    parser.add_argument("--force", action="store_true",
                        help="write into an existing directory, overwriting files")
    parser.add_argument("--dry-run", action="store_true", help="only list the files to create")
    parser.add_argument("-y", "--no-input", action="store_true",
                        help="never ask; use defaults for everything not given")
    parser.add_argument("--no-check", action="store_true",
                        help="do not check that the dependencies can be found")
    parser.add_argument("--list", action="store_true", help="list kinds and plugins and exit")

    # the options of the plugins are command line arguments as well
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--template-dir")
    tdir = pre.parse_known_args(argv)[0].template_dir or default_template_dir()
    tset = TemplateSet(tdir) if tdir and os.path.isdir(tdir) else None
    if tset:
        group = parser.add_argument_group("plugin options")
        for p, c in tset.plugins.items():
            for name, opt in c.options.items():
                group.add_argument("--" + name.replace("_", "-"), dest="option_" + name,
                                   metavar=name.upper(),
                                   help=f"{opt.get('help', name)} (plugin {p})")
    args = parser.parse_args(argv)
    if not tset:
        sys.exit("Cannot find the duneproject templates (share/dune-common/templates).")

    if args.list:
        print("Kinds:")
        for k, c in tset.kinds.items():
            print(f"  {k:14} {c.description}")
        print("Plugins:")
        for p, c in tset.plugins.items():
            default = f" (default for {', '.join(c.default)})" if c.default else ""
            print(f"  {p:14} {c.description} [{', '.join(c.kinds)}]{default}")
        return 0

    defaults = user_defaults()
    answers = {
        "kind": args.kind,
        "name": args.name,
        "depends": args.depends if args.depends is not None else defaults.get("depends", "dune-common"),
        "suggests": args.suggests if args.suggests is not None else defaults.get("suggests", ""),
        "version": args.version or defaults.get("version", "0.1"),
        "maintainer": args.maintainer or defaults.get("maintainer", ""),
        "author": args.author or defaults.get("author", ""),
        "description": args.description or "",
        "url": args.url or defaults.get("url", ""),
        "layout": args.layout or defaults.get("layout", "split"),
        "header_only": bool(args.header_only),
    }
    if args.with_ is None and "with" in defaults:
        args.with_ = ",".join(defaults["with"])
    if args.without is None and "without" in defaults:
        args.without = ",".join(defaults["without"])

    known = {} if args.no_check else find_modules()
    can_ask = not args.no_input and sys.stdin.isatty()
    if can_ask:
        interactive(args, answers, tset, known)
    if not answers["kind"] or not answers["name"]:
        parser.error("kind and name are required with --no-input")
    if answers["kind"] not in tset.kinds:
        parser.error(f"unknown kind '{answers['kind']}', use one of {', '.join(tset.kinds)}")
    err = validate_name(answers["name"])
    if err:
        parser.error(err)
    if answers["kind"] != "lib":
        answers["header_only"] = False
    if not answers["maintainer"]:
        answers["maintainer"] = "nobody@example.org"
        print("Warning: no maintainer given, using 'nobody@example.org'")
    if not args.no_check and known:
        missing = check_dependencies(answers, known)
        if missing:
            sys.exit(f"Error: dependencies not found: {' '.join(missing)}. Set DUNE_CONTROL_PATH "
                     "or use --no-check.")
    try:
        plugins = tset.select_plugins(answers["kind"], split_list(args.with_), split_list(args.without))
        ask_options(tset, plugins, answers, args, defaults, known, can_ask)
        files, ctx, components = render_project(tset, answers, plugins, known)
    except (ValueError, TemplateError) as e:
        sys.exit(f"Error: {e}")
    files[ANSWERS_FILE] = answers_file(tset, answers, plugins)
    try:
        files = add_headers(files, ctx, components)
    except TemplateError as e:
        sys.exit(f"Error: {e}")

    outdir = args.output or answers["name"]
    print(f"\nCreating {answers['kind']} '{answers['name']}' in {outdir}"
          f" (plugins: {', '.join(plugins) or 'none'})")
    if can_ask and not ask_yes_no("Is this correct?", True):
        sys.exit("Aborted.")
    if args.dry_run:
        for f in sorted(files):
            print(f"  {f}")
        return 0
    if os.path.exists(outdir) and os.listdir(outdir) and not args.force:
        sys.exit(f"Error: directory '{outdir}' exists and is not empty (use --force).")
    for rel, content in sorted(files.items()):
        path = os.path.join(outdir, rel)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(content)
        print(f"  {rel}")
    run_post_actions(outdir, components, args.no_input)
    notes = render_notes(components, ctx)
    if notes:
        print("\nNotes:")
        for note in notes:
            print("  - " + note.replace("\n", "\n    "))

    print(f"\nDone. Next steps:\n"
          f"  dunecontrol --only={answers['name']} all\n"
          f"or with plain CMake:\n"
          f"  cmake -S {outdir} -B {outdir}/build -DCMAKE_PREFIX_PATH=<path/to/dune/build/dirs>\n"
          f"  cmake --build {outdir}/build\n"
          f"See {os.path.join(outdir, 'README.md')} for more.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
