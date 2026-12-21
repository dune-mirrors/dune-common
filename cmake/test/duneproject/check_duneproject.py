# SPDX-FileCopyrightInfo: Copyright © DUNE Project contributors, see file LICENSE.md in module root
# SPDX-License-Identifier: LicenseRef-GPL-2.0-only-with-DUNE-exception

"""Test bin/duneproject.py: the template engine, and generated projects.

  check_duneproject.py --duneproject <script> engine
  check_duneproject.py --duneproject <script> --output-root <dir> \
      --dune-common-dir <build dir> [--generator G] [--cxx CXX] project <variant>

The second form generates the project variant, then configures and builds it
against the given dune-common build directory, and runs its tests.
"""

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile

VARIANTS = {
    "app": ["app", "dune-testapp"],
    "lib": ["lib", "dune-test-lib"],
    "lib-header-only": ["lib", "dune-test-ho", "--header-only", "--layout", "joined"],
    "lib-all": ["lib", "dune-test-all", "--with", "python,cmake-macros,ci-gitlab",
                "--layout", "hyphen"],
    "lib-license": ["lib", "dune-test-license", "--with", "ci-gitlab,license,reuse,python",
                    "--license", "MIT"],
}


def load(script):
    spec = importlib.util.spec_from_file_location("duneproject", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def test_engine(dp):
    r = dp.render_string
    check(r("a {{ x }} b", {"x": 1}) == "a 1 b", "expression")
    check(r("{{ xs | join(', ') }}", {"xs": ["a", "b"]}) == "a, b", "filter with argument")
    check(r("{{ s | upper }}", {"s": "ab"}) == "AB", "filter")
    tpl = "x\n{% if a and not b %}\nyes\n{% elif b %}\nb\n{% else %}\nno\n{% endif %}\ny\n"
    check(r(tpl, {"a": True, "b": False}) == "x\nyes\ny\n", "if: block lines are removed")
    check(r(tpl, {"a": False, "b": True}) == "x\nb\ny\n", "elif")
    check(r(tpl, {"a": False, "b": False}) == "x\nno\ny\n", "else")
    check(r("{% for i in xs %}{{ i }}{% if not loop.last %},{% endif %}{% endfor %}",
            {"xs": [1, 2, 3]}) == "1,2,3", "for with loop.last")
    check(r("{% if 'b' in xs %}y{% endif %}", {"xs": ["a", "b"]}) == "y", "in")
    check(r("{% if 'c' not in xs %}y{% endif %}", {"xs": ["a"]}) == "y", "not in")
    check(r("a\n  {{ s }}\nb\n", {"s": "1\n2"}) == "a\n  1\n  2\nb\n", "indented slot")
    check(r("a\n  {{ s }}\nb\n", {"s": ""}) == "a\nb\n", "empty slot removes the line")
    check(r("{# comment #}\nx{# c #}\n", {}) == "x\n", "comments")
    check(r("${CMAKE_VAR} @V@", {}) == "${CMAKE_VAR} @V@", "CMake syntax is untouched")
    t = {"a": {"b": [1, 2]}, "k": "a"}
    check(r("{{ t[k]['b'][0] }}", {"t": t, "k": "a"}) == "1", "subscript")
    check(r("{{ t[k].b[1] }}", {"t": t, "k": "a"}) == "2", "subscript and attribute")
    check(r("{{ xs | reject('in', ys) | join(',') }}", {"xs": ["a", "b", "c"], "ys": ["b"]})
          == "a,c", "reject")
    check(r("{{ xs | select('in', ys) | join(',') }}", {"xs": ["a", "b"], "ys": {"b": 1}})
          == "b", "select with a dict")
    check(r("{{ '%s-%s' | format(a, 2) }}", {"a": 1}) == "1-2", "format")
    check(dp.join_slot(["a", "b"]) == "a\nb", "slot lines")
    check(dp.join_slot(["a", "b\nc", "d"]) == "a\n\nb\nc\n\nd", "slot blocks")
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(os.path.join(tmp, "sub"))
        with open(os.path.join(tmp, "sub", "a.txt"), "w") as f:
            f.write("<{{ x }}>\n")
        ctx = {"_template_dir": tmp, "x": 1, "n": "a"}
        check(r("A\n{% include 'sub/%s.txt' | format(n) %}\nB\n", ctx) == "A\n<1>\nB\n",
              "include")
        for bad in ("{% include '../a.txt' %}", "{% include 'sub/b.txt' %}"):
            try:
                r(bad, ctx)
            except dp.TemplateError:
                continue
            raise AssertionError(f"no error for '{bad}'")
    for bad in ("{{ undefined }}", "{% if x %}", "{% endif %}", "{{ x | nofilter }}",
                "{{ x[1] }}", "{{ x[ }}"):
        try:
            r(bad, {"x": 1})
        except dp.TemplateError:
            continue
        raise AssertionError(f"no error for '{bad}'")

    names = dp.module_names("dune-foo-bar")
    check(names["include_dir"] == "dune/foo/bar", "split include dir")
    check(names["namespace"] == "Dune::Foo::Bar", "split namespace")
    check(names["export_name"] == "FooBar", "export name")
    check(names["python_package"] == "foo_bar", "python package")
    check(dp.module_names("dune-foo-bar", "joined")["include_dir"] == "dune/foobar", "joined")
    check(dp.module_names("dune-foo-bar", "hyphen")["include_dir"] == "dune/foo-bar", "hyphen")
    for bad in ("dune.foo", "1abc", "foo--bar", "foo-"):
        try:
            dp.module_names(bad)
        except ValueError:
            continue
        raise AssertionError(f"invalid name '{bad}' accepted")

    # dependency order: required dependencies of found modules come first
    with tempfile.TemporaryDirectory() as tmp:
        for name, deps in (("dune-a", ""), ("dune-b", "dune-a"), ("dune-c", "dune-b dune-a")):
            os.makedirs(os.path.join(tmp, name))
            with open(os.path.join(tmp, name, "dune.module"), "w") as f:
                f.write(f"Module: {name}\nDepends: {deps}\n")
        known = dp.find_modules([tmp])
        check(dp.dependency_order(["dune-c", "dune-x"], known)
              == ["dune-a", "dune-b", "dune-c", "dune-x"], "dependency order")

    # dunecontrol must not find template files as Dune modules
    tdir = dp.default_template_dir()
    for root, dirs, files in os.walk(tdir):
        check("dune.module" not in files, f"{root}/dune.module: name it dune.module.jinja")

    # all variants render without errors, each plugin alone and all together
    tset = dp.TemplateSet(tdir)
    for kind in tset.kinds:
        avail = [p for p in tset.plugins if kind in tset.plugins[p].kinds]
        for selection in [[p] + tset.plugins[p].requires for p in avail] + [avail]:
            answers = dict(kind=kind, name="dune-x-y", depends="dune-common dune-grid",
                           suggests="dune-istl", version="1.0", maintainer="a@b.c",
                           author="", description="", url="", layout="split",
                           header_only=False)
            plugins = tset.select_plugins(kind, selection)
            files, ctx, components = dp.render_project(tset, answers, plugins)
            files = dp.add_headers(files, ctx, components)
            if "reuse" in plugins:
                spdx = "SPDX-License-Identifier: " + ctx["license"]
                for path, content in files.items():
                    check(spdx in content or path == "LICENSE.md" or path.startswith("LICENSES/"),
                          f"{kind}: {path} has no license header")

    # plugin options: defaults, given values, and the pattern
    answers = dict(kind="lib", name="dune-x", depends="dune-common", suggests="", version="1.0",
                   maintainer="a@b.c", author="", description="", url="", layout="split",
                   header_only=False)
    plugins = tset.select_plugins("lib", ["license"])
    files, ctx, _ = dp.render_project(tset, dict(answers), plugins)
    check(ctx["copyright_holder"] == "The dune-x contributors", "option default")
    files, ctx, _ = dp.render_project(tset, dict(answers, license="MIT"), plugins)
    check("Copyright (c)" in files["LICENSE.md"] and ctx["license"] == "MIT", "option value")
    try:
        dp.render_project(tset, dict(answers, license="no license"), plugins)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid license identifier accepted")
    print("engine: ok")


def run(cmd, **kwargs):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kwargs)


def test_project(args, variant):
    gen = VARIANTS[variant]
    root = os.path.join(args.output_root, variant)
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root)
    src = os.path.join(root, gen[1])
    build = os.path.join(src, "build")
    run([sys.executable, args.duneproject, *gen, "--no-input", "--no-check",
         "--without", "git", "--maintainer", "test@example.org", "-o", src])
    # before the build: the project is no git repository, so reuse would check
    # the build directory as well
    if os.path.exists(os.path.join(src, "REUSE.toml")):
        if shutil.which("reuse"):
            run(["reuse", "--root", src, "lint"])
        else:
            print("reuse not found, the license information is not checked")
    cmake = [args.cmake, "-S", src, "-B", build, f"-Ddune-common_DIR={args.dune_common_dir}",
             "-DDUNE_ENABLE_PYTHONBINDINGS=OFF"]
    if args.generator:
        cmake += ["-G", args.generator]
    if args.cxx:
        cmake += [f"-DCMAKE_CXX_COMPILER={args.cxx}"]
    run(cmake)
    run([args.cmake, "--build", build])
    if gen[0] == "lib":
        run([args.cmake, "--build", build, "--target", "build_tests"])
    run([args.ctest, "--output-on-failure", "--no-tests=ignore"], cwd=build)
    ci = os.path.join(src, ".gitlab-ci.yml")
    if os.path.exists(ci):
        try:
            import yaml
        except ImportError:
            print("PyYAML not found, .gitlab-ci.yml is not checked")
        else:
            with open(ci) as f:
                jobs = yaml.safe_load(f)
            check(all("script" in v for k, v in jobs.items() if k.startswith("dune:")),
                  ".gitlab-ci.yml: jobs without script")
    if gen[0] == "app":
        # the app is a plain CMake project: it must find MPI with AddMPIFlags
        out = subprocess.run([os.path.join(build, gen[1])], check=True,
                             capture_output=True, text=True).stdout
        print(out)
        if args.expect_mpi:
            check("sequential" not in out,
                  "the app was built without MPI, but dune-common has MPI")
    print(f"{variant}: ok")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--duneproject", required=True)
    parser.add_argument("--output-root")
    parser.add_argument("--dune-common-dir")
    parser.add_argument("--generator")
    parser.add_argument("--cxx")
    parser.add_argument("--cmake", default="cmake")
    parser.add_argument("--ctest", default="ctest")
    parser.add_argument("--expect-mpi", action="store_true",
                        help="dune-common was configured with MPI")
    parser.add_argument("what", choices=["engine", "project"])
    parser.add_argument("variant", nargs="?", choices=sorted(VARIANTS))
    args = parser.parse_args()
    if args.what == "engine":
        test_engine(load(args.duneproject))
    else:
        test_project(args, args.variant)


if __name__ == "__main__":
    main()
