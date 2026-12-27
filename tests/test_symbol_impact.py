# Authored by Christopher Wilson.
# Licensed under the Apache License, Version 2.0
"""Acceptance and regression cases for the Python symbol impact graph."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from blastradius.artifacts import Artifacts
from blastradius.cli import main
from blastradius.import_graph.snapshot import Snapshot
from blastradius.index import build, db_path_for
from blastradius.python_symbols import analyze_python_symbols
from blastradius.reporter import encode_agent_impact
from blastradius.store import SCHEMA_VERSION, Store
from blastradius.store.db import SYMBOL_GRAPH_GENERATION_KEY
from blastradius.symbol_graph import query_symbol_graph
from blastradius.symbol_impact import indexed_symbol_impact


def analyze(files):
    contents = {path: source.encode("utf-8") for path, source in files.items()}
    return analyze_python_symbols(Snapshot(contents, contents.__getitem__))


def test_hand_labeled_site_precision_and_recall():
    graph = analyze(
        {
            "pkg/__init__.py": "",
            "pkg/auth.py": (
                "def validate_token(token):\n"
                "    return bool(token)\n\n"
                "class Primary:\n"
                "    def validate_token(self, token):\n"
                "        return validate_token(token)\n\n"
                "    def delegated(self, token):\n"
                "        return self.validate_token(token)\n\n"
                "class Backup:\n"
                "    def validate_token(self, token):\n"
                "        return False\n"
            ),
            "pkg/consumer.py": (
                "from .auth import validate_token as check\n"
                "from .auth import Primary as Validator\n"
                "import pkg.auth as auth\n"
                "import pkg.auth\n\n"
                "def use(token, instance):\n"
                "    check(token)\n"
                "    check(token)\n"
                "    auth.validate_token(token)\n"
                "    pkg.auth.validate_token(token)\n"
                "    callback = check\n"
                "    Validator.validate_token(instance, token)\n\n"
                "def shadow(check, instance, token):\n"
                "    check(token)\n"
                "    'validate_token'\n"
                "    # validate_token\n"
                "    instance.validate_token(token)\n"
                "    local = Validator()\n"
                "    local.validate_token(token)\n"
                "    getattr(instance, 'validate_token')(token)\n\n"
                "register(check)\n"
                "def handler(token, instance):\n"
                "    use(token, instance)\n"
            ),
        }
    )
    target = "pkg/auth.py::validate_token"
    primary = "pkg/auth.py::Primary"
    method = "pkg/auth.py::Primary.validate_token"
    user = "pkg/consumer.py::use"
    auth = "pkg/auth.py"
    consumer = "pkg/consumer.py"
    expected = {
        (auth, 6, method, target, "call"),
        (consumer, 7, user, target, "call"),
        (consumer, 8, user, target, "call"),
        (consumer, 9, user, target, "call"),
        (consumer, 10, user, target, "call"),
        (consumer, 11, user, target, "reference"),
        (consumer, 12, user, method, "call"),
        (consumer, 12, user, primary, "reference"),
        (consumer, 19, f"{consumer}::shadow", primary, "call"),
        (consumer, 23, None, target, "reference"),
        (consumer, 25, f"{consumer}::handler", user, "call"),
    }
    actual = {
        (site.file, site.range.start_line, site.source, site.target, site.kind)
        for site in graph.sites
        if site.resolution == "resolved"
    }
    true_positive = len(expected & actual)
    print(
        f"Labeled site precision: {true_positive / len(actual):.3f}, "
        f"recall: {true_positive / len(expected):.3f} "
        f"({true_positive} true positives, {len(actual - expected)} false positives, "
        f"{len(expected - actual)} false negatives)"
    )
    assert actual == expected
    assert not any(
        site.file == consumer and site.range.start_line in (16, 17)
        for site in graph.sites
    )
    assert any(
        site.resolution == "inferred"
        and site.target == method
        and site.method == "instance_dispatch"
        for site in graph.sites
    )
    gaps = {
        (site.range.start_line, site.method)
        for site in graph.sites
        if site.file == consumer and site.resolution == "unresolved"
    }
    assert {
        (15, "unsupported_binding"),
        (18, "dynamic_receiver"),
        (20, "dynamic_receiver"),
        (21, "dynamic_attribute_lookup"),
        (21, "dynamic_callable"),
    } <= gaps
    result = query_symbol_graph(graph, target)
    assert result["direct"]["total"] == 2
    assert result["transitive"]["total"] == 1
    assert result["blast_score"] == 2.5
    assert result["module_evidence"]["total"] == 1
    evidence = next(
        item["evidence"] for item in result["direct"]["items"] if item["id"] == user
    )
    assert (evidence["total"], evidence["omitted"]) == (5, 2)


def test_ambiguity_disambiguation_and_source_ranges():
    graph = analyze(
        {
            "a.py": "class Validator:\n    def check(self):\n        pass\n",
            "z.py": "class Validator:\n    def check(self):\n        pass\n",
        }
    )
    for name in ("check", "Validator.check"):
        result = query_symbol_graph(graph, name)
        assert result["status"] == "ambiguous"
        assert [
            (item["file"], item["range"]["start_line"], item["range"]["end_line"])
            for item in result["candidates"]["items"]
        ] == [("a.py", 2, 3), ("z.py", 2, 3)]
    selected = query_symbol_graph(graph, "Validator.check", file="z.py")
    assert selected["target"]["id"] == "z.py::Validator.check"
    assert selected["blast_score"] == 0
    assert query_symbol_graph(graph, selected["target"]["id"]) == selected


def test_conservative_bindings_skip_reassignment_and_uncertain_imports():
    graph = analyze(
        {
            "auth.py": "def validate():\n    pass\n",
            "src/auth.py": "def validate():\n    pass\n",
            "other.py": (
                "from auth import validate\n"
                "def conditional(token):\n"
                "    if token:\n"
                "        from auth import validate\n"
                "    validate()\n"
                "def rebound():\n"
                "    validate()\n"
                "    validate = None\n"
                "def ambiguous():\n"
                "    validate()\n"
            ),
        }
    )
    assert not any(site.resolution == "resolved" for site in graph.sites)
    assert {site.method for site in graph.sites} == {
        "conditional",
        "binding_before_declaration",
        "ambiguous_module",
    }


def test_submodules_require_direct_import_evidence():
    graph = analyze(
        {
            "pkg/__init__.py": "",
            "pkg/auth.py": "def login(): pass\n",
            "pkg/other.py": "def target(): pass\n",
            "pkg/use.py": (
                "from . import other as relative\n"
                "from pkg import auth as absolute\n"
                "import pkg.auth\n"
                "pkg.other.target()\n"
                "import pkg.other\n"
                "def use():\n"
                "    pkg.auth.login()\n"
                "    pkg.other.target()\n"
                "    relative.target()\n"
                "    absolute.login()\n"
                "    pkg.unimported.target()\n"
                "def local():\n"
                "    import pkg.auth\n"
                "    pkg.other.target()\n"
                "    import pkg.other\n"
                "    pkg.other.target()\n"
                "def rebound():\n"
                "    import pkg.auth\n"
                "    pkg = None\n"
                "    pkg.auth.login()\n"
            ),
            "pkg/unimported.py": "def target(): pass\n",
            "exports/__init__.py": "from pkg.other import target as exported\n",
            "namespace/child.py": "def work(): pass\n",
            "dynamic/__init__.py": "def __getattr__(name): return None\n",
            "dynamic/child.py": "def work(): pass\n",
            "regular.py": "",
            "regular/child.py": "def work(): pass\n",
            "consumer.py": (
                "from namespace import child\n"
                "def run(): child.work()\n"
                "import pkg.auth\n"
                "pkg.other.target()\n"
                "from exports import exported\n"
                "exported()\n"
                "from dynamic import child as dynamic_child\n"
                "dynamic_child.work()\n"
                "import regular.child as shadowed\n"
                "shadowed.work()\n"
            ),
        }
    )
    assert {
        (site.file, site.range.start_line, site.target)
        for site in graph.sites
        if site.resolution == "resolved"
    } == {
        ("pkg/use.py", 7, "pkg/auth.py::login"),
        ("pkg/use.py", 8, "pkg/other.py::target"),
        ("pkg/use.py", 9, "pkg/other.py::target"),
        ("pkg/use.py", 10, "pkg/auth.py::login"),
        ("pkg/use.py", 16, "pkg/other.py::target"),
        ("consumer.py", 2, "namespace/child.py::work"),
    }


def test_definition_headers_use_outer_bindings_and_own_their_evidence():
    graph = analyze(
        {
            "api.py": (
                "from __future__ import annotations\n"
                "class Base: pass\n"
                "def callback(): pass\n"
                "def decorate(): pass\n"
                "def marker(): pass\n"
                "class Child(Base):\n"
                "    def local(self): pass\n"
                "    @decorate()\n"
                "    def method(self, cb=local, *, typed: marker()) -> Base:\n"
                "        return local()\n"
                "def caller(cb=callback): pass\n"
                "def use(): return Child()\n"
                "def indirect(): caller()\n"
                "def quoted(value: 'Base'): pass\n"
                "callback\n"
                "def meta(): pass\n"
                "class Custom(metaclass=meta()): pass\n"
            )
        }
    )
    result = query_symbol_graph(graph, "Base")
    assert result["blast_score"] == 2.5
    assert {item["id"] for item in result["direct"]["items"]} == {
        "api.py::Child",
        "api.py::Child.method",
    }
    assert result["transitive"]["items"][0]["path"] == [
        "api.py::Base",
        "api.py::Child",
        "api.py::use",
    ]
    assert result["module_evidence"]["total"] == 0
    assert query_symbol_graph(graph, "callback")["blast_score"] == 1.5
    assert {
        (site.source, site.target, site.kind, site.range.start_line)
        for site in graph.sites
        if site.resolution == "resolved"
    } >= {
        ("api.py::Child.method", "api.py::Child.local", "reference", 9),
        ("api.py::Child.method", "api.py::decorate", "call", 8),
        ("api.py::Child.method", "api.py::marker", "reference", 9),
        (None, "api.py::callback", "reference", 15),
        ("api.py::Custom", "api.py::meta", "call", 17),
    }
    assert not any(
        site.target == "api.py::marker" and site.kind == "call" for site in graph.sites
    )
    assert not any(
        site.range.start_line == 10 and site.resolution == "resolved"
        for site in graph.sites
    )


def test_unparsed_import_candidates_block_resolution():
    sources = {
        "bad/__init__.py": b"def :\n",
        "bad/child.py": b"def target(): pass\n",
        "hidden.py": b"def :\n",
        "hidden/child.py": b"def target(): pass\n",
        "unreadable.py": b"",
        "unreadable/child.py": b"def target(): pass\n",
        "regular.py": b"def :\n",
        "regular/__init__.py": b"def member(): pass\n",
        "regular/child.py": b"def target(): pass\n",
        "regular/member.py": b"def :\n",
        "namespace/child.py": b"def target(): pass\n",
        "rooted/__init__.py": b"",
        "src/rooted/child.py": b"def target(): pass\n",
        "calls.py": (
            b"import bad.child\n"
            b"from hidden.child import target as hidden_target\n"
            b"import unreadable.child as unavailable\n"
            b"from regular import child\n"
            b"from namespace.child import target as namespace_target\n"
            b"from rooted.child import target as misplaced\n"
            b"def invoke():\n"
            b"    bad.child.target()\n"
            b"    hidden_target()\n"
            b"    unavailable.target()\n"
            b"    child.target()\n"
            b"    namespace_target()\n"
            b"    misplaced()\n"
            b"from regular import member\n"
            b"def direct_member(): member()\n"
        ),
    }

    def read(file):
        if file == "unreadable.py":
            raise OSError("read failed")
        return sources[file]

    graph = analyze_python_symbols(Snapshot(sources, read))
    calls = {
        site.range.start_line: site for site in graph.sites if site.file == "calls.py"
    }
    for line in (8, 9, 10):
        assert (calls[line].resolution, calls[line].method, calls[line].target) == (
            "unresolved",
            "unparsed_import",
            None,
        )
    assert calls[11].target == "regular/child.py::target"
    assert calls[12].target == "namespace/child.py::target"
    assert calls[13].resolution == "unresolved"
    assert calls[15].target == "regular/__init__.py::member"
    assert graph.files["bad/__init__.py"] == "parse_error"
    assert graph.files["unreadable.py"] == "unreadable"


@pytest.mark.parametrize("decorator", ["staticmethod", "classmethod"])
def test_method_decorator_resolution_checks_the_binding_at_its_site(decorator):
    graph = analyze(
        {
            "api.py": (
                "class Builtin:\n"
                f"    @{decorator}\n"
                "    def target(first=None): pass\n"
                "def replacement(fn=None): pass\n"
                "class ClassShadow:\n"
                f"    {decorator} = replacement\n"
                f"    @{decorator}\n"
                "    def target(first=None): pass\n"
                f"def {decorator}(fn): return replacement\n"
                "class ModuleShadow:\n"
                f"    @{decorator}\n"
                "    def target(first=None): pass\n"
                "def invoke():\n"
                "    Builtin.target()\n"
                "    ClassShadow.target()\n"
                "    ModuleShadow.target()\n"
            )
        }
    )
    for name, resolution in (
        ("Builtin", "resolved"),
        ("ClassShadow", "inferred"),
        ("ModuleShadow", "inferred"),
    ):
        target = f"api.py::{name}.target"
        assert {
            site.resolution
            for site in graph.sites
            if site.kind == "call" and site.target == target
        } == {resolution}
        assert query_symbol_graph(graph, target)["blast_score"] == (
            resolution == "resolved"
        )


def test_class_header_fallback_distinguishes_globals_from_closures():
    graph = analyze(
        {
            "api.py": (
                "def target(): pass\n"
                "class Config:\n"
                "    def target(self, callback=target): pass\n"
                "def outer():\n"
                "    def target(): pass\n"
                "    class Local:\n"
                "        def target(self, callback=target): pass\n"
                "    class Closure:\n"
                "        def method(self, callback=target): pass\n"
            )
        }
    )
    assert {
        item["id"]
        for item in query_symbol_graph(graph, "api.py::target")["direct"]["items"]
    } == {
        "api.py::Config.target",
        "api.py::outer.Local.target",
    }
    assert [
        item["id"]
        for item in query_symbol_graph(graph, "api.py::outer.target")["direct"]["items"]
    ] == ["api.py::outer.Closure.method"]


def test_exception_alias_shadows_the_module_binding_only_after_its_type():
    graph = analyze(
        {
            "api.py": (
                "class CallableError(Exception):\n"
                "    def __call__(self): pass\n"
                "def target(): return CallableError\n"
                "class Container:\n"
                "    try:\n"
                "        raise CallableError()\n"
                "    except target() as target:\n"
                "        result = target()\n"
            ),
        }
    )
    calls = {site.range.start_line: site for site in graph.sites if site.kind == "call"}
    assert calls[7].target == "api.py::target"
    assert calls[7].resolution == "resolved"
    assert calls[8].resolution == "unresolved"
    assert calls[8].method == "conditional"
    assert calls[8].target is None


@pytest.mark.parametrize(
    "assignment",
    [
        "target = target()",
        "target: target = target()",
        "alias = target = target()",
        "target, *rest = target()",
    ],
)
def test_class_assignment_reads_its_value_before_binding_targets(assignment):
    graph = analyze(
        {
            "api.py": (
                "def target(): pass\n"
                "class Container:\n"
                f"    {assignment}\n"
                "    result = target()\n"
            )
        }
    )
    assert [
        (site.range.start_line, site.kind, site.resolution, site.target)
        for site in graph.sites
    ] == [
        (3, "call", "resolved", "api.py::target"),
        (4, "call", "unresolved", None),
    ]


@pytest.mark.skipif(
    sys.version_info < (3, 12), reason="Generic class syntax requires 3.12"
)
def test_generic_class_type_parameters_shadow_globals_in_method_bodies():
    graph = analyze(
        {
            "api.py": (
                "def T(): pass\n"
                "def helper(): pass\n"
                "class Box[T]:\n"
                "    T = 1\n"
                "    def get(self): return T\n"
                "    class Nested:\n"
                "        def get(self): return T()\n"
                "    def known(self): return helper()\n"
                "def outside(): return T()\n"
            ),
        }
    )
    assert [site.source for site in graph.sites if site.target == "api.py::T"] == [
        "api.py::outside"
    ]
    calls = {site.source: site for site in graph.sites if site.kind == "call"}
    assert calls["api.py::Box.Nested.get"].resolution == "unresolved"
    assert calls["api.py::Box.Nested.get"].target is None
    assert calls["api.py::Box.known"].target == "api.py::helper"


@pytest.mark.skipif(
    sys.version_info < (3, 12), reason="Generic type aliases require 3.12"
)
def test_generic_type_alias_reports_unsupported_parameter_scope():
    graph = analyze(
        {
            "api.py": ("def T(): pass\nclass Container:\n    type Alias[T] = T\n"),
        }
    )
    assert query_symbol_graph(graph, "api.py::T")["blast_score"] == 0
    assert [
        (site.source, site.resolution, site.method, site.target) for site in graph.sites
    ] == [
        ("api.py::Container", "unresolved", "unsupported_type_parameter_scope", None),
    ]


def test_private_class_members_use_the_lexical_class_runtime_name():
    graph = analyze(
        {
            "api.py": (
                "class Validator:\n"
                "    @staticmethod\n"
                "    def __private(): pass\n"
                "    def inside(self, cb=__private):\n"
                "        def nested(): Validator.__private()\n"
                "        Validator.__private()\n"
                "    class Inner:\n"
                "        def cross(self): Validator.__private()\n"
                "    class __Base: pass\n"
                "    class Header(__Base): pass\n"
                "def wrong(): Validator.__private()\n"
                "def right(): Validator._Validator__private()\n"
                "class Collision:\n"
                "    def __private(self): pass\n"
                "    def _Collision__private(self): pass\n"
                "    def ambiguous(self): Collision.__private(self)\n"
                "class ___:\n"
                "    def __plain(self): pass\n"
                "def unmangled(value): ___.__plain(value)\n"
            ),
        }
    )
    target = "api.py::Validator.__private"
    assert {
        (site.source, site.kind)
        for site in graph.sites
        if site.target == target and site.resolution == "resolved"
    } == {
        ("api.py::Validator.inside", "reference"),
        ("api.py::Validator.inside", "call"),
        ("api.py::Validator.inside.nested", "call"),
        ("api.py::right", "call"),
    }
    assert any(
        site.source == "api.py::Validator.Header"
        and site.target == "api.py::Validator.__Base"
        and site.resolution == "resolved"
        for site in graph.sites
    )
    assert any(
        site.target == "api.py::___.__plain" and site.resolution == "resolved"
        for site in graph.sites
    )
    assert not any(
        site.target
        and site.target.startswith("api.py::Collision.")
        and site.resolution == "resolved"
        for site in graph.sites
    )


@pytest.mark.parametrize(
    "mutation", ["cls.__check = staticmethod(replacement)", "del cls.__check"]
)
def test_classmethod_writes_invalidate_members_but_instance_writes_do_not(mutation):
    graph = analyze(
        {
            "api.py": (
                "def replacement(): pass\n"
                "class Validator:\n"
                "    @staticmethod\n"
                "    def __check(): pass\n"
                "    def regular(self): pass\n"
                "    @classmethod\n"
                "    def replace(cls):\n"
                f"        {mutation}\n"
                "        cls.regular()\n"
                "    def instance_only(self): del self.regular\n"
                "def use():\n"
                "    Validator.replace()\n"
                "    Validator._Validator__check()\n"
                "    Validator.regular(None)\n"
            ),
        }
    )
    assert query_symbol_graph(graph, "Validator.__check")["blast_score"] == 0
    regular = query_symbol_graph(graph, "Validator.regular")
    assert regular["blast_score"] == 1
    assert (
        regular["target_uncertainty"]["items"][0]["source"]
        == "api.py::Validator.replace"
    )


def test_nested_classmethod_writes_invalidate_members_without_resolving_reads():
    graph = analyze(
        {
            "api.py": (
                "def replacement(): pass\n"
                "class Outer:\n"
                "    class Nested:\n"
                "        class Inner:\n"
                "            @staticmethod\n"
                "            def target(): pass\n"
                "            @staticmethod\n"
                "            def sibling(): pass\n"
                "    @classmethod\n"
                "    def patch(cls):\n"
                "        cls.Nested.Inner.target = staticmethod(replacement)\n"
                "        cls.Nested.Inner.sibling()\n"
                "Outer.patch()\n"
                "def caller():\n"
                "    Outer.Nested.Inner.target()\n"
                "    Outer.Nested.Inner.sibling()\n"
            ),
        }
    )
    assert query_symbol_graph(graph, "Outer.Nested.Inner.target")["blast_score"] == 0
    sibling = query_symbol_graph(graph, "Outer.Nested.Inner.sibling")
    assert sibling["blast_score"] == 1
    assert [site["source"] for site in sibling["target_uncertainty"]["items"]] == [
        "api.py::Outer.patch",
    ]


@pytest.mark.parametrize("mutation", ["src.ns.child = replacement", "del src.ns.child"])
def test_namespace_package_writes_invalidate_the_rebound_child(mutation):
    graph = analyze(
        {
            "src/ns/child.py": "def run(): pass\n",
            "src/ns/sibling.py": "def run(): pass\n",
            "calls.py": (
                "import src.ns.child\n"
                "import ns.child\n"
                "import ns.sibling\n"
                "def replacement(): pass\n"
                f"{mutation}\n"
                "def use():\n"
                "    ns.child.run()\n"
                "    ns.sibling.run()\n"
            ),
        }
    )
    assert query_symbol_graph(graph, "src/ns/child.py::run")["blast_score"] == 0
    assert query_symbol_graph(graph, "src/ns/sibling.py::run")["blast_score"] == 1


def test_dotted_import_failures_apply_only_to_the_selected_branch():
    graph = analyze(
        {
            "pkg/good.py": "def run(): pass\n",
            "pkg/broken.py": "def :\n",
            "pkg/left/__init__.py": "def run(): pass\n",
            "pkg/left/broken.py": "def :\n",
            "pkg/sub/good.py": "def run(): pass\n",
            "pkg/sub/broken.py": "def :\n",
            "calls.py": (
                "import pkg.unindexed\n"
                "import pkg.broken\n"
                "import pkg.good\n"
                "import pkg.left.broken\n"
                "import pkg.sub.broken\n"
                "import pkg.sub.good\n"
                "def use():\n"
                "    pkg.good.run()\n"
                "    pkg.broken.run()\n"
                "    pkg.left.run()\n"
                "    pkg.sub.good.run()\n"
                "    pkg.unindexed.run()\n"
                "def local():\n"
                "    import pkg.broken\n"
                "    pkg.good.run()\n"
                "    import pkg.good\n"
                "    pkg.good.run()\n"
            ),
        }
    )
    calls = {site.range.start_line: site for site in graph.sites if site.kind == "call"}
    assert {line for line, call in calls.items() if call.resolution == "resolved"} == {
        8,
        11,
        17,
    }
    assert calls[8].target == calls[17].target == "pkg/good.py::run"
    assert calls[11].target == "pkg/sub/good.py::run"
    assert calls[9].method == calls[10].method == "unparsed_import"
    assert calls[12].method != "unparsed_import"


def test_source_snapshot_isolation_and_coverage(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "auth.py").write_text("def different(): pass\n", encoding="utf-8")
    before = analyze(
        {
            "auth.py": "\ndef validate():\n    pass\n",
            "caller.py": "from auth import validate\n\ndef caller(): validate()\n",
            "broken.py": "def :\n",
            "main.rs": "fn validate() {}\n",
        }
    )
    after = analyze(
        {
            "auth.py": "def replacement(): pass\n",
            "caller.py": "from auth import validate\n\ndef caller(): validate()\n",
        }
    )
    result = query_symbol_graph(before, "validate")
    assert result["target"]["range"]["start_line"] == 2
    assert result["direct"]["total"] == 1
    assert result["coverage"]["unparsed_files"]["items"] == [
        {"file": "broken.py", "reason": "parse_error"}
    ]
    assert "main.rs" not in before.files
    assert query_symbol_graph(after, "validate")["status"] == "not_found"
    assert before.snapshot_id != after.snapshot_id
    assert not (tmp_path / ".blastradius").exists()


def test_shortest_paths_are_deterministic_and_cycles_are_excluded():
    graph = analyze(
        {
            "a.py": (
                "def target(): target(); end()\n"
                "def first(): target()\n"
                "def second(): target(); first()\n"
                "def end(): second(); first()\n"
            )
        }
    )
    result = query_symbol_graph(graph, "target")
    assert [item["name"] for item in result["direct"]["items"]] == ["first", "second"]
    assert result["transitive"]["total"] == 1
    assert result["transitive"]["items"][0]["path"] == [
        "a.py::target",
        "a.py::first",
        "a.py::end",
    ]
    assert result["blast_score"] == 2.5
    assert result["traversal"]["complete"]
    assert (
        query_symbol_graph(
            replace(
                graph, sites=graph.sites[::-1], declarations=graph.declarations[::-1]
            ),
            "target",
        )
        == result
    )

    limited = query_symbol_graph(graph, "target", max_depth=1)
    assert limited["direct"]["total"] == 2
    assert limited["transitive"]["total"] == limited["transitive"]["omitted"] == 0
    assert limited["blast_score"] == 2
    assert limited["traversal"]["transitive_total_is_lower_bound"]
    assert limited["traversal"]["score_is_lower_bound"]
    cycle = analyze({"a.py": "def target(): follower()\ndef follower(): target()\n"})
    assert query_symbol_graph(cycle, "target", max_depth=1)["traversal"]["complete"]


def test_high_fan_out_output_size():
    source = "def target(): pass\n" + "".join(
        f"def caller_{i:03}(): target(); target(); target(); target()\n"
        f"def user_{i:03}(): caller_{i:03}()\n"
        for i in range(100)
    )
    result = query_symbol_graph(analyze({"wide.py": source}), "target")
    for group in ("direct", "transitive"):
        assert result[group]["total"] == 100
        assert result[group]["omitted"] == 80
        assert len(result[group]["items"]) == 20
    assert result["direct"]["items"][0]["evidence"]["omitted"] == 1
    assert result["blast_score"] == 150
    assert result["traversal"]["complete"]
    size = len(encode_agent_impact(result).encode("utf-8"))
    print(f"High fan-out fixture (100 direct and 100 transitive): {size} JSON bytes")


def test_path_clipping_preserves_distance_and_completion():
    source = "def target(): pass\ndef hop_01(): target()\n" + "".join(
        f"def hop_{step:02}(): hop_{step - 1:02}()\n" for step in range(2, 22)
    )
    graph = analyze({"deep.py": source})
    result = query_symbol_graph(graph, "target")
    last = result["transitive"]["items"][-1]
    assert last["hop_count"] == 21
    assert last["omitted_hops"] == 1
    assert last["path_segments"][0][0] == "deep.py::target"
    assert last["path_segments"][-1][-1] == "deep.py::hop_21"
    assert "path" not in last
    assert result["traversal"]["complete"]
    assert result["transitive"]["omitted"] == 0


def test_migrate_v4_without_fabricating_symbol_results(tmp_path):
    (tmp_path / "auth.py").write_text("def validate(): pass\n", encoding="utf-8")
    (tmp_path / "caller.py").write_text(
        "from auth import validate\n\ndef use(): validate()\n", encoding="utf-8"
    )
    export = build(str(tmp_path))
    db = db_path_for(tmp_path)
    with closing(Store(db)) as store:
        legacy = store.exported_symbols_for_file("auth.py")
        for table in (
            "symbol_graph_sites",
            "symbol_graph_declarations",
            "symbol_graph_files",
        ):
            store._conn.execute(f"DROP TABLE {table}")
        store._conn.execute("DELETE FROM index_meta WHERE key GLOB 'symbol_graph_*'")
        store.set_meta("schema_version", "4")
        store._conn.commit()

    for _ in range(2):
        with Artifacts(tmp_path) as artifacts:
            store = artifacts.database()
            assert store.get_meta("schema_version") == SCHEMA_VERSION == "5"
            assert store.exported_symbols_for_file("auth.py") == legacy
            result = indexed_symbol_impact(artifacts, "validate", file_path="auth.py")
            assert result["reason"] == "symbol_graph_not_ready"
            assert "blast_score" not in result
            assert result["file_fallback"]["kind"] == "file_impact"
            assert result["file_fallback"]["result"]["blast_score"] == 1

    assert build(str(tmp_path)) == export
    with Artifacts(tmp_path) as artifacts:
        result = indexed_symbol_impact(artifacts, "validate", file_path="auth.py")
    assert result["status"] == "ok"
    assert result["direct"]["total"] == 1
    assert "file_fallback" not in result


def test_symbol_publish_is_atomic_and_rejects_superseded_builds(tmp_path):
    path = tmp_path / "index.db"
    graph = analyze({"auth.py": "def validate(): validate()\n"})
    with closing(Store(path)) as store:
        store.set_meta(SYMBOL_GRAPH_GENERATION_KEY, "current")
        store._conn.commit()
        assert not store.publish_symbol_graph("old", graph)
        assert store.publish_symbol_graph("current", graph)
        invalid_site = replace(graph.sites[0], target="not indexed")
        with pytest.raises(sqlite3.IntegrityError):
            store.publish_symbol_graph("current", replace(graph, sites=(invalid_site,)))
        assert store.read_symbol_graph() == graph
        store.set_meta(SYMBOL_GRAPH_GENERATION_KEY, "new")
        store._conn.commit()
        assert store.read_symbol_graph() is None
        assert not store.publish_symbol_graph("current", graph)


def test_reanalysis_replaces_symbol_data_even_when_file_edges_are_unchanged(tmp_path):
    auth = tmp_path / "auth.py"
    caller = tmp_path / "caller.py"
    auth.write_text("def old(): pass\ndef new(): pass\n", encoding="utf-8")
    caller.write_text("import auth\n\ndef use(): auth.old()\n", encoding="utf-8")
    old_export = build(str(tmp_path))
    caller.write_text("import auth\n\ndef use(): auth.new()\n", encoding="utf-8")
    with Artifacts(tmp_path) as artifacts:
        indexed = indexed_symbol_impact(artifacts, "old")
        assert indexed["index_scope"]["worktree_freshness"] == "unchecked"
        assert indexed["direct"]["total"] == 1
    auth.write_text("def new(): pass\n", encoding="utf-8")
    new_export = build(str(tmp_path))
    assert new_export["links"] == old_export["links"]
    with Artifacts(tmp_path) as artifacts:
        updated = indexed_symbol_impact(artifacts, "new")
        assert (
            updated["index_scope"]["snapshot_id"]
            != indexed["index_scope"]["snapshot_id"]
        )
        assert updated["direct"]["total"] == 1
        assert indexed_symbol_impact(artifacts, "old")["status"] == "not_found"


def test_cli_explicit_and_parent_directory_database_selection(
    tmp_path, monkeypatch, capsys
):
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src/auth.py").write_text("def validate(): pass\n", encoding="utf-8")
    build(str(repo))
    monkeypatch.chdir(tmp_path)
    capsys.readouterr()
    for flags in ([], ["--db", str(db_path_for(repo))]):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "blastradius",
                "symbol-impact",
                "validate",
                "--file",
                "repo/src/auth.py",
                *flags,
            ],
        )
        main()
        captured = capsys.readouterr()
        assert captured.err == ""
        assert json.loads(captured.out)["target"]["id"] == "src/auth.py::validate"


def test_file_export_fallback_without_a_database(tmp_path):
    (tmp_path / "blastradius.json").write_text(
        '{"nodes":[{"id":"auth.py"}],"links":[]}', encoding="utf-8"
    )
    with Artifacts(tmp_path) as artifacts:
        result = indexed_symbol_impact(artifacts, "validate", file_path="auth.py")
        assert result["status"] == "unavailable"
        assert result["file_fallback"]["result"]["target"] == {"id": "auth.py"}
        missing = indexed_symbol_impact(
            artifacts, "validate", file_path="auth.py", db_path="elsewhere.db"
        )
        assert "file_fallback" not in missing


def test_cli_symbol_file_exact_paths_before_suffixes(tmp_path, monkeypatch, capsys):
    for file in (
        "auth.py",
        "a/auth.py",
        "b/auth.py",
        "a/login.py",
        "b/login.py",
        "b/only.py",
    ):
        path = tmp_path / file
        path.parent.mkdir(exist_ok=True)
        path.write_text("def validate(): pass\n", encoding="utf-8")
    build(str(tmp_path))
    monkeypatch.chdir(tmp_path / "a")
    capsys.readouterr()
    for selector, flags, target in (
        ("validate", ["--file", "auth.py"], "auth.py::validate"),
        ("validate", ["--file", "./auth.py"], "a/auth.py::validate"),
        ("validate", ["--file", r".\auth.py"], "a/auth.py::validate"),
        ("validate", ["--file", "login.py"], "a/login.py::validate"),
        ("validate", ["--file", "../b/login.py"], "b/login.py::validate"),
        ("a/login.py::validate", [], "a/login.py::validate"),
    ):
        monkeypatch.setattr(
            sys, "argv", ["blastradius", "symbol-impact", selector, *flags]
        )
        main()
        captured = capsys.readouterr()
        assert captured.err == ""
        assert json.loads(captured.out)["target"]["id"] == target

    with Artifacts(tmp_path) as artifacts:
        for missing in ("./only.py", str(tmp_path / "only.py")):
            result = indexed_symbol_impact(artifacts, "validate", file_path=missing)
            assert result["reason"] == "file_not_indexed"
        result = indexed_symbol_impact(artifacts, "only.py::validate")
        assert result["reason"] == "file_not_indexed"
        result = indexed_symbol_impact(artifacts, "validate", file_path="only.py")
        assert result["target"]["id"] == "b/only.py::validate"
        with pytest.raises(ValueError, match="Ambiguous file login.py"):
            indexed_symbol_impact(artifacts, "validate", file_path="login.py")


@pytest.fixture(params=[False, True], ids=["native", "normalize-first"])
def symlink_path_resolution(request, monkeypatch):
    if request.param:
        resolve = Path.resolve

        def resolve_normalized(path, *, strict=False):
            # Windows can collapse parent steps before looking up any symlinks.
            if ".." in path.parts:
                path = Path(os.path.normpath(path))
            return resolve(path, strict=strict)

        monkeypatch.setattr(Path, "resolve", resolve_normalized)


@pytest.mark.usefixtures("symlink_path_resolution")
def test_exact_indexed_symlinks_and_canonical_fallback(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    target = repo / "auth.py"
    target.write_text("def validate(): pass\n", encoding="utf-8")
    outside = tmp_path / "outside.py"
    outside.write_text("def validate(): pass\n", encoding="utf-8")
    (tmp_path / target.name).write_text("def validate(): pass\n", encoding="utf-8")
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    alias = repo / "indexed_alias.py"
    directory_alias = tmp_path / "repo_alias"
    outside_dir_alias = repo / "outside_dir_alias"
    try:
        alias.symlink_to(target.name)
        directory_alias.symlink_to(repo, target_is_directory=True)
        outside_dir_alias.symlink_to(outside_dir, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"Symlinks unavailable: {exc}")
    build(str(repo))
    (repo / "new_alias.py").symlink_to(target.name)
    (repo / "outside_alias.py").symlink_to(outside)
    with Artifacts(repo) as artifacts:
        for selector, file in (
            ("indexed_alias.py", "indexed_alias.py"),
            ("./indexed_alias.py", "indexed_alias.py"),
            (str(alias), "indexed_alias.py"),
            (str(directory_alias / alias.name), "indexed_alias.py"),
            ("./new_alias.py", "auth.py"),
        ):
            result = indexed_symbol_impact(artifacts, "validate", file_path=selector)
            assert result["target"]["id"] == f"{file}::validate"
        for selector in (
            "./outside_alias.py",
            str(outside_dir_alias / ".." / target.name),
        ):
            result = indexed_symbol_impact(artifacts, "validate", file_path=selector)
            assert result["reason"] == "file_not_indexed"
            assert "file_fallback" not in result
        alias.unlink()
        alias.symlink_to(outside)
        result = indexed_symbol_impact(
            artifacts, "validate", file_path="./indexed_alias.py"
        )
        assert result["target"]["id"] == "indexed_alias.py::validate"


def test_bare_symbol_file_symlinks_prefer_selected_repository(tmp_path):
    repo = tmp_path / "repo"
    work = repo / "work"
    for name in ("actual/auth.py", "work/alias/auth.py"):
        file = repo / name
        file.parent.mkdir(parents=True)
        file.write_text("def validate(): pass\n", encoding="utf-8")
    try:
        (repo / "actual/indexed.py").symlink_to("auth.py")
    except OSError as exc:
        pytest.skip(f"Symlinks unavailable: {exc}")
    build(str(repo))
    (repo / "alias").symlink_to("actual", target_is_directory=True)
    (repo / "unindexed.py").symlink_to("actual/auth.py")

    for base, database in ((work, None), (tmp_path, db_path_for(repo))):
        with Artifacts(base) as artifacts:
            for selector, target in (
                ("alias/auth.py", "actual/auth.py"),
                ("unindexed.py", "actual/auth.py"),
                ("actual/indexed.py", "actual/indexed.py"),
                ("alias/indexed.py", "actual/indexed.py"),
            ):
                result = indexed_symbol_impact(
                    artifacts, "validate", file_path=selector, db_path=database
                )
                assert result["target"]["id"] == f"{target}::validate"

    with Artifacts(work) as artifacts:
        result = indexed_symbol_impact(
            artifacts, "validate", file_path="./alias/auth.py"
        )
        assert result["target"]["id"] == "work/alias/auth.py::validate"


@pytest.mark.usefixtures("symlink_path_resolution")
def test_symbol_file_traversal_resolves_directory_symlinks_first(tmp_path):
    (tmp_path / "nested/deep").mkdir(parents=True)
    for name in ("auth.py", "alias.py", "only_at_root.py", "nested/auth.py"):
        (tmp_path / name).write_text("def validate(): pass\n", encoding="utf-8")
    try:
        (tmp_path / "link").symlink_to("nested/deep", target_is_directory=True)
        (tmp_path / "nested/alias.py").symlink_to("auth.py")
    except OSError as exc:
        pytest.skip(f"Symlinks unavailable: {exc}")
    build(str(tmp_path))

    with Artifacts(tmp_path) as artifacts:
        for selector, file in (
            ("./link/../auth.py", "nested/auth.py"),
            ("link/../auth.py", "nested/auth.py"),
            (str(tmp_path / "link/../auth.py"), "nested/auth.py"),
            ("./link/../alias.py", "nested/alias.py"),
            ("./link/../../auth.py", "auth.py"),
            ("./nested/../auth.py", "auth.py"),
        ):
            result = indexed_symbol_impact(artifacts, "validate", file_path=selector)
            assert result["target"]["id"] == f"{file}::validate"
        result = indexed_symbol_impact(
            artifacts, "validate", file_path="link/../only_at_root.py"
        )
        assert result["reason"] == "file_not_indexed"


def test_older_symbol_graph_requires_reanalysis(tmp_path):
    (tmp_path / "auth.py").write_text("def validate(): pass\n", encoding="utf-8")
    build(str(tmp_path))
    with closing(sqlite3.connect(db_path_for(tmp_path))) as connection, connection:
        connection.execute(
            "UPDATE index_meta SET value = '5' WHERE key = 'symbol_graph_revision'"
        )

    with Artifacts(tmp_path) as artifacts:
        old = indexed_symbol_impact(artifacts, "auth.py::validate")
    assert old["status"] == "unavailable"
    assert old["reason"] == "symbol_graph_not_ready"
    assert "blastradius analyze" in old["hint"]
    assert old["file_fallback"]["result"]["target"] == {"id": "auth.py"}
    assert "blast_score" not in old

    build(str(tmp_path))
    with Artifacts(tmp_path) as artifacts:
        assert indexed_symbol_impact(artifacts, "auth.py::validate")["status"] == "ok"


@pytest.mark.parametrize(
    ("symbol", "pending"),
    [("validate", False), ("absent", False), ("absent", True)],
)
def test_symbol_query_uses_one_snapshot_during_publication(
    tmp_path, monkeypatch, symbol, pending
):
    old_path = tmp_path / "old/auth.py"
    new_path = tmp_path / "new/auth.py"
    old_path.parent.mkdir()
    new_path.parent.mkdir()
    old_path.write_text("def validate(): pass\n", encoding="utf-8")
    build(str(tmp_path))
    if pending:
        with closing(Store(db_path_for(tmp_path))) as store, store._conn:
            store.set_meta(SYMBOL_GRAPH_GENERATION_KEY, "pending")
    get_meta = Store.get_meta
    published = False

    def publish_after_first_read(store, key):
        nonlocal published
        value = get_meta(store, key)
        if key == SYMBOL_GRAPH_GENERATION_KEY and not published:
            published = True
            old_path.rename(new_path)
            build(str(tmp_path))
        return value

    monkeypatch.setattr(Store, "get_meta", publish_after_first_read)
    with Artifacts(tmp_path) as artifacts:
        first = indexed_symbol_impact(artifacts, symbol, file_path="auth.py")
    with Artifacts(tmp_path) as artifacts:
        second = indexed_symbol_impact(artifacts, symbol, file_path="auth.py")
    assert published
    for result, file, in_progress in (
        (first, "old/auth.py", pending),
        (second, "new/auth.py", False),
    ):
        if symbol == "validate":
            assert result["target"]["id"] == f"{file}::validate"
        else:
            assert result["status"] == ("unavailable" if in_progress else "not_found")
            assert result["file_fallback"]["result"]["target"] == {"id": file}


def test_failed_refresh_keeps_the_file_fallback(tmp_path, monkeypatch):
    from blastradius import python_symbols

    (tmp_path / "auth.py").write_text("def validate(): pass\n", encoding="utf-8")
    build(str(tmp_path))

    def unavailable(snapshot):
        raise OSError("source reader interrupted")

    monkeypatch.setattr(python_symbols, "analyze_python_symbols", unavailable)
    build(str(tmp_path))
    with Artifacts(tmp_path) as artifacts:
        result = indexed_symbol_impact(artifacts, "validate", file_path="auth.py")
    assert result["status"] == "unavailable"
    assert result["reason"] == "symbol_graph_not_ready"
    assert result["file_fallback"]["result"]["target"] == {"id": "auth.py"}
    assert "blast_score" not in result


def test_unsupported_languages_can_use_available_file_impact(tmp_path):
    (tmp_path / "lib.rs").write_text("pub fn validate() {}\n", encoding="utf-8")
    (tmp_path / "auth.py").write_text("def validate(): pass\n", encoding="utf-8")
    build(str(tmp_path))
    with Artifacts(tmp_path) as artifacts:
        report = indexed_symbol_impact(artifacts, "validate", file_path="lib.rs")
    assert report["status"] == "unavailable"
    assert report["reason"] == "unsupported_language"
    assert report["supported_languages"] == ["python"]
    assert report["file_fallback"]["result"]["target"] == {"id": "lib.rs"}


def test_rebound_class_attribute_and_dynamic_expression_scopes_are_gaps():
    graph = analyze(
        {
            "auth.py": (
                "def validate(): pass\n"
                "class Validator:\n"
                "    def check(self): pass\n"
                "Validator.check = validate\n"
                "def wrapper(client):\n"
                "    Validator.check(client)\n"
                "    return [validate() for item in client]\n"
            ),
            "other.py": ("from auth import *\ndef wrapper():\n    return validate()\n"),
        }
    )
    for target in ("auth.py::validate", "auth.py::Validator.check"):
        assert query_symbol_graph(graph, target)["blast_score"] == 0
    assert {site.method for site in graph.sites if site.resolution == "unresolved"} == {
        "class_member_not_resolved",
        "unsupported_expression_scope",
        "dynamic_binding",
    }
