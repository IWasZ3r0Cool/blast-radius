# Copyright 2026 Christopher Wilson
# Licensed under the Apache License, Version 2.0
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

from blastradius import diff_review, review
from blastradius.diff_review import collect_review_facts
from blastradius.index import CLEAN_INDEX_META_KEY, build, db_path_for
from blastradius.store import Store
from blastradius.store import db as store_db
from blastradius.temporal.history import materialize_commit


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        encoding="utf-8",
    ).stdout.strip()


def _commit(repo: Path, message: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def _cli(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "blastradius.cli", *args],
        cwd=repo,
        capture_output=True,
        check=check,
    )


def _symlink(path: Path, target: str, *, directory: bool = False) -> None:
    try:
        path.symlink_to(target, target_is_directory=directory)
    except OSError as exc:
        pytest.skip(f"Source symlinks are unavailable: {exc}")


def _stage_blob(repo: Path, path: str, data: bytes, *, mode: str = "100644") -> None:
    blob = subprocess.run(
        ["git", "hash-object", "-w", "--stdin"], cwd=repo,
        input=data, capture_output=True, check=True,
    ).stdout.decode("ascii").strip()
    _git(repo, "update-index", "--add", "--cacheinfo", f"{mode},{blob},{path}")


def _stage_symlink(repo: Path, path: str, target: str) -> None:
    _stage_blob(repo, path, os.fsencode(target), mode="120000")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-b", "main")
    _git(tmp_path, "config", "user.name", "Test")
    _git(tmp_path, "config", "user.email", "test@example.com")
    _git(tmp_path, "config", "commit.gpgsign", "false")
    _git(tmp_path, "config", "tag.gpgsign", "false")
    _git(tmp_path, "config", "core.autocrlf", "false")
    (tmp_path / ".gitignore").write_text(".blastradius/\nblastradius.json\n")
    return tmp_path


def test_review_matches_golden_from_nested_directory(repo: Path) -> None:
    (repo / "b.py").write_text("import a\n")
    (repo / "a.py").write_text("import b\n")
    (repo / "independent.py").write_text("import os\n")
    build(str(repo))
    db_path_for(repo).unlink()

    nested = repo / "nested"
    nested.mkdir()
    golden = Path(__file__).with_name("fixtures") / "review_snapshot.md"
    expected = golden.read_text(encoding="utf-8").encode("utf-8")
    assert _cli(nested, "review").stdout == expected

    destination = nested / "review.md"
    result = _cli(nested, "review", "--out", "review.md")
    assert result.stdout == b""
    assert destination.read_bytes() == expected


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
def test_symbol_review_distinguishes_staged_deletion_and_disk_restoration(
    repo: Path, newline: bytes
) -> None:
    path = repo / "subject.py"
    original = b"def calculate():\n    return 1\n"
    path.write_bytes(original)
    (repo / "consumer.py").write_text(
        "from subject import calculate\n\ndef run():\n    return calculate()\n"
    )
    base = _commit(repo, "base")
    if newline == b"\r\n":
        _git(repo, "config", "core.autocrlf", "true")
    _git(repo, "rm", "subject.py")
    restored_bytes = original.replace(b"\n", newline)
    path.write_bytes(restored_bytes)

    staged = _cli(repo, "review", "--staged").stdout.decode()
    assert f"- Base: `HEAD` → `{base}`" in staged
    assert "removed `subject.py::calculate`" in staged
    assert "`consumer.py::run` → `subject.py::calculate`" in staged
    assert "base call" in staged

    restored = _cli(repo, "review", "--worktree").stdout.decode()
    assert "## Changed files (0)" in restored
    assert "## Changed symbols (0)" in restored
    assert "## Test recommendations (0)" in restored
    assert "Observed test coverage: unknown" in restored

    path.write_bytes(restored_bytes.replace(b"return 1", b"return 2"))
    edited = _cli(repo, "review", "--worktree").stdout.decode()
    assert "## Changed symbols (1)" in edited
    assert "modified `subject.py::calculate`" in edited
    assert _cli(repo, "review", "--staged").stdout.decode() == staged
    assert not db_path_for(repo).exists()


def test_revision_review_maps_exact_symbols_and_pairs_git_file_renames(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    subject = repo / "subject.py"
    original = (
        "def update():\n    first = 1\n    second = 2\n    total = first + second\n"
        "    return total\n\n"
        "def untouched():\n    return 'sibling'\n\n"
        "def old_name():\n    return 'rename'\n\n"
        "def deleted():\n    return 'removed'\n\n"
        "class Service:\n    def compute(self):\n        return 'old result'\n\n"
        "    def sibling(self):\n        return 'same method'\n"
    )
    subject.write_text(original)
    moved = "def move_me():\n    return 'moved across files'\n"
    (repo / "origin.py").write_text("def stay():\n    return 'origin'\n\n" + moved)
    (repo / "destination.py").write_text("def here():\n    return 'destination'\n")
    (repo / "plain.py").write_text("def pure():\n    return 'pure file rename'\n")
    rename_body = (
        "def paired(value):\n    phase_one = value + 12345\n"
        "    phase_two = phase_one * 77777\n    phase_three = phase_two + value\n"
        "    return phase_three\n\n"
        "def preserved():\n    return 'same across file paths'\n"
    )
    (repo / "before.py").write_text(rename_body)
    base = _commit(repo, "baseline")
    _git(repo, "tag", "baseline")

    subject.write_text(
        original.replace("first = 1", "first = 10").replace("return total", "return total + 1")
        .replace("old_name", "new_name").replace("def deleted():\n    return 'removed'\n\n", "")
        .replace("old result", "new result") + "\ndef created():\n    return 'new declaration'\n"
    )
    (repo / "origin.py").write_text("def stay():\n    return 'origin'\n")
    (repo / "destination.py").write_text("def here():\n    return 'destination'\n\n" + moved)
    (repo / "plain.py").rename(repo / "plain relocated.py")
    (repo / "before.py").unlink()
    (repo / "after.py").write_text(rename_body.replace("return phase_three", "return phase_three + 1"))
    head = _commit(repo, "head")
    subject.write_text("def workspace_only():\n    pass\n")
    _git(repo, "add", "subject.py")
    monkeypatch.setenv("GIT_DIFF_OPTS", "--unified=20")
    _git(repo, "config", "diff.interHunkContext", "20")

    facts = collect_review_facts(repo, mode="revisions", base="baseline", head="HEAD")
    assert facts["inputs"] == {
        "base": {"kind": "commit", "ref": "baseline", "commit": base},
        "head": {"kind": "commit", "ref": "HEAD", "commit": head},
    }
    symbols = [
        (item["status"], item["base"]["id"] if item["base"] else None,
         item["head"]["id"] if item["head"] else None)
        for item in facts["changed_symbols"]
    ]
    assert len(symbols) == len(set(symbols)) == 9
    assert set(symbols) == {
        ("modified", "before.py::paired", "after.py::paired"),
        ("added", None, "destination.py::move_me"),
        ("removed", "origin.py::move_me", None),
        ("modified", "subject.py::Service.compute", "subject.py::Service.compute"),
        ("added", None, "subject.py::created"),
        ("removed", "subject.py::deleted", None),
        ("added", None, "subject.py::new_name"),
        ("removed", "subject.py::old_name", None),
        ("modified", "subject.py::update", "subject.py::update"),
    }
    assert {
        (item["base_path"], item["head_path"], bool(item["hunks"]))
        for item in facts["changed_files"] if item["status"] == "renamed"
    } == {("before.py", "after.py", True), ("plain.py", "plain relocated.py", False)}
    nested = repo / "nested"
    nested.mkdir()
    result = _cli(nested, "review", "--base", "baseline", "--head", "HEAD", "--out", "report.md")
    assert result.stdout == b""
    report = (nested / "report.md").read_text(encoding="utf-8")
    assert f"- Comparison: `HEAD` → `{head}`" in report
    assert "## Changed symbols (9)" in report
    assert "workspace_only" not in report


def test_revision_review_preserves_case_distinct_paths(repo: Path) -> None:
    # Write the trees through the index so the checkout need not represent these names.
    _git(repo, "config", "core.ignorecase", "false")
    paths = {"Foo.py": "upper", "foo.py": "lower", "Pkg/a.py": "upper_pkg", "pkg/b.py": "lower_pkg"}
    for path, name in paths.items():
        _stage_blob(repo, path, f"def {name}():\n    return 1\n".encode())
    renamed = b"def relocated():\n    return 'moved without content changes'\n"
    _stage_blob(repo, "old/location.py", renamed)
    _git(repo, "commit", "-m", "before")

    for path, name in paths.items():
        _stage_blob(repo, path, f"def {name}():\n    return 2\n".encode())
    _git(repo, "update-index", "--force-remove", "--", "old/location.py")
    _stage_blob(repo, "new/location.py", renamed)
    _git(repo, "commit", "-m", "after")

    facts = collect_review_facts(repo, mode="revisions", base="HEAD^", head="HEAD")
    assert {row["head"]["id"] for row in facts["changed_symbols"]} == {
        f"{path}::{name}" for path, name in paths.items()
    }
    changes = facts["changed_files"]
    assert {
        (row["base_path"], row["head_path"], row["hunks"])
        for row in changes if row["status"] == "modified"
    } == {(path, path, ((2, 1, 2, 1),)) for path in paths}
    rename, = (row for row in changes if row["status"] == "renamed")
    assert (rename["base_path"], rename["head_path"]) == ("old/location.py", "new/location.py")


def test_worktree_review_uses_disk_for_head_and_index_paths(repo: Path) -> None:
    subject = repo / "subject.py"
    original = b"def before():\n    return 'base'\n\ndef sibling():\n    return 'unchanged'\n"
    subject.write_bytes(original)
    _commit(repo, "base")
    subject.write_bytes(original.replace(b"'base'", b"'unstaged'").replace(b"\n", b"\r\n"))
    (repo / "added.py").write_text("def index_only():\n    pass\n")
    _git(repo, "add", "added.py")
    (repo / "added.py").write_text("def on_disk():\n    pass\n")
    staged_before_intent = collect_review_facts(repo, mode="staged")
    (repo / "intent.py").write_text("def intended():\n    pass\n")
    _git(repo, "add", "-N", "intent.py")
    (repo / "untracked.py").write_text("def ignored():\n    pass\n")

    staged = collect_review_facts(repo, mode="staged")
    worktree = collect_review_facts(repo, mode="worktree")
    assert staged["changed_files"] == staged_before_intent["changed_files"]
    assert staged["inputs"]["head"] == staged_before_intent["inputs"]["head"]
    assert {item["head"]["id"] for item in staged["changed_symbols"]} == {"added.py::index_only"}
    assert {item["head"]["id"] for item in worktree["changed_symbols"]} == {
        "subject.py::before", "added.py::on_disk", "intent.py::intended",
    }
    assert {item["head_path"] for item in worktree["changed_files"]} == {
        "added.py", "intent.py", "subject.py",
    }
    assert staged["inputs"]["head"]["kind"] == "index"
    assert worktree["inputs"]["head"]["kind"] == "worktree"
    assert worktree["inputs"]["head"]["fingerprint"] != staged["inputs"]["head"]["fingerprint"]

    (repo / "empty.py").write_bytes(b"")
    _git(repo, "add", "empty.py")
    with_empty = collect_review_facts(repo, mode="staged")
    assert [(item["status"], item["head_path"]) for item in with_empty["changed_files"]] == [
        ("added", "added.py"), ("added", "empty.py"),
    ]
    assert with_empty["inputs"]["head"]["fingerprint"] != staged["inputs"]["head"]["fingerprint"]


@pytest.mark.parametrize("replacement,reason", [
    ("directory", "unsupported_file_type"),
    ("file_parent", "non_directory_parent"),
    ("symlink_parent", "symlinked_parent"),
])
def test_worktree_review_reports_blocked_paths_at_file_level(
    repo: Path, replacement: str, reason: str,
) -> None:
    package = repo / "pkg"
    package.mkdir()
    subject = package / "subject.py"
    subject.write_bytes(b"def calculate():\n    return 1\n")
    (repo / "consumer.py").write_bytes(b"from pkg.subject import calculate\n")
    _commit(repo, "base")

    subject.unlink()
    removed = collect_review_facts(repo, mode="worktree")
    assert [(item["status"], item["base"]["id"]) for item in removed["changed_symbols"]] == [
        ("removed", "pkg/subject.py::calculate"),
    ]
    if replacement == "directory":
        subject.mkdir()
    else:
        package.rmdir()
        if replacement == "file_parent":
            package.write_bytes(b"replacement\n")
        else:
            (repo / "other").mkdir()
            _symlink(package, "other", directory=True)

    facts = collect_review_facts(repo, mode="worktree")
    change, = facts["changed_files"]
    assert (change["status"], change["base_path"], change["head_path"], change["hunks"]) == (
        "modified", "pkg/subject.py", "pkg/subject.py", (),
    )
    assert facts["changed_symbols"] == []
    assert any(
        item["side"] == "head" and item["file"] == "pkg/subject.py" and reason in item["reasons"]
        for item in facts["file_fallbacks"]
    )
    base_fallback = next(item for item in facts["file_fallbacks"] if item["side"] == "base")
    assert base_fallback["dependents"] == [
        {"file": "consumer.py", "path": ["consumer.py", "pkg/subject.py"]},
    ]


@pytest.mark.parametrize("change_kind", ["mode_only", "content", "rename"])
def test_staged_review_keeps_mode_changes_with_hunks_and_renames(repo: Path, change_kind: str) -> None:
    original = (
        b"def calculate(value):\n    first = value * 1000\n    second = first * 2000\n"
        b"    return first + second\n\ndef sibling():\n    return 'untouched declaration'\n"
    )
    path = "before.py"
    (repo / path).write_bytes(original)
    _commit(repo, "base")
    if change_kind == "rename":
        path = "after.py"
        _git(repo, "mv", "before.py", path)
    if change_kind != "mode_only":
        (repo / path).write_bytes(original.replace(b"first + second", b"first - second"))
        _git(repo, "add", path)
    _git(repo, "update-index", "--chmod=+x", path)

    facts = collect_review_facts(repo, mode="staged")
    change, = facts["changed_files"]
    assert change["status"] == ("renamed" if change_kind == "rename" else "modified")
    assert (change["base_path"], change["head_path"]) == ("before.py", path)
    assert (change["base_mode"], change["head_mode"]) == ("100644", "100755")
    if change_kind == "mode_only":
        assert change["reason"] == "mode_change"
        assert facts["changed_symbols"] == []
    else:
        assert change["hunks"] == ((4, 1, 4, 1),)
        assert [(item["base"]["id"], item["head"]["id"]) for item in facts["changed_symbols"]] == [
            ("before.py::calculate", f"{path}::calculate"),
        ]
    assert "mode `100644` → `100755`" in _cli(repo, "review", "--staged").stdout.decode("utf-8")


@pytest.mark.parametrize("mode,native_link", [
    ("worktree", False), ("staged", False), ("revisions", False), ("worktree", True),
])
def test_review_reports_alias_symbols_when_the_target_changes(
    repo: Path, mode: str, native_link: bool,
) -> None:
    _git(repo, "config", "core.symlinks", str(native_link).lower())
    original = b"def calculate():\n    return 1\n\ndef sibling():\n    return 'untouched'\n"
    target = repo / "target.py"
    target.write_bytes(original)
    (repo / "consumer.py").write_bytes(b"from alias import calculate\n\ndef run():\n    return calculate()\n")
    _git(repo, "add", "-A")
    if native_link:
        (repo / "links").mkdir()
        _symlink(repo / "alias.py", "links/entry")
        _symlink(repo / "links" / "entry", "../target.py")
        _git(repo, "add", "alias.py", "links/entry")
    else:
        _stage_symlink(repo, "alias.py", "links/entry")
        _stage_symlink(repo, "links/entry", "../target.py")
    _git(repo, "commit", "-m", "before")
    base = _git(repo, "rev-parse", "HEAD")
    if not native_link:
        _git(repo, "checkout", "--", "alias.py", "links/entry")
        assert not (repo / "alias.py").is_symlink()

    assert collect_review_facts(repo, mode="worktree")["changed_files"] == []
    target.write_bytes(original.replace(b"return 1", b"return 2"))
    if mode != "worktree":
        _git(repo, "add", "target.py")
        if mode == "revisions":
            _git(repo, "commit", "-m", "change target")
        # The staged and revision snapshots must never read the current link or source.
        (repo / "alias.py").write_bytes(b"missing.py")
        target.write_bytes(b"def workspace_only():\n    pass\n")

    kwargs = {"base": base, "head": "HEAD"} if mode == "revisions" else {}
    facts = collect_review_facts(repo, mode=mode, **kwargs)
    change, = facts["changed_files"]
    assert (change["head_path"], change["hunks"]) == ("target.py", ((2, 1, 2, 1),))
    symbols = {item["head"]["id"]: item for item in facts["changed_symbols"]}
    assert set(symbols) == {"target.py::calculate", "alias.py::calculate"}
    assert "via_symlink" not in symbols["target.py::calculate"]
    assert symbols["alias.py::calculate"]["via_symlink"] == {
        "base": "target.py", "head": "target.py",
    }
    caller, = facts["affected_callers"]
    assert {(item["side"], tuple(item["path"])) for item in caller["evidence"]} == {
        ("base", ("consumer.py::run", "alias.py::calculate")),
        ("head", ("consumer.py::run", "alias.py::calculate")),
    }
    if mode == "worktree":
        report = _cli(repo, "review", "--worktree").stdout.decode("utf-8")
        assert "## Changed files (1)" in report
        assert "modified `alias.py::calculate` (via symlink to `target.py`)" in report


def test_worktree_review_keeps_base_alias_evidence_when_target_disappears(repo: Path) -> None:
    _git(repo, "config", "core.symlinks", "false")
    source = repo / "extensionless"
    original = b"def calculate():\n    return 1\n"
    source.write_bytes(original)
    (repo / "alternate").write_bytes(original.replace(b"return 1", b"return 3"))
    (repo / "test_alias.py").write_bytes(b"def test_something():\n    assert True\n")
    (repo / "consumer.py").write_bytes(b"from alias import calculate\n\ndef run():\n    return calculate()\n")
    _git(repo, "add", "-A")
    _stage_symlink(repo, "alias.py", "extensionless")
    _git(repo, "commit", "-m", "before")
    _git(repo, "checkout", "--", "alias.py")

    source.write_bytes(original.replace(b"return 1", b"return 2"))
    edited = collect_review_facts(repo, mode="worktree")
    assert [item["head_path"] for item in edited["changed_files"]] == ["extensionless"]
    modified, = edited["changed_symbols"]
    assert modified["head"]["id"] == "alias.py::calculate"
    assert modified["via_symlink"]["head"] == "extensionless"
    candidate, = edited["test_candidates"]
    assert candidate["file"] == "test_alias.py"
    reason, = candidate["evidence"]
    assert (reason["kind"], reason["rule"], reason["changed_file"]) == (
        "heuristic", "matching_module_name", "alias.py",
    )

    source.write_bytes(original)
    alias = repo / "alias.py"
    alias.write_bytes(b"alternate")
    retargeted = collect_review_facts(repo, mode="worktree")
    assert [item["head_path"] for item in retargeted["changed_files"]] == ["alias.py"]
    linked, = retargeted["changed_symbols"]
    assert linked["head"]["id"] == "alias.py::calculate"
    assert linked["via_symlink"] == {"base": "extensionless", "head": "alternate"}
    assert retargeted["test_candidates"] == [candidate]

    alias.write_bytes(b"extensionless")
    source.unlink()
    facts = collect_review_facts(repo, mode="worktree")
    uncertain, = facts["changed_symbols"]
    assert uncertain["status"] == "changed"
    assert uncertain["base"]["id"] == "alias.py::calculate"
    assert uncertain["head"] is None
    assert facts["graph_gaps"]["head"]["unresolved_symlinks"]["alias.py"] == "missing_symlink_target"
    caller, = facts["affected_callers"]
    assert [(item["side"], item["path"]) for item in caller["evidence"]] == [
        ("base", ["consumer.py::run", "alias.py::calculate"]),
    ]


def test_staged_review_resolves_symlinked_ignore_and_reports_unsafe_links(repo: Path) -> None:
    (repo / "rules").write_bytes(b"excluded.py\n")
    excluded = repo / "excluded.py"
    excluded.write_bytes(b"def hidden():\n    return 1\n")
    _git(repo, "add", "-A")
    for path, target in {
        ".gitignore": "rules", "escape.py": "../escape", "broken.py": "missing.py",
        "cycle.py": "other", "other": "cycle.py", "blocked.py": "excluded.py/../excluded.py",
    }.items():
        _stage_symlink(repo, path, target)
    _git(repo, "commit", "-m", "before")
    excluded.write_bytes(b"def hidden():\n    return 2\n")
    _git(repo, "add", "excluded.py")

    facts = collect_review_facts(repo, mode="staged")
    assert [item["head_path"] for item in facts["changed_files"]] == ["excluded.py"]
    assert facts["changed_symbols"] == []
    assert facts["graph_gaps"]["head"]["unresolved_symlinks"] == {
        "blocked.py": "unsupported_symlink_target", "broken.py": "missing_symlink_target",
        "cycle.py": "symlink_resolution_limit", "escape.py": "unsafe_symlink_target",
        "other": "symlink_resolution_limit",
    }
    report = _cli(repo, "review", "--staged").stdout.decode("utf-8")
    assert "`escape.py`: unsafe symlink target" in report


@pytest.mark.parametrize("prefix", [b"", b"r", b"f", b"rf"])
def test_diff_review_maps_whitespace_inside_multiline_strings(repo: Path, prefix: bytes) -> None:
    path = repo / "subject.py"
    first = b"first {1}" if b"f" in prefix else b"first"
    before = b'def message():\n    return ' + prefix + b'"""' + first + b'\n  \nlast"""\n'
    path.write_bytes(before)
    (repo / "consumer.py").write_bytes(b"from subject import message\n\ndef run():\n    return message()\n")
    _commit(repo, "before")
    path.write_bytes(before.replace(b"\n  \n", b"\n    \n"))

    facts = collect_review_facts(repo, mode="worktree")
    assert [(item["status"], item["head"]["id"]) for item in facts["changed_symbols"]] == [
        ("modified", "subject.py::message")
    ]
    caller, = facts["affected_callers"]
    assert caller["id"] == "consumer.py::run"
    assert {(item["side"], tuple(item["path"])) for item in caller["evidence"]} == {
        ("base", ("consumer.py::run", "subject.py::message")),
        ("head", ("consumer.py::run", "subject.py::message")),
    }


@pytest.mark.parametrize("before", [
    b"class Service:\n    def a(self):\n        return 1\n  \n    def b(self):\n        return 2\n",
    b'def message():\n    return (\n        "first"\n  \n        "last"\n    )\n',
    b'def message():\n    return f"""{(1\n  \n+ 2)}"""\n',
])
def test_diff_review_keeps_layout_whitespace_at_file_level(repo: Path, before: bytes) -> None:
    path = repo / "subject.py"
    path.write_bytes(before)
    _commit(repo, "before")
    path.write_bytes(before.replace(b"\n  \n", b"\n    \n"))

    facts = collect_review_facts(repo, mode="worktree")
    assert facts["changed_symbols"] == []
    assert [(item["side"], item["file"], item["reasons"]) for item in facts["file_fallbacks"]] == [
        ("base", "subject.py", ["unmapped_hunk"]),
        ("head", "subject.py", ["unmapped_hunk"]),
    ]


@pytest.mark.parametrize("sparse_index", ["--sparse-index", "--no-sparse-index"])
def test_worktree_review_keeps_sparse_callers(repo: Path, sparse_index: str) -> None:
    app = repo / "app"
    app.mkdir()
    (app / "__init__.py").write_bytes(b"")
    subject = app / "subject.py"
    subject.write_bytes(b"def calculate():\n    return 1\n")
    checks = repo / "tests"
    checks.mkdir()
    test = checks / "test_subject.py"
    test.write_bytes(b"from app.subject import calculate\n\ndef test_calculate():\n    assert calculate()\n")
    _commit(repo, "before")
    _git(repo, "sparse-checkout", "set", "--cone", sparse_index, "app")
    _git(repo, "config", "core.autocrlf", "true")
    subject.write_bytes(b"def calculate():\r\n    return 1\r\n")
    assert not test.exists()
    index_before = (repo / ".git" / "index").read_bytes()

    assert collect_review_facts(repo, mode="worktree")["changed_files"] == []
    subject.write_bytes(b"def calculate():\r\n    return 2\r\n")
    facts = collect_review_facts(repo, mode="worktree")
    assert [item["head_path"] for item in facts["changed_files"]] == ["app/subject.py"]
    assert [(item["status"], item["head"]["id"]) for item in facts["changed_symbols"]] == [
        ("modified", "app/subject.py::calculate")
    ]
    caller, = facts["affected_callers"]
    assert caller["id"] == "tests/test_subject.py::test_calculate"
    assert {item["side"] for item in caller["evidence"]} == {"base", "head"}
    candidate, = facts["test_candidates"]
    assert candidate["file"] == "tests/test_subject.py"
    assert any(item["kind"] == "static" and item["side"] == "head" for item in candidate["evidence"])
    assert not test.exists()
    assert (repo / ".git" / "index").read_bytes() == index_before

    subject.unlink()
    removed, = collect_review_facts(repo, mode="worktree")["changed_files"]
    assert (removed["status"], removed["base_path"], removed["head_path"]) == (
        "removed", "app/subject.py", None,
    )


def test_worktree_review_uses_sparse_index_edits_until_a_file_is_present(repo: Path) -> None:
    (repo / "app").mkdir()
    (repo / "app" / "present.py").write_bytes(b"value = 1\n")
    outside = repo / "outside"
    outside.mkdir()
    path = outside / "feature.py"
    original = b"def feature():\n    return 1\n"
    path.write_bytes(original)
    _commit(repo, "before")
    _git(repo, "sparse-checkout", "set", "--cone", "app")

    outside.mkdir(exist_ok=True)
    path.write_bytes(original.replace(b"return 1", b"return 2"))
    _git(repo, "add", "--sparse", "outside/feature.py")
    path.unlink()
    _git(repo, "update-index", "--skip-worktree", "outside/feature.py")
    assert _git(repo, "ls-files", "-t", "outside/feature.py") == "S outside/feature.py"

    staged = collect_review_facts(repo, mode="staged")
    worktree = collect_review_facts(repo, mode="worktree")
    assert worktree["changed_files"] == staged["changed_files"]
    symbol, = worktree["changed_symbols"]
    assert symbol["status"] == "modified"
    assert symbol["head"]["id"] == "outside/feature.py::feature"

    path.write_bytes(original)
    assert collect_review_facts(repo, mode="worktree")["changed_files"] == []
    path.unlink()
    _git(repo, "rm", "-f", "--sparse", "outside/feature.py")
    removed, = collect_review_facts(repo, mode="worktree")["changed_symbols"]
    assert removed["status"] == "removed"
    assert removed["base"]["id"] == "outside/feature.py::feature"


@pytest.mark.parametrize("autocrlf,attributes", [
    ("true", b""),
    ("input", b""),
    ("false", b"*.py eol=crlf\n"),
    ("false", b"*.py text=auto eol=crlf\n"),
    ("false", b"*.py crlf=input\n"),
])
def test_worktree_review_honors_git_eol_policy(repo: Path, autocrlf: str, attributes: bytes) -> None:
    path = repo / "subject.py"
    original = b"def calculate():\n    return 1\n\ndef sibling():\n    return 2\n"
    path.write_bytes(original)
    (repo / ".gitattributes").write_bytes(attributes)
    _commit(repo, "before")
    _git(repo, "config", "core.autocrlf", autocrlf)
    checkout = original.replace(b"\n", b"\r\n")
    path.write_bytes(checkout)
    assert _git(repo, "diff", "HEAD", "--name-only") == ""

    clean = collect_review_facts(repo, mode="worktree")
    for field in ("changed_files", "changed_symbols", "file_fallbacks", "test_candidates"):
        assert clean[field] == []

    edited = checkout.replace(b"return 1", b"return 3")
    path.write_bytes(edited)
    assert _git(repo, "diff", "HEAD", "--name-only") == "subject.py"
    index_before = (repo / ".git" / "index").read_bytes()
    facts = collect_review_facts(repo, mode="worktree")
    change, = facts["changed_files"]
    assert change["hunks"] == ((2, 1, 2, 1),)
    symbol, = facts["changed_symbols"]
    assert symbol["head"]["id"] == "subject.py::calculate"
    assert facts["file_fallbacks"] == []
    assert path.read_bytes() == edited
    assert (repo / ".git" / "index").read_bytes() == index_before


def test_worktree_review_preserves_git_binary_and_legacy_crlf(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    global_config = repo / ".git" / "test-global-config"
    global_config.write_bytes(b"[core]\n\tautocrlf = true\n")
    global_attrs = repo / ".git" / "test-global-attributes"
    global_attrs.write_bytes(b"*.dat text\n")
    _git(repo, "config", "--file", str(global_config), "core.attributesFile", str(global_attrs))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(global_config))
    attrs = repo / ".gitattributes"
    attrs.write_bytes(b"legacy.dat -text\nraw.dat -text eol=crlf\nbinary.dat text=auto\n")
    (repo / "legacy.dat").write_bytes(b"first\r\nlast\r\n")
    (repo / "raw.dat").write_bytes(b"retained\n")
    (repo / "binary.dat").write_bytes(b"\0retained\n")
    _commit(repo, "legacy bytes")
    attrs.write_bytes(attrs.read_bytes().replace(b"legacy.dat -text", b"legacy.dat text=auto"))
    _commit(repo, "enable automatic text classification")
    _git(repo, "config", "core.autocrlf", "true")
    assert collect_review_facts(repo, mode="worktree")["changed_files"] == []

    (repo / "raw.dat").write_bytes(b"retained\r\n")
    (repo / "binary.dat").write_bytes(b"\0retained\r\n")
    (repo / "legacy.dat").write_bytes(b"changed\r\nlast\r\n")
    expected = _git(repo, "diff", "HEAD", "--name-only").splitlines()
    assert expected == ["binary.dat", "legacy.dat", "raw.dat"]
    facts = collect_review_facts(repo, mode="worktree")
    changes = {item["head_path"]: item for item in facts["changed_files"]}
    assert sorted(changes) == expected
    assert changes["binary.dat"]["reason"] == "binary_file"
    assert changes["legacy.dat"]["hunks"] == ((1, 1, 1, 1),)


def test_worktree_review_reads_eol_metadata_without_running_clean_filters(repo: Path) -> None:
    (repo / ".gitattributes").write_bytes(b"subject.py text filter=blocked\n")
    path = repo / "subject.py"
    source = b"def calculate():\n    return 1\n"
    path.write_bytes(source)
    _commit(repo, "before")
    _git(repo, "config", "filter.blocked.clean", "false")
    _git(repo, "config", "filter.blocked.required", "true")
    path.write_bytes(source.replace(b"\n", b"\r\n"))

    assert collect_review_facts(repo, mode="worktree")["changed_files"] == []


def test_diff_review_reports_file_fallback_and_preserves_mixed_hunks(repo: Path) -> None:
    (repo / "module.py").write_text("setting = 1\ndef task():\n    return 1\n")
    (repo / "imports.py").write_text(
        "import math\n\ndef display():\n    import math\n    return math.pi\n"
    )
    (repo / "consumer.py").write_text("from imports import display\n")
    (repo / "tests").mkdir()
    (repo / "tests" / "test_display.py").write_text("from consumer import display\n")
    (repo / "pyproject.toml").write_text("[tool.example]\nvalue = 1\n")
    (repo / "unsupported.js").write_text("export const mode = 1;\n")
    (repo / "picture.bin").write_bytes(b"\0before")
    (repo / "broken.py").write_text("def snapshot():\n    return 1\n")
    _commit(repo, "before")

    (repo / "module.py").write_text("setting = 2\ndef task(flag=False):\n    return 1\n")
    (repo / "imports.py").write_text("import cmath\n\ndef display():\n    import cmath\n    return math.pi\n")
    (repo / "pyproject.toml").write_text("[tool.example]\nvalue = 2\n")
    (repo / "unsupported.js").write_text("export const mode = 2;\n")
    (repo / "picture.bin").write_bytes(b"\0after")
    (repo / "broken.py").write_text("def snapshot(\n")

    facts = collect_review_facts(repo, mode="worktree")
    assert {(item["status"], (item["head"] or item["base"])["id"])
            for item in facts["changed_symbols"]} == {
        ("modified", "module.py::task"), ("changed", "broken.py::snapshot"),
    }
    fallback = {(item["side"], item["file"]): item for item in facts["file_fallbacks"]}
    assert "unmapped_hunk" in fallback["head", "module.py"]["reasons"]
    assert "import_only" in fallback["head", "imports.py"]["reasons"]
    assert fallback["head", "imports.py"]["dependents"] == [
        {"file": "consumer.py", "path": ["consumer.py", "imports.py"]},
        {"file": "tests/test_display.py", "path": ["tests/test_display.py", "consumer.py", "imports.py"]},
    ]
    assert "configuration" in fallback["head", "pyproject.toml"]["reasons"]
    assert fallback["head", "pyproject.toml"]["dependents"] is None
    assert "unsupported_language" in fallback["head", "unsupported.js"]["reasons"]
    assert "binary_file" in fallback["head", "picture.bin"]["reasons"]
    assert "parse_error" in fallback["head", "broken.py"]["reasons"]
    assert facts["test_candidates"] == [{
        "file": "tests/test_display.py",
        "evidence": [{
            "kind": "static", "side": side, "reason": "File dependency path",
            "path": ["tests/test_display.py", "consumer.py", "imports.py"],
        } for side in ("base", "head")],
    }]
    report = _cli(repo, "review", "--worktree").stdout.decode()
    assert "File-level fallback" in report
    assert "`consumer.py` → `imports.py`" in report
    assert "Observed test coverage: unknown" in report


def test_diff_review_deduplicates_callers_and_recommends_tests_with_evidence(repo: Path) -> None:
    tests = repo / "tests"
    tests.mkdir()
    subject = repo / "orders.py"
    subject.write_text(
        "def first():\n    amount = 1\n    rate = 2\n    total = amount * rate\n    return total\n\n"
        "def second():\n    return 'before'\n\n"
        "def gone():\n    return 'deleted symbol'\n"
    )
    original = subject.read_text()
    (repo / "runner.py").write_text(
        "from orders import first, second\n"
        "\ndef run():\n    return first() + first() + len(second())\n"
    )
    (tests / "test_orders.py").write_text(
        "from runner import run\n\ndef test_runner():\n    assert run() > 0\n"
    )
    (tests / "test_integration.py").write_text("from orders import second\n\nsecond()\n")
    (tests / "test_old_behavior.py").write_text(
        "from orders import gone\n\ndef test_old_behavior():\n    assert gone()\n"
    )
    (repo / "pricing.py").write_text("def price():\n    return 1\n")
    (tests / "test_pricing.py").write_text("raise RuntimeError('review never runs tests')\n")
    _commit(repo, "before")
    subject.write_text(
        original.replace("amount = 1", "amount = 3").replace("return total", "return total + 1")
        .replace("before", "after").replace("\n\ndef gone():\n    return 'deleted symbol'\n", "\n")
    )
    (repo / "pricing.py").write_text("def price():\n    return 2\n")

    facts = collect_review_facts(repo, mode="worktree")
    assert [item["id"] for item in facts["affected_callers"]].count("runner.py::run") == 1
    runner = next(item for item in facts["affected_callers"] if item["id"] == "runner.py::run")
    assert {(item["side"], item["target"]) for item in runner["evidence"]} == {
        ("base", "orders.py::first"), ("head", "orders.py::first"),
        ("base", "orders.py::second"), ("head", "orders.py::second"),
    }
    assert len(runner["evidence"]) == 4
    candidates = {item["file"]: item["evidence"] for item in facts["test_candidates"]}
    assert len(candidates) == len(facts["test_candidates"]) == 4
    assert {item["kind"] for item in candidates["tests/test_orders.py"]} == {"static", "heuristic"}
    assert any(item.get("path") == [
        "tests/test_orders.py::test_runner", "runner.py::run", "orders.py::first",
    ] for item in candidates["tests/test_orders.py"])
    assert {item["kind"] for item in candidates["tests/test_integration.py"]} == {"static"}
    assert {item["kind"] for item in candidates["tests/test_pricing.py"]} == {"heuristic"}
    assert {item["side"] for item in candidates["tests/test_old_behavior.py"]} == {"base"}
    assert candidates["tests/test_old_behavior.py"][0]["path"] == [
        "tests/test_old_behavior.py::test_old_behavior", "orders.py::gone",
    ]
    for evidence in candidates.values():
        for item in evidence:
            assert item["reason"]
            assert item["path"] if item["kind"] == "static" else item["rule"]
    assert facts["observed_test_coverage"] == "unknown"
    assert not facts["caller_evidence_truncated"]
    report = _cli(repo, "review", "--worktree").stdout.decode()
    assert "advisory" in report
    assert "static" in report and "heuristic" in report
    assert "Observed test coverage: unknown" in report
    assert "Caller evidence is incomplete" not in report


@pytest.mark.parametrize("limit", ["count", "depth"])
def test_diff_review_prioritizes_direct_callers_and_reports_omissions(
    repo: Path, monkeypatch: pytest.MonkeyPatch, limit: str,
) -> None:
    if limit == "count":
        monkeypatch.setattr(diff_review, "ITEM_LIMIT", 3)
    else:
        monkeypatch.setattr(diff_review, "PATH_HOP_LIMIT", 2)

    subject = repo / "subject.py"
    subject.write_bytes(b"def changed():\n    return 1\n")
    (repo / "callers.py").write_bytes(
        b"from subject import changed\n\n"
        b"def first():\n    return changed()\n\n"
        b"def second():\n    return changed()\n\n"
        b"def middle():\n    return first()\n\n"
        b"def distant():\n    return middle()\n\n"
        b"changed()\n"
    )
    (repo / "test_subject.py").write_bytes(b"def test_something():\n    assert True\n")
    _commit(repo, "before")
    subject.write_bytes(b"def changed():\n    return 2\n")

    facts = collect_review_facts(repo, mode="worktree")
    expected = {
        f"callers.py::{name}": [f"callers.py::{name}", "subject.py::changed"]
        for name in ("<module>", "first", "second")
    }
    if limit == "depth":
        expected["callers.py::middle"] = ["callers.py::middle", "callers.py::first", "subject.py::changed"]
    assert {row["id"] for row in facts["affected_callers"]} == set(expected)
    for row in facts["affected_callers"]:
        assert [(item["side"], item["path"]) for item in row["evidence"]] == [
            ("base", expected[row["id"]]), ("head", expected[row["id"]]),
        ]
    changed, = facts["changed_symbols"]
    assert changed["head"]["id"] == "subject.py::changed"
    test, = facts["test_candidates"]
    assert test["file"] == "test_subject.py"
    assert {item["kind"] for item in test["evidence"]} == {"heuristic"}
    assert facts["caller_evidence_truncated"]
    report = diff_review.render_diff_review(facts)
    assert "Caller evidence is incomplete" in report
    assert "Static test suggestions may also be incomplete" in report


@pytest.mark.parametrize(
    "args,message",
    [
        (("--staged", "--worktree"), b"Choose one review mode"),
        (("--ref", "HEAD", "--base", "HEAD", "--head", "HEAD"), b"Choose one review mode"),
        (("--head", "HEAD"), b"--base and --head must be supplied together"),
        (("--base", "missing", "--head", "HEAD"), b"Could not resolve commit ref: 'missing'"),
    ],
)
def test_diff_review_validates_modes(repo: Path, args: tuple[str, ...], message: bytes) -> None:
    _commit(repo, "base")
    result = _cli(repo, "review", *args, check=False)
    assert result.returncode != 0
    assert message in result.stderr


def test_review_ref_is_identical_across_base_snapshot_states(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (repo / "Old.java").write_text("package example;\nclass Old {}\n")
    (repo / "Main.java").write_text(
        "package example;\nimport example.Old;\nclass Main {}\n"
    )
    (repo / "café.md").write_text("Before\n")
    base = _commit(repo, "base")
    _git(repo, "tag", "-a", "baseline", "-m", "baseline")

    (repo / "Old.java").unlink()
    (repo / "New.java").write_text("package example;\nclass New {}\n")
    (repo / "Main.java").write_text(
        "package example;\nimport example.New;\nclass Main {}\n"
    )
    (repo / "café.md").write_text("After\n")
    head = _commit(repo, "swap dependency")
    build(str(repo))
    result = _cli(repo, "review", "--ref", "baseline").stdout
    report = result.decode("utf-8")
    assert f"- Base: `{base}`\n- HEAD: `{head}`\n" in report
    assert "### Added files (1)\n\n- `New.java`" in report
    assert "### Removed files (1)\n\n- `Old.java`" in report
    assert "### Modified files (2)\n\n- `Main.java`\n- `café.md`" in report
    assert "### Added edges (1)\n\n- `Main.java` → `New.java`" in report
    assert "### Removed edges (1)\n\n- `Main.java` → `Old.java`" in report

    _cli(repo, "history")
    assert _cli(repo, "review", "--ref", base).stdout == result

    with monkeypatch.context() as legacy, closing(Store(db_path_for(repo))) as store:
        legacy.setattr(store_db, "FULL_INDEX_SNAPSHOT_VERSION", "3")
        store.record_graph_snapshot(base, {"Main.java"}, set(), coverage="index")
    assert _cli(repo, "review", "--ref", base).stdout == result

    _git(repo, "checkout", "--detach", base)
    build(str(repo))
    _git(repo, "checkout", "--detach", head)
    build(str(repo))

    # These edits happened after the indexed commit and must not enter the report.
    (repo / "Main.java").write_text("class Main {}\n")
    (repo / "Uncommitted.java").write_text("class Uncommitted {}\n")

    def unexpected_analysis(*args):
        pytest.fail("Current full snapshots should be reused")

    monkeypatch.setattr(review, "analyze_commit", unexpected_analysis)
    assert review.build_review(repo, ref=base) == report
    assert _git(repo, "rev-parse", "HEAD") == head


def test_review_go_file_changes_touch_the_root_package(repo: Path) -> None:
    (repo / "go.mod").write_text("module example.com/app\n")
    (repo / "main.go").write_text("package main\n")
    (repo / "lib").mkdir()
    (repo / "lib" / "lib.go").write_text("package lib\n")
    base = _commit(repo, "base")
    build(str(repo))

    (repo / "main.go").write_text('package main\nimport "example.com/app/lib"\n')
    _commit(repo, "import library from root package")
    build(str(repo))

    report = _cli(repo, "review", "--ref", base).stdout.decode("utf-8")
    assert "## Top blast scores\n\nNo indexed files." in report
    assert "### Modified files (1)\n\n- `main.go`" in report
    assert "### Added edges (1)\n\n- `.` → `lib`" in report


@pytest.mark.parametrize("location", ["service", ".hidden", "build"])
def test_clean_index_is_independent_of_checkout_location(
    repo: Path, location: str
) -> None:
    (repo / "Main.java").write_text(
        "package example;\nimport example.Lib;\nclass Main {}\n"
    )
    (repo / "Lib.java").write_text("package example;\nclass Lib {}\n")
    (repo / "vendor").mkdir()
    (repo / "vendor" / "Ignored.java").write_text("class Ignored {}\n")
    head = _commit(repo, "base")

    checkout = repo.parent / f"{repo.name}-checkout" / location
    shutil.copytree(repo, checkout)
    expected = build(str(repo))
    data = build(str(checkout))
    assert data["nodes"] == expected["nodes"]
    assert data["links"] == expected["links"]
    assert {node["id"] for node in data["nodes"]} == {"Main.java", "Lib.java"}
    assert (
        _cli(checkout, "review", "--ref", head).stdout
        == _cli(repo, "review", "--ref", head).stdout
    )


def test_review_ref_accepts_harmless_ignored_artifacts(repo: Path) -> None:
    (repo / ".gitignore").write_text(
        ".blastradius/\nblastradius.json\n.DS_Store\n*.egg-info/\n"
    )
    (repo / "main.py").write_text("VALUE = 1\n")
    head = _commit(repo, "base")
    (repo / ".DS_Store").write_bytes(b"metadata")
    egg_info = repo / "demo.egg-info"
    egg_info.mkdir()
    (egg_info / "PKG-INFO").write_text("Name: demo\n")
    assert _git(repo, "status", "--porcelain") == ""

    build(str(repo))

    report = _cli(repo, "review", "--ref", head).stdout.decode("utf-8")
    assert "Graph coverage: full analyzer" in report
    assert "`main.py`" in report


def test_ignored_router_override_cannot_certify_a_working_graph(repo: Path) -> None:
    (repo / ".gitignore").write_text(".blastradius/\nblastradius.json\nbuild/\n")
    (repo / "auth.py").write_text(
        'router = APIRouter(prefix="/expected")\n'
        '@router.get("/users")\n'
        "def users():\n    return []\n"
    )
    (repo / "client.js").write_text('fetch("/expected/users");\n')
    head = _commit(repo, "committed API dependency")
    generated = repo / "build" / "local.py"
    generated.parent.mkdir()
    override = 'app.include_router(auth.router, prefix="/other")\n'
    edge = ("client.js", "auth.py")

    generated.write_text(override)
    assert _git(repo, "status", "--porcelain") == ""
    data = build(str(repo))
    assert edge not in {(link["source"], link["target"]) for link in data["links"]}
    with closing(Store(db_path_for(repo))) as store:
        assert store.snapshot_graph(head) is None
    rejected = _cli(repo, "review", "--ref", head, check=False)
    assert rejected.returncode == 1
    assert b"ignored files that affect the dependency graph" in rejected.stderr
    assert not rejected.stdout
    assert b"auth.py" in _cli(repo, "review").stdout

    generated.unlink()
    build(str(repo))
    assert (
        b"Graph coverage: full analyzer" in _cli(repo, "review", "--ref", head).stdout
    )
    with closing(Store(db_path_for(repo))) as store:
        verified = store.snapshot_graph(head)
        assert verified is not None and edge in verified.edges

    generated.write_text(override)
    build(str(repo))
    with closing(Store(db_path_for(repo))) as store:
        assert store.snapshot_graph(head) == verified
    assert _cli(repo, "review", "--ref", head, check=False).returncode == 1


def test_review_ref_keeps_tracked_symlinks_in_stored_deltas(repo: Path) -> None:
    (repo / "main.py").write_text("VALUE = 1\n")
    (repo / "target.py").write_text("VALUE = 2\n")
    base = _commit(repo, "base")
    build(str(repo))

    _symlink(repo / "alias-target", "target.py")
    _symlink(repo / "alias.py", "alias-target")
    (repo / "main.py").write_text("from alias import VALUE\n")
    _commit(repo, "import through tracked symlink")
    build(str(repo))

    report = _cli(repo, "review", "--ref", base).stdout.decode("utf-8")
    assert "Graph coverage: full analyzer" in report
    assert "### Added files (1)\n\n- `alias.py`" in report
    assert "### Added edges (1)\n\n- `main.py` → `alias.py`" in report


def test_review_ref_keeps_edges_for_a_git_type_change(repo: Path) -> None:
    (repo / "app.py").write_text("import before\n")
    (repo / "before.py").write_text("VALUE = 1\n")
    (repo / "after.py").write_text("VALUE = 2\n")
    (repo / "target.py").write_text("import after\n")
    base = _commit(repo, "base")
    build(str(repo))

    (repo / "app.py").unlink()
    _symlink(repo / "app.py", "target.py")
    _commit(repo, "replace app with a symlink")
    build(str(repo))

    report = _cli(repo, "review", "--ref", base).stdout.decode("utf-8")
    assert "### Modified files (1)\n\n- `app.py`" in report
    assert "### Added edges (1)\n\n- `app.py` → `after.py`" in report
    assert "### Removed edges (1)\n\n- `app.py` → `before.py`" in report
    changes = json.loads(_cli(repo, "changed-since", base, "--json").stdout)
    assert "app.py" not in changes["modified_files"]


def test_materialization_omits_escaping_and_cyclic_symlinks(repo: Path) -> None:
    (repo / "main.py").write_text("VALUE = 1\n")
    (repo / "readme.txt").write_text("Tracked documentation\n")
    outside = repo.parent / f"{repo.name}-external.txt"
    outside.write_text("External documentation\n")
    _symlink(repo / "absolute-link", str(outside))
    _symlink(repo / "escape-link", f"../{outside.name}")
    _symlink(repo / "escape-chain", "escape-link")
    _symlink(repo / "loop-a", "loop-b")
    _symlink(repo / "loop-b", "loop-a")
    _symlink(repo / "readme-link", "readme.txt")
    _symlink(repo / "readme-chain", "readme-link")
    head = _commit(repo, "base")

    destination = repo.parent / f"{repo.name}-materialized"
    destination.mkdir()
    materialize_commit(repo, head, destination)
    assert {path.name for path in destination.iterdir()} == {
        ".gitignore",
        "main.py",
        "readme.txt",
        "readme-link",
        "readme-chain",
    }
    assert (destination / "readme-chain").read_text() == "Tracked documentation\n"
    build(str(repo))
    assert _cli(repo, "review", "--ref", head).stdout


def test_graph_changing_external_symlink_prevents_certification(repo: Path) -> None:
    (repo / "main.py").write_text("VALUE = 1\n")
    outside = repo.parent / f"{repo.name}-external.css"
    outside.write_text("body { color: red; }\n")
    _symlink(repo / "external.css", str(outside))
    head = _commit(repo, "base")

    data = build(str(repo))
    assert "external.css" in {node["id"] for node in data["nodes"]}
    with closing(Store(db_path_for(repo))) as store:
        assert store.snapshot_graph(head) is None
    assert _cli(repo, "review", "--ref", head, check=False).returncode == 1


@pytest.mark.skipif(os.name == "nt", reason="Windows filenames cannot contain CR")
def test_review_ref_preserves_carriage_returns_in_tracked_paths(repo: Path) -> None:
    source = repo / "old\rname.py"
    source.write_text("VALUE = 1\n")
    base = _commit(repo, "base")
    build(str(repo))
    source.unlink()
    _commit(repo, "remove file")
    build(str(repo))

    report = _cli(repo, "review", "--ref", base).stdout.decode("utf-8")
    assert "Graph coverage: full analyzer" in report
    assert "### Removed files (1)\n\n- `old\\rname.py`" in report


def test_review_ref_requires_a_new_stamp_after_upgrade(repo: Path) -> None:
    (repo / "main.py").write_text("VALUE = 1\n")
    head = _commit(repo, "base")
    build(str(repo))
    graph = (repo / "blastradius.json").read_text(encoding="utf-8")
    old_stamp = f"v2:{head}:{hashlib.sha256(graph.encode('utf-8')).hexdigest()}"
    with closing(Store(db_path_for(repo))) as store:
        store.set_meta(CLEAN_INDEX_META_KEY, old_stamp)
        store._conn.commit()

    rejected = _cli(repo, "review", "--ref", head, check=False)
    assert rejected.returncode == 1
    assert b"run blastradius analyze . on a clean checkout" in rejected.stderr
    build(str(repo))
    assert _cli(repo, "review", "--ref", head).stdout


def test_review_ref_rejects_stale_and_dirty_indexes(repo: Path) -> None:
    source = repo / "a.py"
    source.write_text("VALUE = 1\n")
    _commit(repo, "base")
    build(str(repo))

    source.write_text("VALUE = 2\n")
    _commit(repo, "new head with identical dependency graph")
    stale = _cli(repo, "review", "--ref", "HEAD", check=False)
    assert stale.returncode == 1
    assert b"run blastradius analyze . on a clean checkout" in stale.stderr
    assert not stale.stdout

    build(str(repo))
    (repo / "dirty.py").write_text("import a\n")
    build(str(repo))
    dirty = _cli(repo, "review", "--ref", "HEAD", check=False)
    assert dirty.returncode == 1
    assert b"run blastradius analyze . on a clean checkout" in dirty.stderr
    assert not dirty.stdout
    assert b"dirty.py" in _cli(repo, "review").stdout


def test_review_ref_rejects_mismatched_artifact_and_invalid_ref(repo: Path) -> None:
    (repo / "a.py").write_text("VALUE = 1\n")
    _commit(repo, "base")
    build(str(repo))
    invalid = _cli(repo, "review", "--ref", "HEAD:a.py", check=False)
    assert invalid.returncode == 1
    assert b"Could not resolve commit ref" in invalid.stderr

    index = repo / "blastradius.json"
    data = json.loads(index.read_text(encoding="utf-8"))
    data["nodes"][0]["blast_score"] = 42
    index.write_text(json.dumps(data), encoding="utf-8")
    mismatch = _cli(repo, "review", "--ref", "HEAD", check=False)
    assert mismatch.returncode == 1
    assert b"run blastradius analyze . on a clean checkout" in mismatch.stderr
    assert not mismatch.stdout


def test_review_ref_requires_an_index_of_the_git_root(repo: Path) -> None:
    nested = repo / "nested"
    nested.mkdir()
    (nested / "a.py").write_text("VALUE = 1\n")
    _commit(repo, "base")
    build(str(nested))

    result = _cli(nested, "review", "--ref", "HEAD", check=False)
    assert result.returncode == 1
    assert b"from the Git repository root" in result.stderr
    assert b"a.py" in _cli(nested, "review").stdout


def test_review_limits_ranking_and_handles_deep_cycle(tmp_path: Path) -> None:
    chain = [f"{i:04}.py" for i in range(1200)]
    nodes = [{"id": path, "blast_score": 1} for path in reversed(chain)]
    nodes.append({"id": "self.py", "blast_score": 0})
    links = [
        {"source": source, "target": target}
        for source, target in zip(chain, chain[1:] + chain[:1])
    ]
    links.append({"source": "self.py", "target": "self.py"})
    (tmp_path / "blastradius.json").write_text(
        json.dumps({"nodes": nodes, "links": links})
    )
    report = _cli(tmp_path, "review").stdout.decode("utf-8")
    top, cycles = report.split("## Dependency cycle groups (2)")
    assert "1. `0000.py`" in top
    assert "20. `0019.py`" in top
    assert "0020.py" not in top
    assert "- `0000.py`, `0001.py`" in cycles
    assert "`1199.py`\n- `self.py`" in cycles


def test_review_reports_an_indexed_prisma_cycle(repo: Path) -> None:
    (repo / "schema.prisma").write_text(
        "model Alpha {\n  next Beta\n}\n"
        "model Beta {\n  next Gamma\n}\n"
        "model Gamma {\n  next Alpha\n}\n"
    )
    build(str(repo))

    report = _cli(repo, "review").stdout.decode("utf-8")
    assert "## Top blast scores\n\nNo indexed files." in report
    assert "## Dependency cycle groups (1)" in report
    assert (
        "- `schema.prisma:Alpha`, `schema.prisma:Beta`, `schema.prisma:Gamma`" in report
    )
