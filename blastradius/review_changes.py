# Authored by Christopher Wilson.
# Licensed under the Apache License, Version 2.0
"""Capture Git review inputs and compare the same bytes used for analysis."""

from __future__ import annotations

import hashlib
import os
import re
import stat
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from blastradius.import_graph.snapshot import Snapshot
from blastradius.index import git_resolve
from blastradius.temporal.history import (
    _git_cat_file_batch,
    _invalid_path_part,
    _tree_blobs,
)

REGULAR_MODES = {"100644", "100755"}
_HUNK = re.compile(rb"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", re.MULTILINE)


@dataclass(frozen=True)
class FileEntry:
    mode: str
    data: bytes | None
    error: str | None = None

    @property
    def regular(self) -> bool:
        return self.mode in REGULAR_MODES and self.data is not None


@dataclass(frozen=True)
class _IndexEntry:
    mode: str
    oid: str
    skip_worktree: bool


@dataclass(frozen=True)
class FileChange:
    status: str
    base_path: str | None
    head_path: str | None
    # One-based start and count on the base and comparison sides.
    hunks: tuple[tuple[int, int, int, int], ...] = ()
    reason: str | None = None


def _git(root: Path, *args: str, diff: bool = False) -> bytes:
    # GIT_DIFF_OPTS overrides the command line's context setting.
    result = subprocess.run(
        ["git", *args], cwd=root, stdin=subprocess.DEVNULL, check=False, capture_output=True, timeout=60,
        env={**os.environ, "GIT_DIFF_OPTS": "--unified=0", "GIT_ATTR_NOSYSTEM": "1"} if diff else None,
    )
    if result.returncode != 0 and not (diff and result.returncode == 1):
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(detail or f"git {args[0]} failed")
    return result.stdout


def _commit(root: Path, ref: str) -> str:
    commit = git_resolve(root, ref)
    if commit is None:
        raise ValueError(f"Could not resolve commit ref: {ref!r}")
    return commit


def _index_tree(
    root: Path, base_commit: str, base_tree: dict[str, tuple[str, str]]
) -> dict[str, tuple[str, str]]:
    # The cached delta also accounts for intent-to-add paths, whose empty
    # placeholder blobs in ls-files are outside the staged change set.
    changes = _git(
        root, "diff", "--cached", "--raw", "-z", "--no-abbrev", "--no-renames",
        "--no-ext-diff", "--no-relative", "--ignore-submodules=none",
        "--ita-invisible-in-index", base_commit, "--",
    )
    tree = base_tree.copy()
    records = iter(changes.rstrip(b"\0").split(b"\0") if changes else ())
    for header, path_bytes in zip(records, records, strict=True):
        _, mode, _, oid, status = header.decode("ascii").split()
        path = os.fsdecode(path_bytes)
        if status == "U":
            raise ValueError(f"Cannot review an unmerged Git index entry: {path!r}")
        if mode == "000000":
            tree.pop(path, None)
        else:
            tree[path] = mode, oid
    return tree


def _valid_path(path: str) -> bool:
    return all(
        part not in {"", ".", ".."} and not _invalid_path_part(part)
        for part in path.split("/")
    )


def _disk_entry(
    root: Path, path: str, gitlink: str | None, *, filemode: bool
) -> tuple[FileEntry | None, bool]:
    """Return the disk entry and whether the path was absent."""
    if not _valid_path(path):
        return FileEntry("unknown", None, "unsupported_path"), False
    local = root / path
    try:
        # A tracked directory can be replaced by a symlink. Never follow it
        # while reading the recorded descendants.
        if local.parent.resolve() != local.parent:
            return None, False
        mode = local.lstat().st_mode
        if stat.S_ISREG(mode):
            executable = filemode and bool(mode & stat.S_IXUSR)
            return FileEntry("100755" if executable else "100644", local.read_bytes()), False
        if stat.S_ISLNK(mode):
            return FileEntry("120000", os.fsencode(os.readlink(local))), False
        if stat.S_ISDIR(mode):
            if gitlink is None:
                return None, False
            oid = git_resolve(local, "HEAD") if (local / ".git").exists() else None
            return FileEntry("160000", (oid or gitlink).encode("ascii")), False
        return FileEntry("unknown", None, "unsupported_file_type"), False
    except FileNotFoundError:
        return None, True
    except NotADirectoryError:
        return None, False
    except (OSError, RuntimeError):
        return FileEntry("unknown", None, "unreadable"), False


def _normalize_worktree_eol(
    root: Path, entries: dict[str, FileEntry], candidates: set[str], overlay_commit: str | None,
) -> None:
    if not candidates:
        return
    config = subprocess.run(
        ["git", "config", "--type=bool-or-str", "--get", "core.autocrlf"],
        cwd=root, stdin=subprocess.DEVNULL, check=False, capture_output=True, timeout=10,
    )
    auto_default = config.stdout.strip() in {b"true", b"input"}
    # --eol gives Git's effective text attribute and its binary classification
    # without running filters. The HEAD overlay includes paths restored on disk
    # after their removal from the index.
    overlay = [f"--with-tree={overlay_commit}"] if overlay_commit else []
    records = _git(root, "ls-files", "--cached", "--eol", "-z", *overlay)
    for record in records.split(b"\0"):
        if not record:
            continue
        header, path_bytes = record.split(b"\t", 1)
        path = os.fsdecode(path_bytes)
        if path not in candidates:
            continue
        index_eol, worktree_eol, attrs = header.split(maxsplit=2)
        action = attrs.removeprefix(b"attr/").rstrip().split(b" ", 1)[0]
        automatic = action == b"text=auto" or (not action and auto_default)
        # Under automatic conversion Git preserves CRLF already in the index.
        if action == b"text" or (
            automatic and worktree_eol in {b"w/crlf", b"w/mixed"}
            and index_eol not in {b"i/crlf", b"i/mixed"}
        ):
            entry = entries[path]
            assert entry.data is not None
            entries[path] = replace(entry, data=entry.data.replace(b"\r\n", b"\n"))


def _worktree(
    root: Path, base_commit: str, tree: dict[str, tuple[str, str]], base_entries: dict[str, FileEntry]
) -> dict[str, FileEntry]:
    entries = _git(root, "ls-files", "-t", "--cached", "--stage", "--full-name", "-z")
    index: dict[str, _IndexEntry] = {}
    for entry in entries.split(b"\0"):
        if entry:
            header, path_bytes = entry.split(b"\t", 1)
            tag, mode, oid, stage = header.decode("ascii").split()
            path = os.fsdecode(path_bytes)
            if stage == "0" or path not in index:
                index[path] = _IndexEntry(mode, oid, stage == "0" and tag == "S")

    config = subprocess.run(
        ["git", "config", "--bool", "--get", "core.filemode"],
        cwd=root, check=False, capture_output=True, timeout=10,
    )
    filemode = config.stdout.strip() != b"false"
    captured = {}
    sparse = {}
    eol_candidates = set()
    for path in sorted(tree.keys() | index.keys()):
        indexed = index.get(path)
        mode, oid = (indexed.mode, indexed.oid) if indexed else tree[path]
        entry, absent = _disk_entry(root, path, oid if mode == "160000" else None, filemode=filemode)
        if entry is not None:
            if not filemode and entry.regular and mode in REGULAR_MODES:
                entry = FileEntry(mode, entry.data)
            captured[path] = entry
            # For a HEAD-only path, an exact on-disk restoration is unchanged
            # even if automatic conversion would alter its old blob's bytes.
            if (
                entry.regular and entry.data is not None and b"\r\n" in entry.data
                and (indexed or entry.data != base_entries[path].data)
            ):
                eol_candidates.add(path)
        elif absent and indexed and indexed.skip_worktree:
            sparse[path] = mode, oid

    overlay_commit = base_commit if eol_candidates - index.keys() else None
    _normalize_worktree_eol(root, captured, eol_candidates, overlay_commit)
    blobs = _git_cat_file_batch(root, sorted({
        oid for path, (mode, oid) in sparse.items()
        if mode != "160000" and tree.get(path) != (mode, oid)
    }))
    for path, (mode, oid) in sparse.items():
        if tree.get(path) == (mode, oid):
            captured[path] = base_entries[path]
        else:
            captured[path] = FileEntry(mode, oid.encode("ascii") if mode == "160000" else blobs[oid])
    return captured


def _fingerprint(entries: dict[str, FileEntry]) -> str:
    digest = hashlib.sha256(b"blastradius-review-v1\0")
    for path, entry in sorted(entries.items()):
        digest.update(os.fsencode(path) + b"\0" + entry.mode.encode("ascii") + b"\0")
        if entry.data is None:
            digest.update(b"\0" + (entry.error or "unknown").encode("ascii") + b"\0")
        else:
            digest.update(b"\1" + hashlib.sha256(entry.data).digest())
    return digest.hexdigest()


def capture_comparison(
    start: Path, mode: str, base: str | None, head: str | None
) -> tuple[Path, dict, dict[str, FileEntry], dict[str, FileEntry]]:
    """Return provenance and immutable file contents for the requested comparison."""
    if mode == "revisions":
        if base is None or head is None:
            raise ValueError("--base and --head must be supplied together")
    elif mode not in {"staged", "worktree"} or base is not None or head is not None:
        raise ValueError("Choose staged, working-tree, or explicit revision review")
    root_bytes = _git(start, "rev-parse", "--show-toplevel")
    root = Path(os.fsdecode(root_bytes.removesuffix(b"\n"))).resolve()
    base_ref = base if base is not None else "HEAD"
    base_commit = _commit(root, base_ref)
    base_tree = _tree_blobs(root, base_commit, include_gitlinks=True)
    if mode == "revisions":
        assert head is not None
        head_commit = _commit(root, head)
        head_tree = _tree_blobs(root, head_commit, include_gitlinks=True)
        head_input = {"kind": "commit", "ref": head, "commit": head_commit}
    elif mode == "staged":
        head_tree = _index_tree(root, base_commit, base_tree)
        head_input = {"kind": "index"}
    else:
        head_tree = {}
        head_input = {"kind": "worktree"}

    blobs = _git_cat_file_batch(root, sorted({
        oid for tree in (base_tree, head_tree) for mode_bits, oid in tree.values()
        if mode_bits != "160000"
    }))

    def capture(tree: dict[str, tuple[str, str]]) -> dict[str, FileEntry]:
        return {
            path: FileEntry(mode_bits, oid.encode("ascii") if mode_bits == "160000" else blobs[oid])
            for path, (mode_bits, oid) in tree.items()
        }

    before = capture(base_tree)
    after = _worktree(root, base_commit, base_tree, before) if mode == "worktree" else capture(head_tree)
    if mode != "revisions":
        head_input["fingerprint"] = _fingerprint(after)
    inputs = {
        "base": {"kind": "commit", "ref": base_ref, "commit": base_commit},
        "head": head_input,
    }
    return root, inputs, before, after


def source_snapshot(entries: dict[str, FileEntry]) -> Snapshot:
    def read(path: str) -> bytes:
        data = entries[path].data
        assert data is not None
        return data

    return Snapshot((path for path, entry in entries.items() if entry.regular), read)


def _text_changes(before: dict[str, bytes], after: dict[str, bytes]) -> list[FileChange]:
    if not before and not after:
        return []
    with TemporaryDirectory(prefix="blastradius-diff-") as temporary:
        root = Path(temporary)
        for side, files in (("base", before), ("head", after)):
            directory = root / side
            directory.mkdir()
            for path, data in files.items():
                file = directory / path
                file.parent.mkdir(parents=True, exist_ok=True)
                with file.open("xb") as output:
                    output.write(data)
        # EOL rules were already applied during capture. Compare the projected
        # bytes without inheriting machine-wide text conversion rules.
        output = _git(
            root, "-c", "core.autocrlf=false", "-c", f"core.attributesFile={os.devnull}",
            "diff", "--no-index", "--no-ext-diff",
            "--no-textconv", "--no-color", "--no-relative", "--no-indent-heuristic",
            "--diff-algorithm=myers", "--find-renames", "--raw", "-z", "--patch",
            "--unified=0", "--inter-hunk-context=0", "--", "base", "head", diff=True,
        )
    if not output:
        return []
    raw, separator, patch = output.partition(b"\0\0")
    if not separator:
        raise RuntimeError("Git diff did not return a raw inventory and patch")
    # Git emits the NUL-delimited raw inventory before the corresponding patch
    # sections. Lines inside a hunk are prefixed, even if they look like headers.
    sections = patch.split(b"\ndiff --git ")
    records = iter(raw.split(b"\0"))
    pairs = []
    for header in records:
        code = chr(header.split()[-1][0])
        path = os.fsdecode(next(records)).split("/", 1)[1]
        old_path = path if code != "A" else None
        new_path = os.fsdecode(next(records)).split("/", 1)[1] if code == "R" else path
        status = {"A": "added", "D": "removed", "R": "renamed", "M": "modified"}[code]
        pairs.append((status, old_path, new_path if code != "D" else None))
    if len(pairs) != len(sections):
        raise RuntimeError("Git diff inventory does not match its patch sections")

    changes = []
    for (status, old_path, new_path), section in zip(pairs, sections, strict=True):
        hunks = tuple(
            (int(old), int(old_count or 1), int(new), int(new_count or 1))
            for old, old_count, new, new_count in _HUNK.findall(section)
        )
        reason = None
        if not hunks:
            reason = "binary_file" if b"\nBinary files " in section else "no_text_hunks"
        changes.append(FileChange(status, old_path, new_path, hunks, reason))
    return changes


def compare_files(before: dict[str, FileEntry], after: dict[str, FileEntry]) -> list[FileChange]:
    old_text: dict[str, bytes] = {}
    new_text: dict[str, bytes] = {}
    changes = []
    for path in sorted(before.keys() | after.keys()):
        old, new = before.get(path), after.get(path)
        if old == new:
            continue
        entries = [entry for entry in (old, new) if entry is not None]
        status = "added" if old is None else "removed" if new is None else "modified"
        reason = next((entry.error for entry in entries if entry.error), None)
        if reason is None and not _valid_path(path):
            reason = "unsupported_path"
        if reason is None and any(not entry.regular for entry in entries):
            reason = "unsupported_file_type"
        if reason is None and old is not None and new is not None and old.data == new.data:
            reason = "mode_change"
        if reason:
            changes.append(FileChange(status, path if old else None, path if new else None, reason=reason))
            continue
        if old is not None and old.data is not None:
            old_text[path] = old.data
        if new is not None and new.data is not None:
            new_text[path] = new.data
    changes.extend(_text_changes(old_text, new_text))
    return sorted(changes, key=lambda change: change.head_path or change.base_path or "")
