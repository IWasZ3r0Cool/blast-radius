# Authored by Christopher Wilson.
# Licensed under the Apache License, Version 2.0
"""Shared artifact selection for the CLI and MCP symbol impact query."""

from __future__ import annotations

import os
from pathlib import Path

from blastradius.artifacts import Artifacts, resolve_file_id
from blastradius.reporter import build_agent_impact
from blastradius.symbol_graph import SymbolGraph, query_symbol_graph

_DATABASE = ".blastradius/index.db"


def _unavailable(reason: str, graph: SymbolGraph | None = None) -> dict:
    return {
        "schema_version": 1,
        "status": "unavailable",
        "reason": reason,
        "index_scope": {
            "snapshot_id": graph.snapshot_id if graph else None,
            "worktree_freshness": "unchecked",
        },
    }


def _resolve_file(
    file: str, paths: set[str], repository: Path, base: Path, *, indexed_id: bool
) -> str | None:
    """Check both exact path contexts before trying suffix shorthand."""
    if indexed_id:
        return file if file in paths else None

    normalized = file.replace("\\", "/")
    path = Path(normalized)
    exact_only = path.is_absolute() or normalized.startswith(("./", "../"))
    has_parent_step = ".." in path.parts
    root = Path(os.path.abspath(repository))
    contexts = (base,) if exact_only or base == root else (root, base)
    for context in contexts:
        supplied = context / path
        # A parent step must follow symlinks before choosing the directory.
        # Other selectors can keep an exact indexed ID without a filesystem read.
        if not has_parent_step:
            candidate = _exact_relative_file(
                Path(os.path.abspath(supplied)), root, paths
            )
            if candidate is not None:
                return candidate
        candidate = _canonical_file(supplied, root, paths)
        if candidate is not None:
            return candidate
    if exact_only or has_parent_step:
        return None
    return resolve_file_id(normalized, paths, repository)


def _canonical_file(supplied: Path, root: Path, paths: set[str]) -> str | None:
    try:
        root = root.resolve()
        # A directory alias can lead to a file symlink with its own indexed ID.
        supplied = _resolve_directory(supplied.parent) / supplied.name
        candidate = _exact_relative_file(supplied, root, paths)
        if candidate is not None:
            return candidate
        return _exact_relative_file(supplied.resolve(), root, paths)
    except (OSError, RuntimeError):
        return None


def _resolve_directory(directory: Path) -> Path:
    if ".." not in directory.parts:
        return directory.resolve()

    # Windows can normalize '..' before following directory symlinks. Resolve
    # each prefix before taking its parent to keep traversal order explicit.
    prefix = Path(directory.anchor)
    for part in directory.parts[1:]:
        if part == "..":
            prefix = prefix.resolve().parent
        else:
            prefix /= part
    return prefix.resolve()


def _exact_relative_file(path: Path, root: Path, paths: set[str]) -> str | None:
    if path.is_relative_to(root):
        candidate = path.relative_to(root).as_posix()
        if candidate in paths:
            return candidate
    return None


def _file_fallback(data: dict, file: str) -> dict | None:
    if not any(
        node["id"] == file and node.get("type") != "import" for node in data["nodes"]
    ):
        return None
    return {
        "kind": "file_impact",
        "scope": "current_file_index",
        "result": build_agent_impact(data, file),
    }


def _without_database(
    artifacts: Artifacts, file: str | None, *, indexed_id: bool, explicit: bool
) -> dict:
    result = _unavailable("database_missing")
    result["hint"] = "Run blastradius analyze <repo> to build the symbol graph."
    if file is not None and not explicit:
        try:
            graph_path = artifacts.find("blastradius.json")
            data = artifacts.index(graph_path)
        except (OSError, ValueError):
            return result
        file_id = _resolve_file(
            file,
            {node["id"] for node in data["nodes"] if node.get("type") != "import"},
            graph_path.parent,
            artifacts.base,
            indexed_id=indexed_id,
        )
        if file_id is not None:
            fallback = _file_fallback(data, file_id)
            if fallback is not None:
                result["file_fallback"] = fallback
    return result


def indexed_symbol_impact(
    artifacts: Artifacts,
    symbol: str,
    *,
    file_path: str | None = None,
    db_path: str | Path | None = None,
    max_depth: int | None = None,
) -> dict:
    """Resolve and query the selected database, with separately labeled fallback."""
    if not symbol.strip():
        raise ValueError("symbol must not be empty")
    if max_depth is not None and (type(max_depth) is not int or max_depth < 1):
        raise ValueError("max_depth must be a positive integer")
    indexed_id = file_path is None and "::" in symbol
    if indexed_id:
        file_path = symbol.rpartition("::")[0]

    try:
        database = artifacts.find(_DATABASE, db_path)
        store = artifacts.database(database)
    except FileNotFoundError:
        return _without_database(
            artifacts, file_path, indexed_id=indexed_id, explicit=db_path is not None
        )

    with store.read_snapshot():
        graph = store.read_symbol_graph()
        file_id = None
        if file_path is not None:
            repository = Path(store.get_meta("repo_root") or artifacts.base)
            if database.parent.name == ".blastradius":
                repository = database.parent.parent
            elif not repository.is_absolute():
                repository = artifacts.base
            paths = store.current_file_paths()
            if graph is not None:
                paths.update(graph.files)
            file_id = _resolve_file(
                file_path, paths, repository, artifacts.base, indexed_id=indexed_id
            )

        if graph is None:
            result = _unavailable("symbol_graph_not_ready")
            result["hint"] = (
                "Run blastradius analyze <repo> to refresh the symbol graph."
            )
        elif (
            file_path is not None and Path(file_id or file_path).suffix.lower() != ".py"
        ):
            result = _unavailable("unsupported_language", graph)
            result["supported_languages"] = [graph.language]
        elif file_path is not None and file_id not in graph.files:
            result = _unavailable("file_not_indexed", graph)
        elif file_id in graph.files and graph.files[file_id] != "parsed":
            result = _unavailable(graph.files[file_id], graph)
        else:
            result = query_symbol_graph(
                graph, symbol, file=file_id, max_depth=max_depth
            )

        if result["status"] in {"unavailable", "not_found"} and file_id is not None:
            fallback = _file_fallback(store.current_file_graph(), file_id)
            if fallback is not None:
                result["file_fallback"] = fallback
    return result
