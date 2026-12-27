# Authored by Christopher Wilson.
# Licensed under the Apache License, Version 2.0
"""Shared artifact selection for the CLI and MCP symbol impact query."""

from __future__ import annotations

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
    file: str, paths: set[str], repository: Path, base: Path
) -> str | None:
    """Accept repository-relative paths and paths relative to the caller."""
    candidate = resolve_file_id(file, paths, repository)
    if candidate is not None or Path(file).is_absolute():
        return candidate
    return resolve_file_id(str(base / file), paths, repository)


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


def _without_database(artifacts: Artifacts, file: str | None, explicit: bool) -> dict:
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
            {node["id"] for node in data["nodes"]},
            graph_path.parent,
            artifacts.base,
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
    if file_path is None and "::" in symbol:
        file_path = symbol.rpartition("::")[0]

    try:
        database = artifacts.find(_DATABASE, db_path)
        store = artifacts.database(database)
    except FileNotFoundError:
        return _without_database(artifacts, file_path, db_path is not None)

    graph = store.read_symbol_graph()
    file_id = None
    if file_path is not None:
        repository = Path(store.get_meta("repo_root") or artifacts.base)
        if database.parent.name == ".blastradius":
            repository = database.parent.parent
        elif not repository.is_absolute():
            repository = artifacts.base
        if graph is not None:
            file_id = _resolve_file(
                file_path, set(graph.files), repository, artifacts.base
            )
        if file_id is None:
            paths = store.current_file_paths()
            file_id = _resolve_file(file_path, paths, repository, artifacts.base)

    if graph is None:
        result = _unavailable("symbol_graph_not_ready")
        result["hint"] = "Run blastradius analyze <repo> to refresh the symbol graph."
    elif file_path is not None and Path(file_id or file_path).suffix.lower() != ".py":
        result = _unavailable("unsupported_language", graph)
        result["supported_languages"] = [graph.language]
    elif file_path is not None and file_id not in graph.files:
        result = _unavailable("file_not_indexed", graph)
    elif file_id in graph.files and graph.files[file_id] != "parsed":
        result = _unavailable(graph.files[file_id], graph)
    else:
        result = query_symbol_graph(graph, symbol, file=file_id, max_depth=max_depth)

    if result["status"] in {"unavailable", "not_found"} and file_id is not None:
        fallback = _file_fallback(store.current_file_graph(), file_id)
        if fallback is not None:
            result["file_fallback"] = fallback
    return result
