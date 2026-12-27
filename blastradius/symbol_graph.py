# Authored by Christopher Wilson.
# Licensed under the Apache License, Version 2.0
"""Language-independent declarations, evidence and impact queries."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from heapq import nsmallest

ITEM_LIMIT = 20
SITE_LIMIT = 3
PATH_HOP_LIMIT = 20


@dataclass(frozen=True, order=True)
class SourceRange:
    start_line: int
    start_column: int
    end_line: int
    end_column: int


@dataclass(frozen=True)
class Declaration:
    id: str
    file: str
    name: str
    qualified_name: str
    kind: str
    range: SourceRange


@dataclass(frozen=True)
class Site:
    file: str
    range: SourceRange
    kind: str
    resolution: str
    method: str
    source: str | None = None
    target: str | None = None


@dataclass(frozen=True)
class SymbolGraph:
    language: str
    snapshot_id: str
    files: dict[str, str]
    declarations: tuple[Declaration, ...]
    sites: tuple[Site, ...]


def _bounded(items: list, limit: int = ITEM_LIMIT, *, render=None) -> dict:
    visible = items[:limit]
    return {
        "total": len(items),
        "omitted": len(items) - len(visible),
        "items": [render(item) for item in visible] if render else visible,
    }


def _site_order(site: Site) -> tuple:
    return (
        site.file,
        site.range,
        site.kind,
        site.resolution,
        site.method,
        site.source or "",
        site.target or "",
    )


def _edge_location(site: Site) -> dict:
    """Endpoints are already represented by the containing edge or path."""
    return {
        "file": site.file,
        "range": asdict(site.range),
        "kind": site.kind,
        "method": site.method,
    }


def symbol_graph_coverage(graph: SymbolGraph) -> dict:
    gaps = [site for site in graph.sites if site.resolution != "resolved"]
    examples = nsmallest(ITEM_LIMIT, gaps, key=_site_order)
    file_counts = Counter(graph.files.values())
    return {
        "language": graph.language,
        "files": dict(sorted(file_counts.items())),
        "unparsed_files": _bounded(
            [
                {"file": file, "reason": status}
                for file, status in sorted(graph.files.items())
                if status != "parsed"
            ]
        ),
        "usage_gaps": {
            "total": len(gaps),
            "omitted": len(gaps) - len(examples),
            "items": [asdict(site) for site in examples],
            "by_reason": dict(sorted(Counter(site.method for site in gaps).items())),
        },
    }


def reverse_paths(reverse: dict[str, list[str]], target: str, max_depth: int | None = None):
    parents: dict[str, str] = {}
    distances = {target: 0}
    frontier = deque([target])
    complete = True
    while frontier:
        node = frontier.popleft()
        depth = distances[node]
        for dependent in reverse.get(node, ()):
            if dependent in distances:
                continue
            if max_depth is not None and depth == max_depth:
                complete = False
                continue
            parents[dependent] = node
            distances[dependent] = depth + 1
            frontier.append(dependent)
    del distances[target]
    return parents, distances, complete


def resolved_incoming(sites: Iterable[Site]) -> dict[str, dict[str, list[Site]]]:
    """Group resolved, declaration-owned evidence by target and source."""
    incoming: dict[str, dict[str, list[Site]]] = defaultdict(lambda: defaultdict(list))
    for site in sites:
        if site.resolution == "resolved" and site.target is not None and site.source is not None:
            incoming[site.target][site.source].append(site)
    return incoming


def _display_path(dependent: str, parents: dict[str, str], hops: int) -> dict:
    if hops <= PATH_HOP_LIMIT:
        nodes = [dependent]
        while nodes[-1] in parents:
            nodes.append(parents[nodes[-1]])
        return {"path": list(reversed(nodes)), "hop_count": hops}

    # Keep both endpoints and split the path into two segments, so clipping
    # cannot imply that the nodes on either side of the gap are adjacent.
    tail = [dependent]
    for _ in range(PATH_HOP_LIMIT // 2):
        tail.append(parents[tail[-1]])
    node = tail[-1]
    for _ in range(hops - PATH_HOP_LIMIT):
        node = parents[node]
    head = [node]
    while head[-1] in parents:
        head.append(parents[head[-1]])
    return {
        "path_segments": [list(reversed(head)), list(reversed(tail))],
        "hop_count": hops,
        "omitted_hops": hops - PATH_HOP_LIMIT,
    }


def query_symbol_graph(
    graph: SymbolGraph,
    selector: str,
    *,
    file: str | None = None,
    max_depth: int | None = None,
) -> dict:
    """Query one analyzed snapshot. Returned paths start at the target."""
    if max_depth is not None and (type(max_depth) is not int or max_depth < 1):
        raise ValueError("max_depth must be a positive integer")

    eligible = [
        decl for decl in graph.declarations if file is None or decl.file == file
    ]
    exact = [decl for decl in eligible if decl.id == selector]
    qualified = [decl for decl in eligible if decl.qualified_name == selector]
    candidates = exact or (
        qualified
        if "." in selector
        else [decl for decl in eligible if decl.name == selector]
    )
    result = {
        "schema_version": 1,
        "index_scope": {
            "snapshot_id": graph.snapshot_id,
            "worktree_freshness": "unchecked",
        },
        "coverage": symbol_graph_coverage(graph),
    }
    if len(candidates) != 1:
        ordered = sorted(candidates, key=lambda decl: (decl.file, decl.range, decl.id))
        return {
            **result,
            "status": "ambiguous" if ordered else "not_found",
            "candidates": _bounded(ordered, render=asdict),
        }

    target = candidates[0]
    declarations = {decl.id: decl for decl in graph.declarations}
    incoming = resolved_incoming(graph.sites)
    module_sites = []
    target_uncertainty = []
    for site in graph.sites:
        if site.target is None:
            continue
        if site.resolution != "resolved":
            if site.target == target.id:
                target_uncertainty.append(site)
            continue
        if site.source is None and site.target == target.id:
            module_sites.append(site)

    reverse = {symbol: sorted(sources) for symbol, sources in incoming.items()}
    parents, distances, complete = reverse_paths(reverse, target.id, max_depth)
    direct = sorted(node for node, depth in distances.items() if depth == 1)
    transitive = sorted(
        (node for node, depth in distances.items() if depth > 1),
        key=lambda node: (distances[node], node),
    )

    def group(nodes: list[str], *, paths: bool = False) -> dict:
        items = []
        for node in nodes[:ITEM_LIMIT]:
            parent = parents[node]
            sites = sorted(incoming[parent][node], key=_site_order)
            item = {
                **asdict(declarations[node]),
                "evidence": {
                    "target": parent,
                    **_bounded(sites, SITE_LIMIT, render=_edge_location),
                },
            }
            if paths:
                item.update(_display_path(node, parents, distances[node]))
            items.append(item)
        count = _bounded(nodes)
        return {**count, "items": items}

    module_sites.sort(key=_site_order)
    target_uncertainty.sort(key=_site_order)
    return {
        **result,
        "status": "ok",
        "target": asdict(target),
        "blast_score": len(direct) + 0.5 * len(transitive),
        "traversal": {
            "complete": complete,
            "max_depth": max_depth,
            "transitive_total_is_lower_bound": not complete,
            "score_is_lower_bound": not complete,
        },
        "direct": group(direct),
        "transitive": group(transitive, paths=True),
        "module_evidence": _bounded(module_sites, render=_edge_location),
        "target_uncertainty": _bounded(target_uncertainty, render=asdict),
    }
