# Authored by Christopher Wilson.
# Licensed under the Apache License, Version 2.0
"""Symbol diff review facts and their CLI report."""

from __future__ import annotations

import ast
import tokenize
from collections import defaultdict
from dataclasses import asdict
from heapq import nsmallest
from io import BytesIO
from pathlib import Path, PurePosixPath

from blastradius.impact import compute_blast_radius
from blastradius.import_graph import ImportGraph, Snapshot
from blastradius.python_symbols import analyze_python_symbols
from blastradius.reporter import is_test_path
from blastradius.review import _code
from blastradius.review_changes import (
    FileChange,
    capture_comparison,
    compare_alias_sources,
    compare_files,
    source_snapshot,
)
from blastradius.symbol_graph import (
    ITEM_LIMIT,
    PATH_HOP_LIMIT,
    Declaration,
    Site,
    resolved_incoming,
    reverse_paths,
    symbol_graph_coverage,
)

_CONFIG_SUFFIXES = {".cfg", ".ini", ".json", ".lock", ".toml", ".xml", ".yaml", ".yml"}
_CONFIG_NAMES = {".gitattributes", ".gitignore", ".gitmodules", "go.mod", "go.sum", "Makefile"}
_SIDES = ("base", "head")


def _import_lines(data: bytes, file: str) -> set[int]:
    tree = ast.parse(data, filename=file)
    encoding, _ = tokenize.detect_encoding(BytesIO(data).readline)
    # AST columns count UTF-8 bytes regardless of the original file encoding.
    lines = data.decode(encoding).encode("utf-8").split(b"\n")
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            start, end = node.lineno, node.end_lineno
            prefix = lines[start - 1][:node.col_offset].strip()
            suffix = lines[end - 1][node.end_col_offset:].strip()
            if not prefix and (not suffix or suffix.startswith(b"#")):
                imports.update(range(start, end + 1))
    return imports


def _legacy_fstring_lines(text: str, start: int, candidates: set[int]) -> set[int]:
    # Python 3.10 and 3.11 tokenize the entire f-string as STRING. Adding a
    # space to literal text changes the AST, while spacing inside an expression
    # is ignored. Let Python parse the token without evaluating it.
    original = ast.dump(ast.parse(text, mode="eval"))
    lines = text.split("\n")
    literal_lines = set()
    for line in candidates:
        index = line - start
        actual = lines[index]
        lines[index] = " " + actual
        try:
            if ast.dump(ast.parse("\n".join(lines), mode="eval")) != original:
                literal_lines.add(line)
        except SyntaxError:
            pass
        finally:
            lines[index] = actual
    return literal_lines


def _multiline_string_lines(data: bytes, blank_edits: set[int]) -> set[int]:
    if not blank_edits:
        return set()
    literal_lines = set()
    try:
        for token in tokenize.tokenize(BytesIO(data).readline):
            start, end = token.start[0], token.end[0]
            if start == end or tokenize.tok_name[token.type] not in {"STRING", "FSTRING_MIDDLE"}:
                continue
            candidates = {line for line in blank_edits if start <= line <= end}
            if (
                candidates and token.type == tokenize.STRING
                and token.string[:2].lower().startswith(("f", "rf"))
            ):
                candidates = _legacy_fstring_lines(token.string, start, candidates)
            literal_lines.update(candidates)
    except (SyntaxError, tokenize.TokenError):
        # Unclassified whitespace still appears in the file-level fallback.
        pass
    return literal_lines


def _map_hunks(
    change: FileChange, offset: int, declarations: list[Declaration], lines: list[bytes],
    imports: set[int], literal_lines: set[int],
) -> tuple[set[str], set[str]]:
    touched = set()
    reasons = set()
    for hunk in change.hunks:
        start, count = hunk[offset:offset + 2]
        owners = {}
        # Declaration collection is in source order, with parents before children.
        for decl in declarations:
            first = max(start, decl.range.start_line)
            last = min(start + count, decl.range.end_line + 1)
            for line in range(first, last):
                owners[line] = decl.id
        for line in range(start, start + count):
            if line in imports:
                reasons.add("import_only")
            elif line in owners and (lines[line - 1].strip() or line in literal_lines):
                touched.add(owners[line])
            else:
                reasons.add("unmapped_hunk")
    return touched, reasons


def _map_side(
    change: FileChange, offset: int, file: str | None, snapshot: Snapshot,
    declarations: list[Declaration], status: str | None,
) -> tuple[set[str], set[str], list[bytes]]:
    if file is None:
        return set(), set(), []
    reasons = {change.reason} if change.reason else set()
    path = PurePosixPath(file)
    if path.name in _CONFIG_NAMES or path.suffix in _CONFIG_SUFFIXES:
        return set(), reasons | {"configuration"}, []
    if path.suffix != ".py":
        return set(), reasons | {"unsupported_language"}, []
    if status != "parsed":
        if status:
            reasons.add(status)
        elif not reasons or file in snapshot.paths:
            reasons.add("excluded_python_file")
        return set(), reasons, []
    data = snapshot.read(file)
    normalized = data.replace(b"\r\n", b"\n")
    lines = normalized.split(b"\n")
    if change.hunks and b"\r" in normalized:
        return set(), reasons | {"unsupported_line_endings"}, lines
    imports = _import_lines(data, file) if change.hunks else set()
    blank_edits = {
        line
        for start, count in (hunk[offset:offset + 2] for hunk in change.hunks)
        for line in range(start, start + count)
        if not lines[line - 1].strip()
    }
    literal_lines = _multiline_string_lines(normalized, blank_edits)
    touched, unmapped = _map_hunks(change, offset, declarations, lines, imports, literal_lines)
    return touched, reasons | unmapped, lines


def _symbol_changes(
    old: list[Declaration], new: list[Declaration], old_ids: set[str], new_ids: set[str],
    old_lines: list[bytes], new_lines: list[bytes], old_unknown: bool, new_unknown: bool,
) -> list[dict]:
    old_names = defaultdict(list)
    new_names = defaultdict(list)
    for decl in old:
        old_names[decl.qualified_name, decl.kind].append(decl)
    for decl in new:
        new_names[decl.qualified_name, decl.kind].append(decl)
    changes = []
    for name in sorted(old_names.keys() | new_names.keys()):
        left, right = old_names[name], new_names[name]
        old_touched = [decl for decl in left if decl.id in old_ids]
        new_touched = [decl for decl in right if decl.id in new_ids]
        if not old_touched and not new_touched:
            continue
        if len(left) > 1 or len(right) > 1:
            for side, touched in (("base", old_touched), ("head", new_touched)):
                for decl in touched:
                    item = {"status": "changed", "base": None, "head": None, "reason": "ambiguous_declaration"}
                    item[side] = asdict(decl)
                    changes.append(item)
        else:
            if left and right:
                before, after = left[0].range, right[0].range
                if old_lines[before.start_line - 1:before.end_line] == new_lines[after.start_line - 1:after.end_line]:
                    continue
                status = "modified"
            elif left:
                status = "changed" if new_unknown else "removed"
            else:
                status = "changed" if old_unknown else "added"
            changes.append({
                "status": status,
                "base": asdict(left[0]) if left else None,
                "head": asdict(right[0]) if right else None,
            })
    return changes


class _CallerPaths:
    def __init__(self, sites: tuple[Site, ...]):
        self.truncated = False
        self.incoming = resolved_incoming(sites)
        self.reverse = {target: sorted(sources) for target, sources in self.incoming.items()}
        calls = resolved_incoming(site for site in sites if site.kind == "call")
        self.call_reverse = {target: sorted(sources) for target, sources in calls.items()}
        self.module_sites: dict[str, dict[tuple[str, str], Site]] = defaultdict(dict)
        for site in sites:
            if site.resolution == "resolved" and site.source is None and site.target is not None:
                self.module_sites[site.target].setdefault((site.file, site.kind), site)

    def _endpoints(self, target: str, distances: dict[str, int]):
        # Include module-level users of the target and of declarations reached
        # through it. A module is an endpoint, not a declaration in traversal.
        for site in self.module_sites.get(target, {}).values():
            yield 1, target, site
        for source, depth in distances.items():
            yield depth, source, None
            for site in self.module_sites.get(source, {}).values():
                yield depth + 1, source, site

    def evidence(self, target: str, side: str):
        parents, distances, complete = reverse_paths(self.reverse, target, PATH_HOP_LIMIT)
        call_parents, call_distances, _ = reverse_paths(self.call_reverse, target, PATH_HOP_LIMIT)
        # Keep nearby callers first and check one extra endpoint for omissions.
        endpoints = nsmallest(ITEM_LIMIT + 1, self._endpoints(target, distances), key=lambda item: item[0])
        if not complete or len(endpoints) > ITEM_LIMIT:
            self.truncated = True
        for depth, source, module_site in endpoints[:ITEM_LIMIT]:
            if depth > PATH_HOP_LIMIT:
                self.truncated = True
                break
            chain = [source]
            locations = [asdict(module_site)] if module_site is not None else []
            # Keep direct paths direct. Otherwise prefer an all-call path if it fits.
            call_limit = 1 if depth == 1 else PATH_HOP_LIMIT - int(module_site is not None)
            call_depth = call_distances.get(source)
            links = call_parents if call_depth is not None and call_depth <= call_limit else parents
            while chain[-1] in links:
                caller = chain[-1]
                parent = links[caller]
                site = min(
                    self.incoming[parent][caller],
                    key=lambda use: (use.kind != "call", use.file, use.range, use.method),
                )
                locations.append(asdict(site))
                chain.append(parent)
            if module_site is not None:
                chain.insert(0, f"{module_site.file}::<module>")
            yield chain[0], locations[0]["file"], self._evidence(side, target, chain, locations)

    @staticmethod
    def _evidence(side: str, target: str, path: list[str], sites: list[dict]) -> dict:
        return {
            "side": side, "target": target, "path": path, "sites": sites,
            "kind": "call" if all(site["kind"] == "call" for site in sites) else "reference",
        }


def _file_fallbacks(side: str, snapshot: Snapshot, reasons: dict[str, set[str]]) -> list[dict]:
    if not reasons:
        return []
    files, edges = ImportGraph(snapshot).graph()
    nodes = [{"id": file} for file in files]
    links = [{"source": source, "target": target} for source, target in sorted(edges)]
    results = []
    for file, why in sorted(reasons.items()):
        target = file
        if file.endswith(".go") and file in snapshot.files:
            target = PurePosixPath(file).parent.as_posix()
        dependents = None
        if target in files:
            impact = compute_blast_radius(nodes, links, target=target)[target]
            dependents = [
                {"file": dependent, "path": list(reversed(path)) + [target]}
                for dependent, path in sorted(impact["dep_paths"].items()) if dependent != target
            ]
        results.append({"side": side, "file": file, "reasons": sorted(why), "dependents": dependents})
    return results


def _test_candidates(facts: dict, snapshot: Snapshot, changes: list[FileChange]) -> list[dict]:
    tests = {
        file for file in snapshot.files if file.endswith(".py") and is_test_path(PurePosixPath(file))
    }
    candidates: dict[str, list[dict]] = defaultdict(list)
    for caller in facts["affected_callers"]:
        file = caller["file"]
        if file in tests:
            for evidence in caller["evidence"]:
                candidates[file].append({
                    "kind": "static", "side": evidence["side"], "path": evidence["path"],
                    "location": evidence["sites"][0],
                    "reason": f"Resolved symbol {evidence['kind']} path",
                })
    for fallback in facts["file_fallbacks"]:
        for dependent in fallback["dependents"] or ():
            if dependent["file"] in tests:
                item = {
                    "kind": "static", "side": fallback["side"], "path": dependent["path"],
                    "reason": "File dependency path",
                }
                evidence = candidates[dependent["file"]]
                if item not in evidence:
                    evidence.append(item)

    by_name = defaultdict(list)
    for file in sorted(tests):
        by_name[PurePosixPath(file).name].append(file)
    for file in dict.fromkeys(change.head_path for change in changes):
        if file in tests:
            candidates[file].append({
                "kind": "heuristic", "rule": "changed_test_file", "changed_file": file,
                "reason": "The changed file matches a Python test path convention",
            })
    for file in dict.fromkeys(path for change in changes for path in (change.base_path, change.head_path)):
        if file is None or not file.endswith(".py") or is_test_path(PurePosixPath(file)):
            continue
        stem = PurePosixPath(file).stem
        for name in (f"test_{stem}.py", f"{stem}_test.py"):
            for test in by_name[name]:
                candidates[test].append({
                    "kind": "heuristic", "rule": "matching_module_name", "changed_file": file,
                    "reason": "Test filename matches the changed module",
                })
    return [{"file": file, "evidence": evidence} for file, evidence in sorted(candidates.items())]


def collect_review_facts(
    start: Path, *, mode: str, base: str | None = None, head: str | None = None
) -> dict:
    """Collect post-edit evidence independently of CLI formatting or MCP transport."""
    root, inputs, before, after = capture_comparison(start, mode, base, head)
    changes = compare_files(before, after)
    facts = {
        "mode": mode, "repository": str(root), "inputs": inputs,
        "changed_files": [asdict(change) for change in changes],
        "changed_symbols": [], "affected_callers": [], "file_fallbacks": [],
        "caller_evidence_truncated": False,
        "test_candidates": [], "observed_test_coverage": "unknown", "graph_gaps": {},
    }
    if not changes:
        return facts

    snapshots = {"base": source_snapshot(before), "head": source_snapshot(after)}
    alias_changes = compare_alias_sources(
        snapshots["base"], snapshots["head"], base_paths=before.keys(), head_paths=after.keys(),
    )
    source_changes = changes + alias_changes
    graphs = {side: analyze_python_symbols(snapshot) for side, snapshot in snapshots.items()}
    declarations = {}
    caller_paths = {}
    fallback: dict[str, dict[str, set[str]]] = {side: {} for side in _SIDES}
    for side, graph in graphs.items():
        by_path = defaultdict(list)
        for decl in graph.declarations:
            by_path[decl.file].append(decl)
        declarations[side] = by_path
        caller_paths[side] = _CallerPaths(graph.sites)
        coverage = symbol_graph_coverage(graph)
        if link_gaps := snapshots[side].link_gaps:
            coverage["unresolved_symlinks"] = link_gaps
        facts["graph_gaps"][side] = coverage

    for change in source_changes:
        mapped = {}
        for side, offset, path in (("base", 0, change.base_path), ("head", 2, change.head_path)):
            decls = declarations[side].get(path, [])
            status = graphs[side].files.get(path) or snapshots[side].link_gaps.get(path)
            ids, reasons, lines = _map_side(change, offset, path, snapshots[side], decls, status)
            if path is not None and reasons:
                fallback[side].setdefault(path, set()).update(reasons)
            mapped[side] = decls, ids, lines, path is not None and status != "parsed"
        old, old_ids, old_lines, old_unknown = mapped["base"]
        new, new_ids, new_lines, new_unknown = mapped["head"]
        symbols = _symbol_changes(
            old, new, old_ids, new_ids, old_lines, new_lines, old_unknown, new_unknown
        )
        for symbol in symbols:
            via = {}
            for side in _SIDES:
                if symbol[side] and (target := snapshots[side].aliases.get(symbol[side]["file"])):
                    via[side] = target
            if via:
                symbol["via_symlink"] = via
        facts["changed_symbols"].extend(symbols)
        for side, ids, path in (("base", old_ids, change.base_path), ("head", new_ids, change.head_path)):
            reported = {item[side]["id"] for item in symbols if item[side]}
            if ids - reported and path is not None:
                fallback[side].setdefault(path, set()).add("unchanged_declaration_content")

    callers: dict[str, dict] = {}
    for change in facts["changed_symbols"]:
        for side in _SIDES:
            if symbol := change[side]:
                for caller, file, evidence in caller_paths[side].evidence(symbol["id"], side):
                    record = callers.setdefault(caller, {"id": caller, "file": file, "evidence": []})
                    if evidence not in record["evidence"]:
                        record["evidence"].append(evidence)
    facts["affected_callers"] = [callers[key] for key in sorted(callers)]
    facts["caller_evidence_truncated"] = any(paths.truncated for paths in caller_paths.values())
    facts["file_fallbacks"] = [
        item for side in _SIDES for item in _file_fallbacks(side, snapshots[side], fallback[side])
    ]
    facts["test_candidates"] = _test_candidates(facts, snapshots["head"], source_changes)
    return facts


def render_diff_review(facts: dict) -> str:
    """Render the reusable review facts for a person reading Markdown."""
    lines = ["# Blast Radius diff review", "", f"- Mode: {_code(facts['mode'])}",
             f"- Repository: {_code(facts['repository'])}"]
    for side, label in (("base", "Base"), ("head", "Comparison")):
        info = facts["inputs"][side]
        identity = (
            f"{_code(info['ref'])} → {_code(info['commit'])}" if info["kind"] == "commit"
            else f"{info['kind']} (SHA-256 {_code(info['fingerprint'])})"
        )
        lines.append(f"- {label}: {identity}")

    changes = facts["changed_files"]
    lines.extend(["", f"## Changed files ({len(changes)})", ""])
    for change in changes:
        paths = dict.fromkeys(path for path in (change["base_path"], change["head_path"]) if path)
        path_text = " → ".join(map(_code, paths))
        base_mode, head_mode = change["base_mode"], change["head_mode"]
        mode = ""
        if base_mode and head_mode and base_mode != head_mode:
            mode = f" (mode {_code(base_mode)} → {_code(head_mode)})"
        lines.append(f"- {change['status']} {path_text}{mode}")
    symbols = facts["changed_symbols"]
    lines.extend(["", f"## Changed symbols ({len(symbols)})", ""])
    for change in symbols:
        names = dict.fromkeys(symbol["id"] for symbol in (change["base"], change["head"]) if symbol)
        ranges = []
        for side in _SIDES:
            if symbol := change[side]:
                span = symbol["range"]
                location = f"{symbol['file']}:{span['start_line']}-{span['end_line']}"
                ranges.append(f"{side} {_code(location)}")
        names_text = " → ".join(map(_code, names))
        if via := change.get("via_symlink"):
            targets = " → ".join(map(_code, dict.fromkeys(via.values())))
            names_text += f" (via symlink to {targets})"
        reason = f" ({change['reason'].replace('_', ' ')})" if "reason" in change else ""
        lines.append(f"- {change['status']} {names_text}{reason} ({', '.join(ranges)})")
    callers = facts["affected_callers"]
    lines.extend(["", f"## Affected callers and references ({len(callers)})", ""])
    if facts.get("caller_evidence_truncated"):
        lines.extend([
            (
                "Caller evidence is incomplete because review limits paths and hops per changed symbol and side. "
                "Static test suggestions may also be incomplete."
            ),
            "",
        ])
    for caller in callers:
        lines.append(f"- {_code(caller['id'])}")
        for evidence in caller["evidence"]:
            path = " → ".join(map(_code, evidence["path"]))
            locations = ", ".join(_location(site) for site in evidence["sites"])
            lines.append(f"  - {evidence['side']} {evidence['kind']}: {path} ({locations})")

    fallbacks = facts["file_fallbacks"]
    lines.extend(["", f"## File-level fallback ({len(fallbacks)})", ""])
    for fallback in fallbacks:
        reasons = ", ".join(reason.replace("_", " ") for reason in fallback["reasons"])
        lines.append(f"- {fallback['side']} {_code(fallback['file'])}: {reasons}")
        if fallback["dependents"] is None:
            lines.append("  - File dependents: unknown")
        elif not fallback["dependents"]:
            lines.append("  - No dependents found in the file graph.")
        else:
            for dependency in fallback["dependents"]:
                lines.append("  - " + " → ".join(map(_code, dependency["path"])))

    gaps = facts["graph_gaps"]
    if gaps:
        lines.extend(["", "## Symbol graph gaps", ""])
        for side, gap in gaps.items():
            usage = gap["usage_gaps"]
            reasons = ", ".join(f"{count} {reason}" for reason, count in usage["by_reason"].items())
            detail = f" ({reasons})" if reasons else ""
            lines.append(
                f"- {side}: {gap['unparsed_files']['total']} unparsed files, "
                f"{usage['total']} unresolved or inferred sites{detail}"
            )
            for file, reason in gap.get("unresolved_symlinks", {}).items():
                lines.append(f"  - {_code(file)}: {reason.replace('_', ' ')}")

    tests = facts["test_candidates"]
    lines.extend([
        "", f"## Test recommendations ({len(tests)})", "",
        f"Observed test coverage: {facts['observed_test_coverage']}.", "",
        "These recommendations are advisory. Run the normal test suite.", "",
    ])
    for test in tests:
        lines.append(f"- {_code(test['file'])}")
        for evidence in test["evidence"]:
            if evidence["kind"] == "static":
                path = " → ".join(map(_code, evidence["path"]))
                location = f" ({_location(evidence['location'])})" if "location" in evidence else ""
                lines.append(f"  - static ({evidence['side']}): {evidence['reason']} — {path}{location}")
            else:
                file = _code(evidence["changed_file"])
                lines.append(f"  - heuristic: {evidence['reason']} ({file})")
    return "\n".join(lines).rstrip() + "\n"


def _location(site: dict) -> str:
    return _code(f"{site['file']}:{site['range']['start_line']}")
