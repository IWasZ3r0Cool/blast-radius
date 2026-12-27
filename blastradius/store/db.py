# Copyright 2026 David Scheiderman
# Licensed under the Apache License, Version 2.0
# Modified by Christopher Wilson.
from __future__ import annotations

"""SQLite-backed persistent store for blastradius graph data.

Dependency rule: this module must not import from blastradius.graph or
blastradius.semantic. The dependency arrow points only upward into this layer.
"""

import hashlib
import json
import re
import sqlite3
import struct
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from blastradius.symbol_graph import Declaration, Site, SourceRange, SymbolGraph

SCHEMA_VERSION = "5"
FULL_INDEX_SNAPSHOT_VERSION = "5"
SYMBOL_GRAPH_GENERATION_KEY = "symbol_graph_generation"
SYMBOL_GRAPH_REVISION = "4"


@dataclass(frozen=True)
class GraphSnapshot:
    paths: set[str]
    edges: set[tuple[str, str]]
    coverage: str
    extraction_version: str

    @classmethod
    def from_index(cls, data: dict) -> GraphSnapshot:
        """Project a full analyzer graph onto its internal nodes and edges."""
        node_ids = {node["id"] for node in data["nodes"]}
        external_ids = {
            node["id"] for node in data["nodes"] if node.get("type") == "import"
        }
        edges = {(link["source"], link["target"]) for link in data["links"]}
        # Validate before projecting so external edges cannot hide a missing endpoint.
        _validate_snapshot_edges(node_ids, edges)
        paths = node_ids - external_ids
        return cls(
            paths,
            {
                (source, target)
                for source, target in edges
                if source in paths and target in paths
            },
            "index",
            FULL_INDEX_SNAPSHOT_VERSION,
        )


# sqlite-vec is an optional C extension; absence is a graceful degradation, not an error.
try:
    import sqlite_vec as _sqlite_vec

    _HAS_SQLITE_VEC = True
except ImportError:
    _sqlite_vec = None  # type: ignore[assignment]
    _HAS_SQLITE_VEC = False

_DDL = """
CREATE TABLE IF NOT EXISTS index_meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE IF NOT EXISTS commits (
    hash         TEXT PRIMARY KEY,
    authored_at  TEXT,
    committed_at TEXT,
    author       TEXT,
    message      TEXT,
    parent_hash  TEXT
);

CREATE TABLE IF NOT EXISTS files (
    id                    INTEGER PRIMARY KEY,
    path                  TEXT NOT NULL,
    node_type             TEXT DEFAULT 'module',
    language              TEXT,
    layer                 TEXT,
    size                  INTEGER,
    loc                   INTEGER,
    node_group            INTEGER DEFAULT 0,
    imports_count         INTEGER DEFAULT 0,
    package               TEXT,
    content_hash          TEXT,
    blast_score           REAL DEFAULT 0.0,
    direct_dependents     INTEGER DEFAULT 0,
    transitive_dependents INTEGER DEFAULT 0,
    active                INTEGER NOT NULL DEFAULT 1,
    first_seen_commit     TEXT,
    last_seen_commit      TEXT,
    first_seen_at         TEXT,
    last_seen_at          TEXT,
    UNIQUE (path)
);

CREATE TABLE IF NOT EXISTS edges (
    id                INTEGER PRIMARY KEY,
    source_file_id    INTEGER NOT NULL REFERENCES files(id),
    target_file_id    INTEGER NOT NULL REFERENCES files(id),
    kind              TEXT NOT NULL,
    weight            REAL DEFAULT 1,
    active            INTEGER NOT NULL DEFAULT 1,
    first_seen_commit TEXT,
    last_seen_commit  TEXT,
    first_seen_at     TEXT,
    last_seen_at      TEXT,
    UNIQUE (source_file_id, target_file_id, kind)
);

CREATE TABLE IF NOT EXISTS symbols (
    id                INTEGER PRIMARY KEY,
    file_id           INTEGER NOT NULL REFERENCES files(id),
    name              TEXT NOT NULL,
    kind              TEXT,
    line              INTEGER,
    exported          INTEGER DEFAULT 0,
    signature         TEXT,
    doc               TEXT,
    active            INTEGER NOT NULL DEFAULT 1,
    first_seen_commit TEXT,
    last_seen_commit  TEXT,
    first_seen_at     TEXT,
    last_seen_at      TEXT
);

CREATE INDEX IF NOT EXISTS idx_edges_source ON edges(source_file_id);
CREATE INDEX IF NOT EXISTS idx_edges_target ON edges(target_file_id);
CREATE INDEX IF NOT EXISTS idx_symbols_name  ON symbols(name);
CREATE INDEX IF NOT EXISTS idx_symbols_file  ON symbols(file_id);
CREATE INDEX IF NOT EXISTS idx_files_active  ON files(active);

CREATE TABLE IF NOT EXISTS graph_snapshots (
    id TEXT PRIMARY KEY,
    coverage TEXT NOT NULL,
    extraction_version TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS snapshot_nodes (
    snapshot_id TEXT NOT NULL REFERENCES graph_snapshots(id),
    path TEXT NOT NULL,
    PRIMARY KEY (snapshot_id, path)
);
CREATE TABLE IF NOT EXISTS snapshot_edges (
    snapshot_id TEXT NOT NULL REFERENCES graph_snapshots(id),
    source TEXT NOT NULL,
    target TEXT NOT NULL,
    PRIMARY KEY (snapshot_id, source, target)
);
CREATE TABLE IF NOT EXISTS commit_snapshots (
    commit_hash TEXT PRIMARY KEY,
    snapshot_id TEXT NOT NULL REFERENCES graph_snapshots(id)
);

CREATE TABLE IF NOT EXISTS symbol_graph_files (
    path TEXT PRIMARY KEY,
    status TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS symbol_graph_declarations (
    id TEXT PRIMARY KEY,
    path TEXT NOT NULL REFERENCES symbol_graph_files(path),
    name TEXT NOT NULL,
    qualified_name TEXT NOT NULL,
    kind TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    start_column INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    end_column INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS symbol_graph_sites (
    path TEXT NOT NULL REFERENCES symbol_graph_files(path),
    start_line INTEGER NOT NULL,
    start_column INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    end_column INTEGER NOT NULL,
    kind TEXT NOT NULL,
    resolution TEXT NOT NULL,
    method TEXT NOT NULL,
    source TEXT REFERENCES symbol_graph_declarations(id),
    target TEXT REFERENCES symbol_graph_declarations(id)
);
"""

# FTS is created separately because executescript cannot mix DDL and virtual tables
# on all SQLite builds.
_FTS_DDL = """
CREATE VIRTUAL TABLE IF NOT EXISTS symbols_fts USING fts5(
    name, doc, signature,
    tokenize="porter unicode61"
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _content_hash(repo_root: Path | None, file_id: str) -> str | None:
    """Hash a regular file only when its resolved path stays inside the repository."""
    if repo_root is None:
        return None
    try:
        path = Path(file_id)
        if path.anchor:
            return None
        target = (repo_root / path).resolve()
        target.relative_to(repo_root)
        if not target.is_file():
            return None
        return hashlib.sha256(target.read_bytes()).hexdigest()[:16]
    except (OSError, RuntimeError, ValueError):
        return None


def _validate_snapshot_edges(nodes: set[str], edges: set[tuple[str, str]]) -> None:
    missing = {endpoint for edge in edges for endpoint in edge} - nodes
    if missing:
        raise ValueError(
            "Snapshot edges reference missing nodes: " + ", ".join(sorted(missing))
        )


class Store:
    """Persistent graph store backed by SQLite.

    Opens (or creates) the database at *db_path*, applies the schema, and
    exposes upsert / export / status operations.  All writes are transactional.
    """

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path))
        try:
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._has_vec = False
            self._vec_dims: int | None = None
            self._apply_schema()
            self._maybe_load_vec()
        except BaseException:
            self._conn.close()
            raise

    # ── schema ────────────────────────────────────────────────────────────────

    def _apply_schema(self) -> None:
        self._conn.executescript(_DDL)

        fts_ok = False
        try:
            self._conn.executescript(_FTS_DDL)
            fts_ok = True
        except sqlite3.OperationalError:
            pass  # FTS5 unavailable — degraded gracefully.

        existing = self.get_meta("schema_version")

        if existing is None:
            self.set_meta("schema_version", SCHEMA_VERSION)

        elif existing != SCHEMA_VERSION:
            # Snapshot migrations do not require FTS to be available.
            if not fts_ok and existing in {"1", "2"}:
                return
            self._migrate(existing)

        self._conn.commit()

    def _migrate(self, from_version: str) -> None:
        """Apply forward migrations. vec_symbols is created on demand via init_vectors()."""
        v = from_version
        if v == "1":
            self.set_meta("schema_version", "2")
            v = "2"
        if v == "2":
            # Recreate symbols_fts with Porter stemmer so "authentication" matches "auth*".
            try:
                self._conn.executescript("DROP TABLE IF EXISTS symbols_fts;")
                self._conn.executescript(
                    "CREATE VIRTUAL TABLE IF NOT EXISTS symbols_fts USING fts5("
                    'name, doc, signature, tokenize="porter unicode61");'
                )
                self._conn.execute(
                    "INSERT INTO symbols_fts(rowid, name, doc, signature)"
                    " SELECT id, name, COALESCE(doc,''), COALESCE(signature,'')"
                    " FROM symbols WHERE active=1"
                )
            except sqlite3.OperationalError:
                pass  # FTS5 unavailable — degraded gracefully
            self.set_meta("schema_version", "3")
            v = "3"
        if v == "3":
            # Additive snapshot tables were created by _DDL. Existing lifetime
            # metadata cannot reconstruct removals/reintroductions; do not infer it.
            self.set_meta("schema_version", "4")
            v = "4"
        if v == "4":
            # The additive symbol graph tables start out unavailable. Old
            # short-name symbols are insufficient to populate them.
            self.set_meta("schema_version", "5")
        self._conn.commit()

    def _maybe_load_vec(self) -> None:
        """Load sqlite-vec and activate vec_symbols if previously initialized."""
        if not _HAS_SQLITE_VEC:
            return
        dims_str = self.get_meta("embedding_dims")
        if not dims_str:
            return
        try:
            self._conn.enable_load_extension(True)
            _sqlite_vec.load(self._conn)
            self._conn.enable_load_extension(False)
            self._vec_dims = int(dims_str)
            self._has_vec = True
        except Exception as exc:  # noqa: BLE001
            print(f"[blastradius] sqlite-vec load failed: {exc}", file=sys.stderr)
            self._has_vec = False

    # ── meta ──────────────────────────────────────────────────────────────────

    def get_meta(self, key: str) -> str | None:
        row = self._conn.execute(
            "SELECT value FROM index_meta WHERE key = ?", (key,)
        ).fetchone()
        return row[0] if row else None

    def set_meta(self, key: str, value: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO index_meta(key, value) VALUES (?, ?)",
            (key, value),
        )

    def publish_symbol_graph(self, generation: str, graph: SymbolGraph) -> bool:
        """Replace the graph atomically if this analysis is still current."""
        with self._conn:
            current = self._conn.execute(
                "UPDATE index_meta SET value = value WHERE key = ? AND value = ?",
                (SYMBOL_GRAPH_GENERATION_KEY, generation),
            )
            if not current.rowcount:
                return False
            self._conn.execute("DELETE FROM symbol_graph_sites")
            self._conn.execute("DELETE FROM symbol_graph_declarations")
            self._conn.execute("DELETE FROM symbol_graph_files")
            self._conn.executemany(
                "INSERT INTO symbol_graph_files VALUES (?, ?)", graph.files.items()
            )
            self._conn.executemany(
                "INSERT INTO symbol_graph_declarations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    (
                        decl.id, decl.file, decl.name, decl.qualified_name, decl.kind,
                        decl.range.start_line, decl.range.start_column,
                        decl.range.end_line, decl.range.end_column,
                    )
                    for decl in graph.declarations
                ),
            )
            self._conn.executemany(
                "INSERT INTO symbol_graph_sites VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    (
                        site.file, site.range.start_line, site.range.start_column,
                        site.range.end_line, site.range.end_column, site.kind,
                        site.resolution, site.method, site.source, site.target,
                    )
                    for site in graph.sites
                ),
            )
            self.set_meta("symbol_graph_snapshot", graph.snapshot_id)
            self.set_meta("symbol_graph_language", graph.language)
            self.set_meta("symbol_graph_revision", SYMBOL_GRAPH_REVISION)
            self.set_meta("symbol_graph_published", generation)
        return True

    @contextmanager
    def read_snapshot(self) -> Iterator[None]:
        """Pin a SQLite snapshot without ending an enclosing transaction."""
        if self._conn.in_transaction:
            yield
            return
        with self._conn:
            self._conn.execute("BEGIN")
            yield

    def read_symbol_graph(self) -> SymbolGraph | None:
        """Read readiness and all graph rows from one SQLite snapshot."""
        with self.read_snapshot():
            generation = self.get_meta(SYMBOL_GRAPH_GENERATION_KEY)
            if generation is None or generation != self.get_meta("symbol_graph_published"):
                return None
            if self.get_meta("symbol_graph_revision") != SYMBOL_GRAPH_REVISION:
                return None
            snapshot = self.get_meta("symbol_graph_snapshot")
            language = self.get_meta("symbol_graph_language")
            if snapshot is None or language is None:
                return None
            files = dict(self._conn.execute(
                "SELECT path, status FROM symbol_graph_files"
            ).fetchall())
            declarations = tuple(
                Declaration(*row[:5], SourceRange(*row[5:]))
                for row in self._conn.execute(
                    """SELECT id, path, name, qualified_name, kind,
                              start_line, start_column, end_line, end_column
                       FROM symbol_graph_declarations"""
                )
            )
            sites = tuple(
                Site(row[0], SourceRange(*row[1:5]), *row[5:])
                for row in self._conn.execute(
                    """SELECT path, start_line, start_column, end_line, end_column,
                              kind, resolution, method, source, target
                       FROM symbol_graph_sites"""
                )
            )
        return SymbolGraph(language, snapshot, files, declarations, sites)

    def current_file_paths(self) -> set[str]:
        return {
            row[0] for row in self._conn.execute(
                "SELECT path FROM files WHERE active = 1 AND node_type IS NOT 'import'"
            )
        }

    def current_file_graph(self) -> dict:
        """Read the current file graph for fallback from this same database."""
        with self.read_snapshot():
            nodes = [
                {"id": row[0], "type": row[1]} for row in self._conn.execute(
                    "SELECT path, node_type FROM files WHERE active = 1"
                )
            ]
            links = [
                {"source": row[0], "target": row[1]} for row in self._conn.execute(
                    """SELECT source.path, target.path
                       FROM edges e JOIN files source ON source.id = e.source_file_id
                       JOIN files target ON target.id = e.target_file_id
                       WHERE e.active = 1 AND source.active = 1 AND target.active = 1"""
                )
            ]
        return {"nodes": nodes, "links": links}

    # ── sync ──────────────────────────────────────────────────────────────────

    def sync(
        self,
        data: dict,
        commit: str | None = None,
        changed_paths: set | None = None,
        *,
        snapshot: bool = False,
    ) -> None:
        """Upsert all nodes/edges from a fully-enriched graph dict.

        *changed_paths* is informational: when provided it is logged so callers
        can assert that only the expected change set was processed.  The full
        graph is always written because Phase-1 parsers scan the whole repo;
        per-file parsing is a future optimisation.

        Snapshot recording requires explicit *snapshot=True* and a commit. The
        caller asserts that the graph represents that commit's tree;
        index.build() enables it only for clean inputs. External-package nodes
        and their incident edges are excluded from the snapshot, but retained
        in the current graph. Missing edge endpoints raise ValueError before
        any synchronization writes when snapshot recording is enabled.
        """
        committed_graph = (
            GraphSnapshot.from_index(data) if commit and snapshot else None
        )

        now = _now()
        seen_file_ids: list[int] = []
        node_id_map: dict[str, int] = {}  # path -> rowid

        repo_root = None
        root_value = self.get_meta("repo_root")
        if root_value:
            try:
                root = Path(root_value)
                if root.is_absolute():
                    root = root.resolve(strict=True)
                    if root.is_dir():
                        repo_root = root
            except (OSError, RuntimeError, ValueError):
                pass

        for node in data["nodes"]:
            path = node["id"]
            content_hash = node.get("content_hash")
            if "content_hash" not in node:
                content_hash = _content_hash(repo_root, path)

            imports = node.get("imports", [])
            imports_count = (
                len(imports) if isinstance(imports, list) else int(imports or 0)
            )

            row = self._conn.execute(
                "SELECT id FROM files WHERE path = ?", (path,)
            ).fetchone()

            if row:
                fid = row[0]
                self._conn.execute(
                    """UPDATE files SET
                        node_type=?, language=?, layer=?, size=?, loc=?,
                        node_group=?, imports_count=?, package=?, content_hash=?,
                        blast_score=?, direct_dependents=?, transitive_dependents=?,
                        active=1, last_seen_commit=?, last_seen_at=?
                       WHERE id=?""",
                    (
                        node.get("type", "module"),
                        node.get("language"),
                        node.get("layer"),
                        node.get("size"),
                        node.get("loc"),
                        node.get("group", 0),
                        imports_count,
                        node.get("package"),
                        content_hash,
                        node.get("blast_score", 0.0),
                        node.get("direct_dependents", 0),
                        node.get("transitive_dependents", 0),
                        commit,
                        now,
                        fid,
                    ),
                )
            else:
                cur = self._conn.execute(
                    """INSERT INTO files(
                        path, node_type, language, layer, size, loc,
                        node_group, imports_count, package, content_hash,
                        blast_score, direct_dependents, transitive_dependents,
                        active, first_seen_commit, last_seen_commit,
                        first_seen_at, last_seen_at
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,1,?,?,?,?)""",
                    (
                        path,
                        node.get("type", "module"),
                        node.get("language"),
                        node.get("layer"),
                        node.get("size"),
                        node.get("loc"),
                        node.get("group", 0),
                        imports_count,
                        node.get("package"),
                        content_hash,
                        node.get("blast_score", 0.0),
                        node.get("direct_dependents", 0),
                        node.get("transitive_dependents", 0),
                        commit,
                        commit,
                        now,
                        now,
                    ),
                )
                fid = cur.lastrowid  # type: ignore[assignment]

            node_id_map[path] = fid
            seen_file_ids.append(fid)

        # Soft-delete files absent from current graph; record the commit where they disappeared
        if seen_file_ids:
            placeholders = ",".join("?" * len(seen_file_ids))
            self._conn.execute(
                f"UPDATE files SET active=0, last_seen_commit=?, last_seen_at=?"
                f" WHERE active=1 AND id NOT IN ({placeholders})",
                [commit, now] + seen_file_ids,
            )
        else:
            self._conn.execute(
                "UPDATE files SET active=0, last_seen_commit=?, last_seen_at=? WHERE active=1",
                (commit, now),
            )

        # Sync edges: upsert current links, then soft-delete removed ones
        seen_edge_ids: list[int] = []
        for link in data["links"]:
            s_fid = node_id_map.get(link["source"])
            t_fid = node_id_map.get(link["target"])
            if s_fid is None or t_fid is None:
                continue
            kind = link.get("kind", "imports")
            weight = link.get("weight", 1)

            row = self._conn.execute(
                "SELECT id FROM edges WHERE source_file_id=? AND target_file_id=? AND kind=?",
                (s_fid, t_fid, kind),
            ).fetchone()

            if row:
                eid = row[0]
                self._conn.execute(
                    """UPDATE edges SET weight=?, active=1,
                        last_seen_commit=?, last_seen_at=?
                       WHERE id=?""",
                    (weight, commit, now, eid),
                )
            else:
                cur = self._conn.execute(
                    """INSERT INTO edges(
                        source_file_id, target_file_id, kind, weight, active,
                        first_seen_commit, last_seen_commit, first_seen_at, last_seen_at
                    ) VALUES (?,?,?,?,1,?,?,?,?)""",
                    (s_fid, t_fid, kind, weight, commit, commit, now, now),
                )
                eid = cur.lastrowid  # type: ignore[assignment]

            seen_edge_ids.append(eid)

        if seen_edge_ids:
            placeholders = ",".join("?" * len(seen_edge_ids))
            self._conn.execute(
                f"UPDATE edges SET active=0, last_seen_commit=?, last_seen_at=?"
                f" WHERE active=1 AND id NOT IN ({placeholders})",
                [commit, now] + seen_edge_ids,
            )
        else:
            self._conn.execute(
                "UPDATE edges SET active=0, last_seen_commit=?, last_seen_at=? WHERE active=1",
                (commit, now),
            )

        if commit and committed_graph is not None:
            self.record_graph_snapshot(
                commit,
                committed_graph.paths,
                committed_graph.edges,
                coverage=committed_graph.coverage,
            )
        self._conn.commit()

    def record_graph_snapshot(
        self,
        commit: str,
        nodes: set[str],
        edges: set[tuple[str, str]],
        *,
        coverage: str | None = None,
    ) -> None:
        """Atomically associate an exact commit with deduplicated graph membership.

        Coverage describes extracted languages, not a claim of compiler-level
        completeness. This never changes the active working-directory graph.
        Callers supply the intended node/edge membership; edges with missing
        endpoints raise ValueError before any writes or snapshot replacement.
        """
        from blastradius.import_graph import EXTRACTION_VERSION, HISTORY_COVERAGE

        if coverage is None:
            coverage = HISTORY_COVERAGE
        version = (
            FULL_INDEX_SNAPSHOT_VERSION if coverage == "index" else EXTRACTION_VERSION
        )

        _validate_snapshot_edges(nodes, edges)
        payload = json.dumps(
            [sorted(nodes), sorted(edges), coverage, version],
            ensure_ascii=True,
            separators=(",", ":"),
        )
        snapshot_id = hashlib.sha256(payload.encode()).hexdigest()
        with self._conn:
            # Backfill only replaces full snapshots from version 1, which
            # could include uncommitted files. Later full graphs retain their coverage.
            existing = self._conn.execute(
                "SELECT g.coverage, g.extraction_version FROM commit_snapshots c "
                "JOIN graph_snapshots g ON g.id=c.snapshot_id WHERE c.commit_hash=?",
                (commit,),
            ).fetchone()
            if (
                existing
                and existing[0] == "index"
                and coverage != "index"
                and existing[1] != "1"
            ):
                return
            exists = self._conn.execute(
                "SELECT 1 FROM graph_snapshots WHERE id=?", (snapshot_id,)
            ).fetchone()
            if not exists:
                self._conn.execute(
                    "INSERT INTO graph_snapshots VALUES (?,?,?)",
                    (snapshot_id, coverage, version),
                )
                self._conn.executemany(
                    "INSERT INTO snapshot_nodes VALUES (?,?)",
                    ((snapshot_id, path) for path in sorted(nodes)),
                )
                self._conn.executemany(
                    "INSERT INTO snapshot_edges VALUES (?,?,?)",
                    ((snapshot_id, source, target) for source, target in sorted(edges)),
                )
            self._conn.executemany(
                "INSERT OR IGNORE INTO files(path, active) VALUES (?,0)",
                ((path,) for path in sorted(nodes)),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO commit_snapshots VALUES (?,?)",
                (commit, snapshot_id),
            )

    def sync_symbols(
        self,
        symbol_data: dict,
        commit: str | None = None,
    ) -> None:
        """Upsert symbols from build_symbol_index() output and refresh FTS."""
        now = _now()
        seen_symbol_ids: list[int] = []

        for rel_path, syms in symbol_data.get("file_symbols", {}).items():
            row = self._conn.execute(
                "SELECT id FROM files WHERE path=? AND active=1", (rel_path,)
            ).fetchone()
            if not row:
                continue
            fid = row[0]

            for sym in syms:
                existing = self._conn.execute(
                    "SELECT id FROM symbols WHERE file_id=? AND name=?",
                    (fid, sym["name"]),
                ).fetchone()

                if existing:
                    sid = existing[0]
                    self._conn.execute(
                        """UPDATE symbols SET kind=?, line=?, exported=?,
                            signature=?, doc=?, active=1,
                            last_seen_commit=?, last_seen_at=?
                           WHERE id=?""",
                        (
                            sym.get("kind"),
                            sym.get("line"),
                            1 if sym.get("exported") else 0,
                            sym.get("signature"),
                            sym.get("doc"),
                            commit,
                            now,
                            sid,
                        ),
                    )
                else:
                    cur = self._conn.execute(
                        """INSERT INTO symbols(
                            file_id, name, kind, line, exported,
                            signature, doc, active,
                            first_seen_commit, last_seen_commit,
                            first_seen_at, last_seen_at
                        ) VALUES (?,?,?,?,?,?,?,1,?,?,?,?)""",
                        (
                            fid,
                            sym["name"],
                            sym.get("kind"),
                            sym.get("line"),
                            1 if sym.get("exported") else 0,
                            sym.get("signature"),
                            sym.get("doc"),
                            commit,
                            commit,
                            now,
                            now,
                        ),
                    )
                    sid = cur.lastrowid  # type: ignore[assignment]

                seen_symbol_ids.append(sid)

        if seen_symbol_ids:
            placeholders = ",".join("?" * len(seen_symbol_ids))
            self._conn.execute(
                f"UPDATE symbols SET active=0, last_seen_at=? WHERE active=1 AND id NOT IN ({placeholders})",
                [now] + seen_symbol_ids,
            )
        else:
            self._conn.execute(
                "UPDATE symbols SET active=0, last_seen_at=? WHERE active=1", (now,)
            )

        # Refresh FTS: repopulate with explicit rowid = symbol id so FTS rowid → symbols.id.
        # Uses standalone FTS5 table (no content=) — DELETE works normally in WAL mode.
        try:
            self._conn.execute("DELETE FROM symbols_fts")
            self._conn.execute(
                """INSERT INTO symbols_fts(rowid, name, doc, signature)
                   SELECT id, name, COALESCE(doc,''), COALESCE(signature,'')
                   FROM symbols WHERE active=1"""
            )
        except sqlite3.OperationalError:
            pass  # FTS5 not available on this build

        self._conn.commit()

    # ── temporal ──────────────────────────────────────────────────────────────

    def record_commit(self, commit: dict) -> None:
        """Insert a commit record (idempotent)."""
        self._conn.execute(
            """INSERT OR IGNORE INTO commits(
                hash, authored_at, committed_at, author, message, parent_hash
            ) VALUES (?,?,?,?,?,?)""",
            (
                commit.get("hash"),
                commit.get("authored_at"),
                commit.get("committed_at"),
                commit.get("author"),
                commit.get("message"),
                commit.get("parent_hash"),
            ),
        )

    def apply_file_temporal(
        self,
        file_first_seen: dict,
        file_last_seen_alive: dict,
    ) -> None:
        """Bulk-update first_seen_commit on files from history backfill.

        Only sets first_seen_commit where it is currently NULL — we never
        overwrite a value already recorded by analyze().  last_seen_commit for
        active files is left alone; for files absent from the current HEAD that
        we find in backfill, we insert a skeleton row.
        """
        now = _now()
        for path, first_hash in file_first_seen.items():
            # Insert skeleton if the file has never been seen by analyze()
            self._conn.execute(
                """INSERT OR IGNORE INTO files(
                    path, active, first_seen_commit, first_seen_at, last_seen_at
                ) VALUES (?,0,?,?,?)""",
                (path, first_hash, now, now),
            )
            # Always overwrite first_seen_commit from history — analyze() only knows HEAD,
            # but history walks back to the true first commit for each file.
            self._conn.execute(
                "UPDATE files SET first_seen_commit=? WHERE path=?",
                (first_hash, path),
            )
        self._conn.commit()

    def apply_edge_temporal(
        self,
        edge_first_seen: dict,
        edge_last_seen_alive: dict,
    ) -> None:
        """Bulk-update first_seen_commit on edges from history backfill.

        Edges are identified by (source_path, target_path, kind).  Only sets
        first_seen_commit where NULL; does not overwrite existing values.
        """
        now = _now()
        for (src_path, tgt_path, kind), first_hash in edge_first_seen.items():
            src_row = self._conn.execute(
                "SELECT id FROM files WHERE path=?", (src_path,)
            ).fetchone()
            tgt_row = self._conn.execute(
                "SELECT id FROM files WHERE path=?", (tgt_path,)
            ).fetchone()
            if not src_row or not tgt_row:
                continue
            s_fid, t_fid = src_row[0], tgt_row[0]

            self._conn.execute(
                """INSERT OR IGNORE INTO edges(
                    source_file_id, target_file_id, kind, weight, active,
                    first_seen_commit, first_seen_at, last_seen_at
                ) VALUES (?,?,?,1,0,?,?,?)""",
                (s_fid, t_fid, kind, first_hash, now, now),
            )
            # Update ALL edge kinds between this pair — the backfill only tracks "imports"
            # but the analyzer may record the same relationship as "renders"/"styles"/"depends".
            # The historical first-seen time applies regardless of how the edge is classified.
            self._conn.execute(
                """UPDATE edges SET first_seen_commit=?
                   WHERE source_file_id=? AND target_file_id=?""",
                (first_hash, s_fid, t_fid),
            )
        self._conn.commit()

    def _populate_reachable_temp(self, reachable: set) -> None:
        """Populate _reachable temp table for as-of / changed-since queries."""
        self._conn.execute(
            "CREATE TEMP TABLE IF NOT EXISTS _reachable(hash TEXT PRIMARY KEY)"
        )
        self._conn.execute("DELETE FROM _reachable")
        self._conn.executemany(
            "INSERT OR IGNORE INTO _reachable(hash) VALUES(?)",
            [(h,) for h in reachable],
        )

    def snapshot_paths(self, commit_hash: str) -> list[str] | None:
        """Exact node membership, or None when this commit has no snapshot."""
        row = self._conn.execute(
            "SELECT snapshot_id FROM commit_snapshots WHERE commit_hash=?",
            (commit_hash,),
        ).fetchone()
        if row is None:
            return None
        return [
            row[0]
            for row in self._conn.execute(
                "SELECT path FROM snapshot_nodes WHERE snapshot_id=? ORDER BY path",
                (row[0],),
            )
        ]

    def snapshot_graph(self, commit_hash: str) -> GraphSnapshot | None:
        """Read an exact commit graph and its metadata, or return None if absent.

        SQLite errors propagate to the caller.
        """
        row = self._conn.execute(
            "SELECT g.id, g.coverage, g.extraction_version FROM commit_snapshots c "
            "JOIN graph_snapshots g ON g.id=c.snapshot_id WHERE c.commit_hash=?",
            (commit_hash,),
        ).fetchone()
        if row is None:
            return None
        snapshot_id, coverage, version = row
        paths = {
            path
            for (path,) in self._conn.execute(
                "SELECT path FROM snapshot_nodes WHERE snapshot_id=?", (snapshot_id,)
            )
        }
        edges = {
            (source, target)
            for source, target in self._conn.execute(
                "SELECT source, target FROM snapshot_edges WHERE snapshot_id=?",
                (snapshot_id,),
            )
        }
        return GraphSnapshot(paths, edges, coverage, version)

    def as_of_impact(
        self, file_path: str, reachable: set, *, commit_hash: str | None = None
    ) -> dict | None:
        """Compute blast radius for file_path at the historical point defined by reachable.

        Supplying *commit_hash* selects exact snapshot membership. The legacy
        *reachable*-only call retains first/last metadata semantics. Returns None
        if the requested file or exact snapshot is unavailable.
        """
        from blastradius.impact import (
            compute_blast_radius,  # avoid circular at module level
        )

        if commit_hash is not None:
            graph = self.snapshot_graph(commit_hash)
            if graph is None:
                return None
            nodes = [{"id": path} for path in sorted(graph.paths)]
            links = [
                {"source": source, "target": target}
                for source, target in sorted(graph.edges)
            ]
            return compute_blast_radius(nodes, links).get(file_path)

        self._populate_reachable_temp(reachable)

        # Files active at this historical point:
        # first_seen in reachable AND (still active at HEAD OR removed after ref)
        file_rows = self._conn.execute("""
            SELECT id, path FROM files
            WHERE first_seen_commit IN (SELECT hash FROM _reachable)
            AND (
                active = 1
                OR (active = 0
                    AND last_seen_commit IS NOT NULL
                    AND last_seen_commit NOT IN (SELECT hash FROM _reachable))
            )
        """).fetchall()

        if not file_rows:
            return None

        nodes = [{"id": r[1]} for r in file_rows]
        {r[0] for r in file_rows}

        # Edges active at this historical point
        edge_rows = self._conn.execute("""
            SELECT f1.path, f2.path
            FROM edges e
            JOIN files f1 ON e.source_file_id = f1.id
            JOIN files f2 ON e.target_file_id = f2.id
            WHERE e.first_seen_commit IN (SELECT hash FROM _reachable)
            AND (
                e.active = 1
                OR (e.active = 0
                    AND e.last_seen_commit IS NOT NULL
                    AND e.last_seen_commit NOT IN (SELECT hash FROM _reachable))
            )
        """).fetchall()

        links = [{"source": r[0], "target": r[1]} for r in edge_rows]

        blast_map = compute_blast_radius(nodes, links)
        return blast_map.get(file_path)

    def _backfill_warning(self) -> str | None:
        """Return a warning string if git history hasn't been backfilled.

        Heuristic: if all active files share exactly one distinct first_seen_commit,
        temporal data comes from a single analyze run — history was never backfilled.
        changed_since results against any ref older than that run will be inaccurate.
        """
        row = self._conn.execute(
            "SELECT COUNT(DISTINCT first_seen_commit) FROM files WHERE active=1"
        ).fetchone()
        if row and row[0] <= 1:
            return (
                "Git history has not been backfilled — all files share the same "
                "first_seen_commit. Run `blastradius history` first for accurate "
                "changed_since results."
            )
        return None

    def changed_since(self, reachable: set) -> dict:
        """List files/edges added or removed since the historical point defined by reachable."""
        self._populate_reachable_temp(reachable)

        warning = self._backfill_warning()

        _source_types = "('module','component','hook','store','route','config')"

        added_files = [
            r[0]
            for r in self._conn.execute(f"""
                SELECT path FROM files
                WHERE active = 1
                AND first_seen_commit IS NOT NULL
                AND first_seen_commit NOT IN (SELECT hash FROM _reachable)
                AND COALESCE(node_type,'module') IN {_source_types}
            """).fetchall()
        ]

        removed_files = [
            r[0]
            for r in self._conn.execute(f"""
                SELECT path FROM files
                WHERE active = 0
                AND last_seen_commit IS NOT NULL
                AND last_seen_commit NOT IN (SELECT hash FROM _reachable)
                AND COALESCE(node_type,'module') IN {_source_types}
            """).fetchall()
        ]

        added_edges = [
            {"source": r[0], "target": r[1], "kind": r[2], "first_seen_commit": r[3]}
            for r in self._conn.execute(f"""
                SELECT f1.path, f2.path, e.kind, e.first_seen_commit
                FROM edges e
                JOIN files f1 ON e.source_file_id = f1.id
                JOIN files f2 ON e.target_file_id = f2.id
                WHERE e.active = 1
                AND e.first_seen_commit IS NOT NULL
                AND e.first_seen_commit NOT IN (SELECT hash FROM _reachable)
                AND COALESCE(f1.node_type,'module') IN {_source_types}
                AND COALESCE(f2.node_type,'module') IN {_source_types}
            """).fetchall()
        ]

        removed_edges = [
            {"source": r[0], "target": r[1], "kind": r[2]}
            for r in self._conn.execute(f"""
                SELECT f1.path, f2.path, e.kind
                FROM edges e
                JOIN files f1 ON e.source_file_id = f1.id
                JOIN files f2 ON e.target_file_id = f2.id
                WHERE e.active = 0
                AND e.last_seen_commit IS NOT NULL
                AND e.last_seen_commit NOT IN (SELECT hash FROM _reachable)
                AND COALESCE(f1.node_type,'module') IN {_source_types}
                AND COALESCE(f2.node_type,'module') IN {_source_types}
            """).fetchall()
        ]

        result: dict = {
            "added_files": added_files,
            "removed_files": removed_files,
            "added_edges": added_edges,
            "removed_edges": removed_edges,
        }
        if warning:
            result["warning"] = warning
        return result

    # ── semantic / vector ─────────────────────────────────────────────────────

    def init_vectors(self, dims: int) -> bool:
        """Create vec_symbols virtual table (sqlite-vec required).

        Safe to call multiple times; uses CREATE VIRTUAL TABLE IF NOT EXISTS.
        Returns True if the table is ready, False if sqlite-vec is unavailable.
        """
        if not _HAS_SQLITE_VEC:
            print(
                "[blastradius] sqlite-vec not installed — semantic search unavailable. "
                "Install with: uv tool install --force 'blastradius-cli[semantic]'",
                file=sys.stderr,
            )
            return False
        try:
            if not self._has_vec:
                self._conn.enable_load_extension(True)
                _sqlite_vec.load(self._conn)
                self._conn.enable_load_extension(False)
            # DDL must be a string literal with dims baked in
            self._conn.executescript(
                f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_symbols USING vec0("
                f"symbol_id INTEGER PRIMARY KEY, embedding FLOAT[{dims}]);"
            )
            self._vec_dims = dims
            self._has_vec = True
            self.set_meta("embedding_dims", str(dims))
            self._conn.commit()
            return True
        except Exception as exc:  # noqa: BLE001
            print(f"[blastradius] sqlite-vec init failed: {exc}", file=sys.stderr)
            self._has_vec = False
            return False

    def upsert_embeddings(self, vecs: list[tuple[int, list[float]]]) -> None:
        """Store embeddings for symbol IDs into vec_symbols.

        *vecs* is a list of (symbol_id, float_list) pairs.
        Silently no-ops if vec_symbols is not initialized.
        """
        if not self._has_vec or not vecs:
            return
        for sid, vec in vecs:
            blob = struct.pack(f"{len(vec)}f", *vec)
            self._conn.execute(
                "INSERT OR REPLACE INTO vec_symbols(symbol_id, embedding) VALUES (?, ?)",
                (sid, blob),
            )
        self._conn.commit()

    def semantic_search(self, query_vec: list[float], k: int) -> list[int]:
        """KNN search over vec_symbols. Returns symbol IDs ordered by distance.

        Caller must check _has_vec before calling.
        """
        blob = struct.pack(f"{len(query_vec)}f", *query_vec)
        rows = self._conn.execute(
            "SELECT symbol_id, distance FROM vec_symbols "
            "WHERE embedding MATCH ? ORDER BY distance LIMIT ?",
            (blob, k),
        ).fetchall()
        return [r[0] for r in rows]

    def fts_search(self, query: str, k: int) -> list[int]:
        """Full-text search over symbols_fts. Returns symbol IDs ordered by relevance.

        The FTS rowid equals symbols.id (set explicitly in sync_symbols).
        Multi-word queries use AND semantics first; if that returns nothing, retries
        with OR so "auth token" finds symbols containing either word.
        Returns empty list if FTS is unavailable or the query is empty.
        """
        if not query.strip():
            return []
        # Strip characters that are FTS5 syntax (", *, ^, -, (, ))
        # so raw user queries don't cause OperationalError.
        safe = re.sub(r'["\*\^\-\(\)]', " ", query).strip()
        if not safe:
            return []
        words = safe.split()
        try:
            # Primary: prefix-OR with Porter stemmer handles most word variants.
            # "auth login" matches "authenticate", "loginAction", etc.
            prefix_or = " OR ".join(w + "*" for w in words)
            rows = self._conn.execute(
                "SELECT rowid FROM symbols_fts WHERE symbols_fts MATCH ? "
                "ORDER BY rank LIMIT ?",
                (prefix_or, k),
            ).fetchall()
            if rows:
                return [r[0] for r in rows]

            # Truncation fallback: bridges abbreviation-to-full-word gaps that
            # stemming can't handle, e.g. "authentication" → "auth*".
            # Only runs when the primary pass found nothing.
            trunc_parts = []
            for w in words:
                if len(w) >= 8:
                    trunc_parts.append(w[: max(4, len(w) * 3 // 4)] + "*")
                if len(w) > 4:
                    trunc_parts.append(w[:4] + "*")
            if trunc_parts:
                trunc_query = " OR ".join(dict.fromkeys(trunc_parts))
                rows = self._conn.execute(
                    "SELECT rowid FROM symbols_fts WHERE symbols_fts MATCH ? "
                    "ORDER BY rank LIMIT ?",
                    (trunc_query, k),
                ).fetchall()
                return [r[0] for r in rows]

            return []
        except sqlite3.OperationalError:
            return []

    def graph_expand(self, symbol_ids: list[int], k: int) -> list[int]:
        """Return symbol IDs from files structurally adjacent to the given symbols.

        Finds files that import or are imported by the files containing the input
        symbols, then returns active symbols from those related files (excluding
        symbols already in symbol_ids).
        """
        if not symbol_ids:
            return []
        ph = ",".join("?" * len(symbol_ids))
        file_rows = self._conn.execute(
            f"SELECT DISTINCT file_id FROM symbols WHERE id IN ({ph}) AND active=1",
            symbol_ids,
        ).fetchall()
        if not file_rows:
            return []
        file_ids = [r[0] for r in file_rows]
        fph = ",".join("?" * len(file_ids))
        related = self._conn.execute(
            f"""SELECT DISTINCT fid FROM (
                SELECT source_file_id AS fid FROM edges
                WHERE target_file_id IN ({fph}) AND active=1
                UNION
                SELECT target_file_id AS fid FROM edges
                WHERE source_file_id IN ({fph}) AND active=1
            ) WHERE fid NOT IN ({fph})""",
            file_ids + file_ids + file_ids,
        ).fetchall()
        if not related:
            return []
        related_ids = [r[0] for r in related]
        rph = ",".join("?" * len(related_ids))
        eph = ",".join("?" * len(symbol_ids))
        sym_rows = self._conn.execute(
            f"SELECT id FROM symbols WHERE file_id IN ({rph}) AND active=1 "
            f"AND id NOT IN ({eph}) LIMIT ?",
            related_ids + symbol_ids + [k],
        ).fetchall()
        return [r[0] for r in sym_rows]

    def symbol_visible_at(self, symbol_id: int, reachable: set) -> bool:
        """Return True if the symbol was present at the historical point given by reachable."""
        row = self._conn.execute(
            "SELECT first_seen_commit, last_seen_commit, active FROM symbols WHERE id=?",
            (symbol_id,),
        ).fetchone()
        if not row:
            return False
        first, last, active = row[0], row[1], row[2]
        if first and first not in reachable:
            return False
        return not (active == 0 and last and last not in reachable)

    def get_symbol(self, symbol_id: int) -> dict | None:
        """Return symbol metadata dict or None if not found."""
        row = self._conn.execute(
            """SELECT s.id, s.name, s.kind, s.line, s.exported, s.signature, s.doc,
                      f.path AS file, f.blast_score
               FROM symbols s
               JOIN files f ON s.file_id = f.id
               WHERE s.id = ?""",
            (symbol_id,),
        ).fetchone()
        if not row:
            return None
        return {
            "id": row["id"],
            "name": row["name"],
            "kind": row["kind"],
            "line": row["line"],
            "exported": bool(row["exported"]),
            "signature": row["signature"],
            "doc": row["doc"],
            "file": row["file"],
            "blast_score": row["blast_score"],
        }

    def lookup_by_name(self, name: str) -> list[dict]:
        """Return all active symbols with the given name."""
        rows = self._conn.execute(
            """SELECT s.id, s.name, s.kind, s.line, s.exported, s.signature, s.doc,
                      f.path AS file, f.blast_score
               FROM symbols s
               JOIN files f ON s.file_id = f.id
               WHERE s.name = ? AND s.active = 1""",
            (name,),
        ).fetchall()
        return [
            {
                "id": r["id"],
                "name": r["name"],
                "kind": r["kind"],
                "line": r["line"],
                "exported": bool(r["exported"]),
                "signature": r["signature"],
                "doc": r["doc"],
                "file": r["file"],
                "blast_score": r["blast_score"],
            }
            for r in rows
        ]

    def exported_symbols_for_file(self, file_path: str) -> list[dict]:
        """Return all active exported symbols for a repo-relative file path."""
        rows = self._conn.execute(
            """SELECT s.id, s.name, s.kind, s.line, s.signature, s.doc
               FROM symbols s
               JOIN files f ON s.file_id = f.id
               WHERE f.path = ? AND s.exported = 1 AND s.active = 1
               ORDER BY s.line""",
            (file_path,),
        ).fetchall()
        return [
            {
                "id": r[0],
                "name": r[1],
                "kind": r[2],
                "line": r[3],
                "signature": r[4],
                "doc": r[5],
            }
            for r in rows
        ]

    def importers_of_file(self, file_path: str) -> list[str]:
        """Return repo-relative paths of all active files that import file_path."""
        rows = self._conn.execute(
            """SELECT f.path FROM files f
               JOIN edges e ON e.source_file_id = f.id
               JOIN files t ON e.target_file_id = t.id
               WHERE t.path = ? AND e.active = 1 AND f.active = 1""",
            (file_path,),
        ).fetchall()
        return [r[0] for r in rows]

    def symbols_needing_embeddings(self) -> list[tuple[int, str]]:
        """Return (symbol_id, text) pairs for active symbols without a vec_symbols entry.

        Text is `name + ' ' + signature + ' ' + doc` (empty parts omitted).
        Used by index.py to embed only new/changed symbols incrementally.
        """
        if not self._has_vec:
            return []
        rows = self._conn.execute(
            """SELECT s.id, s.name, COALESCE(s.signature,''), COALESCE(s.doc,'')
               FROM symbols s
               LEFT JOIN vec_symbols v ON v.symbol_id = s.id
               WHERE s.active=1 AND v.symbol_id IS NULL"""
        ).fetchall()
        result = []
        for r in rows:
            parts = [p for p in [r[1], r[2], r[3]] if p]
            result.append((r[0], " ".join(parts)))
        return result

    def neighborhood(self, file_path: str, direction: str, depth: int) -> dict:
        """Return k-hop neighborhood of a file for graph_query MCP tool.

        *direction* is "dependents" (who imports this file), "dependencies"
        (what this file imports), or "both".  Returns all reachable files within
        *depth* hops, annotated with hop distance from the center.
        """
        start = self._conn.execute(
            "SELECT id FROM files WHERE path=? AND active=1", (file_path,)
        ).fetchone()
        if not start:
            return {"error": f"File not found in active index: {file_path}"}

        visited: dict[int, int] = {start[0]: 0}
        frontier = [start[0]]

        for d in range(1, depth + 1):
            next_frontier: list[int] = []
            for fid in frontier:
                if direction in ("dependents", "both"):
                    rows = self._conn.execute(
                        "SELECT source_file_id FROM edges WHERE target_file_id=? AND active=1",
                        (fid,),
                    ).fetchall()
                    for r in rows:
                        if r[0] not in visited:
                            visited[r[0]] = d
                            next_frontier.append(r[0])
                if direction in ("dependencies", "both"):
                    rows = self._conn.execute(
                        "SELECT target_file_id FROM edges WHERE source_file_id=? AND active=1",
                        (fid,),
                    ).fetchall()
                    for r in rows:
                        if r[0] not in visited:
                            visited[r[0]] = d
                            next_frontier.append(r[0])
            frontier = next_frontier
            if not frontier:
                break

        nodes = []
        for fid, hop in visited.items():
            row = self._conn.execute(
                """SELECT path, language, blast_score,
                          direct_dependents, transitive_dependents
                   FROM files WHERE id=?""",
                (fid,),
            ).fetchone()
            if row:
                nodes.append(
                    {
                        "file": row[0],
                        "language": row[1],
                        "blast_score": row[2],
                        "direct_dependents": row[3],
                        "transitive_dependents": row[4],
                        "hop": hop,
                    }
                )

        return {
            "center": file_path,
            "direction": direction,
            "depth": depth,
            "nodes": sorted(nodes, key=lambda x: (x["hop"], x["file"])),
        }

    # ── status ────────────────────────────────────────────────────────────────

    def status(self) -> dict:
        """Return a snapshot of store state for `blastradius db status`."""
        try:
            fts_rows = self._conn.execute(
                "SELECT COUNT(*) FROM symbols_fts"
            ).fetchone()[0]
        except sqlite3.OperationalError:
            fts_rows = 0
        return {
            "schema_version": self.get_meta("schema_version") or "unknown",
            "last_indexed_commit": self.get_meta("last_indexed_commit") or "none",
            "repo_root": self.get_meta("repo_root") or "unknown",
            "active_files": self._conn.execute(
                "SELECT COUNT(*) FROM files WHERE active=1"
            ).fetchone()[0],
            "active_edges": self._conn.execute(
                "SELECT COUNT(*) FROM edges WHERE active=1"
            ).fetchone()[0],
            "active_symbols": self._conn.execute(
                "SELECT COUNT(*) FROM symbols WHERE active=1"
            ).fetchone()[0],
            "fts_symbols": fts_rows,
            "embedding_model": self.get_meta("embedding_model") or "none",
            "embedding_dims": self.get_meta("embedding_dims") or "none",
            "vec_symbols": "enabled" if self._has_vec else "disabled",
        }

    # ── close ─────────────────────────────────────────────────────────────────

    def close(self) -> None:
        self._conn.close()
