# blastradius

Maintained and actively developed by Christopher Wilson.

[Source repository](https://github.com/IWasZ3r0Cool/blast-radius) ·
[Issues](https://github.com/IWasZ3r0Cool/blast-radius/issues) ·
[PyPI package](https://pypi.org/project/blastradius-cli/)

**Temporal code knowledge graph** with blast-radius impact scoring, semantic symbol search, and git-history-aware dependency analysis — for AI-assisted development.

Point it at any project — Python, JavaScript/TypeScript, Go, Ruby, Rust, Java, PHP, and more — and get:

- A persistent **SQLite graph store** at `<repo>/.blastradius/index.db` — incremental, queryable, temporal
- A `blastradius.json` dependency index written directly into your repo (preserved for backward compatibility)
- Per-file blast-radius scores (how many files break if this one changes), including **historical as-of queries**
- A `symbolindex.json` symbol map so AI can find any function/class without scanning every file
- Python symbol impact with SQLite-backed call and reference evidence for agents
- **Hybrid semantic search** over symbols: natural-language queries fused with keyword + graph expansion
- **Git history backfill** — temporal graph from commit history without touching the working tree
- Ways to consume the data include CLI, markdown reports, an MCP server (11 tools), pre-commit hooks, and CLAUDE.md injection
- An interactive visualization UI (2D/3D graphs, dependency matrix, treemap)

No project build step or npm required. SQLite is stdlib; the default installation
includes the official Python MCP SDK, Python Tree-sitter bindings and JS/TS
grammars, and JSON5 configuration parsing.

---

## Install

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) first, then
install the published tool into its own isolated environment:

```bash
uv tool install blastradius-cli
blastradius --help
```

The package is **`blastradius-cli`**; the executable is **`blastradius`**. This
repository maintains and publishes the PyPI package. You do not need to activate
a virtual environment or add blastradius to the project you want to analyze.
Python 3.10+ is required. MCP is included by default; no MCP extra is needed.
See uv's [tool guide](https://docs.astral.sh/uv/guides/tools/) for details.

If your shell cannot find `blastradius`, run `uv tool update-shell` and open a new
terminal. `uv tool dir --bin` shows the executable directory; use
`command -v blastradius` on macOS/Linux or `Get-Command blastradius` in PowerShell
to check which executable your shell finds. Remove an older installation with
its original installer if it shadows the uv-managed command.

### Run without a persistent installation

```bash
uvx --from blastradius-cli blastradius --help
uvx --from blastradius-cli blastradius analyze ./myapp
```

`uvx` is shorthand for `uv tool run`. Keep `--from blastradius-cli`: the package
name differs from the command name. For regular use, MCP clients, and git hooks,
prefer the persistent installation above.

### Upgrade or uninstall

```bash
uv tool upgrade blastradius-cli
uv tool list
uv tool uninstall blastradius-cli
```

Upgrades retain the source and version constraints used for installation.

### Install from this repository

PyPI contains the latest **published release**, not unreleased commits. To install
the default branch directly from this repository (requires Git):

```bash
uv tool install git+https://github.com/IWasZ3r0Cool/blast-radius.git
```

Or install a checkout, after selecting the branch or commit you want:

```bash
git clone https://github.com/IWasZ3r0Cool/blast-radius.git
cd blast-radius
uv tool install .
```

This installs a snapshot of the checkout. Re-run `uv tool install --reinstall .`
after changing it, or use `uv tool install --editable .` to intentionally track
local edits. Keep the checkout available for editable installs. Source installs
replace the same `blastradius-cli` tool; they are not a second executable.

### Develop and test blastradius itself

Inside this repository, use the project environment rather than the installed tool:

```bash
uv sync --extra dev
uv run blastradius --help
uv run pytest
uv run ruff check blastradius tests
uv build
```

The packaging test builds an sdist and wheel, installs the wheel with
`uv tool install` into temporary tool/bin directories, and exercises the installed
command outside the checkout. It does not modify your personal tool installation.

---

## Quickstart

After installation, run commands from the repository you want to analyze. Replace
the example file and release tag below with ones that exist in that repository.

```bash
cd ./myapp

# Build the dependency index (also writes to .blastradius/index.db)
blastradius analyze .

# Build the symbol index (where every function and class lives)
blastradius symbols .

# See blast radius for a file before touching it
blastradius impact src/auth.py

# Search symbols with natural language (no embedding endpoint needed — FTS fallback)
blastradius search "validate auth token"

# See what changed since a release tag
blastradius changed-since v1.2.0

# Launch the visualization UI
blastradius serve --viz --repo .
```

Leave the server running and visit **http://localhost:8080/** in your browser.
Use the HTTP URL, not the HTML file directly; the UI loads your index from `/graph`.

---

## Commands

### `blastradius analyze`

```bash
blastradius analyze [REPO_PATH] [--output PATH] [--watch]
```

Analyzes the repo and writes `blastradius.json` to the repo root. Detects 12+ languages automatically.

| Flag | Default | Description |
|------|---------|-------------|
| `REPO_PATH` | `.` | Path to repo root |
| `--output` | `<repo>/blastradius.json` | Override output path |
| `--watch` | off | Re-index on file changes (requires `watchdog`) |

---

### `blastradius symbols`

```bash
blastradius symbols [REPO_PATH] [--output PATH] [--inline] [--index PATH]
                  [--claude-md] [--claude-md-path PATH] [--all-symbols]
```

Builds a symbol index — a map of every function, class, struct, and type to its exact file and line number. Lets AI tools (and humans) find any symbol in one lookup instead of scanning the entire repo.

**Modes:**

| Flag | Description |
|------|-------------|
| _(none)_ | Write a standalone `symbolindex.json` |
| `--inline` | Embed symbols into each node in `blastradius.json` instead |
| `--claude-md` | Append a compressed symbol summary to `CLAUDE.md` |

Both `--inline` and `--claude-md` can be combined in a single run.

**Options:**

| Flag | Default | Description |
|------|---------|-------------|
| `REPO_PATH` | `.` | Path to repo root |
| `--output` | `<repo>/symbolindex.json` | Output path (standalone mode) |
| `--index` | auto-discovered | Path to `blastradius.json` (for `--inline`) |
| `--claude-md-path` | `<repo>/CLAUDE.md` | Override CLAUDE.md path |
| `--all-symbols` | off | Include non-exported symbols in CLAUDE.md (default: exported only) |

**Examples:**

```bash
# Standalone symbol index
blastradius symbols ./myapp

# Embed into blastradius.json (one file for blast radius + symbols)
blastradius symbols ./myapp --inline

# Write CLAUDE.md summary so Claude Code loads symbols automatically
blastradius symbols ./myapp --claude-md

# All three at once
blastradius symbols ./myapp --inline --claude-md

# Re-generate when code changes
blastradius symbols ./myapp --inline --claude-md
```

**Why it matters:** Claude Code and other AI tools normally scan every file to find a function definition. With a symbol index, Claude can load one file, do an O(1) lookup, and open only the relevant file — cutting token usage 60–90% on symbol-location tasks.

**CLAUDE.md injection** is opt-in because it increases base context size on every prompt. Use it when symbol lookups are frequent in your workflow; skip it for simple tasks where the overhead outweighs the benefit.

---

### `blastradius impact`

```bash
blastradius impact FILE [--index PATH] [--out FILE] [--json] [--as-of REF] [--guidance-threshold N]
blastradius impact FILE --agent-format [--index PATH] [--all-dependents]
```

Shows the blast-radius impact for a specific file: direct dependents, transitive dependents, blast score, and risk level.

Formatted reports append mitigation suggestions at a blast score of **10** or
higher. Use integer `--guidance-threshold N` to change when suggestions appear;
this does not change scoring or risk labels. CLI text (including `--as-of`),
Markdown reports, and MCP report text share this guidance. Raw CLI JSON fields
remain unchanged.

Guidance lists sorted downstream **test candidates** to review and run, with
regression cases added where needed. Candidates are source files beneath `test/`,
`tests/`, or `__tests__/`, or with names matching `test_*`, `*_test`, `*.test.*`, or
`*.spec.*`. This conservative convention check is incomplete: helpers may match,
and graph reachability does not establish test coverage. If none match, the report
states that no candidates were identified; it does not claim tests are absent.
Only paths represented in the graph can be listed; package-level nodes and inline
tests are not expanded into test file paths.

When suggestions are enabled and the score is at least **20** with **more than 8**
direct dependents, the report also suggests considering an interface and links to
the [extract-interface guide](docs/refactor-patterns.md#extract-interface). This is
an option to assess, not a guarantee of a safe refactor.

MCP `get_impact` and current-state `temporal_impact` accept optional integer
`guidance_threshold` (default `10`). Historical MCP `temporal_impact` results
remain metrics-only, so the parameter does not affect those results.

Exact indexed paths, including a leading `./`, take priority. Shortened or suffix
paths must identify one file; ambiguous matches list the candidates and exit with
status 1. Use an exact repo-relative path to select a file. This also applies to
historical queries with `--as-of`.

```
Impact: src/auth.py
Blast Score: 8.5  (2 direct · 7 transitive)  [HIGH]

Direct dependents (2)
  src/api.py
  src/middleware.py

Transitive dependents (5 additional)
  src/main.py  ← src/api.py
  src/app.py   ← src/middleware.py
  ...

Risk: HIGH — affects 7/42 files (16.7% of codebase)
```

**Blast score formula:** `direct + (0.5 × transitive)`

| Flag | Description |
|------|-------------|
| `--index PATH` | Path to `blastradius.json` (auto-discovered if omitted) |
| `--out FILE` | Write a markdown report to this file |
| `--json` | Output raw JSON |
| `--as-of REF` | Compute blast radius at a historical commit/ref instead of HEAD |
| `--agent-format` | Output versioned JSON for the current index. Incompatible with `--json`, `--out`, and `--as-of`. |
| `--all-dependents` | Include every dependent in agent format. |

#### Agent impact output

Use `--agent-format` in the CLI or pass `{"file_path":"src/auth.py","format":"agent"}`
to MCP `get_impact`. Both emit compact JSON, carried in the existing MCP text
content field. Version 1 always includes the indexed `target.id`, `blast_score`,
`risk_level`, and `direct` and `transitive` groups. The score, risk, and group
totals describe the full graph result. Each group reports `omitted`, the number
of dependents absent from `items`.

Direct items contain indexed node IDs and sort by ID. Transitive items contain
the ID and a shortest `path`, starting at the target and ending at the dependent.
Transitive items sort by path length and then ID, with lexical tie-breaking for
equal-length paths to the same node. IDs usually identify files or packages.
Each list shows up to 20 items by default. `--all-dependents` in the CLI or
`all_dependents: true` with `format: "agent"` in MCP returns both lists in full.

**Empty result** for a target with no dependents. Examples are formatted for readability.

```json
{
  "schema_version": 1,
  "target": {"id": "src/standalone.py"},
  "blast_score": 0.0,
  "risk_level": "LOW",
  "direct": {"total": 0, "omitted": 0, "items": []},
  "transitive": {"total": 0, "omitted": 0, "items": []}
}
```

**Bounded result** for a target with 23 direct and 45 transitive dependents.
This command projects the counts from the response. Both item lists contain 20 entries.

```bash
blastradius impact src/core.py --agent-format | jq '{direct: .direct | {total, omitted}, transitive: .transitive | {total, omitted}}'
```

```json
{"direct":{"total":23,"omitted":3},"transitive":{"total":45,"omitted":25}}
```

**Full result** from `blastradius impact src/auth.py --agent-format --all-dependents`
on a three-node graph with one direct and one transitive dependent.

```json
{
  "schema_version": 1,
  "target": {"id": "src/auth.py"},
  "blast_score": 1.5,
  "risk_level": "CRITICAL",
  "direct": {"total": 1, "omitted": 0, "items": [{"id": "src/api.py"}]},
  "transitive": {
    "total": 1,
    "omitted": 0,
    "items": [{"id": "src/main.py", "path": ["src/auth.py", "src/api.py", "src/main.py"]}]
  }
}
```

##### Payload measurements

Both synthetic graphs target `src/auth/token_validation.py` and include 100
unrelated nodes named `src/unrelated/feature_NNN.py`. The small graph has three
direct dependents and five at depth two. The large graph has 60 direct dependents
and 80 at each of depths two, three, and four. Direct IDs are
`src/routes/handler_NNN.py`. Transitive IDs are
`src/services/tier_DEPTH/service_NNN.py`. Numbering starts at zero, and each
transitive node `i` depends on node `i % previous_layer_size` in the preceding layer.

Counts use UTF-8 bytes and the `o200k_base` tokenizer (`tiktoken` 0.12.0), with
`PYTHONHASHSEED=0`. CLI counts exclude the trailing newline. MCP Markdown counts
cover the report body with `guidance_threshold` set to `10000`. The equal-facts
comparison adds the risk label and full transitive paths to legacy-style pretty
CLI JSON, using the same dependent ordering as agent JSON.

| Output | Small (bytes / tokens) | Large (bytes / tokens) |
|--------|----------------------:|----------------------:|
| Existing CLI JSON | 479 / 154 | 12,235 / 3,779 |
| Existing MCP Markdown | 1,095 / 332 | 38,030 / 11,532 |
| Legacy-style pretty JSON with the same facts | 1,361 / 406 | 62,924 / 18,196 |
| Full agent JSON | 1,047 / 297 | 46,944 / 13,142 |
| Bounded agent JSON | 1,047 / 297 | 3,887 / 1,082 |

Full agent JSON used 27–28% fewer tokens than the equal-facts pretty JSON.
On the large graph, the default limits cut token count by 92% relative to full
agent JSON. Both lists in the small graph fit within the limits.

---

### `blastradius search`

```bash
blastradius search QUERY [--k N] [--as-of REF] [--db PATH] [--json]
```

Hybrid semantic + keyword + graph symbol search. Finds relevant functions and classes without knowing their exact names.

**Retrieval signals fused with Reciprocal Rank Fusion (RRF):**
1. **Semantic KNN** — embedding similarity (requires `blastradius-cli[semantic]` + a configured endpoint)
2. **FTS5 keyword** — full-text search over symbol names, signatures, and docstrings
3. **Graph expansion** — structurally adjacent symbols from dependent/dependency files

Degrades gracefully: if no embedding endpoint is configured, falls back to FTS + graph (no crash, no config needed).

```bash
# Keyword + graph search (no embedding setup required)
blastradius search "validate auth token"

# Full semantic search (requires BLASTRADIUS_EMBEDDING_* env vars)
BLASTRADIUS_EMBEDDING_ENDPOINT=http://localhost:11434 \
BLASTRADIUS_EMBEDDING_MODEL=nomic-embed-text \
BLASTRADIUS_EMBEDDING_DIMS=768 \
blastradius search "validate auth token"

# Historical search — symbols visible at a release tag
blastradius search "token validation" --as-of v1.2.0
```

| Flag | Default | Description |
|------|---------|-------------|
| `QUERY` | — | Natural-language or keyword query |
| `--k N` | `10` | Number of results to return |
| `--as-of REF` | HEAD | Restrict to symbols visible at this commit/ref |
| `--db PATH` | auto-discovered | Path to `.blastradius/index.db` |
| `--json` | off | Output raw JSON |

---

### `blastradius history`

```bash
blastradius history [REPO_PATH] [--since REF] [--max-commits N] [--json]
```

Backfills dependency snapshots from Git history without working-tree checkouts.
It reads source and configuration bytes through `git cat-file --batch`, caches
source parsing, and resolves imports against each commit's own file inventory.
Adding a target or changing aliases therefore updates dependencies even when
the importer is unchanged. Identical graphs share snapshot storage.
Local configuration files outside the prefetched extensions are read on demand
and cached through the same Git blob reader.

Historical import extraction covers **Python, JavaScript/TypeScript/Vue, Go, and Rust**.
Python resolution includes relative imports, named child modules, package
initializers, and conventional `src/` layouts. JS/TS uses syntax parsing for
imports, reexports, and literal `require()`/dynamic imports; it supports local
TS/JS configuration aliases, local `extends`, and repository-local package
`imports`/`exports`. Conditional package mappings include all declared local
variants, including type declarations. This is a conservative dependency graph
across builds, rather than a compiler or runtime simulation.

Computed imports, installed-package configuration, Python runtime import hooks,
and generated source/build-output remapping are not resolved. Parse failures,
unsupported computed imports, and unresolved local mappings produce bounded
warnings on stderr. CSS files can be import targets;
historical CSS-to-CSS extraction is not included.

Go retains **package-directory nodes** (including `.` at the repository root).
Resolution uses the snapshot's `go.mod`, nearest `go.work`, and local replacements.
Only explicitly listed `go.work use` modules participate in that workspace;
nonmembers are still indexed independently. Without workspace membership or a
local replacement, a neighboring repository module is treated as external.
Workspace replacements override module replacements; conflicting member
replacements produce diagnostics instead of guessed edges. Nested modules need
separate membership. Module-version selection and build-tag evaluation are not
simulated.

Rust retains **source-file nodes** and resolves nested/inline module declarations,
`#[path]` overrides, uses/reexports, and local Cargo dependencies, including aliases
and inherited workspace dependencies. Custom Cargo roots and conventional targets
are discovered from snapshot files. All statically visible conditional module
variants are retained; feature/target conditions are not evaluated. Macro-generated
dependencies, procedural macros, generated sources, and remote dependencies are
not expanded. Absolute manifest paths and paths outside the repository are
unsupported for both languages; neither resolver runs builds or downloads packages.

After upgrading from Python/JS-only historical extraction, reindex HEAD and rerun
history for the range you need. Existing snapshot tables are reused, and history
snapshots from older extraction versions are refreshed automatically during backfill:

```bash
uv run blastradius analyze .
uv run blastradius history . --max-commits 1000
```

`impact --as-of` and MCP `temporal_impact` use exact commit membership, so removed
or reintroduced dependencies and branch histories do not depend on one lifetime
interval. Clean normal indexes also record commit snapshots. Dirty working-tree
indexes update the current graph without replacing the committed snapshot.
On a clean checkout, analysis checks the working graph against a second graph
from the committed files. Ignored inputs prevent a commit snapshot if they change
the graph. The working index remains available for ordinary queries.

For programmatic writes, `Store.sync()` updates only the current graph by default,
even when given a commit. Pass `snapshot=True` explicitly only when its input
represents that commit's tree. Snapshot projection excludes external-package
nodes (`type="import"`) and their incident edges; other internal nodes and edges
are retained. Both explicit snapshot synchronization and
`Store.record_graph_snapshot()` reject missing edge endpoints with `ValueError`
before writes, rather than silently discarding malformed dependencies.

After upgrading an existing database, run `blastradius history` to populate
snapshots for historical queries. The default covers at most 1000 commits;
references outside the processed range require another backfill with appropriate
bounds. Existing first/last metadata remains available for `changed-since` and
symbol search; their temporal semantics are unchanged by snapshot storage.
Rerun history after upgrading from extraction version 1 to repair older index
snapshots using the documented backfill coverage above. Backfill preserves full
index snapshots from later versions. No database migration is needed.

A local Python 3.10 comparison on 202 source files and eight commits measured
normal indexing at 0.16s (previously 0.25s) and backfill at 0.35s (previously
0.34s). Historical extraction recovered 200 edges versus 100 previously; the
missed edges were JS parent-directory imports. All eight commits shared one
stored graph because their dependency membership was identical. These small
synthetic timings are illustrative, not a large-repository performance guarantee.

```bash
# Backfill up to 1000 commits (default)
blastradius history .

# Backfill only recent history
blastradius history . --since v1.0.0 --max-commits 200
```

| Flag | Default | Description |
|------|---------|-------------|
| `REPO_PATH` | `.` | Path to repo root |
| `--since REF` | — | Only process commits after this date/ref |
| `--max-commits N` | `1000` | Maximum commits to process |
| `--json` | off | Output summary as JSON |

---

### `blastradius changed-since`

```bash
blastradius changed-since REF [--repo PATH] [--db PATH] [--json]
```

Lists files and dependency edges added or removed since a commit, branch, or tag.

```
$ blastradius changed-since v1.2.0
Changes since v1.2.0:

  Added files (2):
    + src/payments/stripe.py
    + src/payments/webhook.py

  Removed edges (1):
    - src/api.py → src/auth_v1.py  [imports]
```

| Flag | Default | Description |
|------|---------|-------------|
| `REF` | — | Commit hash, branch, or tag to compare against |
| `--repo PATH` | `.` | Repo root (for git operations) |
| `--db PATH` | auto-discovered | Path to `.blastradius/index.db` |
| `--json` | off | Output raw JSON |

---

### `blastradius review`

```bash
blastradius review [--ref BASE] [--out FILE]
```

Generate a Markdown snapshot of the indexed graph for a human and an agent to
review together. The report lists up to 20 files by blast score and groups nodes
that participate in dependency cycles, including schema and infrastructure nodes.
Run `blastradius analyze .` to refresh the graph before generating a report.

`--ref BASE` adds a committed comparison against `HEAD`. It requires the graph
and SQLite index from a clean analysis at the Git repository root. Analysis
verifies the graph against the committed tree. Ignored files can stay in the
checkout when they leave the graph unchanged. If an ignored file changes the
graph, remove or isolate it before reindexing for committed review. After upgrading,
run `blastradius analyze .` once on a clean checkout to refresh the verification stamp.
The report lists added and removed graph files and Go packages, Git-modified
paths (including file type changes), and changed edges touching those paths or
their Go packages. When current full-index snapshots are unavailable, review
runs the full analyzer on both committed trees.

For a before and after review, capture the first report at the base commit:

```bash
BASE=$(git rev-parse HEAD)
blastradius analyze .
blastradius review --out .blastradius/review-before.md
```

After committing the change, refresh the graph and capture the second report:

```bash
blastradius analyze .
blastradius review --ref "$BASE" --out .blastradius/review-after.md
```

Share the Markdown files so the reviewer and the agent can cite the same paths,
score changes, and dependencies. Omit `--out` to print the report to stdout.

#### Review after editing

Use symbol-aware review to see which Python declarations changed and which callers
and tests may be affected. These modes read the requested Git inputs directly and
work before you build or refresh an index.

```bash
blastradius review --worktree
blastradius review --staged
blastradius review --base main --head HEAD --out review.md
```

- `--worktree` compares `HEAD` with the files on disk for paths in `HEAD` or the
  Git index. It follows Git's built-in text and line-ending rules and uses the
  index copy for paths omitted by sparse checkout. The fingerprint identifies
  these effective comparison inputs. Stage a brand-new file to include it. If
  you restore a staged deletion on disk, this mode sees the restoration.
- `--staged` compares `HEAD` with the Git index. A deletion stays visible here
  until you stage the restoration.
- `--base BASE --head HEAD` compares the two resolved commits. Pass both revisions.

The report identifies the comparison inputs and shows affected callers and their
paths. Deleted declarations use base-side evidence. Review shows nearby callers
first and flags incomplete evidence when it reaches the path or hop limit.
Git-detected file renames show both paths, even when there are no changed lines.
File mode changes appear alongside any content changes. When a safe symlink's
target changes, review shows the alias's symbols and their callers separately and
identifies the link target.
The changed-file list shows the paths that changed in the comparison inputs.
Declaration moves across files and in-place name changes appear as removals and
additions. Import-only edits, configuration, unsupported files, and lines outside
Python declarations show file-level impact, with dependents marked unknown when
the graph has no evidence.

Test recommendations list Python test files present on the comparison side. A
**static** reason shows a symbol or file dependency path. A **heuristic** reason
identifies a changed test file or matches a changed module such as `orders.py` with
`test_orders.py` or `orders_test.py`. Observed coverage is unknown. Treat these
recommendations as leads for extra attention and run your normal test suite.

---

### `blastradius db`

```bash
blastradius db status [--db PATH] [--json]
blastradius db migrate [--db PATH]
```

Manages the SQLite store at `<repo>/.blastradius/index.db`.

```
$ blastradius db status
schema_version      : 2
repo_root           : /Users/alice/myapp
last_indexed_commit : a3f2e1c8
active_files        : 142
active_edges        : 387
active_symbols      : 1204
embedding_model     : nomic-embed-text
embedding_dims      : 768
vec_symbols         : enabled
```

`db migrate` applies any pending schema migrations automatically (also runs on every `blastradius analyze`).

---

### `blastradius serve`

```bash
blastradius serve --viz [--repo PATH] [--port PORT] [--watch]
blastradius serve --mcp [--repo PATH]
```

`--viz` starts a local HTTP server for the interactive visualization UI (5 modes: 2D force graph, 3D network, dependency matrix, treemap, infrastructure graph). Visit the printed URL in your browser; keep the terminal process running. The installed tool includes the HTML, so no source checkout is needed. Use `--port` if port 8080 is already occupied.

`--mcp` starts a stdio MCP server that exposes blastradius tools directly to Claude and other MCP clients.

For a project-specific server, use either launcher:

```bash
blastradius serve --mcp --repo /path/to/project
uvx --from blastradius-cli blastradius serve --mcp --repo /path/to/project
```

The SDK supports modern MCP `2026-07-28` requests and legacy initialization with
`2024-11-05`, `2025-03-26`, `2025-06-18`, and `2025-11-25`. Modern clients use
`server/discover` and per-request metadata; discovery lists modern revisions.
Legacy clients continue to use `initialize` followed by `notifications/initialized`.
See the [MCP compatibility specification](https://modelcontextprotocol.io/specification/2026-07-28/basic/versioning).

`--repo` sets a fixed default repository; it does not analyze it automatically.
Explicit `index_path`, `symbol_index_path`, and `db_path` arguments take precedence.
Relative artifact and analysis paths are based on `--repo`, or on the startup
working directory when omitted. Without `--repo`, indexes are discovered by
walking up from that directory. With `--repo`, a missing index never falls back
to a parent or unrelated repository. Analyzing another repository does not change
this default. File queries prefer exact repo-relative or absolute paths; shortened
paths must identify a unique file.

For a graph exported outside its repository, keep the export selected with
`index_path` and configure `--repo /path/to/project` when querying absolute source
paths. `get_impact` and `get_dependencies` check exact node matches relative to
the graph's directory and the configured repository. Without `--repo`, repository
context comes from the nearest graph or database above the startup directory,
or that directory itself if neither exists. Conflicting matches are reported as
ambiguous. If no context matches, use a repo-relative file path or configure
`--repo`; absolute paths are never guessed by suffix. The selected graph's data
is never replaced, and its `meta.root` basename is not an absolute-location hint.

Tool arguments are validated without string-to-number coercion. `semantic_search.k`
must be a positive integer; `graph_query.depth` must be a nonnegative integer
(`0` returns the starting node only). Malformed calls, invalid arguments, and
unknown tools return protocol errors. Missing files/indexes and invalid Git refs
return failed tool results with actionable messages; an unknown symbol is a
successful lookup with `found: false`.

MCP uses stdin/stdout, not a browser URL. Diagnostics go to stderr. If a client
cannot connect, check the executable path, Python requirement, and client stderr.
If a tool cannot find its index, run `blastradius analyze /path/to/project`
(or `blastradius symbols /path/to/project` for a standalone symbol index) and
check `--repo` or its explicit artifact argument. Closing stdin shuts down the
server. Cancellation prevents queued work from starting and suppresses late
responses; an already-running synchronous write finishes safely, without rollback.

**MCP tools:**

| Tool | Description |
|------|-------------|
| `analyze_repo` | Build or refresh the dependency index |
| `get_impact` | Blast-radius report for a file |
| `get_symbol_impact` | Versioned Python symbol impact with dependency paths and source evidence |
| `get_dependencies` | imports + imported-by for a file |
| `get_high_blast_files` | All files above a blast score threshold |
| `build_symbol_index` | Build or refresh the symbol index |
| `lookup_symbol` | Find where any function/class/type is defined (file + line) |
| `semantic_search` | Hybrid semantic + keyword + graph symbol search; degrades gracefully without embeddings |
| `temporal_impact` | Blast-radius at a historical commit/ref (`as_of` parameter) |
| `graph_query` | k-hop dependency neighborhood of a file (`dependents`/`dependencies`/`both`) |
| `changed_since` | Files and edges added or removed since a commit/ref |

**Claude Code project MCP config** (`.mcp.json`):

```json
{
  "mcpServers": {
    "blastradius": {
      "command": "/absolute/path/to/blastradius",
      "args": ["serve", "--mcp", "--repo", "/absolute/path/to/project"]
    }
  }
}
```

Replace the command with the full path under `uv tool dir --bin` (append
`blastradius`, or `blastradius.exe` on Windows). See the setup walkthrough below.

---

### `blastradius lookup`

```bash
blastradius lookup SYMBOL [--index PATH] [--json]
```

Finds where a function, class, struct, or other symbol is defined. Queries the SQLite DB (same source as `search`), falling back to `symbolindex.json` if no DB is present. Prints 5 lines of source context around the definition.

```
$ blastradius lookup compute_blast_radius
blastradius/impact.py:6  compute_blast_radius  (function)

  >    6 | def compute_blast_radius(nodes: list[dict], links: list[dict]) -> dict[str, dict]:
         7 |     """..."""
         8 |     ...

$ blastradius lookup AuthService
src/auth.py:44  AuthService  (class)  methods: login, logout, refresh

  >   44 | class AuthService:
        45 |     def login(self, ...):
```

If a symbol isn't found, it's likely a third-party import — only symbols defined in the repo are indexed.

| Flag | Description |
|------|-------------|
| `--index PATH` | Path to `symbolindex.json` fallback (auto-discovered if omitted) |
| `--json` | Output raw JSON |

---

### `blastradius dependencies`

```bash
blastradius dependencies FILE [--index PATH] [--json]
```

Shows what a file imports and what imports it, plus its blast score.

File selection follows the same rules as `impact`: exact paths take priority,
and ambiguous suffix matches list the candidates and exit with status 1. Use an
exact repo-relative path to select a file.

```
$ blastradius dependencies src/auth.py
File: src/auth.py  (blast score: 8.5)

Imports (3):
  src/db.py
  src/config.py
  src/utils.py

Imported by (2):
  src/api.py
  src/middleware.py
```

| Flag | Description |
|------|-------------|
| `--index PATH` | Path to `blastradius.json` (auto-discovered if omitted) |
| `--json` | Output raw JSON |

---

### `blastradius high-blast`

```bash
blastradius high-blast [--threshold N] [--index PATH] [--json]
```

Lists all files whose blast score exceeds the threshold, sorted by score descending. Useful for identifying the riskiest files before a refactor.

```
$ blastradius high-blast --threshold 5
Files with blast score ≥ 5.0  (3 found)

  13.0  src/db.py          (12d / 2t)
   8.5  src/auth.py        (3d / 7t)
   5.5  src/config.py      (5d / 1t)
```

`d` = direct dependents · `t` = transitive dependents

| Flag | Default | Description |
|------|---------|-------------|
| `--threshold N` | `5` | Minimum blast score to include |
| `--index PATH` | auto-discovered | Path to `blastradius.json` |
| `--json` | off | Output raw JSON |

---

### `blastradius symbol-blast`

```bash
blastradius symbol-blast FILE [--json]
```

Per-export blast radius for a file. Lists every exported symbol with the count and exact file paths of importers that reference it by name. Useful when a file exports many symbols and you only need to touch one — lets you confirm the others are safe.

```
$ blastradius symbol-blast lib/db/schema.ts

Symbol-level blast radius: lib/db/schema.ts

  5 exported symbol(s), 12 importer(s)

  userSchema  (const, line 8)  →  8 user(s)
    app/api/users/route.ts
    app/api/profile/route.ts
    ...
  legacySchema  (const, line 42)  →  1 user(s)
    scripts/migrate.ts
  sessionSchema  (const, line 67)  →  3 user(s)
    ...
```

`userSchema` touches 8 routes; `legacySchema` touches only 1 — safe to change in isolation.

| Flag | Description |
|------|-------------|
| `FILE` | Repo-relative path to the file (e.g. `lib/db/schema.ts`) |
| `--json` | Output raw JSON with full `used_by` arrays per symbol |

---

### `blastradius symbol-impact`

```bash
blastradius symbol-impact NAME [--file PATH] [--db PATH] [--max-depth N]
```

Use this before editing a Python declaration. For example, after indexing the
repository, ask which symbols depend on `Validator.validate_token`.

```bash
blastradius analyze .
blastradius symbol-impact Validator.validate_token --file src/auth.py
```

Use the same selector and file with MCP `get_symbol_impact`.

```json
{"symbol":"Validator.validate_token","file_path":"src/auth.py"}
```

`NAME` accepts a short name, a qualified name such as `Validator.validate_token`,
or the returned `target.id`. `--file` narrows the lookup within the selected
repository. `--db` selects the SQLite artifact and corresponds to MCP `db_path`.
Without it, the CLI uses the working directory’s default index, falling back to
discovery from the file’s directory when no default exists. MCP uses its server
repository context. A bare file path checks the repository root, including
symlink aliases, before checking the working directory. If neither matches, it
tries a unique suffix match. Absolute paths and paths
starting with `./` or containing a `..` component require an exact match.
For `..`, directory symlinks are resolved before parent traversal. An exact
indexed symlink keeps its own file ID. An unindexed alias can match an indexed
target inside the selected repository. By default the query searches every
reachable indexed dependent.
`--max-depth` or MCP `max_depth` sets a positive hop limit.

**Version 1 JSON.** `status` is `ok`, `ambiguous`, `not_found`, or `unavailable`.
Ambiguous names return `candidates` with IDs, paths, and declaration ranges.
Source ranges use one-based lines and zero-based UTF-8 byte columns, with an
exclusive end column. `index_scope` identifies the analyzed snapshot and marks
worktree freshness as `unchecked`. After an upgrade that changes symbol extraction,
run `blastradius analyze <repo>` to rebuild the symbol graph. A query against an
older graph returns `symbol_graph_not_ready` and a rebuild hint. When the query
identifies a file and a file result is available, an unavailable or missing symbol
result can include `file_fallback` with a separately labeled file-impact score.
Each database query uses the SQLite snapshot established by its first read for
symbol results, file selection, and any fallback, even during reanalysis.

**Counting and limits.** Each symbol connected by a resolved call or non-call
reference counts once at its shortest distance. The score is `direct + 0.5 ×
transitive`. Recursive edges never count the target itself. Direct results sort
by symbol ID. Transitive results sort by hop count, then ID, and paths use the
lexically first shortest route from the target to the dependent. Evidence on a
transitive item describes the last edge in that route.

Each dependent list, candidate list, and set of coverage examples shows up to 20
items. Each displayed dependent shows up to three evidence sites. The response
includes `total` and `omitted` counts for each group. A path exceeding 20 hops
shows two segments, `hop_count`, and `omitted_hops`. If a traversal cutoff leaves
reachable dependents unexplored, `traversal` marks the transitive total and score
as lower bounds. Totals and omissions in that case describe discovered nodes.

**Coverage.** The Python resolver recognizes declarations, same-file and
cross-file direct calls, explicit import aliases, class-qualified methods, and
non-call references such as passing an indexed function as a callback. Qualified
submodule references use direct import evidence for the branch being accessed.
Direct private class lookups use Python name mangling. Declaration IDs retain the
source spelling. The resolver accounts for members rebound through built-in
classmethod receivers or on namespace packages. Definition headers contribute
dependencies to their declaration. Directly resolved signature annotations count
as static references, including calls written in annotations. The resolver respects
lexical shadowing and skips strings and comments. Module-level
evidence is visible separately from symbol counts. `target_uncertainty` shows
inferred sites for the selected declaration, including calls through shadowed
`staticmethod` and `classmethod` decorators. The coverage summary identifies
calls blocked by an unparsed or unreadable import with `unparsed_import`.
It also includes unresolved calls through instance
receivers, `getattr`, mutable or conditional bindings, uncertain imports, and
unsupported expression scopes such as comprehensions. Re-exports and wildcard
imports are outside the supported resolution subset. Generic type aliases are
reported as `unsupported_type_parameter_scope`, as are calls through generic
class type parameters. Forward annotation resolution is deferred. Static evidence
shows a source dependency. Runtime execution and dead-code status require other
evidence.

The [acceptance fixtures](tests/test_symbol_impact.py) measured **1.000 precision
and 1.000 recall across 11 labeled resolved sites** for the supported subset.
The high fan-out fixture returned **23,268 UTF-8 JSON bytes** for 100 direct and
100 transitive dependents, with 20 of each shown. Reproduce both measurements
with `uv run pytest -q -rP tests/test_symbol_impact.py -k 'hand_labeled or high_fan_out'`.

---

### `blastradius install-hook`

```bash
blastradius install-hook [--repo PATH] [--threshold N] [--strict] [--remove]
```

Installs a git pre-commit hook that warns when staged files exceed the blast score threshold.

The hook passes its warning threshold to the impact report's mitigation guidance,
so reports shown by the hook include next steps at the same threshold. Existing
installations must re-run `blastradius install-hook` with their desired options to
update the generated hook. Warning and strict-mode behavior are unchanged.

| Flag | Default | Description |
|------|---------|-------------|
| `--threshold N` | `10` | Blast score above which to warn |
| `--strict` | off | Block the commit instead of just warning |
| `--remove` | — | Uninstall the hook |

---

## Using blastradius in another repo with Claude

Three workflows, ordered by automation level.

### Workflow 1 — MCP server (recommended for active coding)

Claude gets symbol lookup, dependency, and impact tools it calls automatically. No extra prompting needed.

**One-time setup:**
```bash
cd /your/other/repo
blastradius analyze .
blastradius symbols .
```

Register the MCP server with Claude Code using `claude mcp add`. Use `--scope project`
for this repo, or `--scope user` for all your repos. These are the scopes in
[Claude Code's MCP documentation](https://code.claude.com/docs/en/mcp).

```bash
# Project-scoped (stored in .mcp.json)
claude mcp add --scope project blastradius -- /path/to/blastradius serve --mcp --repo /path/to/project

# User-scoped (available in all your repos)
claude mcp add --scope user blastradius -- /path/to/blastradius serve --mcp
```

Run `uv tool dir --bin`, append `/blastradius` (`\blastradius.exe` on Windows),
and substitute that absolute path above. On macOS/Linux, this can be done directly:

```bash
claude mcp add --scope user blastradius -- "$(uv tool dir --bin)/blastradius" serve --mcp
```

Verify it registered:
```bash
claude mcp list
```

> **Note:** A GUI or MCP client may have a different PATH from your terminal.
> An absolute executable path avoids relying on its shell configuration. Do not
> commit machine-specific executable or repository paths in shared `.mcp.json`
> without adapting them for your team. A user-scoped server without `--repo`
> relies on the client's launch directory; use explicit artifact paths when
> querying a different repository, or configure a project-specific server.

Claude now has all 11 MCP tools available in every session. When it needs to find `processPayment`, it calls `lookup_symbol("processPayment")` and gets `src/billing.py:142` back in one shot — no file scanning. When it needs to find code that validates auth tokens without knowing the exact name, it calls `semantic_search("validate auth token")`.

**Keep the index fresh:**
```bash
# Auto-rebuild the dependency index (requires the watch extra; leave running)
blastradius analyze . --watch

# Rebuild the standalone symbol index after edits, in another terminal
blastradius symbols .
```

`symbols` does not have a `--watch` flag.

---

### Workflow 2 — CLAUDE.md injection (best for repos you revisit often)

Symbol table is embedded in `CLAUDE.md` so it loads into every session automatically — no tool call needed at all.

```bash
cd /your/other/repo
blastradius symbols . --claude-md
```

This upserts a `symbolindex` code fence into `CLAUDE.md`. Every Claude Code session in that repo loads it at startup. Claude can answer "where is `X` defined?" from context alone with zero tool calls.

**Tradeoff:** adds ~500–2000 tokens to every prompt depending on repo size. Worth it for repos where symbol lookups are frequent; skip it for repos where you mostly write new code.

**Keep it fresh:**
```bash
# Re-run after significant refactors
blastradius analyze . && blastradius symbols . --claude-md
```

---

### Workflow 3 — Hybrid (large repos)

For large repos where the `--claude-md` section would be too large, use the MCP server for lookups and add a short hint to `CLAUDE.md` so Claude reaches for the tool first:

```bash
blastradius analyze .
blastradius symbols .
```

Then add to `CLAUDE.md`:
```markdown
## Blastradius
Symbol index: `symbolindex.json` — use the `lookup_symbol` MCP tool before grepping for any function or class.
Dependency index: `blastradius.json` — use `get_impact` before modifying high-blast files.
```

This costs almost no tokens but primes Claude to use the index rather than defaulting to grep.

---

### CLI quick reference for human use

The same data available via MCP is also accessible directly from the terminal:

```bash
# Find where a symbol is defined (shows code snippet)
blastradius lookup MyClassName
blastradius lookup process_payment --json

# Show what a file imports and what depends on it
blastradius dependencies src/auth.py

# List the riskiest files to change
blastradius high-blast --threshold 5

# Blast-radius report before touching a file
blastradius impact src/auth.py

# Per-export blast radius — which importers use each exported symbol
blastradius symbol-blast lib/db/schema.ts
```

---

### Which workflow to pick

| Situation | Workflow |
|-----------|----------|
| Daily driver repo, active feature work | MCP server |
| Medium repo, frequent symbol lookups | CLAUDE.md injection |
| Large repo (1000+ files) | MCP server + short CLAUDE.md hint |
| Quick one-off in an unfamiliar repo | `blastradius symbols . --claude-md`, delete after |
| Terminal / scripting use | CLI commands (`lookup`, `dependencies`, `high-blast`) |

---

## Supported Languages

| Language | Dependency analysis | Symbol extraction |
|----------|--------------------|--------------------|
| Python | AST imports, type detection | Functions, classes, methods (AST-precise) |
| JavaScript / TypeScript | ES modules, `require()`, framework detection | Exported functions, classes, types, enums, consts |
| Vue | SFC `<script>` imports | Exported symbols from `<script>` block |
| Go | Package-level nodes, `import` blocks | Functions, structs, interfaces (exported flag) |
| Ruby | `require`, `require_relative`, `autoload` | Classes, modules, methods |
| Rust | `mod`, `use crate::` | `pub fn`, structs, enums, traits |
| Java / Kotlin | FQN imports, wildcard imports | Classes, interfaces, methods |
| PHP | PSR-4 namespace resolution | Classes, interfaces, functions |
| CSS / SCSS / Less | `@import`, `@use`, `@forward` | — |
| Docker | Services, `depends_on` edges | — |
| CI/CD | GitHub Actions + GitLab CI jobs, `needs:` edges | — |
| SQL / Prisma | Tables/models, foreign key edges | — |

---

## Output schemas

### `blastradius.json`

```json
{
  "meta": {
    "root": "myapp/",
    "total_files": 60,
    "total_loc": 4085,
    "languages": ["python", "javascript"]
  },
  "nodes": [
    {
      "id": "src/auth.py",
      "type": "module",
      "language": "python",
      "layer": "backend",
      "loc": 142,
      "imports": ["src/db.py"],
      "imported_by": ["src/api.py", "src/middleware.py"],
      "direct_dependents": 2,
      "transitive_dependents": 7,
      "blast_score": 5.5,
      "symbols": [
        { "name": "verify_token", "line": 18, "kind": "function", "exported": true },
        { "name": "AuthService",  "line": 44, "kind": "class",    "exported": true,
          "methods": ["login", "logout", "refresh"] }
      ]
    }
  ],
  "links": [
    { "source": "src/api.py", "target": "src/auth.py", "weight": 1, "kind": "imports" }
  ]
}
```

The `symbols` field is only present when `blastradius symbols --inline` has been run.

---

### `symbolindex.json`

```json
{
  "meta": {
    "generated": "2026-05-21",
    "repo": "myapp/",
    "total_symbols": 312
  },
  "symbols": {
    "verify_token": [
      {
        "file": "src/auth.py",
        "line": 18,
        "kind": "function",
        "exported": true,
        "doc": "Verify a JWT and return the decoded payload."
      }
    ],
    "AuthService": [
      {
        "file": "src/auth.py",
        "line": 44,
        "kind": "class",
        "exported": true,
        "methods": ["login", "logout", "refresh"]
      }
    ]
  },
  "file_symbols": {
    "src/auth.py": [
      { "name": "verify_token", "line": 18, "kind": "function", "exported": true },
      { "name": "AuthService",  "line": 44, "kind": "class",    "exported": true,
        "methods": ["login", "logout", "refresh"] }
    ]
  }
}
```

**Lookup patterns:**

- *"Where is `verify_token` defined?"* → `symbols["verify_token"][0].file` + `.line` — O(1)
- *"What symbols live in `src/auth.py`?"* → `file_symbols["src/auth.py"]` — O(1)
- *"What's the blast radius of changing `verify_token`?"* → cross-reference `blastradius.json` via the file

---

### CLAUDE.md symbol section

When `--claude-md` is used, a compact section is upserted into `CLAUDE.md` bounded by HTML comment markers so re-runs update in place:

````markdown
<!-- blastradius-symbols-start -->
## Symbol Index
_Generated by blastradius. Update: `blastradius symbols --claude-md`_

```symbolindex
src/auth.py: verify_token:fn:18 AuthService:cls:44[login,logout,refresh]
src/db.py: connect:fn:12 query:fn:28 close:fn:55
```
<!-- blastradius-symbols-end -->
````

Format per symbol: `name:kind_abbr:line[methods...]`
Kind abbreviations: `fn` function · `cls` class · `st` struct · `en` enum · `tr` trait · `if` interface · `ty` type · `co` const

---

## AI workflow comparison

| Task | Without blastradius | With symbolindex.json |
|------|-------------------|----------------------|
| Find where `process_payment` is defined | Grep / scan ~200 files | Load 1 file, O(1) lookup |
| Understand blast radius of a change | Manual tracing | `blastradius impact <file>` |
| Load only relevant context | Full repo scan | File + line from symbol map |
| Estimated token savings | baseline | **60–90% on symbol tasks** |

---

## Optional dependencies

The MCP SDK, AnyIO, JSON Schema validation, Tree-sitter with JS/TS grammars, and
JSON5 are required runtime dependencies installed automatically. The following
features remain optional:

| Package | Purpose | Install |
|---------|---------|---------|
| `sqlite-vec` | Semantic vector search in `blastradius search` and `semantic_search` MCP tool | `uv tool install --force 'blastradius-cli[semantic]'` |
| `watchdog` | `--watch` file change detection | `uv tool install --force 'blastradius-cli[watch]'` |
| `PyYAML` | Better Docker Compose / CI YAML parsing | `uv tool install --force 'blastradius-cli[yaml]'` |

Cargo manifest parsing is included by default: Python 3.11+ uses `tomllib`, and
Python 3.10 installs `tomli`. The existing `toml` extra remains a compatibility alias.

These commands replace the installed tool's configuration with the requested
extras; they do not accumulate extras from previous commands. Combine everything
you need in one specification:

```bash
uv tool install --force 'blastradius-cli[semantic,watch,yaml,toml]'
```

The commands above install the published package. To retain a source checkout,
run `uv tool install --force '.[semantic,watch,yaml,toml]'` from that checkout.
Manage dependencies through `uv tool`, not by modifying its environment directly.
For contributor tests, use `uv sync --extra dev --extra semantic` instead.

### Semantic search configuration

Semantic search requires a self-hosted embedding endpoint (Ollama, LM Studio, llama.cpp server, or any OpenAI-compatible `/v1/embeddings` API) and the `sqlite-vec` extension.

```bash
uv tool install --force 'blastradius-cli[semantic]'

# Export in the shell that launches blastradius (or its MCP client)
export BLASTRADIUS_EMBEDDING_ENDPOINT=http://localhost:11434
export BLASTRADIUS_EMBEDDING_MODEL=nomic-embed-text
export BLASTRADIUS_EMBEDDING_DIMS=768

# Work in the repository to be indexed and searched
cd ./myapp
blastradius analyze .

# Search
blastradius search "validate JWT token"
```

The installed command does not automatically load `.env` files.

Without these env vars, `blastradius search` and the `semantic_search` MCP tool fall back to FTS5 keyword + graph search — no crash, no config required.

---

## Requirements

- [uv](https://docs.astral.sh/uv/getting-started/installation/) for the recommended tool installation
- Python 3.10+
- A modern browser (for `--viz` mode)

---

## License

Apache 2.0 — free to use and build on; attribution required in derivative works and documentation. Copyright 2026 David Scheiderman.
