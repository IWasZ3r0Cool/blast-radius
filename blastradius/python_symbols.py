# Authored by Christopher Wilson.
# Licensed under the Apache License, Version 2.0
"""Extract conservative Python symbol evidence without importing analyzed code."""

from __future__ import annotations

import ast
import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from blastradius.import_graph.snapshot import Snapshot
from blastradius.symbol_graph import Declaration, Site, SourceRange, SymbolGraph

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_METHOD_DECORATORS = {"staticmethod", "classmethod"}
_CONDITIONAL_STATEMENTS = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.Try,
    ast.With,
    ast.AsyncWith,
    ast.Match,
)
if hasattr(ast, "TryStar"):
    _CONDITIONAL_STATEMENTS += (ast.TryStar,)


def _position(node: ast.AST) -> tuple[int, int]:
    return node.lineno, node.col_offset


def _range(node: ast.AST, *, decorators: bool = False) -> SourceRange:
    start = _position(node)
    if decorators and node.decorator_list:
        first = node.decorator_list[0]
        start = (first.lineno, node.col_offset)
    return SourceRange(*start, node.end_lineno, node.end_col_offset)


@dataclass(frozen=True)
class _Binding:
    kind: str
    value: str
    position: tuple[int, int] = (0, 0)
    imports: tuple[str, ...] = ()


@dataclass(eq=False)
class _Scope:
    parent: _Scope | None = None
    owner: Declaration | None = None
    bindings: dict[str, list[_Binding]] = field(
        default_factory=lambda: defaultdict(list)
    )
    globals: set[str] = field(default_factory=set)
    nonlocals: set[str] = field(default_factory=set)
    blocked: set[str] = field(default_factory=set)
    wildcard: bool = False
    receiver: str | None = None
    receiver_class: _Scope | None = None

    @property
    def is_class(self) -> bool:
        return self.owner is not None and self.owner.kind == "class"


@dataclass
class _Module:
    file: str
    package: str
    tree: ast.Module
    scope: _Scope = field(default_factory=_Scope)
    declarations: list[Declaration] = field(default_factory=list)
    scopes: dict[ast.AST, _Scope] = field(default_factory=dict)
    attribute_writes: list[tuple[_Scope, ast.Attribute]] = field(default_factory=list)


def _definition_expressions(node: ast.AST):
    """Yield header expressions and whether each is a signature annotation."""
    for decorator in node.decorator_list:
        yield decorator, False
    if getattr(node, "type_params", ()):
        return
    if isinstance(node, ast.ClassDef):
        for expr in (*node.bases, *node.keywords):
            yield expr, False
        return
    for default in (*node.args.defaults, *node.args.kw_defaults):
        if default is not None:
            yield default, False
    for arg in _parameters(node.args):
        if arg.annotation is not None:
            yield arg.annotation, True
    if node.returns is not None:
        yield node.returns, True


def _parameters(args: ast.arguments):
    yield from args.posonlyargs
    yield from args.args
    yield from args.kwonlyargs
    if args.vararg is not None:
        yield args.vararg
    if args.kwarg is not None:
        yield args.kwarg


class _Collect(ast.NodeVisitor):
    """Collect declarations and possible lexical bindings before resolving uses."""

    def __init__(self, module: _Module):
        self.module = module
        self.scope = module.scope
        self.depth = 0
        self.names: Counter[str] = Counter()

    def visit(self, node):
        if isinstance(node, _CONDITIONAL_STATEMENTS):
            self.depth += 1
            super().visit(node)
            self.depth -= 1
        else:
            super().visit(node)

    def _bind(self, name, node, kind="unknown", value="", imported_name=""):
        if self.depth:
            kind = "conditional"
        imports = (imported_name,) if imported_name else ()
        self.scope.bindings[name].append(
            _Binding(kind, value, (node.end_lineno, node.end_col_offset), imports)
        )

    def _definition(self, node):
        scope = self.scope
        if isinstance(node, ast.ClassDef):
            kind = "class"
        else:
            kind = "method" if scope.is_class else "function"
        prefix = f"{scope.owner.qualified_name}." if scope.owner else ""
        qualified = prefix + node.name
        self.names[qualified] += 1
        ordinal = self.names[qualified]
        suffix = f"#{ordinal}" if ordinal > 1 else ""
        decl = Declaration(
            f"{self.module.file}::{qualified}{suffix}",
            self.module.file,
            node.name,
            qualified,
            kind,
            _range(node, decorators=True),
        )
        self.module.declarations.append(decl)
        known_decorators = _METHOD_DECORATORS if kind == "method" else set()
        unknown_decorator = any(
            not isinstance(item, ast.Name) or item.id not in known_decorators
            for item in node.decorator_list
        )
        custom_class = isinstance(node, ast.ClassDef) and bool(node.keywords)
        self._bind(
            node.name,
            node,
            "decorated" if unknown_decorator or custom_class else "symbol",
            decl.id,
        )
        for expr, _ in _definition_expressions(node):
            self.visit(expr)

        child = _Scope(scope.parent if scope.is_class else scope, decl)
        child.blocked.update(param.name for param in getattr(node, "type_params", ()))
        self.module.scopes[node] = child
        if isinstance(node, _FUNCTIONS):
            for arg in _parameters(node.args):
                child.bindings[arg.arg].append(_Binding("unknown", ""))
            positional = node.args.posonlyargs + node.args.args
            static = any(
                isinstance(item, ast.Name) and item.id == "staticmethod"
                for item in node.decorator_list
            )
            if scope.is_class and positional and not static:
                child.receiver = positional[0].arg
                child.receiver_class = scope
        self.scope = child
        depth, self.depth = self.depth, 0
        for statement in node.body:
            self.visit(statement)
        self.scope, self.depth = scope, depth

    visit_FunctionDef = _definition
    visit_AsyncFunctionDef = _definition
    visit_ClassDef = _definition

    def visit_Import(self, node):
        for alias in node.names:
            first = alias.name.partition(".")[0]
            self._bind(
                alias.asname or first,
                node,
                "module",
                alias.name if alias.asname else first,
                alias.name,
            )

    def visit_ImportFrom(self, node):
        module = node.module or ""
        if node.level:
            package = self.module.package.split(".") if self.module.package else []
            if node.level > len(package):
                module = ""
            else:
                base = package[: len(package) + 1 - node.level]
                module = ".".join([*base, module] if module else base)
        for alias in node.names:
            if alias.name == "*":
                self.scope.wildcard = True
            else:
                self._bind(alias.asname or alias.name, node, "from", module, alias.name)

    def visit_Name(self, node):
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self._bind(node.id, node)

    def visit_Attribute(self, node):
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.module.attribute_writes.append((self.scope, node))
        self.generic_visit(node)

    def visit_Global(self, node):
        self.scope.globals.update(node.names)

    def visit_Nonlocal(self, node):
        self.scope.nonlocals.update(node.names)

    def visit_ExceptHandler(self, node):
        if node.name:
            self._bind(node.name, node)
        self.generic_visit(node)

    def visit_MatchAs(self, node):
        if node.name:
            self._bind(node.name, node)
        self.generic_visit(node)

    visit_MatchStar = visit_MatchAs

    def visit_MatchMapping(self, node):
        if node.rest:
            self._bind(node.rest, node)
        self.generic_visit(node)

    def visit_Lambda(self, node):
        self.visit(node.args)

    def _comprehension(self, node):
        # A comprehension's iteration variables are local to it. Assignment
        # expressions are different and can shadow a name in the outer scope.
        for expr in ast.walk(node):
            if isinstance(expr, ast.NamedExpr):
                self.visit(expr.target)

    visit_ListComp = _comprehension
    visit_SetComp = _comprehension
    visit_DictComp = _comprehension
    visit_GeneratorExp = _comprehension

    def block_outer_mutations(self):
        for scope in self.module.scopes.values():
            for name in scope.globals.intersection(scope.bindings):
                self.module.scope.blocked.add(name)
            for name in scope.nonlocals.intersection(scope.bindings):
                parent = scope.parent
                while parent and name not in parent.bindings:
                    parent = parent.parent
                if parent is not None:
                    parent.blocked.add(name)


@dataclass(frozen=True)
class _Resolution:
    kind: str
    value: str = ""
    method: str = ""
    loaded_modules: tuple[str, ...] = ()


def _unknown(reason):
    return _Resolution("unknown", method=reason)


def _local_binding(scope: _Scope, name: str, before=None) -> _Binding | None:
    if (
        scope.wildcard
        or name in scope.blocked
        or name in scope.globals
        or name in scope.nonlocals
    ):
        return _Binding("dynamic_binding", "")
    bindings = scope.bindings.get(name, ())
    if not bindings:
        return None
    binding = bindings[0]
    if len(bindings) > 1:
        if binding.kind != "module" or any(
            other.kind != "module" or other.value != binding.value
            for other in bindings[1:]
        ):
            return _Binding("ambiguous_binding", "")
        # Repeated dotted imports extend one binding. A later import in this
        # scope does not establish its submodule before it runs.
        imports = tuple(
            item.imports[0]
            for item in bindings
            if before is None or item.position < before
        )
        if imports:
            return _Binding("module", binding.value, imports=imports)
        return _Binding("binding_before_declaration", "")
    if before is not None and binding.position >= before:
        return _Binding("binding_before_declaration", "")
    return binding


class _Resolve:
    def __init__(self, modules: dict[str, list[_Module]], all_modules: list[_Module]):
        self.modules = modules
        self.prefixes = set()
        for module in modules:
            parts = module.split(".")
            self.prefixes.update(".".join(parts[:n]) for n in range(1, len(parts)))
        self.classes = {
            scope.owner.id: scope
            for module in all_modules
            for scope in module.scopes.values()
            if scope.is_class
        }

    def _is_package(self, module: str) -> bool:
        matches = self.modules.get(module, ())
        if not matches:
            return module in self.prefixes
        return (
            len(matches) == 1 and PurePosixPath(matches[0].file).name == "__init__.py"
        )

    def _module_available(self, module: str) -> bool:
        if module not in self.modules and module not in self.prefixes:
            return False
        parent = module.rpartition(".")[0]
        while parent:
            if not self._is_package(parent):
                return False
            parent = parent.rpartition(".")[0]
        return True

    def _module_member(
        self,
        module: str,
        name: str,
        *,
        loaded: tuple[str, ...] = (),
        from_import: bool = False,
    ) -> _Resolution:
        matches = self.modules.get(module, ())
        if len(matches) > 1:
            return _unknown("ambiguous_module")
        if not self._module_available(module):
            return _unknown("module_not_indexed")
        child = f"{module}.{name}"
        submodule = any(
            path == child or path.startswith(child + ".") for path in loaded
        )
        if from_import:
            submodule = self._module_available(child)
        binding = _local_binding(matches[0].scope, name) if matches else None
        if binding is not None:
            if submodule:
                return _unknown("ambiguous_module_member")
            if binding.kind == "symbol":
                return _Resolution("symbol", binding.value, "module_attribute")
            if binding.kind == "decorated":
                return _Resolution("inferred", binding.value, "decorated_binding")
            return _unknown("unsupported_module_member")
        if submodule:
            if (
                from_import
                and matches
                and _local_binding(matches[0].scope, "__getattr__")
            ):
                return _unknown("dynamic_module_member")
            return _Resolution("module", child, "module_attribute", loaded)
        return _unknown("module_member_not_indexed")

    def _name(self, scope: _Scope, node: ast.Name) -> _Resolution:
        position = _position(node)
        while scope is not None:
            binding = _local_binding(scope, node.id, position)
            if binding is not None:
                if binding.kind == "symbol":
                    return _Resolution("symbol", binding.value, "lexical_name")
                if binding.kind == "decorated":
                    return _Resolution("inferred", binding.value, "decorated_binding")
                if binding.kind == "module":
                    if all(self._module_available(path) for path in binding.imports):
                        return _Resolution(
                            "module", binding.value, "import_alias", binding.imports
                        )
                    return _unknown("module_not_indexed")
                if binding.kind == "from" and binding.value:
                    imported = self._module_member(
                        binding.value, binding.imports[0], from_import=True
                    )
                    if imported.kind in {"module", "symbol"}:
                        return _Resolution(imported.kind, imported.value, "from_import")
                    return imported
                if (
                    binding.kind == "unknown"
                    and binding.position == (0, 0)
                    and scope.receiver == node.id
                    and scope.receiver_class is not None
                ):
                    return _Resolution("instance", scope.receiver_class.owner.id)
                return _unknown(
                    "unsupported_binding"
                    if binding.kind in {"unknown", "from"}
                    else binding.kind
                )
            if not scope.is_class:
                position = None
            scope = scope.parent
        return _unknown("name_not_indexed")

    def expression(self, scope: _Scope, node: ast.expr) -> _Resolution:
        if isinstance(node, ast.Name):
            return self._name(scope, node)
        if not isinstance(node, ast.Attribute):
            return _unknown("dynamic_callable")
        receiver = self.expression(scope, node.value)
        if receiver.kind == "module":
            return self._module_member(
                receiver.value, node.attr, loaded=receiver.loaded_modules
            )
        if receiver.kind in {"symbol", "instance"} and receiver.value in self.classes:
            cls = self.classes[receiver.value]
            binding = _local_binding(cls, node.attr)
            if binding is not None and binding.kind in {"symbol", "decorated"}:
                if receiver.kind == "instance":
                    return _Resolution("inferred", binding.value, "instance_dispatch")
                if binding.kind == "decorated":
                    return _Resolution("inferred", binding.value, "decorated_binding")
                return _Resolution("symbol", binding.value, "class_attribute")
            return _unknown("class_member_not_resolved")
        return _unknown("dynamic_receiver")

    def block_attribute_writes(self, modules: list[_Module]):
        blocked = []
        for module in modules:
            for scope, attribute in module.attribute_writes:
                receiver = self.expression(scope, attribute.value)
                if receiver.kind == "symbol" and receiver.value in self.classes:
                    blocked.append((self.classes[receiver.value], attribute.attr))
                elif receiver.kind == "module":
                    blocked.extend(
                        (candidate.scope, attribute.attr)
                        for candidate in self.modules.get(receiver.value, ())
                    )
        for scope, name in blocked:
            scope.blocked.add(name)


class _Evidence(ast.NodeVisitor):
    def __init__(self, module: _Module, resolver: _Resolve):
        self.module = module
        self.resolver = resolver
        self.scope = module.scope
        self.owner: Declaration | None = None
        self.in_annotation = False
        self.sites: list[Site] = []

    def _site(self, node, kind, resolution, method, target=None):
        self.sites.append(
            Site(
                self.module.file,
                _range(node),
                kind,
                resolution,
                method,
                self.owner.id if self.owner else None,
                target,
            )
        )

    def _record(self, node, kind):
        match = self.resolver.expression(self.scope, node)
        if match.kind == "symbol":
            self._site(node, kind, "resolved", match.method, match.value)
        elif match.kind == "inferred":
            self._site(node, kind, "inferred", match.method, match.value)
        elif kind == "call":
            self._site(node, kind, "unresolved", match.method or "unsupported_callable")

    def _definition(self, node):
        child = self.module.scopes[node]
        owner, self.owner = self.owner, child.owner
        if getattr(node, "type_params", ()):
            self._site(
                node, "reference", "unresolved", "unsupported_type_parameter_scope"
            )
        for expr, is_annotation in _definition_expressions(node):
            self.in_annotation = is_annotation
            self.visit(expr)
        self.in_annotation = False
        scope, self.scope = self.scope, child
        for statement in node.body:
            self.visit(statement)
        self.scope, self.owner = scope, owner

    visit_FunctionDef = _definition
    visit_AsyncFunctionDef = _definition
    visit_ClassDef = _definition

    def visit_Call(self, node):
        if self.in_annotation:
            self._record(node.func, "reference")
        elif isinstance(node.func, ast.Name) and node.func.id == "getattr":
            match = self.resolver.expression(self.scope, node.func)
            if match.kind == "unknown" and match.method == "name_not_indexed":
                self._site(node.func, "call", "unresolved", "dynamic_attribute_lookup")
            else:
                self._record(node.func, "call")
        else:
            self._record(node.func, "call")
        if isinstance(node.func, ast.Attribute):
            self.visit(node.func.value)
        elif not isinstance(node.func, ast.Name):
            self.visit(node.func)
        for child in (*node.args, *node.keywords):
            self.visit(child)

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load):
            self._record(node, "reference")

    def visit_Attribute(self, node):
        if isinstance(node.ctx, ast.Load):
            self._record(node, "reference")
        self.visit(node.value)

    def _expression_scope(self, node):
        self._site(node, "reference", "unresolved", "unsupported_expression_scope")

    visit_Lambda = _expression_scope
    visit_ListComp = _expression_scope
    visit_SetComp = _expression_scope
    visit_DictComp = _expression_scope
    visit_GeneratorExp = _expression_scope


def _module_names(file: str, src_layout: bool) -> tuple[str, str, str]:
    path = PurePosixPath(file)
    init = path.name == "__init__.py"
    parts = path.parts[:-1] if init else path.with_suffix("").parts
    if not all(part.isidentifier() for part in parts):
        return "", "", ""
    raw = ".".join(parts)
    if src_layout and len(parts) > 1 and parts[0] == "src":
        parts = parts[1:]
    name = ".".join(parts)
    return name, name if init else ".".join(parts[:-1]), raw


def analyze_python_symbols(snapshot: Snapshot) -> SymbolGraph:
    """Build a symbol graph from only the bytes supplied by this snapshot."""
    digest = hashlib.sha256(b"blastradius-python-symbols-v1\0")
    files: dict[str, str] = {}
    modules: dict[str, list[_Module]] = defaultdict(list)
    all_modules = []
    src_layout = "src/__init__.py" not in snapshot.files
    for file in sorted(path for path in snapshot.files if path.endswith(".py")):
        digest.update(file.encode("utf-8", errors="surrogatepass") + b"\0")
        try:
            source = snapshot.read(file)
        except OSError:
            files[file] = "unreadable"
            digest.update(b"\0")
            continue
        digest.update(b"\1" + hashlib.sha256(source).digest())
        try:
            tree = ast.parse(source, filename=file)
            name, package, raw = _module_names(file, src_layout)
            module = _Module(file, package, tree)
            collect = _Collect(module)
            collect.visit(tree)
            collect.block_outer_mutations()
        except (SyntaxError, ValueError, UnicodeError, RecursionError):
            files[file] = "parse_error"
            continue
        files[file] = "parsed"
        all_modules.append(module)
        for alias in sorted({name, raw} - {""}):
            modules[alias].append(module)

    resolver = _Resolve(modules, all_modules)
    resolver.block_attribute_writes(all_modules)
    sites = []
    for module in all_modules:
        evidence = _Evidence(module, resolver)
        evidence.visit(module.tree)
        sites.extend(evidence.sites)
    return SymbolGraph(
        "python",
        digest.hexdigest(),
        files,
        tuple(decl for module in all_modules for decl in module.declarations),
        tuple(sites),
    )
