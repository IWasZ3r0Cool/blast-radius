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
_UNPARSED_IMPORT = "unparsed_import"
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
    assignment_value: SourceRange | None = None

    def available_at(self, position: tuple[int, int] | None) -> bool:
        if position is None:
            return True
        if self.position >= position:
            return False
        value = self.assignment_value
        # Class assignments evaluate the RHS before storing the target. An
        # annotation can sit between them in source and still see the store.
        return value is None or not (
            (value.start_line, value.start_column)
            <= position
            < (value.end_line, value.end_column)
        )


@dataclass(eq=False)
class _Scope:
    parent: _Scope | None = None
    owner: Declaration | None = None
    header_scope: _Scope | None = None
    private_prefix: str = ""
    type_parameters: frozenset[str] = frozenset()
    bindings: dict[str, list[_Binding]] = field(
        default_factory=lambda: defaultdict(list)
    )
    globals: set[str] = field(default_factory=set)
    nonlocals: set[str] = field(default_factory=set)
    blocked: set[str] = field(default_factory=set)
    wildcard: bool = False
    receiver: str | None = None
    receiver_class: _Scope | None = None
    receiver_kind: str = "instance"

    @property
    def is_class(self) -> bool:
        return self.owner is not None and self.owner.kind == "class"

    def runtime_name(self, name: str) -> str:
        if (
            self.private_prefix
            and name.startswith("__")
            and not name.endswith("__")
            and "." not in name
        ):
            return f"_{self.private_prefix}{name}"
        return name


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

    def _bind(
        self,
        name,
        node,
        kind="unknown",
        value="",
        imported_name="",
        *,
        assignment_value=None,
    ):
        if self.depth:
            kind = "conditional"
        imports = (imported_name,) if imported_name else ()
        self.scope.bindings[self.scope.runtime_name(name)].append(
            _Binding(
                kind,
                value,
                (node.end_lineno, node.end_col_offset),
                imports,
                assignment_value,
            )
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
        self._bind(node.name, node, "symbol", decl.id)
        for expr, _ in _definition_expressions(node):
            self.visit(expr)

        child = _Scope(
            scope.parent if scope.is_class else scope,
            decl,
            header_scope=scope,
            private_prefix=node.name.lstrip("_")
            if kind == "class"
            else scope.private_prefix,
        )
        type_parameters = frozenset(
            child.runtime_name(param.name) for param in getattr(node, "type_params", ())
        )
        if child.is_class and type_parameters:
            # Methods skip class locals but can still close over its type
            # parameters. Keep that scope in the enclosing lookup chain.
            child.parent = _Scope(child.parent, type_parameters=type_parameters)
        else:
            child.blocked.update(type_parameters)
        self.module.scopes[node] = child
        if isinstance(node, _FUNCTIONS):
            for arg in _parameters(node.args):
                child.bindings[child.runtime_name(arg.arg)].append(
                    _Binding("unknown", "")
                )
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
            endpoint = self.scope.runtime_name(alias.name)
            self._bind(
                alias.asname or first,
                node,
                "module",
                endpoint if alias.asname else endpoint.partition(".")[0],
                endpoint,
            )

    def visit_ImportFrom(self, node):
        module = self.scope.runtime_name(node.module or "")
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
                member = self.scope.runtime_name(alias.name)
                kind = "from" if member == alias.name else "from_private"
                self._bind(alias.asname or alias.name, node, kind, module, member)

    def visit_Name(self, node):
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self._bind(node.id, node)

    def _assignment(self, node):
        if not self.scope.is_class or node.value is None:
            self.generic_visit(node)
            return
        value_range = _range(node.value)
        targets = node.targets if isinstance(node, ast.Assign) else (node.target,)
        for target in targets:
            self._assignment_target(target, value_range)
        self.visit(node.value)
        if isinstance(node, ast.AnnAssign):
            self.visit(node.annotation)

    def _assignment_target(self, target, value_range):
        if isinstance(target, ast.Name):
            self._bind(target.id, target, assignment_value=value_range)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for item in target.elts:
                self._assignment_target(item, value_range)
        elif isinstance(target, ast.Starred):
            self._assignment_target(target.value, value_range)
        else:
            self.visit(target)

    visit_Assign = _assignment
    visit_AnnAssign = _assignment

    def visit_Attribute(self, node):
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.module.attribute_writes.append((self.scope, node))
        self.generic_visit(node)

    def visit_Global(self, node):
        self.scope.globals.update(self.scope.runtime_name(name) for name in node.names)

    def visit_Nonlocal(self, node):
        self.scope.nonlocals.update(
            self.scope.runtime_name(name) for name in node.names
        )

    def visit_ExceptHandler(self, node):
        if node.name:
            # The exception type is evaluated before the alias is assigned.
            self._bind(node.name, node.type, "conditional")
        self.generic_visit(node)

    def visit_TypeAlias(self, node):
        self.visit(node.name)
        if not node.type_params:
            self.visit(node.value)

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

    @property
    def classmethod_receiver(self) -> bool:
        return self.kind == "class_receiver" or (
            self.kind == "inferred" and self.method == "classmethod_dispatch"
        )


def _unknown(reason):
    return _Resolution("unknown", method=reason)


def _local_binding(scope: _Scope, name: str, before=None) -> _Binding | None:
    if name in scope.type_parameters:
        return _Binding("unsupported_type_parameter_scope", "")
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
        if not any(item.available_at(before) for item in bindings):
            return _Binding("binding_before_declaration", "")
        if binding.kind != "module" or any(
            other.kind != "module" or other.value != binding.value
            for other in bindings[1:]
        ):
            return _Binding("ambiguous_binding", "")
        # Repeated dotted imports extend one binding. A later import in this
        # scope does not establish its submodule before it runs.
        imports = tuple(
            item.imports[0] for item in bindings if item.available_at(before)
        )
        if imports:
            return _Binding("module", binding.value, imports=imports)
        return _Binding("binding_before_declaration", "")
    if not binding.available_at(before):
        return _Binding("binding_before_declaration", "")
    return binding


def _lexical_binding(
    scope: _Scope | None, name: str, position: tuple[int, int] | None
) -> tuple[_Scope, _Binding] | None:
    while scope is not None:
        binding = _local_binding(scope, name, position)
        if binding is not None:
            if binding.kind != "binding_before_declaration":
                return scope, binding
            if scope.is_class:
                # LOAD_NAME falls back to globals for a class-local name
                # whose assignment has not run, even inside a closure.
                while scope.parent is not None:
                    scope = scope.parent
                continue
            return (scope, binding) if scope.parent is not None else None
        if not (scope.is_class or scope.type_parameters):
            position = None
        scope = scope.parent
    return None


@dataclass(frozen=True)
class _ImportTarget:
    file: str | None = None
    directories: tuple[str, ...] = ()
    reason: str = ""


class _Resolve:
    def __init__(self, files: dict[str, str], modules: list[_Module], src_layout: bool):
        self.files = files
        self.modules = {module.file: module for module in modules}
        self.directories = {
            parent.as_posix()
            for file in files
            for parent in PurePosixPath(file).parents
        }
        roots = (".", "src") if src_layout else (".",)
        self.import_targets = {"": _ImportTarget(directories=roots)}
        self.classes = {
            scope.owner.id: scope
            for module in modules
            for scope in module.scopes.values()
            if scope.is_class
        }
        self.decorated: set[str] = set()
        self.blocked_namespace_members: set[tuple[_ImportTarget, str]] = set()
        for module in modules:
            for node, scope in module.scopes.items():
                self._classify_definition(node, scope)

    def _classify_definition(self, node, scope: _Scope) -> None:
        decorators = node.decorator_list
        builtin_decorators = [
            item.id
            for item in decorators
            if scope.owner.kind == "method"
            and isinstance(item, ast.Name)
            and item.id in _METHOD_DECORATORS
            and _lexical_binding(scope.header_scope, item.id, _position(item)) is None
        ]
        custom_class = isinstance(node, ast.ClassDef) and node.keywords
        if len(builtin_decorators) != len(decorators) or custom_class:
            self.decorated.add(scope.owner.id)
        if scope.owner.kind == "method" and "staticmethod" not in builtin_decorators:
            positional = node.args.posonlyargs + node.args.args
            if positional:
                scope.receiver = scope.runtime_name(positional[0].arg)
                scope.receiver_class = scope.header_scope
                if len(decorators) == 1 and builtin_decorators == ["classmethod"]:
                    scope.receiver_kind = "class_receiver"

    def _declaration(self, binding: _Binding, method: str) -> _Resolution:
        if binding.value in self.decorated:
            return _Resolution("inferred", binding.value, "decorated_binding")
        return _Resolution("symbol", binding.value, method)

    def _import_target(self, name: str) -> _ImportTarget:
        cached = self.import_targets.get(name)
        if cached is not None:
            return cached
        target = self.import_targets[""]
        prefix = ""
        for member in name.split("."):
            if target.reason:
                break
            prefix = f"{prefix}.{member}" if prefix else member
            if prefix not in self.import_targets:
                self.import_targets[prefix] = self._find_module(target, member)
            target = self.import_targets[prefix]
        self.import_targets[name] = target
        return target

    def _find_module(self, parent: _ImportTarget, name: str) -> _ImportTarget:
        regular = []
        namespaces = []
        for directory in parent.directories:
            stem = PurePosixPath(directory, name).as_posix()
            initializer = f"{stem}/__init__.py"
            module = f"{stem}.py"
            if initializer in self.files:
                regular.append(_ImportTarget(initializer, (stem,)))
            elif module in self.files:
                regular.append(_ImportTarget(module))
            elif stem in self.directories:
                namespaces.append(stem)
        if len(regular) > 1:
            return _ImportTarget(reason="ambiguous_module")
        if regular:
            target = regular[0]
            return (
                target
                if self.files[target.file] == "parsed"
                else _ImportTarget(reason=_UNPARSED_IMPORT)
            )
        if namespaces:
            return _ImportTarget(directories=tuple(namespaces))
        return _ImportTarget(reason="module_not_indexed")

    def _import_error(self, endpoints: tuple[str, ...]) -> str:
        reason = ""
        for endpoint in endpoints:
            error = self._import_target(endpoint).reason
            if not error:
                return ""
            if not reason or error == _UNPARSED_IMPORT:
                reason = error
        return reason

    def _module_member(
        self,
        module: str,
        name: str,
        *,
        loaded: tuple[str, ...] = (),
        from_import: bool = False,
    ) -> _Resolution:
        target = self._import_target(module)
        if target.reason:
            return _unknown(target.reason)
        if (target, name) in self.blocked_namespace_members:
            return _unknown("dynamic_module_member")
        module_scope = self.modules[target.file].scope if target.file else None
        child = f"{module}.{name}"
        endpoints = tuple(
            path for path in loaded if path == child or path.startswith(child + ".")
        )
        error = self._import_error(endpoints or loaded)
        if error:
            if endpoints:
                # Keep enough context to identify the failing branch if the
                # next attribute selects a more specific import endpoint.
                return _Resolution("unknown", child, error, endpoints)
            return _unknown(error)
        submodule = bool(endpoints)
        child_reason = ""
        if from_import:
            child_reason = self._import_target(child).reason
            submodule = child_reason != "module_not_indexed"
        binding = (
            _local_binding(module_scope, name) if module_scope is not None else None
        )
        if binding is not None:
            if submodule and child_reason != _UNPARSED_IMPORT:
                return _unknown("ambiguous_module_member")
            if binding.kind == "symbol":
                return self._declaration(binding, "module_attribute")
            return _unknown("unsupported_module_member")
        if submodule:
            if (
                from_import
                and module_scope is not None
                and _local_binding(module_scope, "__getattr__")
            ):
                return _unknown("dynamic_module_member")
            if child_reason:
                return _unknown(child_reason)
            return _Resolution("module", child, "module_attribute", endpoints)
        return _unknown("module_member_not_indexed")

    def _name(self, scope: _Scope, node: ast.Name) -> _Resolution:
        name = scope.runtime_name(node.id)
        match = _lexical_binding(scope, name, _position(node))
        if match is None:
            return _unknown("name_not_indexed")
        owner, binding = match
        if binding.kind == "symbol":
            return self._declaration(binding, "lexical_name")
        if binding.kind == "module":
            error = self._import_error(binding.imports)
            if error:
                return _Resolution("unknown", binding.value, error, binding.imports)
            return _Resolution("module", binding.value, "import_alias", binding.imports)
        if binding.kind in {"from", "from_private"} and binding.value:
            # IMPORT_FROM can mangle the member name while the from-list still
            # requests loading a child using the original spelling.
            imported = self._module_member(
                binding.value, binding.imports[0], from_import=binding.kind == "from"
            )
            if imported.kind in {"module", "symbol"}:
                return _Resolution(imported.kind, imported.value, "from_import")
            return imported
        if (
            binding.kind == "unknown"
            and binding.position == (0, 0)
            and owner.receiver == name
            and owner.receiver_class is not None
        ):
            return _Resolution(owner.receiver_kind, owner.receiver_class.owner.id)
        return _unknown(
            "unsupported_binding"
            if binding.kind in {"unknown", "from", "from_private"}
            else binding.kind
        )

    def expression(self, scope: _Scope, node: ast.expr) -> _Resolution:
        if isinstance(node, ast.Name):
            return self._name(scope, node)
        if not isinstance(node, ast.Attribute):
            return _unknown("dynamic_callable")
        receiver = self.expression(scope, node.value)
        name = scope.runtime_name(node.attr)
        if receiver.kind == "module" or receiver.loaded_modules:
            return self._module_member(
                receiver.value, name, loaded=receiver.loaded_modules
            )
        if (
            receiver.kind in {"symbol", "instance"} or receiver.classmethod_receiver
        ) and receiver.value in self.classes:
            cls = self.classes[receiver.value]
            binding = _local_binding(cls, name)
            if binding is not None and binding.kind == "symbol":
                if receiver.classmethod_receiver:
                    return _Resolution(
                        "inferred", binding.value, "classmethod_dispatch"
                    )
                if receiver.kind == "instance":
                    return _Resolution("inferred", binding.value, "instance_dispatch")
                return self._declaration(binding, "class_attribute")
            return _unknown("class_member_not_resolved")
        if receiver.method == _UNPARSED_IMPORT:
            return receiver
        return _unknown("dynamic_receiver")

    def block_attribute_writes(self, modules: list[_Module]):
        blocked = []
        blocked_namespaces = set()
        for module in modules:
            for scope, attribute in module.attribute_writes:
                receiver = self.expression(scope, attribute.value)
                name = scope.runtime_name(attribute.attr)
                if (
                    receiver.kind == "symbol" or receiver.classmethod_receiver
                ) and receiver.value in self.classes:
                    blocked.append((self.classes[receiver.value], name))
                elif receiver.kind == "module":
                    target = self._import_target(receiver.value)
                    if target.file is not None:
                        blocked.append((self.modules[target.file].scope, name))
                    else:
                        blocked_namespaces.add((target, name))
        for scope, name in blocked:
            scope.blocked.add(name)
        self.blocked_namespace_members.update(blocked_namespaces)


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
            self._unsupported_type_parameters(node)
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

    def _unsupported_type_parameters(self, node):
        self._site(node, "reference", "unresolved", "unsupported_type_parameter_scope")

    def visit_TypeAlias(self, node):
        if node.type_params:
            self._unsupported_type_parameters(node)
        else:
            self.generic_visit(node)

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


def _package_name(file: str, src_layout: bool) -> str:
    path = PurePosixPath(file)
    init = path.name == "__init__.py"
    parts = path.parts[:-1] if init else path.with_suffix("").parts
    if not all(part.isidentifier() for part in parts):
        return ""
    if src_layout and len(parts) > 1 and parts[0] == "src":
        parts = parts[1:]
    return ".".join(parts if init else parts[:-1])


def analyze_python_symbols(snapshot: Snapshot) -> SymbolGraph:
    """Build a symbol graph from only the bytes supplied by this snapshot."""
    digest = hashlib.sha256(b"blastradius-python-symbols-v1\0")
    files: dict[str, str] = {}
    modules = []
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
            module = _Module(file, _package_name(file, src_layout), tree)
            collect = _Collect(module)
            collect.visit(tree)
            collect.block_outer_mutations()
        except (SyntaxError, ValueError, UnicodeError, RecursionError):
            files[file] = "parse_error"
            continue
        files[file] = "parsed"
        modules.append(module)

    resolver = _Resolve(files, modules, src_layout)
    resolver.block_attribute_writes(modules)
    sites = []
    for module in modules:
        evidence = _Evidence(module, resolver)
        evidence.visit(module.tree)
        sites.extend(evidence.sites)
    return SymbolGraph(
        "python",
        digest.hexdigest(),
        files,
        tuple(decl for module in modules for decl in module.declarations),
        tuple(sites),
    )
