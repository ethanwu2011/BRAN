"""Static analysis of the BRAN code closure. No data rows are read.

Reads Python source only and imports nothing from the project. Every module in
the closure is parsed with ``ast`` and scanned for references that would allow
the AI-READI official test split. Files that macOS marks as dataless (evicted
by iCloud) are never opened, because opening them triggers a download. They
are recorded as unverifiable and make the verdict fail.
"""
from __future__ import annotations

import ast
import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import otv_registry as R


@dataclass
class ModuleScan:
    label: str
    path: Path
    status: str = "parsed"  # parsed, dataless, unreadable, syntax_error
    sha256: str | None = None
    unit_test: bool = False
    predecessor: bool = False
    imports: list = field(default_factory=list)          # (module, names tuple, lineno)
    string_refs: list = field(default_factory=list)      # module stems named in strings
    test_symbol_refs: list = field(default_factory=list)  # (symbol, lineno, kind)
    test_module_imports: list = field(default_factory=list)  # (module, lineno)
    split_parameter_hits: list = field(default_factory=list)  # (function, lineno)
    defines_test_capable: list = field(default_factory=list)  # (symbol, lineno)
    split_reader: bool = False
    participants_path_reference: bool = False
    tabular_read_call: bool = False
    guard_evidence: list = field(default_factory=list)
    unguarded_split_literals: list = field(default_factory=list)  # linenos
    confirmatory_preflight_refs: list = field(default_factory=list)
    reads_official_test_result_json: bool = False
    aliases: dict = field(default_factory=dict)          # maps local alias to imported module
    alias_attributes: dict = field(default_factory=dict)  # maps local alias to the attributes read through it
    alias_bare_use: set = field(default_factory=set)      # aliases used other than as attribute bases
    split_touching: list = field(default_factory=list)   # module-level names that reach split logic
    edges: list = field(default_factory=list)            # (target label, imported names or None, alias)

    @property
    def split_reader_class(self) -> str | None:
        if not self.split_reader:
            return None
        if self.unguarded_split_literals:
            return "test_capable"
        if self.guard_evidence:
            return "guarded_train_val"
        return "unguarded"


def is_dataless(path: Path) -> bool:
    try:
        return bool(getattr(os.stat(path), "st_flags", 0) & R.SF_DATALESS)
    except OSError:
        return False


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_source(path: Path) -> tuple[str, bytes | None]:
    """Return (status, bytes). Never opens a dataless file."""
    if not path.is_file():
        return "unreadable", None
    if is_dataless(path):
        return "dataless", None
    try:
        return "parsed", path.read_bytes()
    except OSError:
        return "unreadable", None


def _parents(tree: ast.AST) -> dict:
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    return parents


def _strings_in(node: ast.AST) -> set:
    return {n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)}


def _names_in(node: ast.AST) -> set:
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.Attribute):
            out.add(n.attr)
    return out


def _contains_raise(statements) -> bool:
    for statement in statements:
        for n in ast.walk(statement):
            if isinstance(n, ast.Raise):
                return True
    return False


def _call_name(call: ast.Call) -> str | None:
    f = call.func
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        return f.attr
    return None


def _in_guard_context(node: ast.AST, parents: dict) -> bool:
    """True when an official split literal sits inside a refusal.

    A literal counts as a guard when it is inside a raise statement, inside
    the test of an if statement whose body raises, inside a require or assert
    style check, or inside a constant collection bound to a name that says
    OFFICIAL or that is used only in a refusal.
    """
    current = node
    while current in parents:
        parent = parents[current]
        if isinstance(parent, ast.Raise):
            return True
        if isinstance(parent, ast.Assert):
            return True
        if isinstance(parent, ast.If) and current is parent.test and _contains_raise(parent.body):
            return True
        if isinstance(parent, ast.Call) and _call_name(parent) in ("require", "_require", "fail_closed"):
            return True
        if isinstance(parent, (ast.Assign, ast.AnnAssign)):
            targets = parent.targets if isinstance(parent, ast.Assign) else [parent.target]
            names = set()
            for target in targets:
                names |= _names_in(target)
            if any("OFFICIAL" in name.upper() for name in names):
                return True
            return False
        if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
            return False
        current = parent
    return False


def _is_docstring(node: ast.AST, parents: dict) -> bool:
    parent = parents.get(node)
    return isinstance(parent, ast.Expr)


def scan_source(label: str, path: Path, data: bytes, *, unit_test: bool, predecessor: bool) -> ModuleScan:
    scan = ModuleScan(label=label, path=path, sha256=sha256_bytes(data), unit_test=unit_test,
                      predecessor=predecessor)
    try:
        tree = ast.parse(data.decode("utf-8"), filename=label)
    except (SyntaxError, UnicodeDecodeError, ValueError):
        scan.status = "syntax_error"
        return scan
    parents = _parents(tree)
    strings = _strings_in(tree)
    scan.split_reader = "recommended_split" in strings
    scan.participants_path_reference = any("participants.tsv" in s for s in strings)
    scan.reads_official_test_result_json = any(R.OT_JSON_TOKEN in s for s in strings)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                local = alias.asname or alias.name.split(".")[0]
                scan.imports.append((alias.name, (), node.lineno, local))
                scan.aliases[local] = alias.name
                if alias.name.split(".")[0] in R.TEST_CAPABLE_MODULES:
                    scan.test_module_imports.append((alias.name, node.lineno))
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.level == 0:
                names = tuple(alias.name for alias in node.names)
                scan.imports.append((node.module, names, node.lineno, None))
                if node.module.split(".")[0] in R.TEST_CAPABLE_MODULES:
                    scan.test_module_imports.append((node.module, node.lineno))
                for name in names:
                    if name in R.TEST_CAPABLE_SYMBOLS:
                        scan.test_symbol_refs.append((name, node.lineno, "import"))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name in R.TEST_CAPABLE_SYMBOLS:
                scan.defines_test_capable.append((node.name, node.lineno))
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in R.TEST_CAPABLE_SYMBOLS:
                    scan.defines_test_capable.append((target.id, node.lineno))
            target_names = set()
            for target in node.targets:
                target_names |= _names_in(target)
            if any("MODULE" in name.upper() for name in target_names):
                for s in _strings_in(node.value):
                    scan.string_refs.append(s[:-3] if s.endswith(".py") else s)
        elif isinstance(node, ast.Name):
            if node.id in R.TEST_CAPABLE_SYMBOLS and isinstance(node.ctx, ast.Load):
                scan.test_symbol_refs.append((node.id, node.lineno, "name"))
            if node.id in R.GUARD_NAMES:
                scan.guard_evidence.append(f"name:{node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr in R.TEST_CAPABLE_SYMBOLS:
                scan.test_symbol_refs.append((node.attr, node.lineno, "attribute"))
            if node.attr in R.GUARD_NAMES:
                scan.guard_evidence.append(f"attribute:{node.attr}")
            if (node.attr == R.CONFIRMATORY_PREFLIGHT[1] and isinstance(node.value, ast.Name)
                    and node.value.id == R.CONFIRMATORY_PREFLIGHT[0]):
                scan.confirmatory_preflight_refs.append(node.lineno)
        elif isinstance(node, ast.Call):
            name = _call_name(node)
            if name in ("read_csv", "DictReader", "reader", "read_table"):
                scan.tabular_read_call = True
            if name in ("import_module", "__import__") and node.args:
                first = node.args[0]
                if isinstance(first, ast.Constant) and isinstance(first.value, str):
                    scan.string_refs.append(first.value)
            if name in R.SPLIT_PARAMETER_FUNCTIONS:
                values = set()
                for arg in list(node.args) + [kw.value for kw in node.keywords]:
                    values |= _strings_in(arg)
                if values & R.OFFICIAL_SPLIT_TOKENS:
                    scan.split_parameter_hits.append((name, node.lineno))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            value = node.value
            if value.endswith(".py") and "/" not in value and not value.startswith("test_"):
                scan.string_refs.append(value[:-3])
            if any(fragment in value.lower() for fragment in R.GUARD_TEXT_FRAGMENTS):
                if not _is_docstring(node, parents):
                    scan.guard_evidence.append("text")
        elif isinstance(node, (ast.Set, ast.Tuple, ast.List)):
            values = [e.value for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
            if values and len(values) == len(node.elts) and frozenset(values) in R.TRAIN_VAL_SETS:
                scan.guard_evidence.append("train_val_literal")
    if scan.split_reader:
        for node in ast.walk(tree):
            if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                    and node.value.lower() in R.OFFICIAL_SPLIT_TOKENS
                    and not _in_guard_context(node, parents)):
                scan.unguarded_split_literals.append(node.lineno)
    # How this module uses each imported module alias.
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in scan.aliases and isinstance(node.ctx, ast.Load):
            parent = parents.get(node)
            if isinstance(parent, ast.Attribute) and parent.value is node:
                scan.alias_attributes.setdefault(node.id, set()).add(parent.attr)
            else:
                scan.alias_bare_use.add(node.id)
    if scan.split_reader or scan.defines_test_capable:
        scan.split_touching = sorted(split_touching_names(tree))
    scan.guard_evidence = sorted(set(scan.guard_evidence))
    return scan


def _pins_train_val(call: ast.Call) -> bool:
    """True when an argument of the call is a literal train and validation split set."""
    for value in list(call.args) + [keyword.value for keyword in call.keywords]:
        node = value
        if isinstance(node, ast.Call) and _call_name(node) in ("frozenset", "set", "tuple") and node.args:
            node = node.args[0]
        if isinstance(node, (ast.Set, ast.Tuple, ast.List)):
            values = [e.value for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
            if values and len(values) == len(node.elts) and frozenset(values) in R.TRAIN_VAL_SETS:
                return True
    return False


def _unpinned_references(function: ast.AST, local_names: set) -> set:
    """Module functions this function reaches, except calls that pin the split set to train and validation."""
    parents = _parents(function)
    unpinned = set()
    for node in ast.walk(function):
        if isinstance(node, ast.Name) and node.id in local_names and isinstance(node.ctx, ast.Load):
            parent = parents.get(node)
            if isinstance(parent, ast.Call) and parent.func is node and _pins_train_val(parent):
                continue
            unpinned.add(node.id)
    return unpinned


def _unpinned_split_parameter_use(function: ast.AST) -> bool:
    """A split-parameter function referenced other than by a call pinned to train and validation."""
    parents = _parents(function)
    for node in ast.walk(function):
        name = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else None
        if name not in R.SPLIT_PARAMETER_FUNCTIONS:
            continue
        parent = parents.get(node)
        if isinstance(parent, ast.Call) and parent.func is node and _pins_train_val(parent):
            continue
        return True
    return False


def split_touching_names(tree: ast.Module) -> set:
    """Module-level names whose code reaches split selection, followed through local calls.

    A function or class touches the split when its body names the
    recommended_split column, holds an official split token, or reads a
    module constant that holds one. Callers of such functions inside the same
    module touch it too. Constants holding an official split token are included.
    """
    top = {}
    constants = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            top[node.name] = node
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            value = node.value
            if value is not None and {s.lower() for s in _strings_in(value)} & R.OFFICIAL_SPLIT_TOKENS:
                for target in targets:
                    if isinstance(target, ast.Name):
                        constants.add(target.id)
    direct = set()
    calls = {}
    for name, node in top.items():
        strings = {s.lower() for s in _strings_in(node)}
        used = _names_in(node)
        calls[name] = _unpinned_references(node, set(top))
        if ("recommended_split" in strings or strings & R.OFFICIAL_SPLIT_TOKENS or used & constants
                or used & R.TEST_CAPABLE_SYMBOLS or _unpinned_split_parameter_use(node)):
            direct.add(name)
    touching = set(direct)
    changed = True
    while changed:
        changed = False
        for name in top:
            if name not in touching and calls[name] & touching:
                touching.add(name)
                changed = True
    return touching | constants


@dataclass
class Closure:
    scans: dict  # maps label to ModuleScan
    roots: tuple
    unresolved_imports: int

    def by_status(self, status: str) -> list:
        return sorted(label for label, scan in self.scans.items() if scan.status == status)


def _label(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def entry_files(config: R.Config) -> list:
    roots = []
    with os.scandir(config.root) as entries:
        for entry in entries:
            name = entry.name
            if (entry.is_file() and name.endswith(".py") and not name.startswith("test_")
                    and name.startswith(R.ENTRY_PREFIXES)):
                roots.append(Path(entry.path))
    for lane in config.lane_dirs:
        if not lane.is_dir():
            continue
        for folder in (lane,) + tuple(lane / sub for sub in R.LANE_SUBFOLDERS if sub != "tests"):
            if not folder.is_dir():
                continue
            with os.scandir(folder) as entries:
                for entry in entries:
                    if entry.is_file() and entry.name.endswith(".py"):
                        roots.append(Path(entry.path))
    return sorted(set(roots))


def _resolver(config: R.Config):
    lane_dirs = [d for d in config.lane_dirs if d.is_dir()]

    def resolve(module: str, origin: Path) -> Path | None:
        parts = module.split(".")
        first = parts[0]
        if not first or not first.replace("_", "a").isalnum():
            return None
        candidates = []
        for base in [origin.parent, config.root] + lane_dirs:
            if len(parts) > 1:
                candidates.append(base / first / (parts[1] + ".py"))
            candidates.append(base / first / "__init__.py")
            candidates.append(base / (first + ".py"))
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return None

    return resolve


def build_closure(config: R.Config, roots: Iterable[Path] | None = None) -> Closure:
    roots = tuple(sorted(set(roots if roots is not None else entry_files(config))))
    resolve = _resolver(config)
    predecessor_labels = set(R.PREDECESSOR_CODE)
    scans: dict = {}
    pending = list(roots)
    unresolved = 0
    seen_paths: set = set()
    while pending:
        path = pending.pop()
        key = path.resolve()
        if key in seen_paths:
            continue
        seen_paths.add(key)
        label = _label(path, config.root)
        unit_test = path.name.startswith("test_") or "tests" in path.parts[-2:-1]
        status, data = read_source(path)
        if status != "parsed":
            scans[label] = ModuleScan(label=label, path=path, status=status, unit_test=unit_test,
                                      predecessor=label in predecessor_labels)
            continue
        scan = scan_source(label, path, data, unit_test=unit_test, predecessor=label in predecessor_labels)
        scans[label] = scan
        if scan.status != "parsed" or unit_test:
            continue
        references = [(module, names, alias) for module, names, _, alias in scan.imports]
        references += [(module, None, "__string__") for module in scan.string_refs]
        for module, names, alias in references:
            target = resolve(module, path)
            if target is None:
                unresolved += 1
                continue
            if target.name.startswith("test_"):
                continue
            if alias != "__string__":
                scan.edges.append((_label(target, config.root), tuple(names) if names else None, alias))
            if target.resolve() not in seen_paths:
                pending.append(target)
    return Closure(scans=scans, roots=tuple(_label(p, config.root) for p in roots), unresolved_imports=unresolved)


def usage(closure: Closure) -> tuple[dict, set]:
    """Names each closure module reads from every other closure module.

    A module imported whole and used other than through attribute access is
    marked as fully used, which the hit rule treats conservatively.
    """
    used: dict = {}
    fully_used: set = set()
    for scan in closure.scans.values():
        if scan.status != "parsed" or scan.unit_test:
            continue
        for target, names, alias in scan.edges:
            if names:
                used.setdefault(target, set()).update(names)
            elif alias in scan.alias_bare_use:
                fully_used.add(target)
            else:
                used.setdefault(target, set()).update(scan.alias_attributes.get(alias, set()))
    return used, fully_used


def _is_test_capable_module(scan: ModuleScan) -> bool:
    return (scan.split_reader_class == "test_capable" or scan.predecessor
            or scan.label.split("/")[-1][:-3] in R.TEST_CAPABLE_MODULES)


def no_split_participant_reader(scan: ModuleScan) -> bool:
    """Names participants.tsv and calls a tabular reader without ever naming recommended_split."""
    return (scan.status == "parsed" and not scan.unit_test and scan.participants_path_reference
            and not scan.split_reader and scan.tabular_read_call)


def hits(closure: Closure, adjudicated: dict | None = None) -> dict:
    """Concrete reasons for a failed verdict, each with code locations only.

    Test-capable modules that BRAN code imports only for names that never reach
    split selection are recorded under informational(). They count as hits when
    a BRAN entry file is itself test capable, when they are imported whole and
    used as an object, or when an imported name reaches split selection.

    A module that reads participants.tsv without naming recommended_split cannot
    be classified by the split rules. It counts as a hit unless it is in the
    adjudicated registry with the same SHA-256 that was adjudicated.
    """
    adjudicated = dict(adjudicated or {})
    out = {"test_capable_symbol_use": [], "split_parameter_test_call": [], "test_capable_split_reader": [],
           "unguarded_split_reader": [], "unverifiable_module": [], "unadjudicated_participants_reader": []}
    used, fully_used = usage(closure)
    roots = set(closure.roots)
    for label, scan in sorted(closure.scans.items()):
        if scan.status != "parsed":
            out["unverifiable_module"].append({"module": label, "status": scan.status})
            continue
        if scan.unit_test:
            continue
        if no_split_participant_reader(scan):
            entry = adjudicated.get(label)
            if entry is None:
                out["unadjudicated_participants_reader"].append({"module": label, "reason": "not_adjudicated"})
            elif entry.get("sha256") != scan.sha256:
                out["unadjudicated_participants_reader"].append({"module": label,
                                                                 "reason": "changed_since_adjudication"})
        if _is_test_capable_module(scan):
            touching = set(scan.split_touching) | set(R.TEST_CAPABLE_SYMBOLS)
            reached = sorted(used.get(label, set()) & touching)
            if label in fully_used or reached or (label in roots and not scan.predecessor):
                out["test_capable_split_reader"].append({
                    "module": label, "lines": sorted(set(scan.unguarded_split_literals))[:12],
                    "imported_names_reaching_split": reached, "imported_whole": label in fully_used,
                    "entry_file": label in roots})
            continue
        own_definitions = {name for name, _ in scan.defines_test_capable}
        for symbol, lineno, kind in scan.test_symbol_refs:
            if symbol in own_definitions and kind != "import":
                continue
            out["test_capable_symbol_use"].append({"module": label, "symbol": symbol, "line": lineno, "kind": kind})
        for module, lineno in scan.test_module_imports:
            out["test_capable_symbol_use"].append({"module": label, "symbol": module, "line": lineno,
                                                   "kind": "module_import"})
        for function, lineno in scan.split_parameter_hits:
            out["split_parameter_test_call"].append({"module": label, "function": function, "line": lineno})
        if scan.split_reader_class == "unguarded":
            out["unguarded_split_reader"].append({"module": label})
    return out


def informational(closure: Closure, adjudicated: dict | None = None) -> dict:
    adjudicated = dict(adjudicated or {})
    parsed = [s for s in closure.scans.values() if s.status == "parsed"]
    readers = {}
    for scan in parsed:
        klass = scan.split_reader_class
        if klass:
            readers.setdefault(klass, []).append(scan.label)
    digest = hashlib.sha256()
    for label in sorted(closure.scans):
        digest.update(label.encode())
        digest.update(b"\0")
        digest.update((closure.scans[label].sha256 or closure.scans[label].status).encode())
        digest.update(b"\n")
    return {
        "modules_in_closure": len(closure.scans),
        "entry_files": len(closure.roots),
        "parsed_modules": len(parsed),
        "unit_test_modules_not_followed": sum(1 for s in parsed if s.unit_test),
        "unresolved_import_references_external_or_stdlib": closure.unresolved_imports,
        "closure_digest_sha256": digest.hexdigest(),
        "split_aware_participant_readers": {k: sorted(v) for k, v in sorted(readers.items())},
        "participants_path_without_split_column_and_tabular_read": sorted(
            s.label for s in parsed if no_split_participant_reader(s)),
        "adjudicated_no_split_readers_in_closure": [
            {"module": s.label, "reason": adjudicated[s.label]["reason"]}
            for s in sorted(parsed, key=lambda s: s.label)
            if no_split_participant_reader(s) and s.label in adjudicated
            and adjudicated[s.label].get("sha256") == s.sha256],
        "modules_defining_test_capable_symbols": sorted(
            {s.label for s in parsed if s.defines_test_capable}),
        "confirmatory_preflight_references": sorted(
            {s.label for s in parsed if s.confirmatory_preflight_refs and not s.predecessor}),
        "modules_reading_official_test_result_json": sorted(
            s.label for s in parsed if s.reads_official_test_result_json),
        "predecessor_modules_in_closure": sorted(s.label for s in parsed if s.predecessor),
        "test_capable_modules_imported_only_for_split_free_names": _split_free_imports(closure),
    }


def _split_free_imports(closure: Closure) -> list:
    used, fully_used = usage(closure)
    roots = set(closure.roots)
    out = []
    for label, scan in sorted(closure.scans.items()):
        if scan.status != "parsed" or scan.unit_test or not _is_test_capable_module(scan):
            continue
        touching = set(scan.split_touching) | set(R.TEST_CAPABLE_SYMBOLS)
        names = used.get(label, set())
        if label not in fully_used and not (names & touching) and not (label in roots and not scan.predecessor):
            out.append({"module": label, "names_imported_by_bran_code": sorted(names),
                        "names_reaching_split_selection": sorted(set(scan.split_touching))[:20]})
    return out


def literal_assignment(path: Path, symbol: str):
    """Literal value bound to a module-level name, read with ast only."""
    status, data = read_source(path)
    if status != "parsed":
        raise ValueError(f"source_{status}")
    tree = ast.parse(data.decode("utf-8"))
    for node in tree.body:
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
            value = node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [node.target]
            value = node.value
        else:
            continue
        for target in targets:
            if isinstance(target, ast.Name) and target.id == symbol:
                if isinstance(value, ast.Call) and value.args:
                    # MappingProxyType({...}), Path("..."), frozenset({...}) and similar wrappers.
                    inner = value.args[0]
                    try:
                        return ast.literal_eval(inner)
                    except ValueError:
                        pass
                return ast.literal_eval(value)
    raise KeyError(symbol)


def function_source_facts(path: Path, function: str) -> dict:
    """Calls, read_csv usecols and string constants inside one function."""
    status, data = read_source(path)
    if status != "parsed":
        raise ValueError(f"source_{status}")
    tree = ast.parse(data.decode("utf-8"))
    target = None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == function:
            target = node
            break
    if target is None:
        raise KeyError(function)
    calls = set()
    read_csv = []
    split_calls = []
    for node in ast.walk(target):
        if isinstance(node, ast.Call):
            name = _call_name(node)
            if name:
                calls.add(name)
            if name == "read_csv":
                usecols = None
                for keyword in node.keywords:
                    if keyword.arg == "usecols":
                        try:
                            usecols = list(ast.literal_eval(keyword.value))
                        except ValueError:
                            usecols = None
                path_strings = sorted(s for s in _strings_in(node.args[0]) if s) if node.args else []
                read_csv.append({"path_parts": path_strings, "usecols": usecols})
            if name == "indices_for_split":
                split_calls.append(sorted(_strings_in(node)))
    return {"calls": sorted(calls), "read_csv": read_csv, "indices_for_split": split_calls,
            "strings": sorted(_strings_in(target))}
