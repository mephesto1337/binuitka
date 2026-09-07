"""Rebuild a ``.pyi``-style stub of a module from its constants blob.

Nuitka compiles function *bodies* to machine code, so they cannot be brought
back.  Everything around them can: the blob still holds each code object's
name, parameters, flags and line number, and -- because Nuitka passes the
qualified name to ``Nuitka_Function_New`` as an ordinary string constant -- the
full dotted qualname of nearly every function too.  Together that is enough to
reconstruct the module's surface.

Two things make the qualnames worth chasing rather than using the one stored on
the code object.  That stored value is only the first component (see
:meth:`blob.CodeObject.signature`), and a full qualname marks function-nested
scopes with ``<locals>``, which is what distinguishes a class from a closure.

This module has no Binary Ninja dependency, so a stub can be produced from a
``blobs/__constant.bin`` alone, and the whole thing is exercised by the fast
test layer.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable
from typing import Any

from .blob import BlobSection, CodeObject, Constant
from .spec import CodeFlag

#: Scope marker Python puts in a qualname for anything defined inside a
#: function.  Such objects are unreachable from outside, so a stub omits them.
LOCALS_MARKER = '<locals>'

#: Comprehensions, generator expressions, lambdas and module bodies all get
#: angle-bracketed names and have no place in a stub.
_SYNTHETIC = '<'


@dataclasses.dataclass
class StubEntry:
    """One function to emit, with whatever else was recovered about it."""

    qualname: str
    code: CodeObject
    doc: str | None = None
    annotations: dict[str, str] | None = None

    @property
    def scope(self) -> tuple[str, ...]:
        """The enclosing class path, empty for a module-level function."""

        return tuple(self.qualname.split('.')[:-1])

    @property
    def name(self) -> str:
        """The bare name, without any enclosing scope."""

        return self.qualname.split('.')[-1]

    @property
    def is_class(self) -> bool:
        """Whether this code object is a class body rather than a function.

        CPython marks function scopes ``CO_OPTIMIZED``; a class body is not,
        which is what tells the two apart.  Module bodies are not optimized
        either, but they are filtered out by their angle-bracketed name.
        """

        return not self.code.flags & CodeFlag.OPTIMIZED

    @property
    def emittable(self) -> bool:
        """Whether this belongs in a stub at all."""

        if self.code.name.startswith(_SYNTHETIC):
            return False

        return LOCALS_MARKER not in self.qualname


def _walk(constants: list[Constant]):
    for constant in constants:
        yield constant
        yield from _walk(constant.children)


def _candidates(code: CodeObject, strings: set[str]) -> list[str]:
    """Qualname strings in the blob that could belong to *code*.

    ``Nuitka_Function_New`` is handed the qualified name as a plain constant, so
    the string is present even though the code object records only its first
    component.  That component plus the function name is not a unique key: a
    class and a class nested inside it can both have an ``__init__``.
    """

    if code.name.startswith(_SYNTHETIC):
        return [code.name]

    return sorted(
        value
        for value in strings
        if (value == code.name or value.endswith(f'.{code.name}')) and value.split('.')[0] == code.qualname
    )


def _stored_qualname(code: CodeObject) -> str:
    """What the code object alone can say, used when nothing else decides."""

    return code.name if code.qualname == code.name else f'{code.qualname}.{code.name}'


def _resolve_qualnames(codes: list[CodeObject], strings: set[str]) -> list[str]:
    """Give every code object its full qualname, resolving ties by assignment.

    Unambiguous matches are taken first; the class bodies among them then say
    where each class starts.  The rest are settled in source order under two
    constraints: a method is defined below its own class, so the nearest class
    body above it wins, and a qualname belongs to exactly one function, so a
    name once taken is out of the running.

    Both are needed.  ``HelpFormatter.__init__`` and the ``__init__`` of a class
    nested inside it are indistinguishable by name alone, and the nearest-class
    rule on its own would hand every later method to the nested class, since
    nothing here records where a class body *ends*.
    """

    candidates = [_candidates(code, strings) for code in codes]
    resolved: list[str | None] = [group[0] if len(group) == 1 else None for group in candidates]
    claimed = {qualname for qualname in resolved if qualname is not None}

    starts: dict[str, int] = {}
    for code, qualname in zip(codes, resolved):
        if qualname is not None and not code.flags & CodeFlag.OPTIMIZED:
            starts[qualname] = code.line_number

    pending = sorted(
        (index for index, qualname in enumerate(resolved) if qualname is None),
        key=lambda index: (codes[index].line_number, codes[index].name),
    )

    for index in pending:
        code = codes[index]
        options = [option for option in candidates[index] if option not in claimed]

        best, best_line = None, -1
        for option in options:
            start = starts.get(option.rpartition('.')[0])
            if start is not None and best_line < start <= code.line_number:
                best, best_line = option, start

        if best is None:
            best = options[0] if len(options) == 1 else _stored_qualname(code)

        resolved[index] = best
        claimed.add(best)

    return [qualname for qualname in resolved if qualname is not None]


def entries_from_section(section: BlobSection) -> list[StubEntry]:
    """Collect every code object in *section* as a stub entry."""

    strings = {constant.value for constant in _walk(section.constants) if isinstance(constant.value, str)}
    codes = [constant.value for constant in _walk(section.constants) if isinstance(constant.value, CodeObject)]

    return [
        StubEntry(qualname=qualname, code=code) for code, qualname in zip(codes, _resolve_qualnames(codes, strings))
    ]


def apply_recovered(entries: list[StubEntry], recovered: Iterable[Any]) -> int:
    """Overlay docstrings and annotations found by the behavioural pass.

    Takes anything with ``qualname``/``name``/``doc``/``annotations`` rather
    than importing :mod:`binuitka.hlil`, which would drag Binary Ninja into
    this module and out of the fast test layer.
    """

    extra = {(item.qualname or item.name): item for item in recovered}
    applied = 0

    for entry in entries:
        found = extra.get(entry.qualname)
        if found is None:
            continue

        entry.doc = found.doc
        entry.annotations = found.annotations
        applied += 1

    return applied


def _render_function(entry: StubEntry, indent: str) -> list[str]:
    lines = [f'{indent}{entry.code.signature(entry.name, entry.annotations)}:']
    lines.extend(_render_doc(entry, f'{indent}    '))
    lines.append(f'{indent}    ...')
    return lines


def _render_doc(entry: StubEntry, indent: str) -> list[str]:
    if not entry.doc:
        return []

    text = entry.doc.strip()
    quote = "'''" if '"""' in text else '"""'
    return [f'{indent}{quote}{text}{quote}']


@dataclasses.dataclass
class _Scope:
    """One class in the tree being rendered, or the module at the root."""

    entry: StubEntry | None = None
    functions: list[StubEntry] = dataclasses.field(default_factory=list)
    children: dict[str, _Scope] = dataclasses.field(default_factory=dict)

    def child(self, name: str) -> _Scope:
        """The nested scope called *name*, created if it is not there yet."""

        return self.children.setdefault(name, _Scope())

    def descend(self, path: tuple[str, ...]) -> _Scope:
        """Follow *path* down the tree, creating scopes as needed."""

        scope = self
        for part in path:
            scope = scope.child(part)
        return scope

    @property
    def line(self) -> int:
        """Where this scope starts, for emitting things in source order."""

        if self.entry is not None:
            return self.entry.code.line_number

        candidates = [item.code.line_number for item in self.functions]
        candidates += [child.line for child in self.children.values()]
        return min(candidates, default=0)


def _build_tree(entries: list[StubEntry]) -> _Scope:
    root = _Scope()

    for entry in entries:
        if entry.is_class:
            root.descend(tuple(entry.qualname.split('.'))).entry = entry
        else:
            root.descend(entry.scope).functions.append(entry)

    return root


def _render_scope(name: str, scope: _Scope, indent: str) -> list[str]:
    lines = [f'{indent}class {name}:']
    inner = f'{indent}    '
    body: list[str] = []

    if scope.entry is not None:
        body.extend(_render_doc(scope.entry, inner))

    for item in _ordered(scope):
        if isinstance(item, StubEntry):
            body.extend(_render_function(item, inner))
        else:
            body.extend(_render_scope(item[0], item[1], inner))

    # A class with nothing in it still needs a body.
    lines.extend(body or [f'{inner}...'])
    return lines


def _ordered(scope: _Scope) -> list[Any]:
    """Functions and nested classes interleaved in source order."""

    items: list[tuple[int, str, Any]] = [(entry.code.line_number, entry.name, entry) for entry in scope.functions]
    items += [(child.line, name, (name, child)) for name, child in scope.children.items()]
    items.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in items]


def render(module: str, entries: list[StubEntry]) -> str:
    """Render *entries* as a ``.pyi`` stub for *module*."""

    root = _build_tree([entry for entry in entries if entry.emittable])

    lines = [
        f'# Stub for {module}, reconstructed by Binuitka from its Nuitka constants blob.',
        '#',
        '# Parameter names, kinds and order are exact.  Default values are not stored in a',
        '# code object and cannot be recovered; bodies were compiled to machine code.',
        '',
    ]

    for item in _ordered(root):
        if isinstance(item, StubEntry):
            lines.extend(_render_function(item, ''))
        else:
            lines.extend(_render_scope(item[0], item[1], ''))
        lines.append('')

    return '\n'.join(lines).rstrip() + '\n'


def render_section(section: BlobSection) -> str:
    """Convenience wrapper: build and render a stub straight from a blob section."""

    return render(section.name, entries_from_section(section))
