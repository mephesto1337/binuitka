"""Ground truth for call recovery, read out of Nuitka's generated C.

The ``.build`` directory beside every fixture holds the C Nuitka compiled, and
that C says exactly which helper is called, at which Python line, in which
function::

    frame_frame_hello$$$function__1_say_hello->m_frame.f_lineno = 2;
    tmp_call_result_1 = CALL_FUNCTION_WITH_SINGLE_ARG(tstate, tmp_called_value_1, tmp_args_element_value_1);

That is the same idea as the pickle oracle in :mod:`oracle`: check the plugin
against what the compiler actually emitted rather than against a recording of
what the plugin did last time, so a systematic misreading fails instead of being
re-recorded as correct.

The Python *line number* is the join key.  The addresses in the binary cannot be
mapped back to lines of C, but two calls in one module cannot share a source
line, so the line identifies the call site on both sides.
"""

from __future__ import annotations

import dataclasses
import os
import re
from typing import Final

#: ``tmp = CALL_METHOD_WITH_ARGS2(`` -- the name and its opening parenthesis are
#: always together, even when the arguments are broken over several lines.
_CALL_RE: Final = re.compile(r'\b(CALL_[A-Z0-9_]+)\s*\(')

#: ``frame_frame_hello$$$function__1_say_hello->m_frame.f_lineno = 2;``
_LINE_RE: Final = re.compile(r'\bframe_([A-Za-z0-9_$]+)->m_frame\.f_lineno\s*=\s*(\d+)\s*;')

#: A constant argument, e.g. ``mod_consts.const_str_plain__get_args``.
_PLAIN_RE: Final = re.compile(r'const_str_plain_([A-Za-z0-9_]+)')

#: Helpers whose positional count is not fixed by their name.
_VARIADIC: Final = frozenset({'CALL_FUNCTION', 'CALL_FUNCTION_WITH_POS_ARGS', 'CALL_METHOD_WITH_POS_ARGS'})


@dataclasses.dataclass(frozen=True)
class CallRecord:
    """One Python-level call, as the generated C describes it."""

    scope: str
    line: int
    helper: str
    method: str | None = None

    @property
    def is_method(self) -> bool:
        """Whether Nuitka fused the attribute lookup into the call."""

        return self.helper.startswith('CALL_METHOD')

    @property
    def positional(self) -> int | None:
        """How many positional arguments the helper's name says it passes."""

        return positional_count(self.helper)

    @property
    def keywords(self) -> bool:
        """Whether the call passes keyword arguments."""

        return self.helper.endswith(('_KW_SPLIT', '_VECTORCALL')) or 'KW_ARGS' in self.helper


def positional_count(helper: str) -> int | None:
    """Read the positional argument count out of a helper's name."""

    if helper in _VARIADIC:
        return None

    if 'SINGLE_ARG' in helper:
        return 1

    matched = re.search(r'_WITH_(?:POS_)?ARGS(\d+)', helper)
    if matched is not None:
        return int(matched.group(1))

    return 0 if 'NO_ARGS' in helper else None


def _arguments(text: str, start: int) -> list[str]:
    """Split the argument list that opens at *start*, which is the ``(``."""

    depth = 0
    arguments: list[str] = []
    current: list[str] = []

    for index in range(start, len(text)):
        character = text[index]

        if character in '([':
            depth += 1
            if depth == 1:
                continue
        elif character in ')]':
            depth -= 1
            if depth == 0:
                arguments.append(''.join(current))
                return [argument.strip() for argument in arguments]
        elif character == ',' and depth == 1:
            arguments.append(''.join(current))
            current = []
            continue

        current.append(character)

    return []


def parse_module(path: str) -> list[CallRecord]:
    """Read every Python-level call out of one generated ``module.*.c``."""

    with open(path, encoding='utf-8', errors='replace') as handle:
        text = handle.read()

    records: list[CallRecord] = []
    scope: str | None = None
    line: int | None = None
    position = 0

    for match in re.finditer(r'^\}|' + _LINE_RE.pattern + r'|' + _CALL_RE.pattern, text, re.MULTILINE):
        token = match.group(0)

        # A closing brace in column zero ends a function: the module loader's
        # own calls have no line number in front of them and must not inherit
        # the previous function's.
        if token == '}':
            scope, line = None, None
            continue

        found = _LINE_RE.match(token)
        if found is not None:
            scope, line = found.group(1), int(found.group(2))
            continue

        if scope is None or line is None:
            continue

        helper = _CALL_RE.match(token).group(1)  # type: ignore[union-attr]
        arguments = _arguments(text, match.end() - 1)
        method = None

        if helper.startswith('CALL_METHOD') and len(arguments) > 2:
            named = _PLAIN_RE.search(arguments[2])
            method = named.group(1) if named is not None else None

        records.append(CallRecord(scope=scope, line=line, helper=helper, method=method))
        position = match.end()

    assert position >= 0
    return records


def module_sources(build_dir: str) -> list[str]:
    """The generated ``module.*.c`` files of one build directory."""

    if not os.path.isdir(build_dir):
        return []

    return [
        os.path.join(build_dir, entry)
        for entry in sorted(os.listdir(build_dir))
        if entry.startswith('module.') and entry.endswith('.c')
    ]


def records(build_dir: str) -> list[CallRecord]:
    """Every Python-level call the fixture's generated C makes."""

    found: list[CallRecord] = []
    for path in module_sources(build_dir):
        found.extend(parse_module(path))

    return found


def by_line(found: list[CallRecord]) -> dict[int, list[CallRecord]]:
    """Index the ground truth by Python source line."""

    index: dict[int, list[CallRecord]] = {}
    for record in found:
        index.setdefault(record.line, []).append(record)

    return index
