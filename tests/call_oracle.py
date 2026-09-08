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
#:
#: A ``*args``/``**kwargs`` call does not reach a ``CALL_*`` helper at the call
#: site at all: it goes through a trampoline Nuitka generates per module, named
#: after the call's shape, which does the real call one frame deeper.
# No ``\b`` in front: the trampoline is reached as
#: ``impl_<module>$$$helper_function_complex_call_helper_star_list(``, so the
#: name it is matched by is preceded by a word character, not a boundary.
_CALL_RE: Final = re.compile(r'(CALL_[A-Z0-9_]+|complex_call_helper_[a-z_]+)\s*\(')

#: ``frame_frame_hello$$$function__1_say_hello->m_frame.f_lineno = 2;``
_LINE_RE: Final = re.compile(r'\bframe_([A-Za-z0-9_$]+)->m_frame\.f_lineno\s*=\s*(\d+)\s*;')

#: ``static PyObject *impl_argparse$$$function__11_format_help(``.  Tracked
#: separately from the line, because a star-args call has no line of its own.
#: Any top-level declaration or definition in the generated C.  The generated
#: code puts ordinary statements in column zero too, so these are recognised by
#: a return type followed directly by a name and its parameter list.  The
#: leading macro is not optional decoration: the star-args trampolines are
#: introduced by ``NUITKA_LOCAL_MODULE`` rather than ``static``, and without it
#: their own definitions get counted as calls the enclosing function makes.
_DEFINITION_RE: Final = re.compile(
    r'^(?:[A-Z][A-Z0-9_]*\s+)?(?:static\s+)?(?:PyObject|int|void|bool|struct\s+\w+)\s*\*?\s*(\w[\w$]*)\s*\(',
    re.MULTILINE,
)

#: ``impl_argparse$$$function__11_format_help`` -- greedy up to the *last*
#: ``$$$``, since a submodule mangles its dot to a ``$`` and arrives as
#: ``impl_json$decoder$$$function__1___init__``.
_IMPL_RE: Final = re.compile(r'^impl_.+\$\$\$(\w+)$')

#: ``module_code_hello`` -- the module body, where top-level code compiles to.
_MODULE_BODY_RE: Final = re.compile(r'^module_code_\S+$')

#: Scope reported for a call made by top-level module code.
MODULE_SCOPE: Final = '<module>'

#: A constant argument, e.g. ``mod_consts.const_str_plain__get_args``.
_PLAIN_RE: Final = re.compile(r'const_str_plain_([A-Za-z0-9_]+)')

#: Helpers whose positional count is not fixed by their name.  Every star-args
#: trampoline is variadic by definition -- the list expands at runtime.
_VARIADIC: Final = frozenset({'CALL_FUNCTION', 'CALL_FUNCTION_WITH_POS_ARGS', 'CALL_METHOD_WITH_POS_ARGS'})


@dataclasses.dataclass(frozen=True)
class CallRecord:
    """One Python-level call, as the generated C describes it."""

    scope: str
    line: int | None
    helper: str
    method: str | None = None

    @property
    def is_method(self) -> bool:
        """Whether Nuitka fused the attribute lookup into the call."""

        return self.helper.startswith('CALL_METHOD')

    @property
    def is_star(self) -> bool:
        """Whether this is a ``*args``/``**kwargs`` call via a trampoline."""

        return self.helper.startswith('complex_call_helper_')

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

    if helper in _VARIADIC or helper.startswith('complex_call_helper_'):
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


def _scope_of(name: str) -> str | None:
    """The Python scope a generated function belongs to, if any.

    Everything else Nuitka emits at the top level -- the ``MAKE_FUNCTION_*``
    makers, the loader, the star-args trampolines -- is not Python code, and
    calls inside those must not be counted as calls the module makes.
    """

    matched = _IMPL_RE.match(name)
    if matched is not None:
        return None if 'helper_function_' in name else matched.group(1)

    return MODULE_SCOPE if _MODULE_BODY_RE.match(name) else None


def parse_module(path: str) -> list[CallRecord]:
    """Read every Python-level call out of one generated ``module.*.c``.

    Two things are tracked, and they are not the same thing.  The *line* comes
    from the ``f_lineno`` store Nuitka puts in front of every ``CALL_*``, and is
    cleared at a closing brace so that a call cannot inherit the line of an
    unrelated block.  The *function* comes from the definition that opens it,
    because a ``*args``/``**kwargs`` call gets no ``f_lineno`` store at all --
    Nuitka calls a trampoline and lets it deal with the frame -- so the line
    rule alone would drop those entirely.

    A ``CALL_*`` is therefore recorded only once its line is known, which is
    what keeps the module loader's own calls out; a trampoline is recorded on
    the strength of its enclosing function, with no line.
    """

    with open(path, encoding='utf-8', errors='replace') as handle:
        text = handle.read()

    records: list[CallRecord] = []
    function: str | None = None
    line: int | None = None

    pattern = r'^\}|' + _DEFINITION_RE.pattern + r'|' + _LINE_RE.pattern + r'|' + _CALL_RE.pattern

    for match in re.finditer(pattern, text, re.MULTILINE):
        token = match.group(0)

        if token == '}':
            line = None
            continue

        opened = _DEFINITION_RE.match(token)
        if opened is not None:
            function, line = _scope_of(opened.group(1)), None
            continue

        found = _LINE_RE.match(token)
        if found is not None:
            line = int(found.group(2))
            continue

        helper = _CALL_RE.match(token).group(1)  # type: ignore[union-attr]
        star = helper.startswith('complex_call_helper_')

        if function is None or (line is None and not star):
            continue

        arguments = _arguments(text, match.end() - 1)
        method = None

        if helper.startswith('CALL_METHOD') and len(arguments) > 2:
            named = _PLAIN_RE.search(arguments[2])
            method = named.group(1) if named is not None else None

        records.append(CallRecord(scope=function, line=line, helper=helper, method=method))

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
