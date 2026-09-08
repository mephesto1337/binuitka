"""Detect the Nuitka version a module was compiled with.

Everything this plugin knows about Nuitka's formats was read off **Nuitka 4.2**
and checked against fixtures built with it: the blob tags, the
``Nuitka_Function_New`` argument order, the shapes the call helpers are
recognised by.  Nuitka renumbers and reshapes those between releases -- the tag
values alone moved from 128/256/512/1024 to 1/2/4/8 -- so a module built by
another version is liable to be parsed *subtly* wrong rather than obviously
wrong.  Saying so up front is worth more than a confidently mangled result.

The version is recoverable because Nuitka bakes it into every module's
``__compiled__`` attribute, which is built at load time from literals
(``__constants.c``, generated per build)::

    PyStructSequence_SET_ITEM(Nuitka_dunder_compiled_value, 0, Nuitka_PyInt_FromLong(4))
    PyStructSequence_SET_ITEM(Nuitka_dunder_compiled_value, 1, Nuitka_PyInt_FromLong(2))
    PyStructSequence_SET_ITEM(Nuitka_dunder_compiled_value, 2, Nuitka_PyInt_FromLong(0))
    PyStructSequence_SET_ITEM(Nuitka_dunder_compiled_value, 3, Nuitka_String_FromString('release'))

Unlike the call helpers, this is anchored on a name that survives: those
``SET_ITEM`` macros compile to calls to ``PyStructSequence_SetItem``, a CPython
import, so it is still there in a stripped binary.  The field index is a
constant argument, and each value leads back to a constant -- the integers
through whichever helper boxes them, the release level through
``PyUnicode_FromString``.
"""

from __future__ import annotations

import dataclasses
import os
import re
from typing import Any, Final

from binaryninja import BinaryView, HighLevelILCall

from .hlil import definition_source, extract_address_from_expr, iter_calls_in

#: ``PyStructSequence_SetItem(seq, index, value)`` -- a CPython import, so it
#: keeps its name even though everything around it is stripped.
SETITEM_SYMBOL: Final = 'PyStructSequence_SetItem'

#: Field order of ``__compiled__``, from ``CodeTemplatesConstants.py``.
FIELD_MAJOR: Final = 0
FIELD_MINOR: Final = 1
FIELD_MICRO: Final = 2
FIELD_LEVEL: Final = 3

#: The version this plugin's format knowledge was verified against, used when
#: no Nuitka checkout is available to read it from.
VALIDATED_VERSION: Final = (4, 2)

#: Longest release level string accepted ("candidate" is the longest real one).
MAX_LEVEL: Final = 16

#: ``version_string = """\\ Nuitka V4.2`` in ``nuitka/Version.py``.
_VERSION_RE: Final = re.compile(r'^Nuitka V(\d+)\.(\d+)(?:\.(\d+))?', re.MULTILINE)

_VERSION_SUFFIX: Final = os.path.join('nuitka', 'Version.py')


@dataclasses.dataclass(frozen=True)
class NuitkaVersion:
    """A Nuitka version, as recovered from a compiled module."""

    major: int
    minor: int
    micro: int = 0
    level: str | None = None

    def __str__(self) -> str:
        text = f'{self.major}.{self.minor}.{self.micro}'
        return text if self.level in (None, 'release') else f'{text}{self.level}'

    @property
    def release(self) -> tuple[int, int]:
        """Major and minor only, which is what the formats track."""

        return self.major, self.minor


def reference_version() -> tuple[int, int]:
    """The version this plugin is known to be correct for.

    Read from a Nuitka checkout when one is shipped beside the plugin, so that
    bumping the submodule moves the expectation with it, exactly as
    :func:`spec.check_spec_header` re-reads the blob tags rather than trusting
    the baked-in copy.
    """

    here = os.path.dirname(os.path.abspath(__file__))

    for relative in (os.path.join('..', 'resources', 'nuitka'), os.path.join('resources', 'nuitka')):
        path = os.path.normpath(os.path.join(here, relative, _VERSION_SUFFIX))
        if not os.path.isfile(path):
            continue

        try:
            with open(path, encoding='utf-8', errors='replace') as handle:
                matched = _VERSION_RE.search(handle.read())
        except OSError:
            continue

        if matched is not None:
            return int(matched.group(1)), int(matched.group(2))

    return VALIDATED_VERSION


def _setitem_addresses(bv: BinaryView) -> set[int]:
    """Every address a call to ``PyStructSequence_SetItem`` may resolve to."""

    return {symbol.address for symbol in bv.symbols.get(SETITEM_SYMBOL) or []}


def _boxed_constant(expression: Any) -> int | None:
    """Read the integer behind ``Nuitka_PyInt_FromLong(<n>)``.

    The value reaches the call already boxed, so the number is the argument of
    whatever boxed it rather than anything about the value itself.
    """

    source = definition_source(expression) if not isinstance(expression, HighLevelILCall) else expression
    if not isinstance(source, HighLevelILCall) or not source.params:
        return None

    return extract_address_from_expr(source.params[0])


def _level_string(bv: BinaryView, expression: Any) -> str | None:
    """Read the release level behind ``PyUnicode_FromString("release")``."""

    address = _boxed_constant(expression)
    if address is None:
        return None

    data = bv.read(address, MAX_LEVEL)
    if not data or b'\x00' not in data:
        return None

    try:
        text = data[: data.index(b'\x00')].decode('ascii')
    except UnicodeDecodeError:
        return None

    return text or None


def detect_version(bv: BinaryView) -> NuitkaVersion | None:
    """Recover the Nuitka version from the module's ``__compiled__`` fields.

    Returns ``None`` when the fields cannot be read -- an unusual build, or a
    binary that is not a Nuitka module at all.  A missing version is reported as
    unknown rather than assumed to be the validated one.
    """

    targets = _setitem_addresses(bv)
    if not targets:
        return None

    # Cross-references rather than a sweep of the binary: this runs before
    # anything else, a full HLIL walk of a real module costs minutes, and the
    # calls being looked for all sit in one constants-setup function.
    callers = {
        reference.function
        for address in targets
        for reference in bv.get_code_refs(address)
        if reference.function is not None
    }

    fields: dict[int, Any] = {}

    for call in (call for function in callers for call in iter_calls_in(function)):
        if len(call.params) != 3 or extract_address_from_expr(call.dest) not in targets:
            continue

        index = extract_address_from_expr(call.params[1])
        if index is None or index in fields or index > FIELD_LEVEL:
            continue

        if index == FIELD_LEVEL:
            fields[index] = _level_string(bv, call.params[2])
        else:
            fields[index] = _boxed_constant(call.params[2])

    major, minor = fields.get(FIELD_MAJOR), fields.get(FIELD_MINOR)
    if not isinstance(major, int) or not isinstance(minor, int):
        return None

    micro = fields.get(FIELD_MICRO)
    level = fields.get(FIELD_LEVEL)

    return NuitkaVersion(
        major=major,
        minor=minor,
        micro=micro if isinstance(micro, int) else 0,
        level=level if isinstance(level, str) else None,
    )


def check_version(version: NuitkaVersion | None) -> str | None:
    """Return a warning when *version* is not the one the plugin was built for.

    Only major and minor are compared: Nuitka's serialised formats track the
    release, and a micro bump has never moved them.  An unknown version draws no
    complaint from here -- the caller knows whether it is even looking at a
    Nuitka module, and saying so is its job.
    """

    if version is None:
        return None

    expected = reference_version()
    if version.release == expected:
        return None

    return (
        f'module was built with Nuitka {version}, but the formats used here were verified '
        f'against {expected[0]}.{expected[1]}. Blob tags and helper signatures are renumbered '
        'between releases, so constants and recovered names may be wrong rather than missing'
    )
