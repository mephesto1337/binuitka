"""Nuitka constants blob specification.

The values mirror ``nuitka/build/include/nuitka/constants_blob_spec.h``.  That
header deliberately keeps its defines in "simple numeric form, so Python code
can parse this file directly without a C preprocessor", so when a Nuitka source
tree is available the values are re-read from it and the baked-in defaults below
act as a fallback only.
"""

from __future__ import annotations

import enum
import os
import re
from typing import Final

_DEFINE_RE: Final = re.compile(
    r'^\s*#define\s+(NUITKA_CONSTANT_BLOB_\w+)\s+(0[xX][0-9a-fA-F]+|\d+)[uUlL]*\s*(?:/\*.*)?$'
)

#: Candidate locations of a Nuitka checkout, relative to this plugin.
_SPEC_RELATIVE_PATHS: Final = (
    os.path.join('..', 'resources', 'nuitka'),
    os.path.join('..', '..', 'resources', 'nuitka'),
    os.path.join('resources', 'nuitka'),
)

_SPEC_SUFFIX: Final = os.path.join('nuitka', 'build', 'include', 'nuitka', 'constants_blob_spec.h')


class BlobTag(enum.IntEnum):
    """Type tag introducing a single constant inside the blob."""

    PREVIOUS = 0x70
    NONE = 0x6E
    TRUE = 0x74
    FALSE = 0x46
    TUPLE = 0x54
    LIST = 0x4C
    DICT = 0x44
    SET = 0x53
    FROZENSET = 0x50
    LONG_POSITIVE_SMALL = 0x6C
    LONG_NEGATIVE_SMALL = 0x71
    LONG_POSITIVE_LARGE = 0x67
    LONG_NEGATIVE_LARGE = 0x47
    INT_POSITIVE = 0x69
    INT_NEGATIVE = 0x49
    FLOAT_SPECIAL = 0x5A
    FLOAT = 0x66
    TEXT_EMPTY = 0x73
    TEXT_SINGLE = 0x77
    TEXT_UTF8_LENGTH_PREFIXED = 0x76
    TEXT_UTF8_ZERO_TERMINATED = 0x75
    ATTRIBUTE_NAME = 0x61
    BYTES_LENGTH_PREFIXED = 0x62
    BYTES_ZERO_TERMINATED = 0x63
    BYTES_SINGLE = 0x64
    SLICE = 0x3A
    RANGE = 0x3B
    COMPLEX_SPECIAL = 0x4A
    COMPLEX = 0x6A
    BYTEARRAY = 0x42
    BUILTIN_ANON = 0x4D
    BUILTIN_SPECIAL = 0x51
    BLOB_DATA = 0x58
    GENERIC_ALIAS = 0x41
    UNION_TYPE = 0x48
    BUILTIN_NAMED = 0x4F
    BUILTIN_EXCEPTION = 0x45
    CODE_OBJECT = 0x43
    END = 0x2E


class CodeFlag(enum.IntFlag):
    """Bits of the leading varint of a ``CODE_OBJECT`` entry.

    Only the four payload-bearing flags below change how many fields follow, so
    they are the ones the parser must get right; the rest only map onto
    ``co_flags``.
    """

    QUALNAME = 0x01
    FREE_VARS = 0x02
    KW_ONLY = 0x04
    POS_ONLY = 0x08
    # KIND_* is a two-bit field rather than independent flags, so the mask and
    # the ASYNCGEN combination deliberately overlap the other kinds.
    KIND_MASK = 0x30  # pylint: disable=implicit-flag-alias
    KIND_GENERATOR = 0x10
    KIND_COROUTINE = 0x20
    KIND_ASYNCGEN = 0x30  # pylint: disable=implicit-flag-alias
    OPTIMIZED = 0x40
    NEWLOCALS = 0x80
    VARARGS = 0x100
    VARKEYWORDS = 0x200
    FUTURE_DIVISION = 0x400
    FUTURE_UNICODE_LITERALS = 0x800
    FUTURE_PRINT_FUNCTION = 0x1000
    FUTURE_ABSOLUTE_IMPORT = 0x2000
    FUTURE_GENERATOR_STOP = 0x4000
    FUTURE_ANNOTATIONS = 0x8000
    NOFREE = 0x20000


#: ``_unpackAnonValue()``: types that have no importable ``builtins`` name.
ANON_VALUES: Final = (
    'NoneType',
    'ellipsis',
    'NotImplementedType',
    'function',
    'generator',
    'builtin_function_or_method',
    'code',
    'module',
    'file',
    'classobj',
    'instance',
    'instancemethod',
)

#: ``_unpackSpecialValue()``.
SPECIAL_VALUES: Final = ('Ellipsis', 'NotImplemented', 'sys.version_info')

#: ``_unpackBlobConstantObjectFloatSpecial()``.
FLOAT_SPECIAL_VALUES: Final = (0.0, -0.0, float('nan'), -float('nan'), float('inf'), -float('inf'))


def _iter_spec_candidates() -> list[str]:
    here = os.path.dirname(os.path.abspath(__file__))
    return [os.path.normpath(os.path.join(here, relative, _SPEC_SUFFIX)) for relative in _SPEC_RELATIVE_PATHS]


def parse_spec_header(path: str) -> dict[str, int]:
    """Return the ``NUITKA_CONSTANT_BLOB_*`` defines found in *path*."""

    defines: dict[str, int] = {}

    with open(path, encoding='utf-8', errors='replace') as spec:
        for line in spec:
            matched = _DEFINE_RE.match(line)
            if matched is not None:
                defines[matched.group(1)] = int(matched.group(2), 0)

    return defines


def find_spec_header() -> str | None:
    """Locate a ``constants_blob_spec.h`` shipped next to the plugin, if any."""

    for candidate in _iter_spec_candidates():
        if os.path.isfile(candidate):
            return candidate

    return None


def check_spec_header() -> list[str]:
    """Compare the baked-in values against an available Nuitka checkout.

    Returns a list of human readable mismatches, empty when the values agree or
    when no reference header could be found.  Nuitka is free to renumber these
    between releases, so surfacing a drift beats silently mis-parsing a blob.
    """

    path = find_spec_header()
    if path is None:
        return []

    defines = parse_spec_header(path)
    mismatches = []

    for tag in BlobTag:
        expected = defines.get(f'NUITKA_CONSTANT_BLOB_TAG_{tag.name}')
        if expected is not None and expected != tag.value:
            mismatches.append(f'tag {tag.name}: plugin {tag.value:#x} != header {expected:#x}')

    for flag in CodeFlag:
        expected = defines.get(f'NUITKA_CONSTANT_BLOB_CODE_FLAG_{flag.name}')
        if expected is None:
            expected = defines.get(f'NUITKA_CONSTANT_BLOB_CODE_{flag.name}')
        if expected is not None and expected != flag.value:
            mismatches.append(f'code flag {flag.name}: plugin {flag.value:#x} != header {expected:#x}')

    return mismatches
