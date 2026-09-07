"""Pure-python re-implementation of Nuitka's ``loadConstantsBlob`` unstreaming.

This mirrors ``nuitka/build/static_src/HelpersConstantsBlob.c``.  It has no
Binary Ninja dependency so it can be exercised directly against the
``blobs/__constant.bin`` file a Nuitka build leaves behind.

The blob is a sequence of named sections::

    <name cstring> <uint32 payload size> <payload>

and each payload is ``<uint16 count>`` followed by *count* tagged constants.
The section named ``""`` holds Nuitka's ``global_constants``; a section named
after a module holds that module's ``mod_consts``.
"""

from __future__ import annotations

import dataclasses
import dis
import marshal
import struct
from collections.abc import Callable
from typing import Any, Final

from .spec import (
    ANON_VALUES,
    FLOAT_SPECIAL_VALUES,
    SPECIAL_VALUES,
    BlobTag,
    CodeFlag,
)

#: Guards against runaway recursion on a corrupt or misidentified blob.
MAX_PARSE_DEPTH: Final = 64

#: Sanity bound for a single section, used while probing for the blob start.
MAX_SECTION_SIZE: Final = 64 * 1024 * 1024

#: Code-object kinds declared with ``async def``.
_ASYNC_KINDS: Final = (CodeFlag.KIND_COROUTINE, CodeFlag.KIND_ASYNCGEN)

_UINT16: Final = struct.Struct('<H')
_UINT32: Final = struct.Struct('<I')
_DOUBLE: Final = struct.Struct('<d')


class BlobError(Exception):
    """Raised when the byte stream does not decode as a Nuitka blob."""


def _with_hint(parameter: str, hints: dict[str, str], prefix: str = '') -> str:
    """Render one parameter, annotated when the annotation is known."""

    hint = hints.get(parameter)
    return f'{prefix}{parameter}: {hint}' if hint else f'{prefix}{parameter}'


@dataclasses.dataclass
class CodeObject:  # pylint: disable=too-many-instance-attributes
    """A ``CODE_OBJECT`` entry, decoded far enough to be useful for naming."""

    name: str
    qualname: str
    line_number: int
    arg_names: tuple[Any, ...]
    arg_count: int
    kw_only_count: int
    pos_only_count: int
    free_vars: tuple[Any, ...] | None
    flags: int

    def __str__(self) -> str:
        return f'<code {self.qualname} line {self.line_number}>'

    def _parameters(self) -> tuple[list[str], list[str], str | None, str | None]:
        """Split ``co_varnames`` into positional, keyword-only, ``*`` and ``**``.

        Parameters come before any other local in a fixed order, so the counts
        on the code object are enough to slice them back out.
        """

        names = [str(item) for item in self.arg_names]
        index = self.arg_count
        positional = names[:index]
        keyword_only = names[index : index + self.kw_only_count]
        index += self.kw_only_count

        star = None
        if self.flags & CodeFlag.VARARGS and index < len(names):
            star = names[index]
            index += 1

        double_star = None
        if self.flags & CodeFlag.VARKEYWORDS and index < len(names):
            double_star = names[index]

        return positional, keyword_only, star, double_star

    def signature(self, name: str | None = None, annotations: dict[str, str] | None = None) -> str:
        """Render the Python declaration this code object was compiled from.

        ``co_varnames`` lists every parameter before any other local, in the
        order CPython fixes: positional first (the leading ``pos_only_count``
        of them positional-only), then keyword-only, then ``*args``, then
        ``**kwargs``.  Validated against ``inspect.signature`` over 632 stdlib
        functions.

        Defaults and annotations live outside the code object, so they cannot
        be shown; *name* overrides the stored one, which is where the qualified
        name recovered from ``Nuitka_Function_New`` belongs.
        """

        positional, keyword_only, star, double_star = self._parameters()
        hints = annotations or {}
        parts: list[str] = []

        for position, parameter in enumerate(positional):
            parts.append(_with_hint(parameter, hints))
            if self.pos_only_count and position == self.pos_only_count - 1:
                parts.append('/')

        if star is not None:
            parts.append(_with_hint(star, hints, '*'))
        elif keyword_only:
            # Bare ``*`` is what separates keyword-only parameters without varargs.
            parts.append('*')

        parts.extend(_with_hint(parameter, hints) for parameter in keyword_only)

        if double_star is not None:
            parts.append(_with_hint(double_star, hints, '**'))

        returns = hints.get('return')
        keyword = 'async def' if self.flags & CodeFlag.KIND_MASK in _ASYNC_KINDS else 'def'
        return f'{keyword} {name or self.name}({", ".join(parts)})' + (f' -> {returns}' if returns else '')


@dataclasses.dataclass
class Constant:
    """One decoded constant together with the byte range it occupies."""

    tag: BlobTag
    offset: int
    end: int
    value: Any
    children: list[Constant] = dataclasses.field(default_factory=list)

    @property
    def size(self) -> int:
        """Number of bytes this constant occupies in the blob."""

        return self.end - self.offset

    def describe(self, limit: int = 48) -> str:
        """Return a short, printable rendition of the decoded value."""

        if self.tag is BlobTag.BLOB_DATA and isinstance(self.value, (bytes, bytearray)):
            decoded = decode_annotations(bytes(self.value))
            text = f'__annotate__ {decoded}' if decoded is not None else repr(self.value)
        elif isinstance(self.value, CodeObject):
            text = str(self.value)
        elif isinstance(self.value, (str, bytes, bytearray)):
            text = repr(self.value)
        elif self.value is _MISSING:
            text = self.tag.name.lower()
        else:
            text = repr(self.value)

        if len(text) > limit:
            text = text[: limit - 3] + '...'

        return text


@dataclasses.dataclass
class BlobSection:
    """A named section of the blob, i.e. one ``loadConstantsBlob()`` target."""

    name: str
    header_offset: int
    payload_offset: int
    payload_size: int
    constants: list[Constant]

    @property
    def end(self) -> int:
        """Offset just past this section's payload."""

        return self.payload_offset + self.payload_size


class _Missing:  # pylint: disable=too-few-public-methods
    """Sentinel for values that have no meaningful python counterpart."""

    __slots__ = ()

    def __repr__(self) -> str:
        return '<unrepresentable>'


_MISSING: Final = _Missing()


#: Tags whose payload is just a fixed number of further constants.
_COMPOSITE_ARITY: Final = {
    BlobTag.SLICE: 3,
    BlobTag.RANGE: 3,
    BlobTag.COMPLEX_SPECIAL: 2,
    BlobTag.GENERIC_ALIAS: 2,
    BlobTag.UNION_TYPE: 1,
}

#: A decoded value paired with the constants nested inside it.
_Decoded = tuple[Any, list['Constant']]

_Handler = Callable[[BlobTag, list['Constant'], int], _Decoded]


def _lookup(table: tuple[str, ...], index: int, kind: str) -> str:
    """Name the *index*-th entry of *table*, tolerating unknown indices."""

    return table[index] if index < len(table) else f'{kind}_{index}'


class BlobParser:
    """Decodes a Nuitka constants blob out of a ``bytes`` buffer."""

    def __init__(self, data: bytes, base: int = 0) -> None:
        self._data = data
        self._base = base
        self._pos = base
        self._handlers = self._build_handlers()

    def _build_handlers(self) -> dict[BlobTag, _Handler]:
        """Map every tag onto the method that decodes its payload."""

        groups: tuple[tuple[_Handler, tuple[BlobTag, ...]], ...] = (
            (
                self._parse_text,
                (
                    BlobTag.ATTRIBUTE_NAME,
                    BlobTag.TEXT_UTF8_ZERO_TERMINATED,
                    BlobTag.TEXT_UTF8_LENGTH_PREFIXED,
                    BlobTag.TEXT_SINGLE,
                    BlobTag.TEXT_EMPTY,
                ),
            ),
            (
                self._parse_bytes,
                (
                    BlobTag.BYTES_ZERO_TERMINATED,
                    BlobTag.BYTES_LENGTH_PREFIXED,
                    BlobTag.BYTES_SINGLE,
                    BlobTag.BYTEARRAY,
                    BlobTag.BLOB_DATA,
                ),
            ),
            (
                self._parse_number,
                (
                    BlobTag.LONG_POSITIVE_SMALL,
                    BlobTag.LONG_NEGATIVE_SMALL,
                    BlobTag.LONG_POSITIVE_LARGE,
                    BlobTag.LONG_NEGATIVE_LARGE,
                    BlobTag.INT_POSITIVE,
                    BlobTag.INT_NEGATIVE,
                    BlobTag.FLOAT,
                    BlobTag.FLOAT_SPECIAL,
                    BlobTag.COMPLEX,
                ),
            ),
            (self._parse_singleton, (BlobTag.NONE, BlobTag.TRUE, BlobTag.FALSE)),
            (self._parse_previous, (BlobTag.PREVIOUS,)),
            (
                self._parse_collection,
                (BlobTag.TUPLE, BlobTag.LIST, BlobTag.SET, BlobTag.FROZENSET),
            ),
            (self._parse_dict_value, (BlobTag.DICT,)),
            (self._parse_composite, tuple(_COMPOSITE_ARITY)),
            (
                self._parse_builtin,
                (
                    BlobTag.BUILTIN_ANON,
                    BlobTag.BUILTIN_SPECIAL,
                    BlobTag.BUILTIN_NAMED,
                    BlobTag.BUILTIN_EXCEPTION,
                ),
            ),
            (self._parse_code_object_value, (BlobTag.CODE_OBJECT,)),
        )

        return {tag: handler for handler, tags in groups for tag in tags}

    @property
    def position(self) -> int:
        """Current read offset into the buffer."""

        return self._pos

    # -- primitive readers, mirroring the ``unpackValue*`` helpers ----------

    def _need(self, count: int) -> int:
        start = self._pos
        if start + count > len(self._data):
            raise BlobError(f'truncated blob: want {count} bytes at {start:#x}')
        self._pos = start + count
        return start

    def _read_u8(self) -> int:
        return self._data[self._need(1)]

    def _read_u16(self) -> int:
        return _UINT16.unpack_from(self._data, self._need(2))[0]

    def _read_u32(self) -> int:
        return _UINT32.unpack_from(self._data, self._need(4))[0]

    def _read_double(self) -> float:
        return _DOUBLE.unpack_from(self._data, self._need(8))[0]

    def _read_bytes(self, count: int) -> bytes:
        start = self._need(count)
        return self._data[start : start + count]

    def _read_cstring(self) -> bytes:
        end = self._data.find(b'\x00', self._pos)
        if end < 0:
            raise BlobError(f'unterminated string at {self._pos:#x}')
        value = self._data[self._pos : end]
        self._pos = end + 1
        return value

    def _read_varint(self) -> int:
        """Decode Nuitka's little-endian variable length quantity."""

        result = 0
        factor = 1

        while True:
            value = self._read_u8()
            result += (value & 127) * factor

            if value < 128:
                return result

            factor <<= 7

    # -- section framing ---------------------------------------------------

    def parse_sections(self, limit: int | None = None) -> list[BlobSection]:
        """Decode consecutive named sections until the buffer is exhausted.

        *limit* bounds the region to consider; parsing also stops cleanly at the
        first header that does not look like a section, which is what lets the
        caller scan for the blob without knowing its exact extent.
        """

        end = len(self._data) if limit is None else min(limit, len(self._data))
        sections: list[BlobSection] = []

        while self._pos < end:
            header_offset = self._pos

            try:
                name = self._read_cstring().decode('utf-8')
                size = self._read_u32()
            except (BlobError, UnicodeDecodeError):
                self._pos = header_offset
                break

            if size > MAX_SECTION_SIZE or self._pos + size > end:
                self._pos = header_offset
                break

            payload_offset = self._pos
            try:
                constants = self._parse_payload()
            except BlobError:
                self._pos = header_offset
                break

            if not self._is_complete(payload_offset + size):
                # Random bytes can look like a plausible header, so only accept a
                # section whose constants actually fill the space it declares.
                self._pos = header_offset
                break

            sections.append(
                BlobSection(
                    name=name,
                    header_offset=header_offset,
                    payload_offset=payload_offset,
                    payload_size=size,
                    constants=constants,
                )
            )

            # Trust the declared size rather than where decoding stopped: a
            # section we only partly understand must not desynchronise the rest.
            self._pos = payload_offset + size

        return sections

    def _is_complete(self, declared_end: int) -> bool:
        """Whether decoding consumed exactly the payload the header declared.

        Nuitka writes a trailing ``END`` tag after the constants of a section,
        so landing one byte short of the declared end is the normal case.
        """

        if self._pos == declared_end:
            return True

        return self._pos == declared_end - 1 and self._data[self._pos] == BlobTag.END

    def _parse_payload(self) -> list[Constant]:
        count = self._read_u16()
        return self._parse_constants(count, depth=0)

    def _parse_constants(self, count: int, depth: int) -> list[Constant]:
        produced: list[Constant] = []

        for _ in range(count):
            produced.append(self._parse_constant(produced, depth))

        return produced

    # -- the tag dispatch, mirroring ``_unpackBlobConstant`` ---------------

    def _parse_constant(self, produced: list[Constant], depth: int) -> Constant:
        if depth > MAX_PARSE_DEPTH:
            raise BlobError(f'constant nesting deeper than {MAX_PARSE_DEPTH}')

        offset = self._pos
        raw = self._read_u8()

        try:
            tag = BlobTag(raw)
        except ValueError:
            raise BlobError(f'unknown tag {raw:#x} at {offset:#x}') from None

        if tag is BlobTag.END:
            raise BlobError(f'unexpected end marker at {offset:#x}')

        value, children = self._parse_value(tag, produced, depth)

        return Constant(tag=tag, offset=offset, end=self._pos, value=value, children=children)

    def _parse_value(self, tag: BlobTag, produced: list[Constant], depth: int) -> tuple[Any, list[Constant]]:
        handler = self._handlers.get(tag)

        if handler is None:
            raise BlobError(f'no decoder for tag {tag.name}')

        return handler(tag, produced, depth)

    def _parse_text(self, tag: BlobTag, _produced: list[Constant], _depth: int) -> _Decoded:
        if tag is BlobTag.TEXT_EMPTY:
            return '', []

        if tag is BlobTag.TEXT_SINGLE:
            return self._read_bytes(1).decode('latin-1'), []

        if tag is BlobTag.TEXT_UTF8_LENGTH_PREFIXED:
            return self._read_bytes(self._read_varint()).decode('utf-8', 'replace'), []

        # ATTRIBUTE_NAME and TEXT_UTF8_ZERO_TERMINATED differ only by interning.
        return self._read_cstring().decode('utf-8', 'replace'), []

    def _parse_bytes(self, tag: BlobTag, _produced: list[Constant], _depth: int) -> _Decoded:
        if tag is BlobTag.BYTES_SINGLE:
            return self._read_bytes(1), []

        if tag is BlobTag.BYTES_ZERO_TERMINATED:
            return self._read_cstring(), []

        raw = self._read_bytes(self._read_varint())

        if tag is BlobTag.BYTEARRAY:
            return bytearray(raw), []

        # BYTES_LENGTH_PREFIXED and BLOB_DATA are both plain length-prefixed runs.
        return raw, []

    def _parse_number(self, tag: BlobTag, _produced: list[Constant], _depth: int) -> _Decoded:
        if tag in (BlobTag.LONG_POSITIVE_SMALL, BlobTag.INT_POSITIVE):
            return self._read_varint(), []

        if tag in (BlobTag.LONG_NEGATIVE_SMALL, BlobTag.INT_NEGATIVE):
            return -self._read_varint(), []

        if tag in (BlobTag.LONG_POSITIVE_LARGE, BlobTag.LONG_NEGATIVE_LARGE):
            return self._parse_large_long(tag), []

        if tag is BlobTag.FLOAT:
            return self._read_double(), []

        if tag is BlobTag.COMPLEX:
            return complex(self._read_double(), self._read_double()), []

        index = self._read_u8()
        if index >= len(FLOAT_SPECIAL_VALUES):
            raise BlobError(f'unknown float special {index}')

        return FLOAT_SPECIAL_VALUES[index], []

    def _parse_singleton(self, tag: BlobTag, _produced: list[Constant], _depth: int) -> _Decoded:
        return {BlobTag.NONE: None, BlobTag.TRUE: True, BlobTag.FALSE: False}[tag], []

    def _parse_previous(self, _tag: BlobTag, produced: list[Constant], _depth: int) -> _Decoded:
        if not produced:
            raise BlobError(f'back-reference with no predecessor at {self._pos:#x}')

        return produced[-1].value, []

    def _parse_collection(self, tag: BlobTag, _produced: list[Constant], depth: int) -> _Decoded:
        children = self._parse_sequence(depth)
        values = [child.value for child in children]

        if tag is BlobTag.TUPLE:
            return tuple(values), children

        if tag is BlobTag.LIST:
            return values, children

        return _Set(tag is BlobTag.FROZENSET, values), children

    def _parse_dict_value(self, _tag: BlobTag, _produced: list[Constant], depth: int) -> _Decoded:
        return self._parse_dict(depth)

    def _parse_composite(self, tag: BlobTag, _produced: list[Constant], depth: int) -> _Decoded:
        """Tags whose payload is simply N further constants."""

        count = _COMPOSITE_ARITY[tag]
        children = self._parse_constants(count, depth + 1)
        values = [child.value for child in children]

        if tag is BlobTag.SLICE:
            return slice(*values), children

        if tag is BlobTag.RANGE:
            return range(*values), children

        # COMPLEX_SPECIAL, GENERIC_ALIAS and UNION_TYPE are built by calling into
        # CPython at load time; the children keep the operands available.
        return _MISSING, children

    def _parse_builtin(self, tag: BlobTag, _produced: list[Constant], _depth: int) -> _Decoded:
        if tag is BlobTag.BUILTIN_ANON:
            index = self._read_u8()
            return _Builtin(_lookup(ANON_VALUES, index, 'anon')), []

        if tag is BlobTag.BUILTIN_SPECIAL:
            index = self._read_u8()
            return _Builtin(_lookup(SPECIAL_VALUES, index, 'special')), []

        return _Builtin(self._read_cstring().decode('utf-8', 'replace')), []

    def _parse_code_object_value(self, _tag: BlobTag, _produced: list[Constant], depth: int) -> _Decoded:
        return self._parse_code_object(depth)

    def _parse_sequence(self, depth: int) -> list[Constant]:
        size = self._read_varint()
        return self._parse_constants(size, depth + 1)

    def _parse_dict(self, depth: int) -> tuple[Any, list[Constant]]:
        size = self._read_varint()

        # Keys come first as a block, then the matching block of values.
        keys = self._parse_constants(size, depth + 1)
        values = self._parse_constants(size, depth + 1)

        mapping: dict[Any, Any] = {}
        for key, value in zip(keys, values):
            try:
                mapping[key.value] = value.value
            except TypeError:
                # Unhashable decoded value; the children still record it.
                pass

        return mapping, keys + values

    def _parse_large_long(self, tag: BlobTag) -> int:
        size = self._read_varint()
        result = 0

        for _ in range(size):
            result <<= 31
            result += self._read_varint()

        if tag is BlobTag.LONG_NEGATIVE_LARGE:
            result = -result

        return result

    def _parse_code_object(self, depth: int) -> tuple[CodeObject, list[Constant]]:
        flags = self._read_varint()
        children: list[Constant] = []

        name = self._parse_constant(children, depth + 1)
        children.append(name)

        line_number = self._read_varint() + 1

        arg_names = self._parse_constant(children, depth + 1)
        children.append(arg_names)

        arg_count = self._read_varint()

        if flags & CodeFlag.QUALNAME:
            qualname = self._parse_constant(children, depth + 1)
            children.append(qualname)
            qualname_value = qualname.value
        else:
            qualname_value = name.value

        free_vars_value: tuple[Any, ...] | None = None
        if flags & CodeFlag.FREE_VARS:
            free_vars = self._parse_constant(children, depth + 1)
            children.append(free_vars)
            free_vars_value = free_vars.value

        kw_only_count = self._read_varint() + 1 if flags & CodeFlag.KW_ONLY else 0
        pos_only_count = self._read_varint() + 1 if flags & CodeFlag.POS_ONLY else 0

        code = CodeObject(
            name=_as_text(name.value),
            qualname=_as_text(qualname_value),
            line_number=line_number,
            arg_names=arg_names.value if isinstance(arg_names.value, tuple) else (),
            arg_count=arg_count,
            kw_only_count=kw_only_count,
            pos_only_count=pos_only_count,
            free_vars=free_vars_value if isinstance(free_vars_value, tuple) else None,
            flags=flags,
        )

        return code, children


@dataclasses.dataclass(frozen=True)
class _Builtin:
    """A reference to a name resolved from ``builtins`` at load time."""

    name: str

    def __repr__(self) -> str:
        return f'<builtin {self.name}>'


@dataclasses.dataclass
class _Set:
    """A set or frozenset; kept ordered so the blob layout stays reproducible."""

    frozen: bool
    values: list[Any]

    def __repr__(self) -> str:
        kind = 'frozenset' if self.frozen else 'set'
        return f'{kind}({self.values!r})'


def _render_annotation(item: tuple[str, Any]) -> str:
    kind, value = item

    if kind in ('name', 'expr'):
        return str(value)
    if value is None:
        return 'None'
    if isinstance(value, str):
        return repr(value)

    return str(value)


def _annotation_push(stack: list[tuple[str, Any]], instruction: Any) -> bool:
    """Apply one value-producing instruction, or report that it is unknown."""

    name = instruction.opname

    if name in ('LOAD_CONST', 'LOAD_SMALL_INT'):
        stack.append(('const', instruction.argval))
    elif name in ('LOAD_GLOBAL', 'LOAD_NAME', 'LOAD_DEREF'):
        stack.append(('name', instruction.argval))
    elif name == 'LOAD_ATTR' and stack:
        stack.append(('expr', f'{_render_annotation(stack.pop())}.{instruction.argval}'))
    elif name == 'BINARY_SUBSCR' and len(stack) >= 2:
        index = stack.pop()
        stack.append(('expr', f'{_render_annotation(stack.pop())}[{_render_annotation(index)}]'))
    elif name == 'BINARY_OP' and len(stack) >= 2:
        right = stack.pop()
        left = stack.pop()
        stack.append(('expr', f'{_render_annotation(left)} {instruction.argrepr} {_render_annotation(right)}'))
    elif name == 'BUILD_TUPLE' and len(stack) >= (instruction.arg or 0):
        items = [stack.pop() for _ in range(instruction.arg or 0)][::-1]
        stack.append(('expr', '(' + ', '.join(_render_annotation(item) for item in items) + ')'))
    else:
        return False

    return True


def decode_annotations(data: bytes) -> dict[str, str] | None:
    """Read a PEP 649 ``__annotate__`` body back into ``{name: annotation}``.

    Nuitka does not compile ``__annotate__`` to C: it stores the code object
    marshalled, as a ``BLOB_DATA`` constant.  That makes annotations the one
    piece of a compiled function's *body* that survives, and the bodies have a
    fixed shape -- a ``format > 2`` guard, then one flat expression per
    annotation -- so a small stack machine reads them without running
    anything.  Returns ``None`` for any shape it does not fully understand,
    since a half-read annotation is worse than none.

    **The code object is attacker-controlled data.**  ``marshal`` is explicitly
    not hardened against malformed input, so a crafted binary could crash the
    interpreter here; the ``except`` below cannot catch that.  The bytecode
    itself is never executed.
    """

    try:
        code = marshal.loads(data)
    except (ValueError, EOFError, TypeError, MemoryError):
        return None

    if getattr(code, 'co_name', None) != '__annotate__':
        return None

    stack: list[tuple[str, Any]] = []
    started = False
    result: dict[str, str] | None = None

    for instruction in dis.get_instructions(code):
        name = instruction.opname

        if not started:
            # Skip the "if format > 2: raise NotImplementedError" preamble.
            started = name == 'RAISE_VARARGS'
            continue

        if _annotation_push(stack, instruction):
            continue

        if name == 'BUILD_MAP' and len(stack) >= 2 * (instruction.arg or 0):
            flat = [stack.pop() for _ in range(2 * (instruction.arg or 0))][::-1]
            result = {str(key[1]): _render_annotation(value) for key, value in zip(flat[0::2], flat[1::2])}
        elif name == 'RETURN_VALUE':
            break
        elif name not in ('NOT_TAKEN', 'RESUME', 'CACHE', 'COPY'):
            return None

    return result


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, bytearray)):
        return value.decode('utf-8', 'replace')
    return str(value)


def parse_blob(data: bytes, base: int = 0, limit: int | None = None) -> list[BlobSection]:
    """Convenience wrapper decoding every section reachable from *base*."""

    return BlobParser(data, base).parse_sections(limit)
