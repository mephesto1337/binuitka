"""Locate and annotate Nuitka's serialised constants blob inside a binary."""

from __future__ import annotations

import dataclasses
import re
from typing import Final

import binaryninja
from binaryninja import BinaryView, StructureBuilder, Type

from .blob import BlobError, BlobParser, BlobSection, CodeObject, Constant

#: Nuitka always emits the bytecode section, which makes it a reliable anchor.
BLOB_ANCHOR: Final = b'.bytecode\x00'

#: How far before the anchor to look for the real start of the blob.  Newer
#: Nuitka puts ``.bytecode`` first, but older releases order sections
#: differently, so a bounded backtrack keeps those working too.
MAX_BACKTRACK: Final = 0x4000

#: Nesting level beyond which collections are emitted as opaque byte arrays.
#: Without this a deeply nested tuple explodes into thousands of members.
MAX_UNPACK_DEPTH: Final = 3

#: Upper bound on how much is read while probing a candidate address.
MAX_BLOB_SIZE: Final = 64 * 1024 * 1024

_UNSAFE_CHARS: Final = re.compile(r'[^0-9A-Za-z_]+')

#: Section holding Nuitka's ``global_constants``; it is always named "".
GLOBAL_SECTION_NAME: Final = ''


@dataclasses.dataclass
class BlobLocation:
    """A decoded blob together with where it lives in the binary."""

    address: int
    data: bytes
    sections: list[BlobSection]

    @property
    def size(self) -> int:
        """Total number of bytes the decoded sections span."""

        return self.sections[-1].end if self.sections else 0

    def section(self, name: str) -> BlobSection | None:
        """Return the section called *name*, if the blob has one."""

        for section in self.sections:
            if section.name == name:
                return section

        return None

    def module_sections(self) -> list[BlobSection]:
        """Sections that correspond to a compiled module's ``mod_consts``."""

        return [section for section in self.sections if section.name and not section.name.startswith('.')]


def _readable_extent(bv: BinaryView, address: int) -> int:
    """Return the end address of the mapped region containing *address*."""

    for section in bv.get_sections_at(address):
        return section.end

    for segment in bv.segments:
        if segment.start <= address < segment.end:
            return segment.end

    return min(address + MAX_BLOB_SIZE, bv.end)


def _iter_anchor_addresses(bv: BinaryView) -> list[int]:
    addresses = []
    address = bv.start

    while True:
        found = bv.find_next_data(address, BLOB_ANCHOR)
        if found is None:
            break

        addresses.append(found)
        address = found + 1

    return addresses


def _try_parse(bv: BinaryView, address: int) -> BlobLocation | None:
    """Decode a blob starting exactly at *address*, or return ``None``."""

    extent = _readable_extent(bv, address)
    data = bv.read(address, min(extent - address, MAX_BLOB_SIZE))
    if not data:
        return None

    try:
        sections = BlobParser(data).parse_sections()
    except BlobError:
        return None

    # A real blob has the global constants section plus at least one module.
    if len(sections) < 2:
        return None

    if not any(section.name == GLOBAL_SECTION_NAME for section in sections):
        return None

    return BlobLocation(address=address, data=data, sections=sections)


def _backtrack(bv: BinaryView, anchor: int) -> BlobLocation | None:
    """Scan backwards from *anchor* for a start address that decodes cleanly."""

    lowest = max(bv.start, anchor - MAX_BACKTRACK)

    for address in range(anchor - 1, lowest - 1, -1):
        location = _try_parse(bv, address)
        if location is not None and location.address + location.size > anchor:
            return location

    return None


def find_constant_blob(bv: BinaryView) -> BlobLocation | None:
    """Find the ``constant_bin`` payload, preferring the largest valid decode.

    The ``.bytecode`` anchor also appears as a plain string literal (Nuitka
    compares against it in ``loadConstantsBlob``), so every hit is validated by
    actually decoding it rather than trusted on sight.
    """

    candidates: list[BlobLocation] = []

    for anchor in _iter_anchor_addresses(bv):
        location = _try_parse(bv, anchor)
        if location is None:
            location = _backtrack(bv, anchor)

        if location is not None:
            candidates.append(location)

    if not candidates:
        return None

    return max(candidates, key=lambda found: (len(found.sections), found.size))


def _slug(text: str, limit: int = 40) -> str:
    """Turn a decoded constant into something usable as a C identifier."""

    cleaned = _UNSAFE_CHARS.sub('_', text).strip('_')

    if len(cleaned) > limit:
        cleaned = cleaned[:limit].rstrip('_')

    return cleaned


def member_name(index: int, constant: Constant) -> str:
    """Build a readable struct member name for the *index*-th constant."""

    value = constant.value
    tag = constant.tag

    if isinstance(value, str) and value:
        label = _slug(value)
    elif isinstance(value, (bytes, bytearray)) and value:
        label = _slug(value.decode('utf-8', 'replace'))
    elif isinstance(value, CodeObject):
        label = _slug(value.qualname)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        label = _slug(str(value))
    else:
        label = ''

    parts = [f'const_{index}', tag.name.lower()]
    if label:
        parts.append(label)

    return '_'.join(parts)


def _unique(name: str, used: set[str]) -> str:
    if name not in used:
        used.add(name)
        return name

    suffix = 2
    while f'{name}_{suffix}' in used:
        suffix += 1

    unique = f'{name}_{suffix}'
    used.add(unique)
    return unique


def _build_constant_type(constant: Constant, depth: int) -> Type:
    """Build a type covering exactly ``constant.size`` bytes."""

    if not constant.children or depth >= MAX_UNPACK_DEPTH:
        return Type.array(Type.char(), constant.size)

    builder = StructureBuilder.create()
    builder.packed = True

    header = constant.children[0].offset - constant.offset
    if header > 0:
        builder.append(Type.array(Type.char(), header), 'tag')

    used: set[str] = {'tag'}
    cursor = constant.children[0].offset

    for index, child in enumerate(constant.children):
        if child.offset != cursor:
            # Should not happen, but never emit a struct that lies about layout.
            return Type.array(Type.char(), constant.size)

        builder.append(
            _build_constant_type(child, depth + 1),
            _unique(member_name(index, child), used),
        )
        cursor = child.end

    trailing = constant.end - cursor
    if trailing > 0:
        builder.append(Type.array(Type.char(), trailing), _unique('padding', used))

    return builder.immutable_copy()


def _section_type_name(section: BlobSection) -> str:
    if section.name == GLOBAL_SECTION_NAME:
        suffix = 'global_constants'
    else:
        suffix = _slug(section.name) or 'unnamed'

    return f'NuitkaBlobSection_{suffix}'


def _build_section_type(section: BlobSection) -> Type:
    builder = StructureBuilder.create()
    builder.packed = True

    builder.append(Type.array(Type.char(), len(section.name) + 1), 'name')
    builder.append(Type.int(4, False), 'payload_size')
    builder.append(Type.int(2, False), 'count')

    used: set[str] = {'name', 'payload_size', 'count'}
    cursor = section.payload_offset + 2

    for index, constant in enumerate(section.constants):
        if constant.offset != cursor:
            break

        builder.append(
            _build_constant_type(constant, 0),
            _unique(member_name(index, constant), used),
        )
        cursor = constant.end

    trailing = section.end - cursor
    if trailing > 0:
        builder.append(Type.array(Type.char(), trailing), _unique('unparsed', used))

    return builder.immutable_copy()


def _reference(type_name: str, width: int) -> Type:
    """Reference a registered struct by name.

    The width has to be supplied explicitly: an unresolved named type reference
    reports a width of zero, which would collapse the enclosing struct.
    """

    return Type.named_type_reference(
        binaryninja.NamedTypeReferenceClass.StructNamedTypeClass,
        type_name,
        width=width,
    )


def annotate_blob(bv: BinaryView, location: BlobLocation) -> None:
    """Define Binary Ninja types and comments describing the decoded blob."""

    blob_builder = StructureBuilder.create()
    blob_builder.packed = True

    used: set[str] = set()

    for section in location.sections:
        type_name = _section_type_name(section)
        section_type = _build_section_type(section)
        bv.define_user_type(type_name, section_type)

        member = _slug(section.name) or 'global_constants'
        blob_builder.append(_reference(type_name, section_type.width), _unique(member, used))

    blob_type = blob_builder.immutable_copy()
    bv.define_user_type('NuitkaConstantsBlob', blob_type)
    bv.define_user_data_var(
        location.address,
        _reference('NuitkaConstantsBlob', blob_type.width),
        'constant_bin',
    )

    for section in location.sections:
        label = section.name or '<global constants>'
        bv.set_comment_at(
            location.address + section.header_offset,
            f'Nuitka blob section {label}: {len(section.constants)} constants',
        )
