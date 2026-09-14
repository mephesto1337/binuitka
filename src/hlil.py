"""Recover Nuitka function names by reading behaviour out of the HLIL.

Nuitka never names the C implementation of a compiled Python function.  The
link between the two is made at runtime::

    loadConstantsBlob(tstate, &mod_consts, "hello");
    ...
    Nuitka_Function_New(impl, mod_consts[4], NULL, mod_consts[0], ...);

So the recovery runs in two steps: find the ``loadConstantsBlob`` call to learn
where ``mod_consts`` lives, then read the constant index out of every
``Nuitka_Function_New`` call to map an implementation onto its Python name.
"""

from __future__ import annotations

import dataclasses
import sys
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, Final

from binaryninja import (
    BinaryView,
    Function,
    FunctionAnalysisSkipOverride,
    HighLevelILAddressOf,
    HighLevelILCall,
    HighLevelILConst,
    HighLevelILConstPtr,
    HighLevelILDeref,
    HighLevelILImport,
    HighLevelILInstruction,
    HighLevelILVar,
    SectionSemantics,
    Symbol,
    SymbolType,
    log,
)

from . import types_mapper
from .blob import BlobTag, CodeObject, Constant, decode_annotations
from .extractor import BlobLocation, member_name

if TYPE_CHECKING:
    from .calls import CallSite

#: ``loadConstantsBlob(tstate, output, name)``.
LOADER_PARAM_COUNT: Final = 3

#: ``Nuitka_Function_New()`` takes 8 arguments on Python 2 and 12 on Python 3;
#: anything with fewer than this cannot be it.
MIN_FUNCTION_NEW_PARAMS: Final = 5

#: Argument positions in ``Nuitka_Function_New`` on Python 3, from
#: ``compiled_function.h``: (c_code, name, qualname, code_object, defaults,
#: kw_defaults, annotations, module, doc, closure, closure_given, type_params).
FUNCTION_NEW_ANNOTATIONS: Final = 6
FUNCTION_NEW_DOC: Final = 8

#: Longest module name accepted while probing a candidate loader call.
MAX_MODULE_NAME: Final = 256

#: Bound on how far a variable definition chain is followed.
MAX_DEFINITION_DEPTH: Final = 8

_LOGGER: Final = 'Binuitka'


@dataclasses.dataclass
class ModuleConstants:
    """A constants array located in the binary.

    This covers both a module's ``mod_consts`` and Nuitka's shared
    ``global_constants``, which is the array named "" in the blob.
    """

    name: str
    address: int
    constants: list[Constant]
    pointer_size: int = 8

    @property
    def is_global(self) -> bool:
        """Whether this is the shared ``global_constants`` array."""

        return self.name == ''

    @property
    def display_name(self) -> str:
        """A name usable in symbols and comments."""

        return 'global_constants' if self.is_global else self.name

    def slot_index(self, address: int) -> int | None:
        """Return the ``mod_consts`` index a load address refers to."""

        if address < self.address:
            return None

        offset = address - self.address
        if offset % self.pointer_size:
            return None

        index = offset // self.pointer_size
        return index if index < len(self.constants) else None

    def slot(self, address: int) -> Constant | None:
        """Return the constant a load address refers to, if any."""

        index = self.slot_index(address)
        return None if index is None else self.constants[index]

    @property
    def end(self) -> int:
        """Address just past the last ``mod_consts`` slot."""

        return self.address + self.pointer_size * len(self.constants)


@dataclasses.dataclass
class RecoveredFunction:  # pylint: disable=too-many-instance-attributes
    """One C implementation matched to the Python function it implements."""

    address: int
    name: str
    module: str
    qualname: str | None = None
    code: CodeObject | None = None
    doc: str | None = None
    #: ``Nuitka_Function_New`` was passed a non-NULL annotations argument, so
    #: this function had annotations even if we cannot say which ones.
    annotated: bool = False
    annotations: dict[str, str] | None = None


@dataclasses.dataclass
class HlilResult:
    """Everything the behavioural pass managed to recover."""

    arrays: list[ModuleConstants] = dataclasses.field(default_factory=list)
    functions: list[RecoveredFunction] = dataclasses.field(default_factory=list)
    #: Python-level call sites, filled in by the :mod:`.calls` pass once the
    #: implementations have been named and typed.
    calls: list[CallSite] = dataclasses.field(default_factory=list)
    #: Addresses of the module-body functions, i.e. the ones that build the
    #: module's functions.  Top-level Python code compiles into these.
    bodies: list[int] = dataclasses.field(default_factory=list)
    renamed: int = 0
    slots_named: int = 0


def walk_il(instruction: HighLevelILInstruction) -> Iterator[HighLevelILInstruction]:
    """Yield *instruction* and every nested expression below it.

    Calls are routinely buried inside assignments and conditions, so matching
    only on top-level instructions misses most of them.
    """

    yield instruction

    for operand in getattr(instruction, 'operands', ()):
        if isinstance(operand, HighLevelILInstruction):
            yield from walk_il(operand)
        elif isinstance(operand, list):
            for element in operand:
                if isinstance(element, HighLevelILInstruction):
                    yield from walk_il(element)


def iter_calls_in(function: Function) -> Iterator[HighLevelILCall]:
    """Yield every HLIL call inside one function, once each."""

    hlil = function.hlil
    if hlil is None:
        return

    seen: set[int] = set()

    for block in hlil:
        for instruction in block:
            for node in walk_il(instruction):
                if isinstance(node, HighLevelILCall) and node.expr_index not in seen:
                    seen.add(node.expr_index)
                    yield node


def iter_function_calls(bv: BinaryView) -> Iterator[tuple[Function, HighLevelILCall]]:
    """Yield every HLIL call in the binary, once each, with its caller."""

    for function in bv.functions:
        for call in iter_calls_in(function):
            yield function, call


def iter_calls(bv: BinaryView) -> Iterator[HighLevelILCall]:
    """Yield every HLIL call in the binary, once each."""

    for _, call in iter_function_calls(bv):
        yield call


def definition_source(expression: HighLevelILVar) -> HighLevelILInstruction | None:
    """Return the sole defining expression of a variable, if there is one."""

    hlil = getattr(expression, 'function', None)
    if hlil is None:
        return None

    try:
        definitions = hlil.get_var_definitions(expression.var)
    except (AttributeError, TypeError):
        return None

    # Several definitions means the value is not a single static constant.
    if len(definitions) != 1:
        return None

    return getattr(definitions[0], 'src', None)


def extract_address_from_expr(  # pylint: disable=too-many-return-statements
    expression: Any, depth: int = 0
) -> int | None:
    """Extract a constant address from *expression*, or return ``None``.

    Data-flow results are frequently ``Undetermined``, and the various
    ``value``/``constant`` attributes are missing rather than empty on those, so
    every access here has to tolerate absence.
    """

    if depth > MAX_DEFINITION_DEPTH or not isinstance(expression, HighLevelILInstruction):
        return None

    match expression:
        case HighLevelILConstPtr(constant=int() as address):
            return address
        case HighLevelILConst(constant=int() as address):
            return address
        case HighLevelILImport(constant=int() as address):
            return address
        case HighLevelILAddressOf():
            return extract_address_from_expr(expression.src, depth + 1)
        case HighLevelILVar():
            source = definition_source(expression)
            if source is None:
                return _address_from_value(expression)
            return extract_address_from_expr(source, depth + 1)

    return _address_from_value(expression)


def _address_from_value(expression: Any) -> int | None:
    """Fall back to Binary Ninja's data flow for a constant value."""

    value = getattr(expression, 'value', None)
    if value is None:
        return None

    if not getattr(value, 'is_constant', False):
        return None

    address = getattr(value, 'value', None)
    return address if isinstance(address, int) else None


def extract_load_address(expression: Any, depth: int = 0) -> int | None:
    """Return the address a value was *loaded from*, rather than its value.

    ``mod_consts[4]`` reaches the call as a variable initialised from a
    dereference, so the interesting address is the one inside that dereference.
    """

    if depth > MAX_DEFINITION_DEPTH or not isinstance(expression, HighLevelILInstruction):
        return None

    match expression:
        case HighLevelILDeref():
            return extract_address_from_expr(expression.src, depth + 1)
        case HighLevelILVar():
            source = definition_source(expression)
            if source is not None:
                return extract_load_address(source, depth + 1)

    return None


def _read_cstring(bv: BinaryView, address: int, limit: int = MAX_MODULE_NAME) -> str | None:
    data = bv.read(address, limit)
    if not data:
        return None

    end = data.find(b'\x00')
    if end < 0:
        return None

    try:
        return data[:end].decode('ascii')
    except UnicodeDecodeError:
        return None


def _is_data_address(bv: BinaryView, address: int) -> bool:
    for section in bv.get_sections_at(address):
        if section.semantics in (
            SectionSemantics.ReadWriteDataSectionSemantics,
            SectionSemantics.ReadOnlyDataSectionSemantics,
        ):
            return True

    for segment in bv.segments:
        if segment.start <= address < segment.end:
            return bool(segment.writable)

    return False


def _loader_candidates(bv: BinaryView, names: set[str]) -> dict[int, int]:
    """Count, per call target, how many module names it is called with.

    ``loadConstantsBlob`` is the only function invoked once per module with that
    module's name, so the target accumulating the most hits is it.
    """

    scores: dict[int, int] = {}

    for call in iter_calls(bv):
        if len(call.params) != LOADER_PARAM_COUNT:
            continue

        target = extract_address_from_expr(call.dest)
        if target is None:
            continue

        name_address = extract_address_from_expr(call.params[2])
        if name_address is None:
            continue

        if _read_cstring(bv, name_address) in names:
            scores[target] = scores.get(target, 0) + 1

    return scores


def _force_skipped_functions(bv: BinaryView) -> int:
    """Re-enable analysis of functions Binary Ninja gave up on.

    A module's ``loadConstantsBlob`` call sits in its module-body function,
    which for a real-world module is exactly the kind of enormous function
    Binary Ninja abandons with ``ExceedFunctionUpdateCountSkipReason``.  When
    that happens the call never reaches HLIL and the module's ``mod_consts``
    cannot be found at all -- ``argparse`` recovers 0 of its 947 constants and
    none of its 145 functions.

    Forcing one of these costs minutes, so it is done only once the blob has
    told us an array is genuinely missing, and never speculatively.  The
    override is per function on this view; the global analysis limits are left
    alone, since raising those slows down every binary.
    """

    forced = [function for function in bv.functions if function.analysis_skipped]

    for function in forced:
        function.analysis_skip_override = FunctionAnalysisSkipOverride.NeverSkipFunctionAnalysis

    if forced:
        addresses = ', '.join(f'{function.start:#x}' for function in forced[:8])
        log.log_info(
            f'forcing analysis of {len(forced)} skipped function(s) ({addresses}); this can take a while',
            _LOGGER,
        )
        bv.update_analysis_and_wait()

    return len(forced)


def find_constant_arrays(bv: BinaryView, location: BlobLocation) -> list[ModuleConstants]:
    """Locate every module's constants array, retrying if one is missing.

    The blob says exactly how many module arrays there should be, so a short
    result is a reliable signal that a ``loadConstantsBlob`` call was missed --
    at which point it is worth paying for the functions Binary Ninja skipped.
    """

    arrays = _find_constant_arrays(bv, location)
    expected = {section.name for section in location.module_sections()}
    missing = expected - {array.name for array in arrays}

    if missing and _force_skipped_functions(bv):
        log.log_info(f'no constants array found for {sorted(missing)}; retrying after forced analysis', _LOGGER)
        arrays = _find_constant_arrays(bv, location)

    return arrays


def _find_constant_arrays(bv: BinaryView, location: BlobLocation) -> list[ModuleConstants]:
    """Locate every constants array by way of its ``loadConstantsBlob`` call.

    Module names are matched first because they are distinctive; the resulting
    call target then also yields ``global_constants``, whose name is the empty
    string and so would be far too weak a signal on its own.
    """

    sections = {section.name: section for section in location.sections if section.constants}
    module_names = {section.name for section in location.module_sections()}

    scores = _loader_candidates(bv, module_names)
    if not scores:
        return []

    loader = max(scores, key=lambda address: scores[address])
    pointer_size = bv.address_size or 8
    found: dict[str, ModuleConstants] = {}

    for call in iter_calls(bv):
        if len(call.params) != LOADER_PARAM_COUNT:
            continue

        if extract_address_from_expr(call.dest) != loader:
            continue

        name_address = extract_address_from_expr(call.params[2])
        if name_address is None:
            continue

        name = _read_cstring(bv, name_address)
        if name is None or name not in sections or name in found:
            continue

        base = extract_address_from_expr(call.params[1])
        if base is None or not _is_data_address(bv, base):
            continue

        found[name] = ModuleConstants(
            name=name,
            address=base,
            constants=sections[name].constants,
            pointer_size=pointer_size,
        )

    return list(found.values())


def _constant_text(constant: Constant | None) -> str | None:
    if constant is None:
        return None

    value = constant.value
    if isinstance(value, str) and value:
        return value

    return None


def resolve_slot(expression: Any, arrays: list[ModuleConstants]) -> tuple[ModuleConstants, Constant] | None:
    """Resolve a call argument to the constant slot it was loaded from."""

    address = extract_load_address(expression)
    if address is None:
        return None

    for array in arrays:
        constant = array.slot(address)
        if constant is not None:
            return array, constant

    return None


def _code_by_name(arrays: list[ModuleConstants], name: str, qualname: str | None) -> CodeObject | None:
    """Pair a recovered function with its code object using names alone.

    Argument 3 of ``Nuitka_Function_New`` is the code object, but on a large
    module Binary Ninja often cannot resolve which slot it came from even when
    argument 1 resolves cleanly -- on ``argparse`` only 10 of 145 do, leaving
    the rest with no Python declaration to show.  Every code object is still in
    the blob, so the pairing can be made without data flow.

    A code object stores only the *first* component of its qualname, which
    confirms the enclosing scope but cannot identify it, so a match counts only
    when exactly one candidate fits.  On ``argparse`` that pairs 139 of 145 and
    leaves 6 genuinely ambiguous rather than guessing at them.
    """

    wanted = qualname or name
    scope = wanted.split('.')[0]
    matches: list[CodeObject] = []

    for array in arrays:
        if array.is_global:
            continue

        for constant in array.constants:
            value = constant.value
            if isinstance(value, CodeObject) and value.name == name and value.qualname in (wanted, scope):
                matches.append(value)

    return matches[0] if len(matches) == 1 else None


def _slot_value(slots: list[Any], position: int) -> Constant | None:
    """Return the constant passed at *position* of ``Nuitka_Function_New``."""

    index = position - 1
    if 0 <= index < len(slots) and slots[index] is not None:
        return slots[index][1]

    return None


def _annotation_maps(arrays: list[ModuleConstants]) -> tuple[list[dict[str, str]], int]:
    """Decode every ``__annotate__`` constant, and say how many were tried.

    The count matters as much as the maps: a module carrying none at all and one
    whose every map failed to unmarshal are otherwise indistinguishable.
    """

    encoded = 0
    maps: list[dict[str, str]] = []

    for array in arrays:
        if array.is_global:
            continue

        for constant in array.constants:
            if constant.tag is BlobTag.BLOB_DATA and isinstance(constant.value, (bytes, bytearray)):
                encoded += 1
                decoded = decode_annotations(bytes(constant.value))
                if decoded:
                    maps.append(decoded)

    return maps, encoded


def _report_undecodable(bv: BinaryView, encoded: int) -> None:
    """Explain a clean sweep of failed unmarshals, which is rarely the binary's fault.

    ``marshal``'s format changes between CPython releases, so a code object
    written by the CPython the module was built for cannot be read by the
    CPython running Binary Ninja.  Every decode then fails identically and the
    module looks exactly like one carrying no annotations at all -- a long way
    to chase for what is a one-line version mismatch, and invisible otherwise,
    since :func:`blob.decode_annotations` reports a shape it *cannot* read the
    same way it reports one it does not recognise.
    """

    target = types_mapper.detect_python_version(bv)
    running = sys.version_info[:2]

    detail = ''
    if target != running:
        detail = (
            f'; it was built for CPython {target[0]}.{target[1]} and Binary Ninja is running '
            f'{running[0]}.{running[1]}, whose marshal cannot read the other'
        )

    log.log_warn(f"none of this module's {encoded} annotation constants could be decoded{detail}", _LOGGER)


def attach_annotations(
    bv: BinaryView, recovered: list[RecoveredFunction], arrays: list[ModuleConstants], allow_unmarshal: bool
) -> int:
    """Pair each decoded ``__annotate__`` map with the function it belongs to.

    Nothing in the marshalled code says which function it annotates -- its own
    qualname is just ``__annotate__`` -- so the pairing is made on parameter
    names: a map's keys, ``return`` aside, must all be parameters of the
    function.  That is not by itself decisive, since a return-only map fits
    every candidate, so this resolves by elimination and accepts a pairing only
    while exactly one candidate remains.  Whatever stays ambiguous is left
    unannotated rather than guessed at.

    Does nothing unless *allow_unmarshal* is set, since reading the maps means
    unmarshalling data from the binary under analysis.

    Reports how many maps were read and how many found a home, because every
    step here fails silently by design: a module with no annotations, one whose
    maps cannot be unmarshalled at all, and one whose maps stay ambiguous all
    produce the same empty result.
    """

    if not allow_unmarshal:
        return 0

    maps, encoded = _annotation_maps(arrays)

    if encoded and not maps:
        _report_undecodable(bv, encoded)

    read = len(maps)
    pending = [entry for entry in recovered if entry.annotated and entry.code is not None]
    attached = 0
    progress = True

    while progress and maps and pending:
        progress = False

        for mapping in list(maps):
            keys = set(mapping) - {'return'}
            candidates = [
                entry
                for entry in pending
                if entry.code is not None and keys <= {str(item) for item in entry.code.arg_names}
            ]

            if len(candidates) != 1:
                continue

            candidates[0].annotations = mapping
            pending.remove(candidates[0])
            maps.remove(mapping)
            attached += 1
            progress = True

    if encoded:
        log.log_info(f'annotations: {read}/{encoded} constants decoded, {attached} paired to a function', _LOGGER)

    return attached


def _doc_and_annotated(call: HighLevelILCall, slots: list[Any]) -> tuple[str | None, bool]:
    """Read the docstring argument, and whether annotations were passed at all.

    ``doc`` is a plain ``mod_consts`` slot.  ``annotations`` is not: it is the
    result of calling the module's ``__annotate__`` maker, so it never resolves
    to a constant.  NULL does resolve, to 0 -- which is what distinguishes a
    function with no annotations from one whose annotations we cannot name.
    """

    doc = _constant_text(_slot_value(slots, FUNCTION_NEW_DOC))

    annotated = False
    if len(call.params) > FUNCTION_NEW_ANNOTATIONS:
        annotated = extract_address_from_expr(call.params[FUNCTION_NEW_ANNOTATIONS]) != 0

    return doc, annotated


def _recover_one(
    bv: BinaryView, call: HighLevelILCall, arrays: list[ModuleConstants], fallback: str
) -> RecoveredFunction | None:
    """Turn one ``Nuitka_Function_New`` call into a recovered function."""

    implementation = extract_address_from_expr(call.params[0])
    if implementation is None or bv.get_function_at(implementation) is None:
        return None

    slots = [resolve_slot(parameter, arrays) for parameter in call.params[1:]]
    resolved = [slot for slot in slots if slot is not None]

    name = _constant_text(slots[0][1]) if slots[0] is not None else None
    if name is None:
        return None

    qualname = _constant_text(slots[1][1]) if len(slots) > 1 and slots[1] is not None else None
    code = next((constant.value for _, constant in resolved if isinstance(constant.value, CodeObject)), None)
    if code is None:
        code = _code_by_name(arrays, name, qualname)

    doc, annotated = _doc_and_annotated(call, slots)

    # Attribute the function to whichever module supplied one of its constants;
    # module-level names often come from the global array only.
    owner = next((array for array, _ in resolved if not array.is_global), None)

    return RecoveredFunction(
        address=implementation,
        name=name,
        module=owner.display_name if owner is not None else fallback,
        qualname=qualname,
        code=code,
        doc=doc,
        annotated=annotated,
    )


def find_functions(
    bv: BinaryView, arrays: list[ModuleConstants], allow_unmarshal: bool = False
) -> tuple[list[RecoveredFunction], set[int]]:
    """Match ``Nuitka_Function_New`` call sites to implementation addresses.

    The signature is ``(c_code, name, qualname, code_object, ...)`` on Python 3,
    so the name comes from argument 1 and the more specific qualified name, when
    the function is not module level, from argument 2.  Either may be served out
    of the shared ``global_constants`` array rather than the module's own.

    Also returns the functions these calls were made *from*: a module builds its
    functions in its module body, which is therefore also where its top-level
    code lives.
    """

    modules = [array for array in arrays if not array.is_global]
    fallback = modules[0].display_name if len(modules) == 1 else 'nuitka'
    recovered: dict[int, RecoveredFunction] = {}
    bodies: set[int] = set()

    for caller, call in iter_function_calls(bv):
        if len(call.params) < MIN_FUNCTION_NEW_PARAMS:
            continue

        entry = _recover_one(bv, call, arrays, fallback)
        if entry is not None:
            recovered[entry.address] = entry
            bodies.add(caller.start)

    entries = list(recovered.values())
    attach_annotations(bv, entries, arrays, allow_unmarshal)
    return entries, bodies


def _describe(constant: Constant, allow_unmarshal: bool) -> str:
    """Render a constant for a slot comment, unpacking annotations if allowed."""

    if allow_unmarshal and constant.tag is BlobTag.BLOB_DATA and isinstance(constant.value, (bytes, bytearray)):
        decoded = decode_annotations(bytes(constant.value))
        if decoded is not None:
            return f'__annotate__ {decoded}'

    return constant.describe(80)


def annotate_constants(bv: BinaryView, module: ModuleConstants, allow_unmarshal: bool = False) -> int:
    """Name and comment each slot of a constants array in the data view."""

    named = 0

    for index, constant in enumerate(module.constants):
        address = module.address + index * module.pointer_size
        name = f'{module.display_name}_{member_name(index, constant)}'

        try:
            bv.define_user_data_var(address, 'void*', name)
        except (ValueError, TypeError):
            continue

        bv.set_comment_at(address, f'{module.display_name}[{index}] = {_describe(constant, allow_unmarshal)}')
        named += 1

    return named


def apply_names(bv: BinaryView, recovered: list[RecoveredFunction]) -> int:
    """Rename, type and document the recovered implementations.

    Every implementation gets the same C prototype, and a comment carrying the
    Python declaration it was compiled from, so the decompiled body reads
    against the source it came from.
    """

    used: set[str] = set()
    renamed = 0
    prototype = types_mapper.nuitka_impl_prototype(bv)

    for entry in sorted(recovered, key=lambda item: item.address):
        function = bv.get_function_at(entry.address)
        if function is None:
            continue

        base = entry.qualname or entry.name
        name = f'{entry.module}.{base}'

        if name in used:
            name = f'{name}_{entry.address:x}'
        used.add(name)

        bv.define_user_symbol(Symbol(SymbolType.FunctionSymbol, entry.address, name))

        if prototype is not None:
            function.set_user_type(prototype)

        details: list[str] = []
        code = entry.code

        if code is not None:
            # The Python declaration first: it is what the reader is actually
            # looking for, and the C prototype is identical for every one of these.
            details.append(code.signature(base, entry.annotations))
            if entry.doc:
                details.append(f'    """{entry.doc.strip()}"""')
            details.append('')

        details.append(f'Nuitka implementation of {entry.module}.{base}')

        if code is not None:
            details.append(f'defined at line {code.line_number}')
            if code.free_vars:
                details.append(f'closes over: {", ".join(str(item) for item in code.free_vars)}')

        function.comment = '\n'.join(details)
        renamed += 1

    return renamed


def analyze(bv: BinaryView, location: BlobLocation, allow_unmarshal: bool = False) -> HlilResult:
    """Run the full behavioural pass against an already-located blob.

    *allow_unmarshal* opts in to reading PEP 649 annotations, which means
    unmarshalling code objects out of the binary; see
    :func:`blob.decode_annotations` for why that is off by default.
    """

    result = HlilResult()
    result.arrays = find_constant_arrays(bv, location)

    for array in result.arrays:
        result.slots_named += annotate_constants(bv, array, allow_unmarshal)

    result.functions, bodies = find_functions(bv, result.arrays, allow_unmarshal)
    result.bodies = sorted(bodies)
    result.renamed = apply_names(bv, result.functions)

    if result.renamed:
        # Applying a user type only schedules reanalysis.  Without this the
        # caller reads half-updated prototypes -- parameters still void* -- and
        # every caller's HLIL misses out on the argument types.
        bv.update_analysis_and_wait()

    return result
