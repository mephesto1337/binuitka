"""Inject CPython and Nuitka C-API types into a Binary Ninja database.

Binary Ninja's type parser is clang based but is not given a compiler's default
include paths, so ``Python.h`` only parses once both the CPython headers and
clang's own builtin headers (``stddef.h``, ``limits.h``, ...) are on the include
path.  Finding those two directories is most of what this module does.
"""

from __future__ import annotations

import dataclasses
import glob
import os
import re
import subprocess
import sys
import sysconfig
from collections.abc import Mapping
from typing import Any, Final

import binaryninja
from binaryninja import BinaryView, StructureBuilder, Type

#: Nuitka's own function object, from ``nuitka/build/include/nuitka/compiled_function.h``.
#: Injected unconditionally so the HLIL pass has something to type against even
#: when no CPython headers are installed.
NUITKA_FUNCTION_TYPE: Final = 'Nuitka_FunctionObject'

#: ``Nuitka_Function_New()`` on Python 3; the first argument is the C
#: implementation and the second the ``mod_consts`` entry holding its name.
NUITKA_FUNCTION_NEW: Final = 'Nuitka_Function_New'

#: Every compiled function implementation shares one signature.  Confirmed
#: against the generated ``module.<name>.c`` of each fixture -- all 145 impls
#: in ``argparse`` declare exactly this, and Nuitka emits no other shape for
#: the target of ``Nuitka_Function_New``.  Generators and coroutines differ
#: only in what the body does, not in the implementation's prototype.
NUITKA_IMPL_SIGNATURE: Final = (
    'PyObject *impl(PyThreadState *tstate, struct Nuitka_FunctionObject const *self, PyObject **python_pars)'
)


@dataclasses.dataclass
class TypeImportResult:
    """What a call to :func:`inject_types` managed to apply."""

    header: str | None = None
    types: int = 0
    functions: int = 0
    variables: int = 0
    applied_functions: int = 0
    applied_variables: int = 0
    error: str | None = None


def find_python_headers() -> list[str]:
    """Return candidate directories containing ``Python.h``, best first."""

    candidates: list[str] = []

    for key in ('include', 'platinclude'):
        path = sysconfig.get_paths().get(key)
        if path:
            candidates.append(path)

    # A Nuitka build targets the interpreter it was built with, which is not
    # necessarily the one hosting Binary Ninja; offer the system ones too.
    candidates.extend(sorted(glob.glob('/usr/include/python3.*'), reverse=True))
    candidates.extend(sorted(glob.glob('/usr/local/include/python3.*'), reverse=True))

    seen: set[str] = set()
    found = []

    for candidate in candidates:
        resolved = os.path.normpath(candidate)
        if resolved in seen:
            continue

        seen.add(resolved)
        if os.path.isfile(os.path.join(resolved, 'Python.h')):
            found.append(resolved)

    return found


def find_clang_builtin_headers() -> list[str]:
    """Return directories holding clang builtin headers, best first.

    Without these, ``#include <limits.h>`` fails: the C library's ``limits.h``
    defers to the compiler's own copy, which is not on the default search path
    of Binary Ninja's embedded parser.  The headers Binary Ninja ships come
    first because they match the version of clang it actually embeds; a newer
    system clang can emit ``stdint.h`` that the embedded parser rejects.
    """

    install = os.path.dirname(os.path.dirname(os.path.dirname(binaryninja.__file__)))
    candidates = [os.path.join(install, 'clang', 'include')]

    try:
        resource_dir = subprocess.run(
            ['clang', '-print-resource-dir'],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        resource_dir = ''

    if resource_dir:
        candidates.append(os.path.join(resource_dir, 'include'))

    candidates.extend(sorted(glob.glob('/usr/lib/clang/*/include'), reverse=True))
    candidates.extend(sorted(glob.glob('/usr/lib64/clang/*/include'), reverse=True))

    seen: set[str] = set()
    found = []

    for candidate in candidates:
        resolved = os.path.normpath(candidate)
        if resolved in seen:
            continue

        seen.add(resolved)
        if os.path.isfile(os.path.join(resolved, 'stddef.h')):
            found.append(resolved)

    return found


def build_parse_options(header_dir: str, builtin_dir: str | None = None) -> list[str]:
    """Assemble the clang options needed to parse ``Python.h``."""

    options = [f'-I{header_dir}']

    if builtin_dir is not None:
        options.append(f'-I{builtin_dir}')

    # Nuitka modules are compiled without the debug allocator; matching that
    # keeps the object layouts in sync with what is actually in the binary.
    options.append('-DNDEBUG')

    return options


def detect_python_version(bv: BinaryView) -> tuple[int, int]:
    """Work out which CPython a Nuitka binary was built against.

    Extension modules carry the ABI tag in their filename, which is the most
    direct evidence available; a linked ``libpython`` is the next best.  The
    interpreter running Binary Ninja is only a last resort.
    """

    name = os.path.basename(bv.file.original_filename or '')
    tagged = re.search(r'cpython-3(\d\d)', name)
    if tagged is not None:
        return 3, int(tagged.group(1))

    for symbol_name in _library_names(bv):
        linked = re.search(r'libpython3\.(\d+)', symbol_name)
        if linked is not None:
            return 3, int(linked.group(1))

    return sys.version_info[:2]


def _library_names(bv: BinaryView) -> list[str]:
    try:
        libraries = bv.get_metadata('Libraries')
    except KeyError:
        libraries = None

    if isinstance(libraries, list):
        return [str(entry) for entry in libraries]

    return []


def _function_object_fields(version: tuple[int, int]) -> list[tuple[str, str]]:
    """The members of ``struct Nuitka_FunctionObject`` for *version*.

    Mirrors ``nuitka/build/include/nuitka/compiled_function.h``, including its
    version guards; the field order is what makes the offsets meaningful.
    """

    fields: list[tuple[str, str]] = [
        ('object', 'ob_base'),
        ('pointer', 'm_name'),
        ('pointer', 'm_module'),
        ('pointer', 'm_doc'),
        ('pointer', 'm_code_object'),
        ('ssize', 'm_args_overall_count'),
        ('ssize', 'm_args_positional_count'),
        ('ssize', 'm_args_keywords_count'),
        ('bool', 'm_args_simple'),
        ('ssize', 'm_args_star_list_index'),
        ('ssize', 'm_args_star_dict_index'),
    ]

    if version >= (3, 8):
        fields.append(('ssize', 'm_args_pos_only_count'))

    fields.append(('pointer', 'm_varnames'))
    fields.append(('pointer', 'm_c_code'))

    if version >= (3, 8):
        fields.append(('pointer', 'm_vectorcall'))

    fields.extend(
        [
            ('pointer', 'm_dict'),
            ('pointer', 'm_weakrefs'),
            ('pointer', 'm_defaults'),
            ('ssize', 'm_defaults_given'),
        ]
    )

    if version >= (3, 0):
        fields.append(('pointer', 'm_kwdefaults'))
        fields.append(('pointer', 'm_annotations'))

    if version >= (3, 14):
        fields.append(('pointer', 'm_annotate'))

    if version >= (3, 0):
        fields.append(('pointer', 'm_qualname'))

    if version >= (3, 12):
        fields.append(('pointer', 'm_type_params'))

    fields.extend(
        [
            ('pointer', 'm_constant_return_value'),
            ('long', 'm_counter'),
            ('ssize', 'm_closure_given'),
            ('pointer', 'm_closure'),
        ]
    )

    return fields


def inject_nuitka_types(bv: BinaryView, version: tuple[int, int] | None = None) -> None:
    """Define the Nuitka structures the later passes rely on."""

    if bv.get_type_by_name(NUITKA_FUNCTION_TYPE) is not None:
        return

    if version is None:
        version = detect_python_version(bv)

    width = bv.address_size or 8
    pointer = Type.pointer_of_width(width, Type.void())
    ssize = Type.int(width, True)

    kinds = {
        # PyObject_VAR_HEAD: ob_refcnt, ob_type and ob_size.
        'object': Type.array(Type.char(), width * 3),
        'pointer': pointer,
        'ssize': ssize,
        'long': ssize,
        'bool': Type.bool(),
    }

    builder = StructureBuilder.create()

    for kind, name in _function_object_fields(version):
        builder.append(kinds[kind], name)

    bv.define_user_type(NUITKA_FUNCTION_TYPE, builder.immutable_copy())


def nuitka_impl_prototype(bv: BinaryView) -> Type | None:
    """Return the C prototype shared by every compiled function implementation.

    Parsed rather than assembled by hand so it resolves against the
    ``PyObject`` and ``PyThreadState`` definitions already injected into *bv*.
    Returns ``None`` when those are missing -- a prototype naming types the
    view does not know is worse than leaving the function untyped.
    """

    try:
        prototype, _ = bv.parse_type_string(NUITKA_IMPL_SIGNATURE)
    except (SyntaxError, ValueError, TypeError):
        return None

    return prototype


def _iter_symbol_names(bv: BinaryView) -> dict[str, list[int]]:
    """Map symbol name to the addresses carrying it.

    Imports show up under a few different symbol kinds depending on how the
    module was linked, so collect them all rather than guessing.
    """

    names: dict[str, list[int]] = {}

    for symbol_list in bv.symbols.values():
        for symbol in symbol_list:
            names.setdefault(symbol.short_name, []).append(symbol.address)
            if symbol.raw_name != symbol.short_name:
                names.setdefault(symbol.raw_name, []).append(symbol.address)

    return names


def _apply_functions(bv: BinaryView, functions: Mapping[Any, Any], symbols: dict[str, list[int]]) -> int:
    """Bind parsed prototypes onto the matching imported functions."""

    applied = 0

    for name, prototype in functions.items():
        for address in symbols.get(str(name), ()):
            function = bv.get_function_at(address)
            if function is None:
                continue

            function.set_user_type(prototype)
            applied += 1

    return applied


def _apply_variables(bv: BinaryView, variables: Mapping[Any, Any], symbols: dict[str, list[int]]) -> int:
    """Type the extern globals, most usefully the CPython type objects."""

    applied = 0

    for name, variable_type in variables.items():
        for address in symbols.get(str(name), ()):
            if bv.get_function_at(address) is not None:
                continue

            bv.define_user_data_var(address, variable_type)
            applied += 1

    return applied


def inject_types(bv: BinaryView, header_dir: str | None = None) -> TypeImportResult:
    """Parse ``Python.h`` and apply the result to *bv*.

    Types are always registered; prototypes and globals are additionally bound
    to any matching PLT import or data symbol.
    """

    inject_nuitka_types(bv)

    result = TypeImportResult()

    directories = [header_dir] if header_dir else find_python_headers()
    if not directories:
        result.error = 'no Python.h found; install the Python development headers'
        return result

    errors = []
    # Mixing include directories from two clang versions breaks the parse, so
    # each builtin directory is tried on its own rather than all at once.
    builtin_dirs: list[str | None] = [*find_clang_builtin_headers(), None]
    parsed = None

    for directory in directories:
        header = os.path.join(directory, 'Python.h')

        for builtin_dir in builtin_dirs:
            try:
                parsed = bv.parse_types_from_string(
                    f'#include "{header}"',
                    options=build_parse_options(directory, builtin_dir),
                )
            except SyntaxError as failure:
                errors.append(f'{header} (builtins: {builtin_dir}): {failure}')
                continue

            result.header = header
            break

        if parsed is not None:
            break

    if parsed is None:
        result.error = '; '.join(errors) or 'Python.h could not be parsed'
        return result

    for name, type_object in parsed.types.items():
        bv.define_user_type(name, type_object)

    result.types = len(parsed.types)
    result.functions = len(parsed.functions)
    result.variables = len(parsed.variables)

    symbols = _iter_symbol_names(bv)
    result.applied_functions = _apply_functions(bv, parsed.functions, symbols)
    result.applied_variables = _apply_variables(bv, parsed.variables, symbols)

    return result


def default_header_directory() -> str | None:
    """The header directory :func:`inject_types` would pick on its own."""

    directories = find_python_headers()
    return directories[0] if directories else None
