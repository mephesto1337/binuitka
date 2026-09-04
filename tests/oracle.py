"""Fixture discovery and ground-truth loading for the test suite.

A Nuitka build directory is an oracle for everything the plugin has to recover
by hand:

``blobs/__constant.bin``
    The exact byte stream the plugin hunts for inside the ``.so``.
``blobs/__constant.txt``
    A JSON manifest naming each blob section and giving its payload size.
``<stem>.const``
    A stream of concatenated pickles holding the *actual python objects*
    Nuitka serialised into that section.  Unpickling needs ``nuitka`` on the
    path, which ``resources/nuitka`` provides.

Comparing our decode against those pickles turns :mod:`binuitka.blob` into a
differentially tested component with no hand-written expectations to rot.

This module imports neither ``binaryninja`` nor ``binuitka``'s Binary Ninja
dependent halves, so it stays usable from a plain interpreter.
"""

from __future__ import annotations

import dataclasses
import importlib
import io
import json
import os
import pickle
import sys
import types
from typing import Any

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(TESTS_DIR)
SRC_DIR = os.path.join(ROOT_DIR, 'src')
GOLDEN_DIR = os.path.join(TESTS_DIR, 'golden')
NEGATIVE_DIR = os.path.join(TESTS_DIR, 'negative')
CORPUS_DIR = os.path.join(TESTS_DIR, 'corpus')
NUITKA_DIR = os.path.join(ROOT_DIR, 'resources', 'nuitka')


class OracleUnavailable(Exception):
    """Raised when ground truth cannot be loaded, e.g. no nuitka checkout."""


# --------------------------------------------------------------------------
# Importing the plugin out of the repository
# --------------------------------------------------------------------------


def _ensure_package() -> types.ModuleType:
    """Make ``src/`` importable as ``binuitka`` without running ``__init__``.

    ``binuitka/__init__.py`` imports ``binaryninja``, which the pure-python
    tests must not require.  Installing a bare package object with the right
    ``__path__`` lets ``binuitka.blob`` resolve its relative imports anyway.
    If a caller already imported the real package, that one wins.
    """

    existing = sys.modules.get('binuitka')
    if existing is not None:
        return existing

    package = types.ModuleType('binuitka')
    package.__path__ = [SRC_DIR]  # type: ignore[attr-defined]
    package.__package__ = 'binuitka'
    sys.modules['binuitka'] = package
    return package


def import_plugin(name: str) -> types.ModuleType:
    """Import ``binuitka.<name>`` from this repository's ``src`` directory."""

    _ensure_package()
    return importlib.import_module(f'binuitka.{name}')


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Fixture:
    """One compiled test module plus the build directory that explains it."""

    name: str
    directory: str
    library: str
    build_dir: str
    #: Set for a binary that is deliberately *not* a Nuitka build, and from
    #: which the plugin must therefore recover nothing.
    negative: bool = False
    #: Set for a large fixture kept for its constants blob alone.  The pickle
    #: oracle checks it in milliseconds; a full Binary Ninja pass over it costs
    #: minutes, so the analysis layer skips it unless asked (test.py --slow).
    blob_only: bool = False

    @property
    def blob_path(self) -> str:
        """The blob exactly as Nuitka emitted it."""

        return os.path.join(self.build_dir, 'blobs', '__constant.bin')

    @property
    def manifest_path(self) -> str:
        """JSON listing each section's blob name and payload size."""

        return os.path.join(self.build_dir, 'blobs', '__constant.txt')

    @property
    def golden_path(self) -> str:
        """Where this fixture's recorded analysis result lives."""

        return os.path.join(GOLDEN_DIR, f'{self.name}.json')

    def has_oracle(self) -> bool:
        """Whether the build directory survived and can be used as truth."""

        return os.path.isfile(self.blob_path) and os.path.isfile(self.manifest_path)

    def blob_bytes(self) -> bytes:
        with open(self.blob_path, 'rb') as handle:
            return handle.read()

    def manifest(self) -> dict[str, dict[str, Any]]:
        """Return the manifest keyed by *blob section name*.

        The file is keyed by ``.const`` file name instead, and carries a
        ``total`` scalar alongside the per-section objects.
        """

        with open(self.manifest_path, encoding='utf-8') as handle:
            raw = json.load(handle)

        sections = {}
        for stem, entry in raw.items():
            if isinstance(entry, dict):
                sections[entry['blob_name']] = dict(entry, stem=stem)

        return sections

    def total_constants(self) -> int | None:
        """The ``total`` slot count Nuitka recorded, if present."""

        with open(self.manifest_path, encoding='utf-8') as handle:
            return json.load(handle).get('total')

    def truth(self, section_name: str) -> list[Any]:
        """Unpickle the constants Nuitka serialised into *section_name*."""

        entry = self.manifest().get(section_name)
        if entry is None:
            raise OracleUnavailable(f'{self.name}: no manifest entry for section {section_name!r}')

        return load_const_stream(os.path.join(self.build_dir, entry['stem']))


def discover_fixtures(tests_dir: str = TESTS_DIR, blob_only: bool = False) -> list[Fixture]:
    """Find every compiled fixture under a directory.

    Keyed off the build directory rather than a hardcoded ABI tag, so a
    fixture rebuilt against another CPython is still picked up instead of
    silently vanishing from the run.
    """

    fixtures = []

    for entry in sorted(os.listdir(tests_dir)):
        directory = os.path.join(tests_dir, entry)
        if not os.path.isdir(directory) or entry in {'venv', 'golden', 'corpus', 'negative', '__pycache__'}:
            continue

        for item in sorted(os.listdir(directory)):
            if not item.endswith('.build'):
                continue

            name = item[: -len('.build')]
            libraries = [
                os.path.join(directory, candidate)
                for candidate in sorted(os.listdir(directory))
                if candidate.startswith(f'{name}.') and candidate.endswith('.so')
            ]
            if not libraries:
                continue

            fixtures.append(
                Fixture(
                    name=name,
                    directory=directory,
                    library=libraries[0],
                    build_dir=os.path.join(directory, item),
                    blob_only=blob_only,
                )
            )

    return fixtures


def discover_corpus(tests_dir: str = TESTS_DIR) -> list[Fixture]:
    """Find the large blob-only fixtures under ``tests/corpus/``.

    These are real stdlib modules compiled with Nuitka.  Two hand-written
    fixtures cover 13 of 39 blob tags and 3 of 17 code-object flags; the corpus
    takes that to 25 and 9, and it is the only thing here that exercises
    closures, generators, keyword-only and positional-only arguments, constant
    de-duplication (``PREVIOUS``) or a blob with more than three sections.

    They need no golden files: the ``.const`` pickles beside them *are* the
    expectation, so a corpus fixture costs nothing to maintain.
    """

    directory = os.path.join(tests_dir, 'corpus')
    if not os.path.isdir(directory):
        return []

    return discover_fixtures(directory, blob_only=True)


def discover_negative_fixtures(tests_dir: str = TESTS_DIR) -> list[Fixture]:
    """Find the binaries that must be recognised as *not* Nuitka builds.

    False positives are the worst failure mode here: the plugin rewrites names
    and types in place, so latching onto a lookalike corrupts an unrelated
    binary's analysis.  These fixtures have no build directory and so no
    oracle -- the expectation is simply that nothing is recovered.
    """

    directory = os.path.join(tests_dir, 'negative')
    if not os.path.isdir(directory):
        return []

    return [
        Fixture(
            name=os.path.basename(entry).split('.')[0],
            directory=directory,
            library=os.path.join(directory, entry),
            build_dir='',
            negative=True,
        )
        for entry in sorted(os.listdir(directory))
        if entry.endswith('.so')
    ]


# --------------------------------------------------------------------------
# Ground truth
# --------------------------------------------------------------------------


def load_const_stream(path: str) -> list[Any]:
    """Load the concatenated pickles Nuitka writes to a ``.const`` file."""

    if not os.path.isdir(NUITKA_DIR):
        raise OracleUnavailable(f'nuitka sources missing at {NUITKA_DIR}; run `git submodule update --init`')

    if NUITKA_DIR not in sys.path:
        sys.path.insert(0, NUITKA_DIR)

    try:
        with open(path, 'rb') as handle:
            stream = io.BytesIO(handle.read())
    except OSError as error:
        raise OracleUnavailable(f'cannot read {path}: {error}') from error

    size = len(stream.getbuffer())
    unpickler = pickle.Unpickler(stream)
    objects = []

    try:
        while stream.tell() < size:
            objects.append(unpickler.load())
    except ModuleNotFoundError as error:
        raise OracleUnavailable(f'cannot unpickle {path}: {error}') from error

    return objects


# --------------------------------------------------------------------------
# Canonicalisation
# --------------------------------------------------------------------------

_BLOB = import_plugin('blob')


def stored_qualname(qualname: str, name: str) -> str:
    """Reduce a full qualname to what a blob code object actually stores.

    ``_writeConstantValueCodeObject`` in
    ``nuitka/tools/data_composer/DataComposer.py`` writes::

        # Do not include the name part in the code object, saving
        # the repetition.
        code_object.getCodeObjectQualname().rsplit('.')[0]

    ``rsplit(".")`` has no maxsplit, so it splits on every dot and ``[0]`` is
    the *first* component rather than the enclosing scope the comment intends:
    ``HelpFormatter._Section.__init__`` is stored as ``HelpFormatter``, not
    ``HelpFormatter._Section``.  That is a quirk of Nuitka's writer, so the
    oracle has to model it rather than correct it.

    The flag is only set when the qualname differs from the name, so when they
    agree nothing is written and the decoder falls back to the name -- which
    must *not* be split, or a dotted module name like ``<module json.decoder>``
    gets truncated to ``<module json``.

    One-level nesting cannot tell the two readings apart, which is why this
    only shows up on fixtures with nested classes, closures or subpackages.
    The plugin does not depend on the stored value: it takes the real qualname
    from ``Nuitka_Function_New`` arg2.
    """

    if qualname == name:
        return name

    return qualname.split('.')[0]


def _canonical_code(value: Any, *, truth: bool) -> tuple[Any, ...]:
    """Reduce either flavour of code object to one comparable tuple."""

    if truth:
        free_vars = value.co_freevars
        return (
            'code',
            value.co_name,
            stored_qualname(value.co_qualname, value.co_name),
            value.line_number,
            value.co_argcount,
            value.co_kwonlyargcount,
            value.co_posonlyargcount,
            tuple(value.co_varnames),
            tuple(free_vars) if free_vars else (),
        )

    return (
        'code',
        value.name,
        value.qualname,
        value.line_number,
        value.arg_count,
        value.kw_only_count,
        value.pos_only_count,
        tuple(value.arg_names),
        tuple(value.free_vars) if value.free_vars else (),
    )


def canonical(value: Any) -> Any:
    """Reduce a decoded constant to a form comparable across both vocabularies.

    Accepts values from :mod:`binuitka.blob` (``_Set``, ``_Builtin``, our
    ``CodeObject``) and from Nuitka's pickles (real ``set``, real classes,
    ``CodeObjectSpec``, ``BlobData``) and maps both onto the same tuples.
    """

    if value is _BLOB._MISSING:  # pylint: disable=protected-access
        return ('unsupported',)

    if value is None:
        return ('none',)

    if isinstance(value, bool):
        return ('bool', value)

    if isinstance(value, int):
        return ('int', value)

    # repr keeps -0.0, nan and inf distinguishable, which is the whole point of
    # the FLOAT_SPECIAL tag.
    if isinstance(value, float):
        return ('float', repr(value))

    if isinstance(value, complex):
        return ('complex', repr(value))

    if isinstance(value, str):
        return ('str', value)

    if isinstance(value, bytearray):
        return ('bytearray', bytes(value))

    if isinstance(value, bytes):
        return ('bytes', value)

    if isinstance(value, tuple):
        return ('tuple', tuple(canonical(item) for item in value))

    if isinstance(value, list):
        return ('list', tuple(canonical(item) for item in value))

    if isinstance(value, (set, frozenset)):
        kind = 'frozenset' if isinstance(value, frozenset) else 'set'
        return (kind, _sorted_items(value))

    if isinstance(value, _BLOB._Set):  # pylint: disable=protected-access
        return ('frozenset' if value.frozen else 'set', _sorted_items(value.values))

    if isinstance(value, dict):
        return ('dict', tuple((canonical(key), canonical(item)) for key, item in value.items()))

    if isinstance(value, range):
        return ('range', value.start, value.stop, value.step)

    if isinstance(value, slice):
        return ('slice', canonical(value.start), canonical(value.stop), canonical(value.step))

    if isinstance(value, _BLOB._Builtin):  # pylint: disable=protected-access
        return ('builtin', value.name)

    if isinstance(value, type):
        return ('builtin', value.__name__)

    if isinstance(value, _BLOB.CodeObject):
        return _canonical_code(value, truth=False)

    if type(value).__name__ == 'CodeObjectSpec':
        return _canonical_code(value, truth=True)

    if type(value).__name__ == 'BlobData':
        return ('bytes', value.getData())

    # Nuitka's pickle transport types for values CPython builds at load time.
    # Reducing them to their operands documents what a future decoder fix has
    # to produce; see KNOWN_UNSUPPORTED_TAGS in test_blob.py.
    if type(value).__name__ == 'BuiltinGenericAliasValue':
        return ('generic_alias', canonical(value.origin), tuple(canonical(item) for item in value.args))

    if type(value).__name__ == 'BuiltinUnionTypeValue':
        return ('union', _sorted_items(value.args))

    if type(value).__name__ == 'BuiltinSpecialValue':
        return ('special', canonical(value.value))

    # Deliberately the type name and not repr(): repr on an unknown object
    # tends to embed its address, which would make comparisons unrepeatable.
    return ('other', type(value).__name__)


def _sorted_items(values: Any) -> tuple[Any, ...]:
    """Canonicalise set members into a stable order.

    Nuitka's pickle yields a real ``set`` whose iteration order is arbitrary,
    while the blob preserves emission order, so neither side can be trusted to
    agree without sorting.  ``repr`` as the key avoids comparing tuples of
    mixed types.
    """

    return tuple(sorted((canonical(item) for item in values), key=repr))
