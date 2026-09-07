"""Pure-python checks for the blob decoder, using Nuitka's own pickles as truth.

Runs without Binary Ninja and in well under a second::

    python tests/test_blob.py

``tests/test.py`` also runs these first, so a decoding regression is reported
before the multi-minute Binary Ninja passes start.
"""

from __future__ import annotations

import argparse
import collections
import sys
from typing import Any

import oracle
from oracle import Fixture, OracleUnavailable, canonical

blob = oracle.import_plugin('blob')
spec = oracle.import_plugin('spec')
stubs = oracle.import_plugin('stubs')

#: Tags the decoder knowingly parses without reconstructing a value: the
#: children are consumed so the stream stays in sync, but ``_MISSING`` is
#: stored because CPython builds the real object at load time.  A mismatch on
#: one of these is expected; a mismatch anywhere else is a bug.  Anything
#: listed here that *does* match is reported too, so the list cannot go stale.
KNOWN_UNSUPPORTED_TAGS = frozenset({'COMPLEX_SPECIAL', 'GENERIC_ALIAS', 'UNION_TYPE'})

#: What :func:`oracle.canonical` yields for a value the decoder left as
#: ``_MISSING``.
UNSUPPORTED = ('unsupported',)


def diff(actual: Any, expected: Any, path: str = '') -> list[tuple[str, str, Any]]:
    """Compare two canonical forms, separating known gaps from real mismatches.

    Returns ``(kind, path, expected)`` triples where *kind* is ``'gap'`` when
    the decoder simply did not reconstruct a value, and ``'mismatch'`` when it
    produced the wrong one.  Walking structurally matters because an
    unsupported value is usually nested inside a tuple rather than filling a
    slot on its own.
    """

    if actual == expected:
        return []

    if actual == UNSUPPORTED:
        return [('gap', path, expected)]

    if isinstance(actual, tuple) and isinstance(expected, tuple) and len(actual) == len(expected):
        found: list[tuple[str, str, Any]] = []
        for index, (left, right) in enumerate(zip(actual, expected)):
            found.extend(diff(left, right, f'{path}[{index}]'))
        if found:
            return found

    return [('mismatch', path, expected)]


class Checks:
    """Minimal assertion recorder; pytest is not available in this env."""

    def __init__(self) -> None:
        self.passed = 0
        self.failures: list[str] = []
        self.notes: list[str] = []

    def ok(self, condition: bool, message: str) -> bool:
        if condition:
            self.passed += 1
        else:
            self.failures.append(message)
        return condition

    def equal(self, actual: Any, expected: Any, message: str) -> bool:
        return self.ok(actual == expected, f'{message}: got {actual!r}, expected {expected!r}')

    def note(self, message: str) -> None:
        self.notes.append(message)

    def report(self, title: str) -> bool:
        for note in self.notes:
            print(f'  note: {note}')
        for failure in self.failures:
            print(f'  FAIL: {failure}')

        status = 'ok' if not self.failures else f'{len(self.failures)} FAILED'
        print(f'{title}: {self.passed} checks passed, {status}')
        return not self.failures


def check_spec_header(checks: Checks) -> None:
    """The baked-in tag numbers must still match the pinned Nuitka checkout.

    Nuitka renumbers these between releases; drift silently mis-parses every
    blob, so it has to fail the suite rather than merely log a warning.
    """

    if spec.find_spec_header() is None:
        checks.note('constants_blob_spec.h not found; tag numbers unverified')
        return

    checks.equal(spec.check_spec_header(), [], 'constants blob spec drift')


def check_manifest(checks: Checks, fixture: Fixture) -> list[Any]:
    """Section names, payload sizes and slot totals must match the manifest."""

    sections = blob.parse_blob(fixture.blob_bytes())
    manifest = fixture.manifest()

    checks.equal(
        sorted(section.name for section in sections),
        sorted(manifest),
        f'{fixture.name}: section names',
    )

    for section in sections:
        entry = manifest.get(section.name)
        if entry is None:
            continue
        checks.equal(
            section.payload_size,
            entry['blob_size'],
            f'{fixture.name}: section {section.name!r} payload size',
        )

    total = fixture.total_constants()
    if total is not None:
        checks.equal(
            sum(len(section.constants) for section in sections),
            total,
            f'{fixture.name}: total constant slots',
        )

    return sections


def check_constants(checks: Checks, fixture: Fixture, sections: list[Any]) -> None:
    """Every decoded constant must equal the object Nuitka pickled for it."""

    for section in sections:
        try:
            truth = fixture.truth(section.name)
        except OracleUnavailable as error:
            checks.note(f'{fixture.name}: {error}')
            return

        label = f'{fixture.name}[{section.name or "<global>"}]'
        if not checks.equal(len(section.constants), len(truth), f'{label}: constant count'):
            continue

        for index, (constant, expected) in enumerate(zip(section.constants, truth)):
            actual_value = canonical(constant.value)
            expected_value = canonical(expected)
            tag = constant.tag.name
            where = f'{label} slot {index} ({tag})'

            differences = diff(actual_value, expected_value)

            if not differences:
                checks.passed += 1
                if tag in KNOWN_UNSUPPORTED_TAGS:
                    checks.failures.append(f'{where}: now decodes correctly, drop it from KNOWN_UNSUPPORTED_TAGS')
                continue

            mismatches = [entry for entry in differences if entry[0] == 'mismatch']
            if mismatches:
                checks.failures.append(f'{where}: got {actual_value!r}, expected {expected_value!r}')
                continue

            # Only gaps left.  A whole-slot gap must name a tag we already know
            # about, otherwise the decoder has quietly stopped decoding something.
            if any(path == '' for _, path, _ in differences) and tag not in KNOWN_UNSUPPORTED_TAGS:
                checks.failures.append(
                    f'{where}: value not reconstructed; add the tag to KNOWN_UNSUPPORTED_TAGS or fix it'
                )
                continue

            for _, path, wanted in differences:
                checks.note(f'{where}{path}: known gap, not reconstructed (expected {wanted!r})')


def coverage(fixtures: list[Fixture]) -> tuple[set[str], set[str]]:
    """Return the blob tags and code-object flags the fixtures exercise.

    Coverage is the honest measure of what a fixture is worth here: the decoder
    dispatches on tag, and a code object's field *order* depends on its flag
    bits, so an unexercised flag is an unexercised branch of the trickiest
    parser in the project.
    """

    tags: set[str] = set()
    flags: set[str] = set()

    for fixture in fixtures:
        if not fixture.has_oracle():
            continue

        for section in blob.parse_blob(fixture.blob_bytes()):
            for constant in _walk(section.constants):
                tags.add(constant.tag.name)
                if isinstance(constant.value, blob.CodeObject):
                    flags |= {flag.name for flag in spec.CodeFlag if constant.value.flags & flag.value}

    return tags, flags


def _walk(constants: list[Any]) -> Any:
    for constant in constants:
        yield constant
        yield from _walk(constant.children)


def report_coverage(fixtures: list[Fixture]) -> None:
    """Print which tags and code flags the given fixtures reach."""

    tags, flags = coverage(fixtures)
    all_tags = {tag.name for tag in spec.BlobTag}
    all_flags = {flag.name for flag in spec.CodeFlag}

    print(f'blob tags:   {len(tags)}/{len(all_tags)}')
    print(f'  missing:   {", ".join(sorted(all_tags - tags)) or "none"}')
    print(f'code flags:  {len(flags)}/{len(all_flags)}')
    print(f'  missing:   {", ".join(sorted(all_flags - flags)) or "none"}')


def check_stubs(checks: Checks, fixture: Fixture, sections: list[Any]) -> None:
    """Every module's reconstructed stub must be valid, unambiguous Python.

    Compiling it is the real test: a mis-nested class emits ``class A.B:``,
    which is a syntax error, and a qualname handed to two code objects shows up
    as the same method declared twice.
    """

    for section in sections:
        if section.name in ('', '.bytecode'):
            continue

        entries = stubs.entries_from_section(section)
        text = stubs.render(section.name, entries)
        label = f'{fixture.name}[{section.name}]'

        try:
            compile(text, f'{section.name}.pyi', 'exec')
            checks.passed += 1
        except SyntaxError as error:
            checks.failures.append(f'{label}: stub is not valid python at line {error.lineno}: {error.msg}')

        counts = collections.Counter(entry.qualname for entry in entries if entry.emittable)
        checks.equal(
            sorted(name for name, count in counts.items() if count > 1),
            [],
            f'{label}: a qualname was assigned to more than one code object',
        )


def run(fixtures: list[Fixture] | None = None) -> Checks:
    """Run every pure-python check and return the accumulated result."""

    checks = Checks()
    check_spec_header(checks)

    if fixtures is None:
        fixtures = oracle.discover_fixtures()

    usable = [fixture for fixture in fixtures if fixture.has_oracle()]
    if not usable:
        checks.failures.append(
            'no fixture build directories found; run tests/build.sh to produce them '
            '(the .so alone is not enough, the .build/ tree is the oracle)'
        )
        return checks

    for fixture in usable:
        sections = check_manifest(checks, fixture)
        check_constants(checks, fixture, sections)
        check_stubs(checks, fixture, sections)

    tags, flags = coverage(usable)
    checks.note(f'{len(tags)}/{len(spec.BlobTag)} blob tags and {len(flags)}/{len(spec.CodeFlag)} code flags exercised')

    return checks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--coverage', action='store_true', help='report tag and code-flag coverage, then exit')
    arguments = parser.parse_args()

    fixtures = oracle.discover_fixtures() + oracle.discover_corpus()

    if arguments.coverage:
        report_coverage(fixtures)
        return 0

    return 0 if run(fixtures).report('blob oracle') else 1


if __name__ == '__main__':
    sys.exit(main())
