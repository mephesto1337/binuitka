"""Regression harness for the Binuitka plugin.

    python tests/test.py                 # everything
    python tests/test.py --only hello    # one fixture
    python tests/test.py --update-golden # re-record expectations

The previous version of this file only called ``task.join()``.  Because
``NuitkaAnalysis.run`` deliberately swallows exceptions so a plugin cannot take
Binary Ninja's analysis thread down with it, that harness exited 0 no matter
what the analysis did -- including doing nothing at all.  Everything here
exists to make a failure actually fail:

* the pure-python blob checks run first, so a decoding regression is reported
  in under a second instead of after several minutes of analysis;
* ``task.error`` is inspected, and the Binary Ninja log is captured and scanned
  for error records;
* what the analysis recovered is compared against ``tests/golden/<name>.json``
  rather than against prose in CLAUDE.md.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import oracle
import test_blob
from oracle import Fixture

#: Snapshot keys compared as lower bounds instead of exact matches: they count
#: what could be pulled out of the *local* Python.h, so they legitimately move
#: with the installed CPython headers and Binary Ninja version.
LOWER_BOUND_KEYS = frozenset({'types'})


def load_plugin() -> Any:
    """Import ``src/`` as ``binuitka``, bypassing the plugin-directory symlink.

    Going through ``~/.binaryninja/plugins`` means testing whatever that
    symlink happens to point at.  Loading straight out of the repository makes
    it unambiguous that this checkout is what ran.
    """

    init = os.path.join(oracle.SRC_DIR, '__init__.py')
    spec = importlib.util.spec_from_file_location('binuitka', init, submodule_search_locations=[oracle.SRC_DIR])
    if spec is None or spec.loader is None:
        raise RuntimeError(f'cannot load the plugin from {init}')

    module = importlib.util.module_from_spec(spec)
    sys.modules['binuitka'] = module
    spec.loader.exec_module(module)
    return module


def snapshot(fixture: Fixture, task: Any) -> dict[str, Any]:
    """Reduce an analysis run to the JSON we compare against the golden file."""

    result: dict[str, Any] = {'fixture': fixture.name}

    location = task.location
    if location is None:
        result['blob'] = None
    else:
        result['blob'] = {
            'address': hex(location.address),
            'size': location.size,
            'sections': [
                {
                    'name': section.name,
                    'payload_size': section.payload_size,
                    'constants': len(section.constants),
                }
                for section in location.sections
            ],
        }

    recovery = task.result
    if recovery is None:
        result['arrays'] = None
        result['functions'] = None
    else:
        result['arrays'] = [
            {'name': array.display_name, 'address': hex(array.address), 'constants': len(array.constants)}
            for array in sorted(recovery.arrays, key=lambda item: item.address)
        ]
        result['functions'] = [
            {
                'address': hex(entry.address),
                'name': f'{entry.module}.{entry.qualname or entry.name}',
                'signature': _signature(entry),
                'doc': entry.doc,
                'annotations': entry.annotations,
            }
            for entry in sorted(recovery.functions, key=lambda item: item.address)
        ]
        # One prototype is shared by every implementation, so a set of size
        # other than one means the typing pass regressed.
        result['prototypes'] = sorted(
            {str(function.type) for function in _recovered_functions(task.bv, recovery.functions)}
        )
        result['renamed'] = recovery.renamed
        result['slots_named'] = recovery.slots_named

    result['stubs'] = task.stubs

    types = task.types
    if types is not None and types.error is None:
        result['types'] = {
            'types': types.types,
            'functions': types.applied_functions,
            'variables': types.applied_variables,
        }

    return result


def _signature(entry: Any) -> str | None:
    """The Python declaration the implementation was compiled from."""

    if entry.code is None:
        return None

    return entry.code.signature(entry.qualname or entry.name, entry.annotations)


def _recovered_functions(bv: Any, entries: list[Any]) -> list[Any]:
    found = (bv.get_function_at(entry.address) for entry in entries)
    return [function for function in found if function is not None]


def compare(actual: Any, expected: Any, path: str, failures: list[str], lower_bound: bool = False) -> None:
    """Structurally diff a snapshot against its golden, reporting leaf paths."""

    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in sorted(set(expected) | set(actual)):
            compare(
                actual.get(key, '<missing>'),
                expected.get(key, '<missing>'),
                f'{path}.{key}' if path else key,
                failures,
                lower_bound or key in LOWER_BOUND_KEYS,
            )
        return

    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            failures.append(
                f'{path}: got {len(actual)} entries, expected {len(expected)}'
                f'\n    got:      {actual}\n    expected: {expected}'
            )
            return
        for index, (left, right) in enumerate(zip(actual, expected)):
            compare(left, right, f'{path}[{index}]', failures, lower_bound)
        return

    if lower_bound and isinstance(actual, int) and isinstance(expected, int):
        if actual < expected:
            failures.append(f'{path}: got {actual}, expected at least {expected}')
        return

    if actual != expected:
        failures.append(f'{path}: got {actual!r}, expected {expected!r}')


def check_blob_matches_oracle(fixture: Fixture, task: Any, checks: test_blob.Checks) -> None:
    """The bytes found in the binary must be the bytes Nuitka emitted.

    This isolates blob *location* from blob *decoding*: if the extractor latched
    onto a lookalike in rodata, this fails even when the decode looks sane.
    """

    if not fixture.has_oracle() or task.location is None:
        return

    expected = fixture.blob_bytes()
    found = task.location.data[: task.location.size]

    checks.equal(task.location.size, len(expected), f'{fixture.name}: blob size vs {fixture.blob_path}')
    checks.ok(found == expected[: len(found)], f'{fixture.name}: blob bytes differ from the ones Nuitka emitted')


def check_recovered_nothing(fixture: Fixture, task: Any, checks: test_blob.Checks) -> None:
    """A non-Nuitka binary must come back empty, not merely without crashing.

    ``tests/negative/plain_ext.c`` deliberately embeds two ".bytecode\0"
    decoys, including one followed by a well formed section and a section named
    "" -- so passing this needs the scanner to actually decode each candidate
    rather than trust the anchor.  Type injection still runs and is expected to.
    """

    checks.ok(task.location is None, f'{fixture.name}: found a constants blob in a non-Nuitka binary')

    recovery = task.result
    if recovery is None:
        checks.passed += 1
        return

    checks.equal(list(recovery.functions), [], f'{fixture.name}: renamed functions in a non-Nuitka binary')
    checks.equal(recovery.renamed, 0, f'{fixture.name}: renamed count')
    checks.equal(recovery.slots_named, 0, f'{fixture.name}: named constant slots')


def run_fixture(binuitka: Any, fixture: Fixture, checks: test_blob.Checks, update: bool) -> None:
    """Analyse one fixture and compare the outcome against its golden file."""

    import binaryninja  # imported late so --help stays fast

    print(f'  loading {os.path.relpath(fixture.library, oracle.ROOT_DIR)}')
    with binaryninja.load(fixture.library, update_analysis=True) as view:
        # Opt in explicitly rather than by writing the binuitka.decodeAnnotations
        # setting: Binary Ninja persists setting writes to the user's
        # ~/.binaryninja/settings.json, which a test run must not touch.
        task = binuitka.start_analysis(view, allow_unmarshal=True)
        task.join()

        if not checks.ok(task.error is None, f'{fixture.name}: analysis raised\n{task.error}'):
            return

        if fixture.negative:
            check_recovered_nothing(fixture, task, checks)
            return

        check_blob_matches_oracle(fixture, task, checks)
        actual = snapshot(fixture, task)

    if update:
        os.makedirs(oracle.GOLDEN_DIR, exist_ok=True)
        with open(fixture.golden_path, 'w', encoding='utf-8') as handle:
            json.dump(actual, handle, indent=2)
            handle.write('\n')
        print(f'  recorded {os.path.relpath(fixture.golden_path, oracle.ROOT_DIR)}')
        return

    if not os.path.isfile(fixture.golden_path):
        checks.failures.append(
            f'{fixture.name}: no golden file at {fixture.golden_path}; run `python tests/test.py --update-golden`'
        )
        return

    with open(fixture.golden_path, encoding='utf-8') as handle:
        expected = json.load(handle)

    failures: list[str] = []
    compare(actual, expected, '', failures)

    for failure in failures:
        checks.failures.append(f'{fixture.name}: {failure}')

    if not failures:
        checks.passed += 1


def check_unmarshal_default_off(binuitka: Any, checks: test_blob.Checks) -> None:
    """Reading annotations must stay opt-in.

    It unmarshals a code object out of the binary under analysis, and marshal
    is not hardened against malformed input, so the default has to be off.
    """

    import binaryninja

    checks.equal(
        binaryninja.Settings().get_bool(binuitka.SETTING_DECODE_ANNOTATIONS),
        False,
        'binuitka.decodeAnnotations must default to off',
    )


def scan_log(path: str, checks: test_blob.Checks) -> None:
    """Fail on any error record the plugin logged during the run.

    Binary Ninja's logger is not attached to stdout, so without this the only
    evidence of a caught-and-logged failure disappears.
    """

    if not os.path.isfile(path):
        return

    # Binary Ninja tags each record as "[<ids> <component>  <level>] message".
    with open(path, encoding='utf-8', errors='replace') as handle:
        errors = [line.rstrip() for line in handle if ' error]' in line]

    for line in errors[:20]:
        checks.failures.append(f'error logged: {line}')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', metavar='NAME', help='run a single fixture by name')
    parser.add_argument('--update-golden', action='store_true', help='re-record the expected results')
    parser.add_argument('--skip-blob', action='store_true', help='skip the pure-python blob checks')
    parser.add_argument(
        '--slow',
        action='store_true',
        help='also run Binary Ninja over the corpus fixtures (minutes each)',
    )
    arguments = parser.parse_args()

    fixtures = oracle.discover_fixtures() + oracle.discover_negative_fixtures() + oracle.discover_corpus()
    if arguments.only:
        fixtures = [fixture for fixture in fixtures if fixture.name == arguments.only]

    if not fixtures:
        target = f' matching {arguments.only!r}' if arguments.only else ''
        print(f'no fixtures found{target}; run tests/build.sh', file=sys.stderr)
        return 1

    def label(fixture: Fixture) -> str:
        if fixture.negative:
            return f'{fixture.name} (negative)'
        if fixture.blob_only:
            return f'{fixture.name} (blob only)'
        return fixture.name

    print(f'fixtures: {", ".join(label(fixture) for fixture in fixtures)}')

    ok = True
    if not arguments.skip_blob:
        positive = [fixture for fixture in fixtures if not fixture.negative]
        ok = test_blob.run(positive).report('blob oracle') and ok

    binuitka = load_plugin()

    import binaryninja

    log_path = os.path.join(oracle.TESTS_DIR, 'binuitka.log')
    binaryninja.log.log_to_file(binaryninja.LogLevel.InfoLog, log_path)
    # The file keeps everything; stdout stays quiet enough to read, since the
    # core emits unrelated warnings while loading a stripped .so.
    binaryninja.log.log_to_stdout(binaryninja.LogLevel.ErrorLog)

    checks = test_blob.Checks()
    check_unmarshal_default_off(binuitka, checks)

    for fixture in fixtures:
        # Corpus fixtures are megabyte-scale; a full analysis pass over one
        # costs minutes and tells us little the blob oracle has not already
        # checked far more thoroughly.
        if fixture.blob_only and not (arguments.slow or arguments.only):
            continue
        run_fixture(binuitka, fixture, checks, arguments.update_golden)

    if not arguments.update_golden:
        scan_log(log_path, checks)

    print(f'log written to {os.path.relpath(log_path, oracle.ROOT_DIR)}')
    return 0 if checks.report('analysis') and ok else 1


if __name__ == '__main__':
    sys.exit(main())
