"""Binuitka - a Binary Ninja plugin for reverse engineering Nuitka builds.

Running the analysis injects the CPython and Nuitka C-API types, decodes
Nuitka's serialised constants blob, and then uses HLIL behaviour to rename the
stripped C implementations back to their Python names.
"""

from __future__ import annotations

import json
import os
import traceback
from typing import Final

from binaryninja import BackgroundTaskThread, BinaryView, PluginCommand, Settings, interaction, log

from . import calls, extractor, hlil, spec, stubs, types_mapper, version

__all__ = ['NuitkaAnalysis', 'start_analysis']

_LOGGER = 'Binuitka'

#: Recovering PEP 649 annotations means unmarshalling a code object taken from
#: the binary under analysis.  ``marshal`` is explicitly not hardened against
#: malformed input, so a crafted file could crash Binary Ninja in a way no
#: ``except`` can catch.  Off unless the user asks for it.
SETTING_DECODE_ANNOTATIONS: Final = 'binuitka.decodeAnnotations'


def _register_settings() -> None:
    """Declare the plugin's settings once, at import time.

    Registration only describes the schema; it writes no value, so it leaves
    ``~/.binaryninja/settings.json`` alone.
    """

    settings = Settings()
    if settings.contains(SETTING_DECODE_ANNOTATIONS):
        return

    settings.register_group('binuitka', 'Binuitka')
    settings.register_setting(
        SETTING_DECODE_ANNOTATIONS,
        json.dumps(
            {
                'title': 'Decode Python annotations',
                'type': 'boolean',
                'default': False,
                'description': (
                    'Recover PEP 649 annotations by unmarshalling __annotate__ code objects out '
                    "of the binary. Python's marshal module is not hardened against malformed "
                    'input, so a crafted binary could crash Binary Ninja. The recovered bytecode '
                    'is never executed.'
                ),
            }
        ),
    )


def _annotations_enabled(bv: BinaryView) -> bool:
    """Whether the user has opted in to unmarshalling this binary's data."""

    try:
        return Settings().get_bool(SETTING_DECODE_ANNOTATIONS, bv)
    except (RuntimeError, ValueError, TypeError):
        return False


class NuitkaAnalysis(BackgroundTaskThread):  # pylint: disable=too-many-instance-attributes
    """Runs the three recovery passes, reporting progress as it goes."""

    def __init__(self, bv: BinaryView, allow_unmarshal: bool | None = None, stub_directory: str | None = None) -> None:
        super().__init__('Binuitka: analysing Nuitka binary', can_cancel=True)
        self.bv = bv
        #: Resolved from the ``binuitka.decodeAnnotations`` setting unless the
        #: caller passed an explicit choice.
        self.allow_unmarshal = _annotations_enabled(bv) if allow_unmarshal is None else allow_unmarshal
        #: When set, each recovered module's stub is written here as ``<name>.pyi``.
        self.stub_directory = stub_directory
        #: Nuitka version the module was built with, when it can be read.
        self.version: version.NuitkaVersion | None = None
        self.location: extractor.BlobLocation | None = None
        self.types: types_mapper.TypeImportResult | None = None
        self.result: hlil.HlilResult | None = None
        #: Reconstructed ``.pyi`` text, keyed by module name.
        self.stubs: dict[str, str] = {}
        #: Traceback of whatever killed the run, so callers can tell a failed
        #: analysis from one that simply found nothing.  ``run()`` deliberately
        #: swallows the exception, which otherwise makes failure invisible.
        self.error: str | None = None

    def run(self) -> None:
        try:
            self._run()
        # A plugin must never take the analysis thread down with it.
        except Exception:  # noqa: BLE001  # pylint: disable=broad-exception-caught
            self.error = traceback.format_exc()
            log.log_error(f'Binuitka failed:\n{self.error}', _LOGGER)
            self.progress = 'Binuitka: failed'

    def _run(self) -> None:
        for mismatch in spec.check_spec_header():
            log.log_warn(f'constants blob spec drift: {mismatch}', _LOGGER)

        self.progress = 'Binuitka: detecting Nuitka version'
        self._report_version()

        self.progress = 'Binuitka: injecting Python types'
        self.types = types_mapper.inject_types(self.bv)
        self._report_types(self.types)

        if self.cancelled:
            return

        self.progress = 'Binuitka: locating constants blob'
        self.location = extractor.find_constant_blob(self.bv)

        if self.location is None:
            log.log_warn('no Nuitka constants blob found; is this a Nuitka build?', _LOGGER)
            self.progress = 'Binuitka: no constants blob found'
            return

        log.log_info(
            f'constants blob at {self.location.address:#x}: '
            f'{len(self.location.sections)} sections, {self.location.size} bytes',
            _LOGGER,
        )

        self.progress = 'Binuitka: annotating constants'
        extractor.annotate_blob(self.bv, self.location)

        if self.cancelled:
            return

        self.progress = 'Binuitka: recovering function names'
        if self.allow_unmarshal:
            log.log_info('annotation decoding enabled; unmarshalling code objects from the binary', _LOGGER)
        self.result = hlil.analyze(self.bv, self.location, self.allow_unmarshal)

        # Call recovery runs last: it reads the argument data flow of the
        # implementations, which is only typed once apply_names has run.
        self.progress = 'Binuitka: recovering call sites'
        self.result.calls = calls.find_calls(self.bv, self.result.arrays, self.result.functions, self.result.bodies)
        calls.apply_comments(self.bv, self.result.calls, self.result.functions)
        self._report_recovery(self.result)

        self.progress = 'Binuitka: building stubs'
        self._build_stubs()

        self.progress = 'Binuitka: done'

    def _report_version(self) -> None:
        """Say which Nuitka built this, and warn when it is not the known one.

        Everything downstream -- blob tags, argument orders, helper shapes --
        was verified against one release, and Nuitka renumbers them between
        releases, so a mismatch means the results may be quietly wrong rather
        than obviously missing.  Worth saying before any of it runs.
        """

        self.version = version.detect_version(self.bv)

        if self.version is None:
            log.log_info('could not determine which Nuitka version built this module', _LOGGER)
            return

        warning = version.check_version(self.version)
        if warning is None:
            log.log_info(f'built with Nuitka {self.version}', _LOGGER)
        else:
            log.log_warn(warning, _LOGGER)

    def _build_stubs(self) -> None:
        """Reconstruct a ``.pyi`` per module, enriched with what HLIL recovered."""

        if self.location is None:
            return

        recovered = self.result.functions if self.result is not None else []

        for section in self.location.module_sections():
            entries = stubs.entries_from_section(section)
            stubs.apply_recovered(entries, recovered)
            text = stubs.render(section.name, entries)
            self.stubs[section.name] = text
            log.log_info(f'stub for {section.name}: {len(text.splitlines())} lines', _LOGGER)

        if self.stub_directory is not None:
            self._write_stubs()

    def _write_stubs(self) -> None:
        """Write the stubs out, reporting each path so nothing lands silently."""

        for module, text in self.stubs.items():
            path = os.path.join(self.stub_directory or '', f'{module}.pyi')
            try:
                with open(path, 'w', encoding='utf-8') as handle:
                    handle.write(text)
            except OSError as error:
                log.log_error(f'cannot write {path}: {error}', _LOGGER)
                continue

            log.log_info(f'wrote {path}', _LOGGER)

    def _report_types(self, types: types_mapper.TypeImportResult) -> None:
        if types.error is not None:
            log.log_warn(f'Python types unavailable: {types.error}', _LOGGER)
            return

        log.log_info(
            f'parsed {types.header}: {types.types} types, '
            f'{types.applied_functions}/{types.functions} prototypes and '
            f'{types.applied_variables}/{types.variables} globals applied',
            _LOGGER,
        )

    def _report_recovery(self, result: hlil.HlilResult) -> None:
        for array in result.arrays:
            log.log_info(
                f'{array.display_name} at {array.address:#x} with {len(array.constants)} constants',
                _LOGGER,
            )

        for entry in sorted(result.functions, key=lambda item: item.address):
            log.log_info(
                f'  {entry.address:#x} -> {entry.module}.{entry.qualname or entry.name}',
                _LOGGER,
            )

        log.log_info(
            f'renamed {result.renamed} functions and named {result.slots_named} constant slots',
            _LOGGER,
        )

        resolved = sum(1 for site in result.calls if site.resolved)
        log.log_info(f'recovered {resolved}/{len(result.calls)} call sites with a named callee', _LOGGER)


def start_analysis(
    bv: BinaryView, *, allow_unmarshal: bool | None = None, stub_directory: str | None = None
) -> NuitkaAnalysis:
    """Plugin entry point: start the analysis and return its running task.

    *allow_unmarshal* overrides the ``binuitka.decodeAnnotations`` setting, so a
    programmatic caller can opt in without writing to the user's settings.
    """

    task = NuitkaAnalysis(bv, allow_unmarshal=allow_unmarshal, stub_directory=stub_directory)
    task.start()
    return task


def _run_command(bv: BinaryView) -> None:
    """Adapter for :meth:`PluginCommand.register`, which wants no return value."""

    start_analysis(bv)


_register_settings()


def _export_stubs_command(bv: BinaryView) -> None:
    """Ask where the stubs should go, then analyse and write them there."""

    directory = interaction.get_directory_name_input('Directory for Binuitka stubs')
    if not directory:
        return

    start_analysis(bv, stub_directory=str(directory))


PluginCommand.register(
    'Binuitka\\Analyse Nuitka binary',
    'Recover Nuitka constants, types and function names',
    _run_command,
)

PluginCommand.register(
    'Binuitka\\Export Python stubs',
    'Reconstruct a .pyi stub for each compiled module',
    _export_stubs_command,
)
