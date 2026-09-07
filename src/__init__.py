"""Binuitka - a Binary Ninja plugin for reverse engineering Nuitka builds.

Running the analysis injects the CPython and Nuitka C-API types, decodes
Nuitka's serialised constants blob, and then uses HLIL behaviour to rename the
stripped C implementations back to their Python names.
"""

from __future__ import annotations

import json
import traceback
from typing import Final

from binaryninja import BackgroundTaskThread, BinaryView, PluginCommand, Settings, log

from . import extractor, hlil, spec, types_mapper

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


class NuitkaAnalysis(BackgroundTaskThread):
    """Runs the three recovery passes, reporting progress as it goes."""

    def __init__(self, bv: BinaryView, allow_unmarshal: bool | None = None) -> None:
        super().__init__('Binuitka: analysing Nuitka binary', can_cancel=True)
        self.bv = bv
        #: Resolved from the ``binuitka.decodeAnnotations`` setting unless the
        #: caller passed an explicit choice.
        self.allow_unmarshal = _annotations_enabled(bv) if allow_unmarshal is None else allow_unmarshal
        self.location: extractor.BlobLocation | None = None
        self.types: types_mapper.TypeImportResult | None = None
        self.result: hlil.HlilResult | None = None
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
        self._report_recovery(self.result)

        self.progress = 'Binuitka: done'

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


def start_analysis(bv: BinaryView, *, allow_unmarshal: bool | None = None) -> NuitkaAnalysis:
    """Plugin entry point: start the analysis and return its running task.

    *allow_unmarshal* overrides the ``binuitka.decodeAnnotations`` setting, so a
    programmatic caller can opt in without writing to the user's settings.
    """

    task = NuitkaAnalysis(bv, allow_unmarshal=allow_unmarshal)
    task.start()
    return task


def _run_command(bv: BinaryView) -> None:
    """Adapter for :meth:`PluginCommand.register`, which wants no return value."""

    start_analysis(bv)


_register_settings()

PluginCommand.register(
    'Binuitka\\Analyse Nuitka binary',
    'Recover Nuitka constants, types and function names',
    _run_command,
)
