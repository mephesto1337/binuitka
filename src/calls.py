"""Read back the Python calls a compiled Nuitka function makes.

:mod:`.helpers` works out which stripped function is which Nuitka call helper;
this module uses that to walk the compiled bodies and say what each call site
was in Python -- the callee's name, how many positional arguments it took, and
which keywords, all named out of the already decoded constants.

Naming the callee means crossing whichever idiom Nuitka used to produce it: a
dict probe against ``builtins``, a module-level accessor thunk, or an attribute
lookup whose own object is named the same way.  Nothing here guesses: a chain it
cannot follow yields a call with no name rather than a plausible one.

The four helpers that are ``static`` in Nuitka's headers -- ``CALL_FUNCTION``,
``CALL_FUNCTION_WITH_POS_ARGS``, ``CALL_FUNCTION_WITH_KW_ARGS`` and
``LOOKUP_BUILTIN`` -- are inlined into the module code and can never appear as
call targets, and ``*args``/``**kwargs`` calls route through a per-module
trampoline instead.  Those calls are missing from the result rather than
approximated.
"""

from __future__ import annotations

import dataclasses
from collections import Counter
from typing import Any, Final

from binaryninja import (
    BinaryView,
    Function,
    HighLevelILArrayIndex,
    HighLevelILCall,
    HighLevelILDeref,
    HighLevelILDerefField,
    HighLevelILVar,
    Variable,
    log,
)

from .blob import CodeObject
from .helpers import (
    Helper,
    Role,
    Site,
    accessor_targets,
    callable_targets,
    classify,
    collect_sites,
    peel_offset,
    plain_var,
)
from .hlil import (
    ModuleConstants,
    RecoveredFunction,
    definition_source,
    extract_address_from_expr,
    extract_load_address,
    resolve_slot,
)

#: Bound on how far a callee is chased through variable definitions.
MAX_TRACE_DEPTH: Final = 6

#: How far past its own ``def`` a function's calls are allowed to be, when
#: checking that a candidate ``f_lineno`` offset really holds line numbers.
MAX_FUNCTION_LINES: Final = 5000

_LOGGER: Final = 'Binuitka'


@dataclasses.dataclass
class CallSite:
    """One Python-level call recovered from a compiled function body."""

    caller: int
    address: int
    line: int | None
    kind: str
    callee: str | None
    positional: int | None
    keywords: tuple[str, ...] = ()

    @property
    def resolved(self) -> bool:
        """Whether the callee could be named."""

        return self.callee is not None

    def render(self) -> str:
        """Render the call the way it was written in Python, as far as known."""

        arguments = ['?'] * (self.positional or 0)
        if self.positional is None:
            arguments.append('...')
        arguments.extend(f'{keyword}=?' for keyword in self.keywords)

        return f'{self.callee or "?"}({", ".join(arguments)})'


# ---------------------------------------------------------------------------
# Naming what is being called
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _Context:
    """Everything naming a callee needs, gathered once."""

    bv: BinaryView
    arrays: list[ModuleConstants]
    helpers: dict[int, Helper]
    accessors: dict[int, str]
    codes: dict[int, CodeObject]


def _called_helper(context: _Context, expression: Any) -> tuple[Helper, HighLevelILCall] | None:
    """Match an expression against a call to a classified helper."""

    if not isinstance(expression, HighLevelILCall):
        return None

    target = extract_address_from_expr(expression.dest)
    helper = context.helpers.get(target) if target is not None else None

    return (helper, expression) if helper is not None else None


def _definition(expression: Any) -> Any:
    """Follow a variable to its single defining expression."""

    if isinstance(expression, HighLevelILVar):
        return definition_source(expression)

    return None


def _parameter_index(expression: Any, holder: Variable | None) -> int | None:
    """Read ``python_pars[i]`` back to *i*.

    A compiled function receives its Python arguments as an array, so this is
    what turns the receiver of a method call back into the name ``self``.
    """

    if holder is None:
        return None

    if isinstance(expression, HighLevelILArrayIndex):
        index = extract_address_from_expr(expression.index)
        return index if plain_var(expression.src) == holder and index is not None else None

    if isinstance(expression, HighLevelILDerefField):
        return expression.offset // 8 if plain_var(expression.src) == holder else None

    if isinstance(expression, HighLevelILDeref):
        base, offset = peel_offset(expression.src)
        return offset // 8 if plain_var(base) == holder and not offset % 8 else None

    return None


def _trace(context: _Context, function: Function, expression: Any, depth: int = 0) -> tuple[str, str] | None:
    """Name the value an expression holds, as ``(kind, name)``.

    Follows the definition chain far enough to cross the idioms Nuitka emits: a
    dict probe for a builtin or module global, an accessor thunk, or an
    attribute lookup whose own object is named the same way.
    """

    if depth > MAX_TRACE_DEPTH or expression is None:
        return None

    return (
        _trace_parameter(context, function, expression)
        or _trace_constant(context, expression)
        or _trace_helper(context, function, expression, depth)
        or _trace_through(context, function, expression, depth)
    )


def _trace_parameter(context: _Context, function: Function, expression: Any) -> tuple[str, str] | None:
    """Name ``python_pars[i]`` from the code object's argument names."""

    parameters = function.parameter_vars
    index = _parameter_index(expression, parameters[2] if len(parameters) > 2 else None)
    if index is None:
        return None

    code = context.codes.get(function.start)
    names = code.arg_names if code is not None else ()

    return ('parameter', str(names[index])) if index < len(names) else None


def _trace_constant(context: _Context, expression: Any) -> tuple[str, str] | None:
    """Name a callee that is itself a constant, such as a string literal."""

    slot = resolve_slot(expression, context.arrays)
    value = slot[1].value if slot is not None else None

    return ('constant', repr(value)) if isinstance(value, str) and value else None


def _trace_helper(context: _Context, function: Function, expression: Any, depth: int) -> tuple[str, str] | None:
    """Name a callee produced by a dict probe, an accessor, or a lookup."""

    match _called_helper(context, expression):
        case (Helper(role=Role.DICT_LOOKUP) as helper, call):
            found = resolve_slot(call.params[helper.subject], context.arrays)
            name = found[1].value if found is not None else None
            if isinstance(name, str) and name:
                dictionary = extract_load_address(call.params[0]) if call.params else None
                return ('builtin' if helper.dicts.get(dictionary or 0) else 'global'), name
        case (Helper(role=Role.LOOKUP_ATTRIBUTE) as helper, call):
            return _trace_attribute(context, function, helper, call, depth)
        case _:
            pass

    if isinstance(expression, HighLevelILCall):
        target = extract_address_from_expr(expression.dest)
        if target in context.accessors:
            return 'global', context.accessors[target]

    return None


def _trace_through(context: _Context, function: Function, expression: Any, depth: int) -> tuple[str, str] | None:
    """Step through a dereference or a variable definition and keep going."""

    if isinstance(expression, (HighLevelILDeref, HighLevelILDerefField)):
        return _trace(context, function, expression.src, depth + 1)

    return _trace(context, function, _definition(expression), depth + 1)


def _trace_attribute(
    context: _Context, function: Function, helper: Helper, call: HighLevelILCall, depth: int
) -> tuple[str, str] | None:
    """Name ``<object>.<attribute>`` from an attribute-lookup call."""

    if helper.attr is None or helper.attr >= len(call.params):
        return None

    found = resolve_slot(call.params[helper.attr], context.arrays)
    attribute = found[1].value if found is not None else None
    if not isinstance(attribute, str) or not attribute:
        return None

    subject = _trace(context, function, call.params[helper.subject], depth + 1)
    return 'method', f'{subject[1] if subject else "?"}.{attribute}'


def _keywords(context: _Context, helper: Helper, call: HighLevelILCall) -> tuple[str, ...]:
    """Read the ``kw_names`` tuple, which is always a constant of strings."""

    if helper.kw_names is None or helper.kw_names >= len(call.params):
        return ()

    found = resolve_slot(call.params[helper.kw_names], context.arrays)
    value = found[1].value if found is not None else None
    if not isinstance(value, tuple):
        return ()

    return tuple(str(item) for item in value)


def _line_offset(context: _Context, sites: list[Site]) -> int | None:
    """Discover the offset of ``f_lineno`` within Nuitka's frame object.

    Every call is preceded by a store of the Python line number into the frame,
    but the field's offset moves with the CPython version, so it has to be
    found rather than assumed.  Frequency alone is not enough on a small module
    -- several offsets are written before roughly as many calls -- so a
    candidate is scored by how often the value it holds could actually be a line
    of the function doing the calling, which the recovered code objects know.
    """

    scores: Counter[int] = Counter()
    counts: Counter[int] = Counter()

    for site in sites:
        if site.target not in context.helpers:
            continue

        code = context.codes.get(site.caller.start)

        for offset, value in site.lines.items():
            counts[offset] += 1
            if code is not None and code.line_number <= value <= code.line_number + MAX_FUNCTION_LINES:
                scores[offset] += 1

    if not counts:
        return None

    return max(counts, key=lambda offset: (scores[offset], counts[offset]))


def extract(context: _Context, sites: list[Site]) -> list[CallSite]:
    """Turn the classified sites into the recovered Python calls.

    A call site is reported only once its Python line is known, because Nuitka
    stores that line immediately before every Python-level call and nothing
    else.  Requiring it drops the module loader's own calls -- ``hello``
    otherwise reports the `_spec_from_module` call in its loader boilerplate --
    and it makes every recovered call checkable against the generated C, which
    is keyed by line.  The cost is real but small: on ``argparse`` four calls of
    fifty are lost to a line that did not resolve.

    If no line offset could be found at all the requirement is dropped, so that
    a build whose frame layout is not recognised degrades to unlocated calls
    rather than silently to none.
    """

    offset = _line_offset(context, sites)
    calls: list[CallSite] = []

    for site in sites:
        helper = context.helpers.get(site.target)
        if helper is None or helper.role not in (Role.CALL_FUNCTION, Role.CALL_METHOD):
            continue

        line = site.lines.get(offset) if offset is not None else None
        if line is None and offset is not None:
            continue

        call = site.call
        if helper.role is Role.CALL_METHOD:
            named = _trace_attribute(context, site.caller, helper, call, 0)
        elif helper.subject < len(call.params):
            named = _trace(context, site.caller, call.params[helper.subject])
        else:
            named = None

        kind, callee = named if named is not None else ('unknown', None)

        calls.append(
            CallSite(
                caller=site.caller.start,
                address=site.address,
                line=line,
                kind=kind,
                callee=callee,
                positional=helper.positional,
                keywords=_keywords(context, helper, call),
            )
        )

    calls.sort(key=lambda item: (item.caller, item.address))
    return calls


# ---------------------------------------------------------------------------
# Applying the result
# ---------------------------------------------------------------------------


def apply_comments(bv: BinaryView, calls: list[CallSite], recovered: list[RecoveredFunction]) -> int:
    """Comment each call site, and list a function's calls in its header.

    ``apply_names`` has already written the function comment by the time this
    runs, so the call list is appended to whatever is there.
    """

    known = {entry.address for entry in recovered}
    grouped: dict[int, list[CallSite]] = {}
    commented = 0

    for site in calls:
        function = bv.get_function_at(site.caller)
        if function is None:
            continue

        function.set_comment_at(site.address, site.render())
        grouped.setdefault(site.caller, []).append(site)
        commented += 1

    for address, group in grouped.items():
        function = bv.get_function_at(address)
        if function is None or address not in known:
            continue

        lines = [f'    {site.render()}' + (f'  # line {site.line}' if site.line else '') for site in group]
        function.comment = '\n'.join([function.comment.rstrip(), '', 'calls:', *lines])

    return commented


def find_calls(
    bv: BinaryView, arrays: list[ModuleConstants], recovered: list[RecoveredFunction], bodies: list[int]
) -> list[CallSite]:
    """Recover every Python-level call the compiled bodies make.

    Returns an empty list for a binary with no constants arrays: without the
    decoded constants nothing here can tell a Nuitka helper from any other
    function, and inventing call sites would be worse than finding none.
    """

    if not arrays:
        return []

    scope = {entry.address for entry in recovered} | set(bodies)
    sites = collect_sites(bv, arrays, callable_targets(bv), scope)
    helpers = classify(sites, recovered)

    context = _Context(
        bv=bv,
        arrays=arrays,
        helpers=helpers,
        accessors=accessor_targets(bv, sites, arrays),
        codes={entry.address: entry.code for entry in recovered if entry.code is not None},
    )

    for helper in sorted(helpers.values(), key=lambda item: item.address):
        log.log_info(f'  helper {helper.describe()}', _LOGGER)

    return extract(context, sites)
