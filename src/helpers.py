"""Identify the call helpers Nuitka emits, in a binary that names none of them.

Nuitka does not emit a Python call as an indirect call through a callable; it
emits a call to one of a *family* of C helpers, picked by the shape of the call
site::

    tmp_called = LOOKUP_BUILTIN(mod_consts.const_str_plain_print)
    tmp_result = CALL_FUNCTION_WITH_SINGLE_ARG(tstate, tmp_called, tmp_arg)
    tmp_result = CALL_METHOD_NO_ARGS(tstate, tmp_self, mod_consts.const_str_plain__get_args)

There are 117 of these declared in ``calling_generated.h`` and the fixtures use
30 of them, so there is no single "call function" to look for.  Worse, none of
them can be identified by name: the module is linked with ``-flto
-fvisibility=hidden`` and then stripped, leaving exactly one defined symbol
(``PyInit_<module>``).  The build objects are no help either -- they are
compiled ``-fno-fat-lto-objects``, so their ``.text`` is empty and holds only
GIMPLE, which rules out byte-signature matching.  Link-time IPA even drops
unused parameters, so a helper's arity in the binary is evidence rather than
specification.

What survives is the *shape of the call sites*, and that is enough, because the
constants are already decoded: an argument that resolves to an
``ATTRIBUTE_NAME`` slot can only be a method or attribute name, a trailing
tuple-of-strings can only be ``kw_names``, and ``tstate`` is recognisable as the
caller's own first parameter.  Every helper is one function, so its sites must
agree with each other; this module classifies a target by consensus over all of
them and refuses to classify when they do not agree.

:mod:`.calls` then reads the actual call sites through the roles decided here.
"""

from __future__ import annotations

import builtins
import dataclasses
import enum
from collections import Counter
from collections.abc import Iterator
from typing import Any, Final

from binaryninja import (
    BinaryView,
    Function,
    HighLevelILAdd,
    HighLevelILAddressOf,
    HighLevelILArrayIndex,
    HighLevelILAssign,
    HighLevelILBlock,
    HighLevelILCall,
    HighLevelILConst,
    HighLevelILDeref,
    HighLevelILDerefField,
    HighLevelILInstruction,
    HighLevelILVar,
    HighLevelILVarInit,
    SymbolType,
    Variable,
)

from .blob import BlobTag, Constant
from .hlil import (
    ModuleConstants,
    RecoveredFunction,
    definition_source,
    extract_address_from_expr,
    extract_load_address,
    resolve_slot,
    walk_il,
)

#: Widest call we consider: the largest helper Nuitka generates by default takes
#: ``(tstate, called, args, kw_values, kw_names)``, and per-build helpers only
#: raise the *positional* count, never the C arity.
MAX_HELPER_ARITY: Final = 6

#: Narrowest: ``CALL_FUNCTION_NO_ARGS(tstate, called)``.
MIN_HELPER_ARITY: Final = 2

#: Bound on how far a callee is chased through variable definitions.
MAX_TRACE_DEPTH: Final = 6

#: Plausible range for a value stored into ``frame->m_frame.f_lineno``.
MAX_LINE_NUMBER: Final = 1_000_000

#: Share of a target's sites that must agree before a role is accepted.
CONSENSUS: Final = 0.8

#: Share of an attribute helper's results that must be consumed as a callee
#: before it is read as a lookup rather than a fused method call.
CALLEE_SHARE: Final = 0.5

#: Share of a candidate call helper's sites whose callee must be traceable to
#: a lookup before it is accepted as a call helper at all.
LOOKUP_SHARE: Final = 0.4

#: Bound on how far the callee gate follows a value back.
MAX_LOOKUP_DEPTH: Final = 8

#: How many definitions of one variable the callee gate is willing to consider.
MAX_DEFINITIONS: Final = 4

#: Share of an attribute helper's names that must be methods of the module
#: before it is read as a fused method call rather than a plain attribute read.
METHOD_SHARE: Final = 0.25

#: Share of a helper's results that must be dereferenced -- refcounting a
#: ``PyObject *`` -- before it is taken to return an object at all.
VALUE_SHARE: Final = 0.5

_BUILTIN_NAMES: Final = frozenset(dir(builtins))

_LOGGER: Final = 'Binuitka'


class ArgKind(enum.Enum):
    """What one argument of a candidate helper call turned out to be."""

    TSTATE = 'tstate'
    IDENT = 'ident'
    TEXT = 'text'
    STR_TUPLE = 'str_tuple'
    TUPLE = 'tuple'
    CONST = 'const'
    ARRAY = 'array'
    GLOBAL = 'global'
    OTHER = 'other'


class Role(enum.Enum):
    """The job a classified target does."""

    CALL_FUNCTION = 'call'
    CALL_METHOD = 'method'
    LOOKUP_ATTRIBUTE = 'attribute'
    DICT_LOOKUP = 'dict'
    ACCESSOR = 'accessor'


@dataclasses.dataclass
class Site:  # pylint: disable=too-many-instance-attributes
    """One observed call, with everything the classifier needs about it."""

    caller: Function
    target: int
    address: int
    kinds: tuple[ArgKind, ...]
    constants: dict[int, Constant]
    result: Variable | None
    param_vars: tuple[tuple[int, Variable], ...]
    lines: dict[int, int]
    call: HighLevelILCall

    @property
    def arity(self) -> int:
        """How many arguments the target was called with."""

        return len(self.kinds)


@dataclasses.dataclass
class Helper:  # pylint: disable=too-many-instance-attributes
    """A call target identified as one of Nuitka's helpers."""

    address: int
    role: Role
    sites: int
    #: Argument index of the called object, or of the object a method or
    #: attribute is looked up on.
    subject: int = 1
    #: Argument index of the attribute name, for the method and lookup roles.
    attr: int | None = None
    #: Number of positional arguments this helper passes, when it is fixed.
    positional: int | None = None
    #: Argument index of the ``kw_names`` tuple, when the helper takes one.
    kw_names: int | None = None
    #: For :attr:`Role.DICT_LOOKUP`, which of the dicts it probes is
    #: ``builtins``, keyed by the address the dict is loaded from.  One probe
    #: function serves the builtins dict and every module dict alike, so this
    #: cannot be a property of the target.
    dicts: dict[int, bool] = dataclasses.field(default_factory=dict)

    def describe(self) -> str:
        """A short label for logs and comments."""

        detail = f'{self.positional} args' if self.positional is not None else 'variadic'
        return f'{self.address:#x} {self.role.value} ({detail}, {self.sites} sites)'


# ---------------------------------------------------------------------------
# Collecting call sites
# ---------------------------------------------------------------------------


def peel_offset(expression: Any) -> tuple[Any, int]:
    """Split ``expr + <const>`` into its base and offset."""

    if isinstance(expression, HighLevelILAdd):
        offset = extract_address_from_expr(expression.right)
        if offset is not None:
            return expression.left, offset

    return expression, 0


def plain_var(expression: Any) -> Variable | None:
    """The variable an expression is, ignoring a constant offset."""

    base, _ = peel_offset(expression)
    return base.var if isinstance(base, HighLevelILVar) else None


def _classify_argument(
    expression: Any, arrays: list[ModuleConstants], tstate: Variable | None
) -> tuple[ArgKind, Constant | None]:
    """Say what one call argument is, using the decoded constants."""

    if tstate is not None and isinstance(expression, HighLevelILVar) and expression.var == tstate:
        return ArgKind.TSTATE, None

    slot = resolve_slot(expression, arrays)
    if slot is None:
        # ``&PyTuple_GET_ITEM(t, 0)`` reaches the call as ``t + 24``.
        base, offset = peel_offset(expression)
        slot = resolve_slot(base, arrays) if offset else None

    if slot is not None:
        return _classify_constant(slot[1]), slot[1]

    if _array_base(expression) is not None:
        return ArgKind.ARRAY, None

    # `dict_builtin` lives in .bss, so its *value* is not constant, but the
    # address it is loaded from is -- which is what makes it a global.
    if extract_load_address(expression) is not None or extract_address_from_expr(expression):
        return ArgKind.GLOBAL, None

    return ArgKind.OTHER, None


def _classify_constant(constant: Constant) -> ArgKind:
    if constant.tag is BlobTag.ATTRIBUTE_NAME:
        # Nuitka interns every identifier under this tag, not just attribute
        # names: `print` and `__main__` carry it as much as `capitalize` does.
        return ArgKind.IDENT

    if isinstance(constant.value, str):
        return ArgKind.TEXT

    if constant.tag is BlobTag.TUPLE and isinstance(constant.value, tuple):
        if constant.value and all(isinstance(item, str) for item in constant.value):
            return ArgKind.STR_TUPLE
        return ArgKind.TUPLE

    return ArgKind.CONST


def _array_base(expression: Any, depth: int = 0) -> Variable | None:
    """The local an argument array starts at, however HLIL spelled it.

    The generated ``PyObject *call_args[N]`` reaches the call as ``&var``, but
    not always directly: it is regularly held in a variable first, and a call
    whose array is missed falls back to assuming one argument, which is where
    the positional counts used to go wrong.
    """

    if depth > 2 or not isinstance(expression, HighLevelILInstruction):
        return None

    if isinstance(expression, HighLevelILAddressOf):
        return expression.src.var if isinstance(expression.src, HighLevelILVar) else None

    if isinstance(expression, HighLevelILVar):
        return _array_base(definition_source(expression), depth + 1)

    return None


def _assigned_variable(statement: Any) -> Variable | None:
    """The variable a statement assigns to, if it assigns to one at all."""

    if isinstance(statement, HighLevelILVarInit):
        return statement.dest

    if isinstance(statement, HighLevelILAssign) and isinstance(statement.dest, HighLevelILVar):
        return statement.dest.var

    return None


def _statement_result(statement: Any, call: HighLevelILCall) -> Variable | None:
    """The variable a call's result was assigned to, if it was assigned."""

    # HLIL instructions are declared ``eq=False`` and rebuilt on every attribute
    # access, so ``==`` compares identity and never matches; the expression
    # index is the stable way to ask whether this statement wraps that call.
    source = getattr(statement, 'src', None)
    if source is None or source.expr_index != call.expr_index:
        return None

    return _assigned_variable(statement)


def _store_offset(destination: Any) -> int | None:
    """The byte offset a store writes to, whatever form HLIL rendered it in."""

    if isinstance(destination, HighLevelILDerefField):
        return destination.offset

    if isinstance(destination, HighLevelILDeref):
        _, offset = peel_offset(destination.src)
        return offset

    # Through a typed pointer the store is rendered as an index, so normalise it
    # back to a byte offset: that is what stays comparable between functions
    # that type the frame pointer differently.
    if isinstance(destination, HighLevelILArrayIndex) and destination.size:
        index = extract_address_from_expr(destination.index)
        return index * destination.size if index is not None else None

    return None


def _line_store(statement: Any) -> tuple[int, int] | None:
    """Read a ``<frame>-><field> = <small constant>`` store.

    Nuitka updates ``frame->m_frame.f_lineno`` immediately before every call, so
    these carry the Python line numbers.  The field's offset is not hard-coded
    -- it moves with the CPython version -- but discovered by consensus.
    """

    if not isinstance(statement, HighLevelILAssign) or not isinstance(statement.src, HighLevelILConst):
        return None

    value = statement.src.constant
    if not 0 < value <= MAX_LINE_NUMBER:
        return None

    offset = _store_offset(statement.dest)
    return (offset, value) if offset is not None else None


@dataclasses.dataclass
class _Scan:
    """Per-function state while sweeping for helper calls."""

    function: Function
    arrays: list[ModuleConstants]
    skip: set[int]
    tstate: Variable | None
    seen: set[int] = dataclasses.field(default_factory=set)
    sites: list[Site] = dataclasses.field(default_factory=list)


def collect_sites(bv: BinaryView, arrays: list[ModuleConstants], skip: set[int], scope: set[int]) -> list[Site]:
    """Describe every call the compiled Python bodies make.

    *scope* is deliberately limited to the functions Nuitka compiled from Python
    -- the recovered implementations and the module bodies.  Nuitka's own C
    runtime calls the same helpers, but sweeping it as well costs a full pass
    over the binary and, more importantly, poisons the consensus: outside a
    compiled body the first parameter is not ``tstate``, so every three-argument
    runtime function starts looking like a call helper.
    """

    sites: list[Site] = []

    for address in sorted(scope):
        function = bv.get_function_at(address)
        if function is None or function.hlil is None:
            continue

        parameters = function.parameter_vars
        scan = _Scan(
            function=function,
            arrays=arrays,
            skip=skip,
            tstate=parameters[0] if len(parameters) else None,
        )

        # The AST form, not the basic blocks: only there does a statement
        # contain the branches nested inside it, which is what keeps a call
        # attached to the line number stored immediately before it.
        root = function.hlil.root
        if root is not None:
            _scan_statements(scan, list(root) if isinstance(root, HighLevelILBlock) else [root], {})

        sites.extend(scan.sites)

    return sites


def _expression_nodes(statement: Any) -> Iterator[Any]:
    """Yield the expressions of one statement, stopping at nested statements.

    A structured statement carries its branches as operands, so a plain
    recursive walk crosses into them and attributes a call several statements
    deep to the ``if`` that encloses it -- which loses both the variable the
    result was assigned to and the line number stored just before it.
    """

    yield statement

    for operand in statement.operands:
        if isinstance(operand, HighLevelILBlock):
            continue
        if isinstance(operand, HighLevelILInstruction):
            yield from _expression_nodes(operand)
        elif isinstance(operand, list):
            for element in operand:
                if isinstance(element, HighLevelILInstruction) and not isinstance(element, HighLevelILBlock):
                    yield from _expression_nodes(element)


def _scan_statements(scan: _Scan, statements: list[Any], lines: dict[int, int]) -> None:
    """Describe the candidate helper calls of one statement list.

    *lines* carries the line numbers stored on the way here; a nested branch
    inherits a copy, so one arm of an ``if`` cannot leak into the other.
    """

    for statement in statements:
        store = _line_store(statement)
        if store is not None:
            lines[store[0]] = store[1]

        for node in _expression_nodes(statement):
            if isinstance(node, HighLevelILCall) and node.expr_index not in scan.seen:
                scan.seen.add(node.expr_index)
                site = _describe_site(scan, statement, lines, node)
                if site is not None:
                    scan.sites.append(site)

        for operand in statement.operands:
            if isinstance(operand, HighLevelILBlock):
                _scan_statements(scan, list(operand), dict(lines))


def _describe_site(scan: _Scan, statement: Any, lines: dict[int, int], call: HighLevelILCall) -> Site | None:
    """Turn one HLIL call into a feature vector, or reject it outright."""

    if not MIN_HELPER_ARITY <= len(call.params) <= MAX_HELPER_ARITY:
        return None

    target = extract_address_from_expr(call.dest)
    if target is None or target in scan.skip:
        return None

    kinds: list[ArgKind] = []
    constants: dict[int, Constant] = {}

    for position, parameter in enumerate(call.params):
        kind, constant = _classify_argument(parameter, scan.arrays, scan.tstate)
        kinds.append(kind)
        if constant is not None:
            constants[position] = constant

    param_vars = tuple(
        (position, parameter.var)
        for position, parameter in enumerate(call.params)
        if isinstance(parameter, HighLevelILVar)
    )

    return Site(
        caller=scan.function,
        target=target,
        address=call.address,
        kinds=tuple(kinds),
        constants=constants,
        result=_statement_result(statement, call),
        param_vars=param_vars,
        lines=dict(lines),
        call=call,
    )


def callable_targets(bv: BinaryView) -> set[int]:
    """Addresses that cannot be a Nuitka helper: imports and thunks."""

    skip: set[int] = set()

    for symbols in bv.symbols.values():
        for symbol in symbols:
            if symbol.type in (
                SymbolType.ImportedFunctionSymbol,
                SymbolType.ImportAddressSymbol,
                SymbolType.ExternalSymbol,
            ):
                skip.add(symbol.address)

    return skip


# ---------------------------------------------------------------------------
# Classifying targets
# ---------------------------------------------------------------------------


def _majority(values: list[Any]) -> Any | None:
    """The value shared by a strong majority of *values*, if there is one."""

    if not values:
        return None

    value, count = Counter(values).most_common(1)[0]
    return value if count >= CONSENSUS * len(values) else None


def _shape(group: list[Site]) -> tuple[ArgKind, ...] | None:
    """The argument shape a target's sites agree on, position by position.

    Voting on the whole tuple is too brittle: one site whose callee happens to
    be a global rather than a temporary would cost the target its shape.  The
    arity is settled first -- a target is one function -- and each position is
    then decided on its own, and a position nobody agrees on is simply not a
    recognisable constant.
    """

    # A plurality, not a majority: Binary Ninja infers the parameter count per
    # call site for an untyped callee, so the same helper is routinely seen with
    # neighbouring arities.
    arity = Counter(site.arity for site in group).most_common(1)[0][0]

    matching = [site for site in group if site.arity == arity]
    kinds = [Counter(site.kinds[position] for site in matching) for position in range(arity)]

    return tuple(
        kind if count * 2 >= len(matching) else ArgKind.OTHER
        for kind, count in (counter.most_common(1)[0] for counter in kinds)
    )


def _share(values: list[bool]) -> float:
    return sum(values) / len(values) if values else 0.0


def _partition(
    grouped: dict[int, list[Site]], shapes: dict[int, tuple[ArgKind, ...]]
) -> tuple[dict[int, Helper], dict[int, list[Site]], dict[int, tuple[ArgKind, ...]]]:
    """Sort the targets into the ones each rule can decide on its own."""

    probes: dict[int, Helper] = {}
    attribute_like: dict[int, list[Site]] = {}
    call_like: dict[int, tuple[ArgKind, ...]] = {}

    for target, shape in shapes.items():
        group = grouped[target]

        if _is_attribute_shape(shape):
            attribute_like[target] = group
        elif (probe := _classify_lookup(target, group, shape)) is not None:
            probes[target] = probe
        elif shape[0] is ArgKind.TSTATE and len(shape) >= 2 and shape[1] in (ArgKind.OTHER, ArgKind.GLOBAL):
            call_like[target] = shape

    return probes, attribute_like, call_like


def classify(sites: list[Site], recovered: list[RecoveredFunction]) -> dict[int, Helper]:
    """Assign a role to every target whose call sites agree on one.

    The roles depend on each other, so they are resolved in order.  The lookup
    idioms come first, because they are recognisable on their own; a call helper
    is then only accepted if its called object actually comes out of one of them,
    which is what keeps the likes of ``Nuitka_Frame_New(tstate, code, ...)`` from
    passing as a call.  The attribute helpers come last, because whether their
    result is consumed as a *callee* is what separates a bare ``LOOKUP_ATTRIBUTE``
    from a fused ``CALL_METHOD_NO_ARGS``: the two are otherwise the same three
    arguments in the same order.
    """

    grouped: dict[int, list[Site]] = {}
    for site in sites:
        grouped.setdefault(site.target, []).append(site)

    shapes = {target: _shape(group) for target, group in grouped.items()}
    shapes = {target: shape for target, shape in shapes.items() if shape is not None}

    helpers, attribute_like, call_like = _partition(grouped, shapes)

    # A one-argument thunk taking only tstate is how a module-level name is
    # read; it produces callees, so it counts as a lookup for the gate below.
    lookups = set(attribute_like) | set(helpers)
    lookups |= {target for target, shape in shapes.items() if shape == (ArgKind.TSTATE,)}

    for target, shape in call_like.items():
        group = grouped[target]
        if _share([_callee_is_looked_up(site, 1, lookups) for site in group]) < LOOKUP_SHARE:
            continue

        helper = _classify_call(target, group, shape)
        if helper is not None:
            helpers[target] = helper

    callee_vars = {
        (site.caller.start, variable)
        for site in sites
        if site.target in helpers and helpers[site.target].role is Role.CALL_FUNCTION
        for position, variable in site.param_vars
        if position == helpers[site.target].subject
    }

    for target, group in attribute_like.items():
        helper = _classify_attribute(target, group, shapes[target], callee_vars, {e.name for e in recovered})
        if helper is not None:
            helpers[target] = helper

    return helpers


def _definitions(expression: HighLevelILVar) -> list[Any]:
    """Every expression that defines a variable, not only an unambiguous one.

    :func:`hlil.definition_source` deliberately gives up unless there is exactly
    one definition, which is right when a single constant is wanted.  Here the
    question is only whether *some* path produces the value from a lookup, and
    on a large function a callee assigned in both arms of a branch is ordinary.
    """

    function = getattr(expression, 'function', None)
    if function is None:
        return []

    try:
        definitions = function.get_var_definitions(expression.var)
    except (AttributeError, TypeError):
        return []

    sources = [getattr(definition, 'src', None) for definition in definitions[:MAX_DEFINITIONS]]
    return [source for source in sources if source is not None]


def _callee_is_looked_up(site: Site, subject: int, lookups: set[int]) -> bool:
    """Whether a call's called object was produced by a lookup idiom.

    A Python callee is never conjured: it is read from ``builtins``, from the
    module dict, or off an object.  Following the value back to one of those is
    what tells a real call helper from the many runtime functions that also take
    ``tstate`` and two pointers -- every binary operation helper among them.
    """

    if subject >= len(site.call.params):
        return False

    queue: list[tuple[Any, int]] = [(site.call.params[subject], 0)]
    visited: set[int] = set()

    while queue:
        expression, depth = queue.pop()

        if expression is None or depth > MAX_LOOKUP_DEPTH:
            continue

        if isinstance(expression, HighLevelILCall):
            if extract_address_from_expr(expression.dest) in lookups:
                return True
            continue

        if isinstance(expression, (HighLevelILDeref, HighLevelILDerefField)):
            queue.append((expression.src, depth + 1))
            continue

        if isinstance(expression, HighLevelILVar):
            for source in _definitions(expression):
                if source.expr_index not in visited:
                    visited.add(source.expr_index)
                    queue.append((source, depth + 1))
            continue

        base, offset = peel_offset(expression)
        if offset:
            queue.append((base, depth + 1))

    return False


def _is_attribute_shape(shape: tuple[ArgKind, ...]) -> bool:
    """Whether a shape is ``(tstate, object, <name>, ...)``.

    The object has to be a computed value: that is what separates these from
    ``RAISE_CURRENT_EXCEPTION_NAME_ERROR(tstate, &state, name)``, which puts an
    identifier in the same place but an address in front of it.  Link-time
    argument removal can drop the unused ``tstate`` -- it does exactly that to
    ``LOOKUP_ATTRIBUTE`` in the fixtures -- so its absence is tolerated.
    """

    if len(shape) >= 3 and shape[0] is ArgKind.TSTATE:
        return shape[1] is ArgKind.OTHER and shape[2] is ArgKind.IDENT

    # The same forms again with ``tstate`` dropped, which covers the fused
    # method calls that take arguments as well as the bare lookup.  Letting
    # SET_ATTRIBUTE in here too is deliberate and safe: it has this very shape,
    # and _classify_attribute rejects it on the names it assigns to.
    return len(shape) >= 2 and shape[0] is ArgKind.OTHER and shape[1] is ArgKind.IDENT


def _classify_call(target: int, group: list[Site], shape: tuple[ArgKind, ...]) -> Helper | None:
    """Identify a ``CALL_FUNCTION_*`` helper from its argument shape.

    The positional count is reported only where there is direct evidence for it:
    a constant tuple states its own length, and a two-argument helper passes
    nothing.  The ``..._WITH_ARGS<N>`` forms state N only in their name, which
    is gone, leaving the run of stack slots written before the call -- and
    checked against the generated C that proved unreliable in both directions,
    so those are left unknown.  The keywords are unaffected: they come from a
    constant tuple whatever the helper.
    """

    if shape[0] is not ArgKind.TSTATE:
        return None

    arity = len(shape)
    kw_names = arity - 1 if arity >= 4 and shape[-1] is ArgKind.STR_TUPLE else None
    positional: int | None

    if arity == 2:
        positional = 0
    elif kw_names is not None and arity == 4 and shape[2] is not ArgKind.ARRAY:
        # ``(tstate, called, kw_values, kw_names)``: keywords and nothing else.
        # This has to be tested before the tuple below, because the keyword
        # values arrive as a pointer into a constant tuple and so look exactly
        # like a tuple of positional arguments.
        positional = 0
    elif shape[2] in (ArgKind.TUPLE, ArgKind.STR_TUPLE) and kw_names != 2:
        positional = _majority([len(site.constants[2].value) for site in group if 2 in site.constants])
    else:
        positional = None

    return Helper(
        address=target,
        role=Role.CALL_FUNCTION,
        sites=len(group),
        subject=1,
        positional=positional,
        kw_names=kw_names,
    )


def _classify_lookup(target: int, group: list[Site], shape: tuple[ArgKind, ...]) -> Helper | None:
    """Identify the inlined ``GET_STRING_DICT_VALUE(dict, name)`` probe.

    ``LOOKUP_BUILTIN`` is static and so is inlined into the module code, but the
    dict probe it expands to is not, and it carries the looked-up name as a
    constant.  The very same probe reads the module dict, so which dict a site
    used is decided per dict: the one whose names are builtins is ``builtins``.
    """

    if len(shape) != 2 or shape[0] is not ArgKind.GLOBAL or shape[1] not in (ArgKind.IDENT, ArgKind.TEXT):
        return None

    names: dict[int, list[str]] = {}

    for site in group:
        address = extract_load_address(site.call.params[0]) if site.call.params else None
        constant = site.constants.get(1)
        if address is not None and constant is not None and isinstance(constant.value, str):
            names.setdefault(address, []).append(constant.value)

    if not names:
        return None

    return Helper(
        address=target,
        role=Role.DICT_LOOKUP,
        sites=len(group),
        subject=1,
        dicts={
            address: _share([name in _BUILTIN_NAMES for name in found]) >= CONSENSUS for address, found in names.items()
        },
    )


def _classify_attribute(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    target: int,
    group: list[Site],
    shape: tuple[ArgKind, ...],
    callee_vars: set[tuple[int, Variable]],
    method_names: set[str],
) -> Helper | None:
    """Split the attribute-shaped helpers three ways.

    ``LOOKUP_ATTRIBUTE``, ``CALL_METHOD_*`` and ``SET_ATTRIBUTE`` are
    indistinguishable by prototype -- the same object and interned name in the
    same positions -- so they are told apart by *which* names they look up and
    what becomes of the result.

    The names are decisive, and cheaply so: a fused method call looks up the
    module's own methods, and an attribute read looks up its data.  On
    ``argparse`` that separates them by an order of magnitude -- 0.04 of the
    lookup helper's names are known methods against 0.75 to 1.00 for the three
    fused ones, which are looking up ``print_help`` and ``parse_known_args``
    while the lookup helper reads ``_current_indent`` and ``columns``.

    Refcounting deliberately plays no part.  A ``PyObject *`` result is always
    refcounted and a predicate's ``bool`` never is, so it ought to separate them,
    but Binary Ninja does not consistently render the increment as a
    dereference: measured across ``argparse`` every one of these helpers scores
    between 0.38 and 0.46, which is not a signal.
    """

    attr = 2 if shape[0] is ArgKind.TSTATE else 1
    names = [str(site.constants[attr].value) for site in group if attr in site.constants]
    methods = _share([name in method_names for name in names])

    if len(shape) > attr + 1:
        # Arguments beyond the name: either a fused method call, or a predicate
        # such as SET_ATTRIBUTE, which takes the value to assign in that slot.
        if methods < METHOD_SHARE:
            return None

        # Only a counted array or a constant tuple is evidence of how many
        # arguments were passed.  Anything else is left unknown rather than
        # assumed to be one, which the generated C showed it often is not.
        positional = 1 if shape[attr + 1] not in (ArgKind.ARRAY, ArgKind.OTHER) else None

        role = Role.CALL_METHOD
    elif _share([(site.caller.start, site.result) in callee_vars for site in group if site.result]) >= CALLEE_SHARE:
        # The result is overwhelmingly called rather than used, so the helper
        # only looked the attribute up; the call came afterwards.
        role, positional = Role.LOOKUP_ATTRIBUTE, None
    elif methods >= METHOD_SHARE:
        role, positional = Role.CALL_METHOD, 0
    else:
        role, positional = Role.LOOKUP_ATTRIBUTE, None

    return Helper(
        address=target,
        role=role,
        sites=len(group),
        subject=attr - 1,
        attr=attr,
        positional=positional,
    )


def accessor_targets(bv: BinaryView, sites: list[Site], arrays: list[ModuleConstants]) -> dict[int, str]:
    """Name the ``module_var_accessor_<module>$<name>`` thunks.

    A module-level name is read through a one-argument static accessor whose
    whole body is a dict probe for a single constant, so the constant names it.
    """

    candidates = {site.target for site in sites if site.target is not None and site.kinds == (ArgKind.TSTATE,)}
    names: dict[int, str] = {}

    for address in candidates:
        function = bv.get_function_at(address)
        hlil = function.hlil if function is not None else None
        if hlil is None:
            continue

        found: set[str] = set()
        for block in hlil:
            for statement in block:
                for node in walk_il(statement):
                    slot = resolve_slot(node, arrays)
                    if slot is not None and isinstance(slot[1].value, str) and slot[1].value:
                        found.add(slot[1].value)

        # More than one constant means this is not a single-name accessor.
        if len(found) == 1:
            names[address] = found.pop()

    return names
