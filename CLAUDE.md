# Nuitka Binary Ninja Plugin: Architecture & Development Context

## 1. Project Overview

This plugin deobfuscates Nuitka-compiled Python extension modules (`.so`) and standalone
executables. It automates the recovery of Nuitka's serialized constants (`constant_bin`), injects
Python/Nuitka C-API types, and uses High-Level IL (HLIL) behavioral analysis to rename and type
stripped function implementations.

Sources of the current Nuitka version are located in `resources/nuitka/`.
Sources of the Binary Ninja Python API are located in `resources/binaryninja-api/`

You should put all code into the `src` directory.

The code must be a valid Binary Ninja plugin, so do not forget about `__init__.py` with plugin
registration and the `plugin.json` file. The entry point of the plugin is
`binuitka.start_analysis`, taking a single argument: the `BinaryView` of the file.
**It must return the started `BackgroundTaskThread`** -- `tests/test.py` calls `.join()` on the
return value.

### Status

Implemented and passing. `python tests/test.py` exits 0; `ruff format`, `ruff check`, `pylint`
(10.00/10) and `pyright` (0 errors) are all clean.

Recovery is verified end to end on both fixtures:

```
hello.so    0x409210 -> hello.say_hello
            0x413ab0 -> hello.test_function
class_.so   0x408ec0 -> class_.SampleClass.__init__
            0x4096c0 -> class_.SampleClass.print_parameter
            0x409c60 -> class_.SampleClass.__str__
```

`tests/corpus/argparse` additionally recovers 145 functions and 1053 constant slots under
`--slow`, which is the regression test for the forced-re-analysis path.

**Call recovery** (`helpers.py` + `calls.py`) reads the Python calls back out of those bodies:

```
hello.say_hello    line 2   name.capitalize()          [method]
                   line 2   print(?)                   [builtin]
argparse           line 266 self._indent()             [method]
                   line 706 action.dest.upper()        [method]
                   line 720 text.splitlines(?, keepends=?)
```

What it does **not** find is the more interesting number, and **the cause is not yet
established**. An earlier version of this document blamed LTO inlining; that was measured and is
wrong. Compiling `argparse` with `--lto=no` recovers **41** calls against the LTO build's 46 --
no better. Whatever hides the other ~450 call sites, it is not link-time optimisation, so the
gap is more likely to be in the recogniser than in the compiler. Treat the numbers below as the
current state, not as a ceiling:

| fixture       | calls in the generated C | recovered | named |
| :---          | ---:                     | ---:      | ---:  |
| `class_`      | 0                        | 0         | --    |
| `hello`       | 4                        | 2         | 2     |
| `argparse`    | 497                      | 46        | 35    |
| `dataclasses` | 187                      | 18        | 14    |
| `json`        | 165                      | 7         | 7     |
| `typing`      | 529                      | 7         | 4     |

`class_` recovering nothing is **correct**, and `tests/call_oracle.py` is what establishes that:
its generated C contains no Python-level call at all. `hello` does lose its other two calls to
inlining -- `test_function`'s call to `say_hello` is a bare `call *%rax` through the callable's
own code pointer -- but `hello` is a two-function module, and that explanation does **not**
generalise to `argparse`, as the `--lto=no` measurement above shows.

What is known about the gap, so the next attempt does not redo it:

*   It is not LTO (measured, above).
*   It is not analysis being skipped: all 278 in-scope functions have HLIL and none is skipped.
*   It is not outlined comprehensions: the 448 non-module calls sit in 117 ordinary
    `function__*` scopes, and there are no outline scopes at all.
*   Of the 1037 candidate call sites collected across those bodies, the largest single target
    (416 sites) is the qualname prologue and the next two are frame construction -- verified by
    sampling across the whole range, not just the first few. The `CALL_*` helpers that *are*
    classified hold only ~46 sites between them, so the invocations are not simply being
    misclassified; they appear not to be present as direct calls at all. Why, is the open
    question.

Nothing recovered is invented: every reported call is cross-checked against the generated C and
the harness reports zero mismatches. That is the property being defended here, so prefer losing a
call to guessing one -- the pass writes names and comments into the binary view in place.

Do not chase the shortfall with an inlined-dispatch recogniser without measuring first. It was
tried and reverted: only **11 of 2529** HLIL calls inside `argparse`'s compiled bodies are
indirect, so there is almost nothing there to recognise, and the 357 indirect instructions
visible in `objdump` belong to Nuitka's runtime rather than to the module code.

Those names are the regression baseline, and they now live in `tests/golden/*.json` rather than in
this document -- the harness compares against the files, so update them with
`python tests/test.py --update-golden` when a change is intended. Expect ~317 CPython types
injected, ~118 prototypes bound to PLT imports, ~100 globals typed, exactly 3 blob sections per
fixture, and 120 (hello) / 128 (class_) named constant slots.

### Environment facts

*   `/home/user/.binaryninja/plugins/binuitka` is a **symlink to `src/`**, so `src/` *is* the
    package and `plugin.json` lives in `src/`.
*   Fixtures are built by `tests/build.sh` with **Nuitka 4.2 / CPython 3.14**, `--mode=module`
    only. `resources/nuitka` is a submodule pinned to the matching Nuitka.
*   Nuitka internals are **fully stripped** from the fixtures: only ~225 CPython import symbols
    survive. There is no `loadConstantsBlob`, `Nuitka_Function_New` or `mod_consts` symbol.
    Everything must be recovered behaviorally.
*   `ruff`, `pylint` and `pyright` are all configured from `pyproject.toml` in the repository root:
    `line-length = 120` and single quotes for ruff, the same 120 for pylint, and pyright's
    excludes (which is what `pyrightconfig.json` used to hold). These used to be *user-level*
    files -- `~/.config/ruff/ruff.toml` and `~/.config/pylintrc` -- so a machine that resolved
    them differently reformatted all of `src/` to ruff's defaults, 88 columns and double quotes.
    Prefer `ruff format src/` from the repository root, which now needs no `--config`.
*   A Nuitka build directory (`tests/*/*.build/`) is an invaluable oracle:
    `blobs/__constant.bin` is the exact blob, `blobs/__constant.txt` names its sections, and
    `module.<name>.c` declares the `mod_consts` struct in slot order. The `*.const` files are
    Nuitka's internal pickles, *not* the blob.

## 2. Core Components & Logic

*   **Build version (`version.py`):**
    *   Runs first, before anything reads the binary, and says which Nuitka built the module.
        Everything downstream was verified against **4.2** and Nuitka renumbers its formats
        between releases -- the code-object flags alone moved from 128/256/512/1024 to 1/2/4/8 --
        so a foreign build is liable to be parsed *subtly* wrong. A mismatch is a warning, not a
        refusal: it is the first thing to check when a build from another version misbehaves.
    *   The version is baked into every module's `__compiled__` as literals, and unlike the call
        helpers this is anchored on a name that survives stripping: those `SET_ITEM` macros compile
        to calls to `PyStructSequence_SetItem`, a CPython import. The field index is a constant
        argument, and the values lead back to constants -- the integers through whichever helper
        boxes them, the release level through `PyUnicode_FromString`.
    *   Found through `bv.get_code_refs` on that import rather than a sweep, since this runs before
        everything else and a full HLIL walk of a real module costs minutes.
    *   The expectation is read from `resources/nuitka/nuitka/Version.py` when the submodule is
        present, so bumping it moves the expectation too -- the same arrangement as
        `spec.check_spec_header()`. Only major and minor are compared. An *unknown* version is
        reported at info level and never warns: on a non-Nuitka binary the blob scan says so far
        more clearly, and a warning there would be noise.
*   **Blob Specification (`spec.py`):**
    *   `BlobTag` / `CodeFlag` enums plus the anon/special/float-special tables.
    *   Values are baked in **and** cross-checked at runtime against
        `resources/nuitka/nuitka/build/include/nuitka/constants_blob_spec.h` via
        `check_spec_header()`, which logs any drift. That header is deliberately kept in "simple
        numeric form, so Python code can parse this file directly without a C preprocessor" --
        always prefer re-reading it over trusting memory, since Nuitka renumbers between releases.
*   **Blob Parsing (`blob.py`):**
    *   Pure Python, no Binary Ninja dependency, so it can be tested directly against
        `blobs/__constant.bin`.
    *   Mirrors `nuitka/build/static_src/HelpersConstantsBlob.c`. Tags dispatch through a
        `_build_handlers()` table rather than one giant `if` chain.
*   **Type Injection (`types_mapper.py`):**
    *   Injects a faithful `Nuitka_FunctionObject` (see quirks below).
    *   Auto-discovers and parses `Python.h` via `bv.parse_types_from_string` with Clang `-I`
        options; extracts `.types` (structs), `.functions` (prototypes mapped to PLT imports) and
        `.variables` (extern globals).
    *   `detect_python_version()` reads the `cpython-3XY` ABI tag from the filename, then a linked
        `libpython3.X`, then falls back to the running interpreter.
*   **Constants Blob Extraction (`extractor.py`):**
    *   Locates `constant_bin` by scanning for `.bytecode\0` and *validating each hit by decoding
        it*, with a bounded backtrack for older Nuitka layouts that do not put `.bytecode` first.
    *   Builds Binary Ninja structures with `StructureBuilder` (`.packed = True` -- correct **here**,
        because blob layout has no alignment padding).
    *   Recursion depth for collections (`MAX_UNPACK_DEPTH`) is capped to prevent struct bloat.
        The cap applies to *struct emission only*; parsing always consumes the full stream so the
        byte stream never desynchronizes.
*   **Recovered function shape (`hlil.apply_names`, `types_mapper`):**
    *   Every implementation reached through `Nuitka_Function_New` arg0 has the *same* C
        prototype, confirmed against the generated `module.<name>.c` of every fixture (all 145 in
        `argparse`):
        `PyObject *(PyThreadState *tstate, struct Nuitka_FunctionObject const *self, PyObject **python_pars)`.
        It is applied with `set_user_type`, and `analyze()` then calls `update_analysis_and_wait()`
        -- without that the prototype is only scheduled and readers still see `void*` parameters.
    *   The comment above each function carries the **Python** declaration, rebuilt from the code
        object by `CodeObject.signature()`. `co_varnames` lists parameters before other locals in
        a fixed order -- positional (leading `pos_only_count` positional-only), keyword-only,
        `*args`, `**kwargs` -- which was validated against `inspect.signature` over 632 stdlib
        functions with zero mismatches. Defaults and annotations are not in a code object and so
        cannot be shown.
    *   **Docstrings** come from argument 8 of `Nuitka_Function_New`, an ordinary `mod_consts`
        slot, so they resolve with the same machinery as the name -- but only when data flow
        reaches that argument, which on a large module it usually does not. `argparse` recovers
        0 of its 3 docstringed functions (of 137). There is deliberately no fallback: unlike a
        code object, a docstring has no key to match on, and attaching the wrong one would be
        worse than attaching none.
    *   **Annotations** are the one part of a compiled function's *body* that survives. Nuitka
        does not compile PEP 649 `__annotate__` to C; it stores the code object **marshalled**, as
        a `BLOB_DATA` constant. `blob.decode_annotations()` reads it with a small stack machine --
        the bodies are a fixed shape (a `format > 2` guard, then one flat expression per
        annotation) and use only 13 distinct opcodes across the whole corpus, so nothing needs to
        be executed. All 51 in the fixtures and corpus decode -- but only under a host interpreter
        matching the module's CPython, since the unmarshalling happens in Binary Ninja's own
        Python; see the **Host CPython version** row in section 4, which is the first thing to
        check when a module recovers no annotations at all.
        **`marshal` is not hardened against malformed input and this data comes from the binary
        under analysis**, so a crafted `BLOB_DATA` could crash the interpreter in a way the
        surrounding `except` cannot catch. The bytecode itself is never run. Because of that this
        is **off by default**, behind the `binuitka.decodeAnnotations` setting; `blob.py` holds no
        policy of its own, the opt-in is threaded down from `analyze()` as a parameter.
        Programmatic callers pass `start_analysis(bv, allow_unmarshal=True)` instead of writing
        the setting, because Binary Ninja persists setting writes to
        `~/.binaryninja/settings.json` -- `tests/test.py` does exactly this, and asserts the
        default is off. Docstrings are unaffected: they are a plain `mod_consts` slot and need no
        unmarshalling.
    *   Nothing in the marshalled code says which function it annotates -- its own qualname is
        just `__annotate__`. `attach_annotations` pairs by parameter name (a map's keys, `return`
        aside, must be parameters of the function) and resolves the rest by elimination, accepting
        a pairing only while exactly one candidate remains. A return-only map fits everything, so
        it is only placed once its siblings are. Argument 6 being non-NULL is what says a function
        had annotations at all; it never resolves to a constant, since it is the `__annotate__`
        result computed at runtime.
    *   Getting the code object at all needs a fallback. It is arg3 of `Nuitka_Function_New`, but
        on a large module Binary Ninja usually cannot resolve which slot that argument came from
        even when arg1 resolves fine -- **10 of 145 on `argparse`**. `_code_by_name` pairs the
        remainder out of the blob instead, matching on the code object's `name` plus the first
        component of its stored qualname. That is not a unique key, so a match counts only when
        exactly one candidate fits: 139 of 145 pair, and the 6 genuine ambiguities are left
        without a signature rather than guessed.
*   **Stub reconstruction (`stubs.py`):**
    *   Rebuilds a `.pyi` per module and needs no Binary Ninja, so it runs in the fast test layer
        and can work from a `blobs/__constant.bin` alone. `NuitkaAnalysis` still enriches it with
        the docstrings and annotations only the HLIL pass can supply, and the
        **Binuitka\Export Python stubs** command writes the result to a chosen directory.
    *   Full dotted qualnames come out of the blob's *string* constants, not the code object:
        Nuitka hands `Nuitka_Function_New` the qualified name as an ordinary constant, so
        `HelpFormatter._Section.__init__` is in there verbatim even though the code object records
        only `HelpFormatter`.
    *   That name is not a unique key -- a class and a class nested inside it can both have an
        `__init__` -- so `_resolve_qualnames` settles ties with two constraints together: a method
        is defined *below* its own class, so the nearest class body above it wins; and a qualname
        belongs to exactly one function, so a name once taken is out of the running. Neither
        suffices alone, because nothing in the blob records where a class body *ends*.
    *   Class bodies are told from functions by `CO_OPTIMIZED`, which CPython sets on function
        scopes and not on class ones. Emitting them as `def` was the original bug; they also
        supply each class's real line number.
    *   Anything named in angle brackets (`<genexpr>`, `<lambda>`, `<module ...>`) and anything
        whose qualname contains `<locals>` is skipped -- neither is reachable from outside.
    *   Measured against the real modules: **443 of 457 names recovered (96.9%)** across argparse,
        dataclasses, json and typing, and every one of the 14 misses is a **class with no methods**
        (`ArgumentTypeError`, `Generic`, ...). Those leave nothing in the blob at all. Every stub
        compiles as valid Python, which is what the fast layer asserts.
*   **HLIL Behavioral Analysis (`hlil.py`):**
    *   Recursively walks the IL AST (`walk_il`) because `HLIL_CALL` operations are often deeply
        nested inside assignments.
    *   Uses structural pattern matching (`match`) on HLIL nodes; finds calls with 5+ parameters
        (indicative of `Nuitka_Function_New`).
    *   `extract_address_from_expr` returns a constant address; `extract_load_address` returns the
        address a value was *loaded from*. Both tolerate `Undetermined` data flow.
    *   Maps `mod_consts` / `global_constants` `.bss` arrays to parsed Python strings, linking
        dynamically assigned names back to the static C implementations.
*   **Call helper recognition (`helpers.py`):**
    *   Nuitka does not emit a Python call as an indirect call through a callable. It calls one of
        a *family* of C helpers chosen by the shape of the call site --
        `CALL_FUNCTION_WITH_SINGLE_ARG`, `CALL_FUNCTION_WITH_ARGS<N>`, `CALL_METHOD_NO_ARGS`, the
        `_KW_SPLIT` / `_VECTORCALL` variants and so on. `calling_generated.h` declares 117; the six
        fixtures use 30. `N > 10` is generated per build into `__helpers.c`
        (`tests/corpus/dataclasses` has a `CALL_FUNCTION_WITH_ARGS11`), so arity is never capped.
    *   **None of them can be identified by name, and no signature database is possible.** The
        module links `-flto=4 -fno-fat-lto-objects -fvisibility=hidden` and is then stripped:
        `nm -D` gives exactly one defined symbol (`PyInit_<module>`) plus ~207 CPython imports, and
        the build objects hold only GIMPLE -- `static_src/CompiledFunctionType.os` has a
        **zero-length `.text`** despite listing 69 `CALL_*` symbols. Its `.gnu.lto_.ipa_sra` and
        `.gnu.lto_.icf` sections are not decorative either: `LOOKUP_ATTRIBUTE` really is called as
        2-argument `(source, attr)` in `hello.so`, with `tstate` dropped.
    *   So a target is identified by the *shape of its call sites*, voted across the binary. That
        works only because the constants are already decoded: an argument resolving to an interned
        identifier, a trailing tuple-of-strings (`kw_names`), or the caller's own first parameter
        (`tstate`) each mean something specific. Arity is decided by plurality and each argument
        position votes on its own -- a whole-tuple vote is far too brittle, since Binary Ninja
        infers a different parameter count per site for an untyped callee.
    *   Roles resolve in dependency order, because they identify each other: the lookup idioms
        first, then a call helper **only if its called object traces back to one of them** (which
        is what stops `Nuitka_Frame_New(tstate, code, ...)` passing as a call), then the attribute
        helpers last. `LOOKUP_ATTRIBUTE`, `CALL_METHOD_NO_ARGS` and `SET_ATTRIBUTE` are
        indistinguishable by prototype, so they are split by what happens to the result: a
        predicate's `bool` is never refcounted, and a lookup's object is overwhelmingly *called*
        rather than merely used.
    *   Most calls in a compiled body are not Python calls, which is worth knowing before
        concluding the classifier is broken: of `argparse`'s 1037 candidate sites across 74
        targets, the single largest target (**416 sites**) is the qualname concatenation Nuitka
        emits twice at the top of every function, and the next two are frame construction. The
        callee gate rejects all of them correctly.
    *   Two measurements settled how the attribute helpers are split, and they are worth keeping
        because the intuitive signal is the one that fails. Refcounting *ought* to separate a
        `PyObject *` result from a predicate's `bool`, but Binary Ninja does not render the
        increment consistently: every attribute helper in `argparse` scores between 0.38 and 0.46,
        which is noise. The names do separate them, cleanly -- **0.04** of the lookup helper's
        names are methods of the module against **0.75 to 1.00** for the three fused ones.
    *   The scan is deliberately limited to the compiled Python bodies (the recovered
        implementations plus the module bodies). Sweeping Nuitka's own C runtime as well poisons
        the vote -- outside a compiled body the first parameter is not `tstate`, so every
        three-argument runtime function starts to look like a call helper. Doing so found 166
        "call sites" in `hello`, essentially all of them false.
*   **Call site recovery (`calls.py`):**
    *   Walks the compiled bodies and reports, per call: the callee's name, the positional count,
        the keyword names, and the Python source line.
    *   Naming the callee means crossing whichever idiom produced it -- a dict probe against
        `builtins`, a module-level accessor thunk, or an attribute lookup whose own object is named
        the same way. A receiver that is `python_pars[i]` is named from the recovered code object's
        `arg_names`, which is what turns a receiver back into `self`. A chain that cannot be
        followed yields a call with no name rather than a plausible one.
    *   `kw_names` is always a constant tuple of `str`, which makes it the most reliable name at
        any call site. The **positional count is only reported where there is direct evidence**:
        a constant tuple states its own length, and a two-argument helper passes nothing. The
        `..._WITH_ARGS<N>` forms state N only in their name, which is gone -- every N shares one C
        signature -- leaving the run of stack slots written into the generated
        `PyObject *call_args[N]`. That was tried and removed: checked against the generated C it
        was wrong in *both* directions, and a call renders as `f(...)` rather than a confident
        `f(?)` when the count is unknown. Ordering matters in the same rule -- keyword values
        arrive as a pointer into a constant tuple, so they look exactly like a tuple of positional
        arguments and must be tested for first. Between them these took `argparse` from 7 wrong
        counts in 46 to 1.
    *   The `f_lineno` store Nuitka emits before every call gives the Python line. Its offset moves
        with the CPython version, so it is discovered rather than assumed: candidates are scored by
        how often the value could really be a line of the function doing the calling, which the
        recovered code objects know. Frequency alone is not enough -- on a small module several
        offsets are written before roughly as many calls.

## 3. Verified Nuitka Formats

### Constants blob container

```
<name cstring> <uint32 payload_size> <payload>   (repeated, no terminator)
payload := <uint16 count> <count tagged constants> <END '.'>
```

*   Section `".bytecode"` comes first (usually 0 constants), then `""` (Nuitka's
    `global_constants`, 106 entries), then one section **per module**, named after the module.
*   Every real section's constants decode to exactly `declared_end - 1`, with a trailing `END`
    (`0x2e`) byte. **This is the validity check that rejects rodata that merely looks like a
    header** -- without it the scan invents spurious trailing sections.
*   Integers are little-endian VLQ (`_unpackVariableLength`): 7 bits per byte, continuation in the
    high bit.
*   `CODE_OBJECT` field order: `flags` (VLQ), `name` (constant), `line_number` (VLQ, +1),
    `arg_names` (constant), `arg_count` (VLQ), then `qualname` / `free_vars` / `kw_only` /
    `pos_only` each only if its flag bit is set.

### Runtime linkage

```c
loadConstantsBlob(tstate, &mod_consts, "hello");          /* 3 args */
Nuitka_Function_New(impl, name, qualname, code_object,    /* 12 args on Py3, 8 on Py2 */
                    defaults, kw_defaults, annotations, module,
                    doc, closure, closure_given, type_params);
```

*   `mod_consts` slot *i* lives at `base + 8*i` and corresponds to constant *i* of that module's
    blob section, in order. Confirmed against the `struct ModuleConstants` declaration in
    `module.<name>.c`.
*   Finding the arrays: identify the `loadConstantsBlob` **call target** by majority vote over
    3-argument calls whose third argument points to a string matching a known module name, then
    accept every call to that target. This is what recovers `global_constants` too -- its name is
    the empty string, far too weak a signal to match on its own.
*   `Nuitka_Function_New` arg1 (name) and arg2 (qualname) may be served from **either** the
    module's `mod_consts` **or** the shared `global_constants`, so resolve against both.
    arg2 is `NULL` for module-level functions; prefer it when present, since it carries the
    qualified name (`SampleClass.__init__`).
*   In HLIL these arrive as `HLIL_VAR` initialised from `HLIL_DEREF(HLIL_CONST_PTR)`, e.g.
    `rsi_24 = data_44bd00`, so follow the single variable definition to get the slot address.

## 4. Key Technical Fixes & Discovered Quirks

| Domain                       | Problem Encountered                                                        | Solution Applied                                                                                                                                                                                                                                                                                                   |
| :---                         | :---                                                                       | :---                                                                                                                                                                                                                                                                                                               |
| **Binja API (Types)**        | `BinaryView.parse_types_from_source_file` doesn't exist.                   | Used `parse_types_from_string(f'#include "{path}"', options=[...])`.                                                                                                                                                                                                                                               |
| **Binja API (Structs)**      | `Type.structureType` is invalid; `StructureBuilder` crashed on `.build()`. | Use `struct_builder.immutable_copy()` directly without invalid wrappers.                                                                                                                                                                                                                                           |
| **Binja API (Padding)**      | 1-byte glitches on string arrays and blob structs.                         | Set `StructureBuilder.packed = True` and use `Type.array(Type.char(), size)` -- **for blob layout only**, see below.                                                                                                                                                                                               |
| **Binja API (Named types)**  | Enclosing struct collapsed to width 0.                                     | `Type.named_type_reference(...)` reports width 0 unresolved; pass `width=` explicitly.                                                                                                                                                                                                                             |
| **Binja API (Prototypes)**   | `function.function_type = t` silently did nothing.                         | `Function.function_type` does not exist. Use `function.set_user_type(t)`.                                                                                                                                                                                                                                          |
| **Binja API (Parse result)** | `parsed.functions` entries raised `NotImplementedError` on `.name`.        | `.types` / `.functions` / `.variables` are dicts **keyed by `QualifiedName`** with the type as the value. Iterate `.items()`; do not read `.name` off values.                                                                                                                                                       |
| **Clang includes**           | `limits.h` / `uintptr_t` not found when parsing `Python.h`.                | Add a clang builtin-header dir. Try **Binary Ninja's bundled `<install>/clang/include` first**; a newer system clang emits `stdint.h` its parser rejects. Never mix two clang versions in one parse.                                                                                                                |
| **Nuitka Constants**         | Desynchronized parser during `CodeObject` tag (`C`) reading.               | Nuitka 4.2 bitmasks are **`1` (QUALNAME), `2` (FREE_VARS), `4` (KW_ONLY), `8` (POS_ONLY)** -- *not* 128/256/512/1024. Parsed from `constants_blob_spec.h`.                                                                                                                                                          |
| **Nuitka Functions**         | Functions are not statically named; strings load via `mod_consts`.         | Parsed `constant_bin` to recreate `mod_consts`, tracked the `loadConstantsBlob` BSS address, and dereferenced it in `Nuitka_Function_New`.                                                                                                                                                                          |
| **Nuitka qualnames**         | All methods of a class collapsed onto the class name.                      | A code object's stored qualname field is the **enclosing class**, not the full qualname. Read the qualname from `Nuitka_Function_New` arg2 instead.                                                                                                                                                                 |
| **Nuitka_FunctionObject**    | Hand-written layout did not match the header.                              | Build it from `compiled_function.h` with **natural alignment (not packed)** -- `bool m_args_simple` at `0x50` pads to `0x58`. Version-gate `m_args_pos_only_count`/`m_vectorcall` (3.8+), `m_kwdefaults`/`m_annotations`/`m_qualname` (3.0+), `m_type_params` (3.12+), `m_annotate` (3.14+). Total 240 bytes on 3.14. |
| **HLIL Data Flow**           | Extracting `arg.value.value` crashed on `Undetermined` variables.          | Wrapped extraction in `extract_address_from_expr` with `getattr` safety checks.                                                                                                                                                                                                                                    |
| **Blob scanning**            | `.bytecode\0` also appears as a plain string literal (`strcmp` operand).   | Validate every candidate by actually decoding it; pick the hit yielding the most sections.                                                                                                                                                                                                                         |
| **Skipped functions**        | On a real module, recovery found *nothing*: 0 arrays, 0 renames.            | A module's `loadConstantsBlob` call lives in its module-body function, which Binary Ninja abandons with `ExceedFunctionUpdateCountSkipReason` once it is big enough -- so the call never reaches HLIL. `find_constant_arrays` now compares what it found against the module sections the blob declares and, if an array is missing, sets `analysis_skip_override = NeverSkipFunctionAnalysis` on every skipped function and retries. Do **not** raise `analysis.limits.*` globally instead: that slows every binary and, being written to `~/.binaryninja/settings.json`, persists across sessions. |
| **Binja API (HLIL forms)**   | Calls were attributed to the `if` several statements above them, losing both the assigned result and the line number. | HLIL has two forms. The basic blocks yield **non-AST** instructions; `function.hlil.root` is the AST, where a nested body is a child of the statement containing it. A structured statement carries its branches as *operands*, so a plain recursive walk crosses into them. Walk `root`, and stop expression walks at `HighLevelILBlock`. |
| **Binja API (identity)**     | `statement.src == call` was never true, so nothing was ever seen as assigned. | `HighLevelILInstruction` is a frozen dataclass declared `eq=False`, and every attribute access rebuilds the wrapper, so `==` compares identity. Compare `expr_index`. |
| **Nuitka constants**         | `print` and `__main__` are tagged `ATTRIBUTE_NAME`.                        | That tag means **any interned identifier**, not "an attribute name". It cannot on its own say a call is a method call; the argument *position* and the value in front of it are what distinguish `LOOKUP_ATTRIBUTE` from a dict probe. |
| **LTO inlining**             | `class_` recovers 0 calls, `hello` 2 of 4, `argparse` 46 of 506.            | Inlining a helper leaves a bare indirect `call *%rax` with no target to recognise, and it demonstrably does this in `hello`. But do **not** reach for it as the general explanation: building `argparse` with `--lto=no` recovers 41 rather than 46, so LTO is not what caps a real module. The star-args trampolines *are* inlined unconditionally -- they are emitted into the module's own translation unit, so `-O3` inlines them whatever LTO does, and raising a fixture from 6 call sites to 30 did not bring a single one back. |
| **Host CPython version**     | With `binuitka.decodeAnnotations` on, a module built by Nuitka 4.2 / CPython 3.14 recovered **no** annotations at all under a Binary Ninja whose embedded Python was 3.13. | `blob.decode_annotations` calls `marshal.loads` **in the interpreter running the plugin**, and marshal's format changes between releases, so a 3.13 host cannot read a code object 3.14 marshalled: it raises `ValueError: bad marshal data` and every map fails identically. The host Python must match the CPython the module was built for. This used to be invisible -- a decode failure and an unrecognised shape both return `None` -- so `attach_annotations` now logs `annotations: <read>/<encoded> constants decoded` and `_report_undecodable` names the two versions when *nothing* decodes. A plain `0/0` means the module genuinely has none: measured, `argparse`, `dataclasses` and `json` carry zero `__annotate__` maps, against 48 in `typing`. |

## 5. Test

Once written, you should amend your code with:
* format your code with `ruff format src/`
* run `ruff check --fix src/` and correct any advice given by the latter command
* apply any lints given from `pylint src/` and `pyright src/`
* format your code with `ruff format src/`

Then run the tests. There are two layers; run the fast one constantly and the slow one before
declaring anything done.

```bash
python tests/test_blob.py            # pure python, <1s, no Binary Ninja
python tests/test_blob.py --coverage # which blob tags and code flags are exercised
python tests/test.py                 # everything, ~1m40s
python tests/test.py --only hello --skip-blob    # iterate on one fixture
python tests/test.py --slow                      # also analyse the corpus (minutes each)
python tests/test.py --update-golden             # re-record after an intended change
```

*   **`tests/test_blob.py`** decodes each fixture's `blobs/__constant.bin` and compares every
    constant against the objects Nuitka pickled into the matching `.const` file, which is exact
    ground truth (see `tests/oracle.py`). It also checks section names and payload sizes against
    `blobs/__constant.txt` and asserts `spec.check_spec_header()` is empty, so a submodule bump
    that renumbers tags fails loudly instead of silently mis-parsing.
*   **`tests/test.py`** runs the blob checks first, then the headless analysis, then compares the
    result against `tests/golden/<name>.json` -- blob address and sections, `mod_consts` arrays,
    every recovered `address -> module.qualname`, and the injected type counts. It also verifies
    the blob found *in the binary* is byte-identical to the one Nuitka emitted, which separates a
    location bug from a decoding bug.
*   **`tests/corpus/`** holds large blob-only fixtures: real stdlib modules (`argparse`,
    `dataclasses`, `typing`) and one package (`json`), compiled by `build.sh` from the venv's own
    stdlib, so they need no network and are pinned to the same CPython. They exist for their
    constants blob alone -- the pickle oracle checks all ~8000 constants in about a tenth of a
    second, and they need **no golden files** because the `.const` pickles are the expectation.
    The two hand-written fixtures reach 13 of 39 blob tags and 3 of 17 code-object flags; the
    corpus takes that to 25 and 9, and it is the only thing that exercises closures, generators,
    keyword-only and positional-only arguments, `PREVIOUS` de-duplication, or a blob with more
    than three sections. Run `python tests/test_blob.py --coverage` to see the gap.
    Binary Ninja does *not* run over them by default: `argparse.so` alone costs about nine
    minutes, most of it the forced re-analysis described in section 4. Use
    `python tests/test.py --slow` for that.
*   The corpus fixtures deliberately have **no golden files** (see below), but
    `python tests/test.py --slow --update-golden` will happily create them, because the harness
    records one for every non-negative fixture it analyses. Delete
    `tests/golden/{dataclasses,json,typing}.json` if they reappear; only `hello`, `class_` and
    `argparse` are meant to be tracked. Recording `argparse` alone is also gentler on memory --
    `--slow --only argparse --update-golden` -- since analysing the whole corpus in one process
    has been killed by the OOM reaper.
*   The Nuitka version detected for each fixture is asserted against the checkout rather than a
    literal, so rebuilding the fixtures against a newer Nuitka keeps the test true. The *mismatch*
    warning is exercised directly with synthetic versions, since every fixture agrees with the
    plugin and so only ever covers the path that does not matter.
*   **`tests/call_oracle.py`** reads the ground truth for call recovery straight out of the
    generated C, which states which helper is called at which Python line in which function. The
    join key is the **Python line**: an address cannot be mapped back to a line of C, but two calls
    in one module cannot share a source line. `tests/test.py` asserts the direction that matters --
    nothing recovered may be absent from the C, and where both sides name something (the fused
    method's name, the positional count) they must agree. The reverse direction is deliberately not
    asserted, because inlining legitimately destroys call sites. Note the oracle does **not** say a
    Python method call must come back as a `CALL_METHOD_*`: Nuitka fuses the lookup into the call
    only when it has nowhere else to go, and otherwise emits `LOOKUP_ATTRIBUTE` plus a plain
    `CALL_FUNCTION_*`. Both are method calls in Python.
*   **`tests/negative/`** holds binaries that are deliberately *not* Nuitka builds; the plugin must
    recover nothing from them. `plain_ext.c` is an ordinary CPython extension compiled with `cc`,
    carrying two `.bytecode\0` decoys: a bare literal, and one followed by a well-formed section
    plus a section named `""`. The second decodes as a plausible two-section blob unless
    `BlobParser._is_complete` rejects the section that does not fill the space it declares --
    deleting that check makes the negative fixture fail, which is the point of it. False positives
    matter more than usual here, because the plugin rewrites names and types in place.

Both exit non-zero on failure, and that is now meaningful. `NuitkaAnalysis.run` still swallows
exceptions (a plugin must not kill Binary Ninja's analysis thread) but records the traceback on
`task.error`, which the harness inspects; the full Binary Ninja log is captured to
`tests/binuitka.log` and scanned for `error]` records. Type counts depend on the local `Python.h`
and so are compared as lower bounds; everything else is exact.

Values `blob.py` deliberately does not reconstruct -- `COMPLEX_SPECIAL`, `GENERIC_ALIAS`,
`UNION_TYPE`, which CPython builds at load time -- are listed in `KNOWN_UNSUPPORTED_TAGS`. They are
reported as notes, and the list is strict: fixing one without removing it from the list fails the
run. The oracle prints the exact value each ought to produce.

A full-analysis load takes about 50s per fixture; `bv.create_database(...)` and reloading the
`.bndb` would make iteration faster still.

## 6. Known Scope

*   Validated only against `--mode=module` builds, since that is all `tests/build.sh` produces for
    the positive fixtures. Standalone-executable support needs a fixture; the blob-location logic is
    entry-point agnostic, so it should be an additive change rather than a rewrite.
*   Rejection of non-Nuitka binaries is covered by `tests/negative/` only for a hand-written CPython
    extension. A Cython-built module would be the next most valuable lookalike.
*   Large modules cost a **forced re-analysis**: see the `analysis_skipped` row in section 4.
    `tests/corpus/argparse` recovers fully but takes about nine minutes rather than three.
*   Only x86-64 Linux ELF has been exercised.
