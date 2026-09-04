# Nuitka Binary Ninja Plugin: Architecture & Development Context

## 1. Project Overview
This plugin aims to deobfuscate Nuitka-compiled Python extension modules (`.so`) and standalone
executables. It automates the recovery of Nuitka's serialized constants (`constant_bin`), injects
Python/Nuitka C-API types, and uses High-Level IL (HLIL) behavioral analysis to rename and type
stripped function implementations (e.g., recovering `talk` and `main`).

Sources of the current Nuitka version are located in `resources/nuitka/`.
Sources of the Binary Ninja Python API are located in `resources/binaryninja-api/`

You should put all code into `src` directory.

## 2. Core Components & Logic

*   **Type Injection (`types_mapper.py`):**
    *   Injects baseline `Nuitka_FunctionObject` structures.
    *   Auto-discovers and parses `Python.h` via `bv.parse_types_from_string` and Clang `-I`
        options. Clang might need additionnal include directories to work.
    *   Crucially, extracts `.types` (structs), `.functions` (prototypes mapped to PLT imports), and
        `.variables` (extern globals).
*   **Constants Blob Extraction (`extractor.py`):**
    *   Locates Nuitka's `.rodata` payload (`constant_bin`) by backtracking from `.bytecode\0` or
        via linear scanning.
    *   Emulates Nuitka's `loadConstantsBlob` unstreaming logic using a custom `BlobParser`.
    *   Dynamically builds Binary Ninja UI structures using `StructureBuilder` (with `.packed =
        True` to prevent padding glitches).
    *   Uses a `NuitkaBlobTag` Enum to label variable types (strings, ints, floats, tuples).
        Recursion depth for collections (`MAX_UNPACK_DEPTH`) is capped to prevent struct bloat.
*   **HLIL Behavioral Analysis (`hlil.py`):**
    *   Recursively walks the IL AST (`walk_il`) because `HLIL_CALL` operations are often deeply
        nested inside assignments.
    *   Uses Python 3.10 structural pattern matching (`match`) on `HighLevelILCall` nodes to find
        calls with 5+ parameters (indicative of `Nuitka_Function_New`).
    *   Safely extracts constant pointers or dereferenced BSS addresses using a dedicated
        `extract_address_from_expr` helper to prevent `AttributeError` on `Undetermined` data-flow
        objects.
    *   Maps the `mod_consts` `.bss` array to the parsed Python strings, linking the dynamically
        assigned names (e.g., `talk`) back to the static C implementations.

The code must be a valid Ninja plugin, so do not forget about `__init__.py` with plugin
registrationn and the `plugin.json` file. The entry point of the plugi should be
`binuitka.start_analysis`. This function takes a signle argument: the `BinaryView` of the file.

## 3. Key Technical Fixes & Discovered Quirks

| Domain                  | Problem Encountered                                                            | Solution Applied                                                                                                                       |
| :---                    | :---                                                                           | :---                                                                                                                                   |
| **Binja API (Types)**   | `BinaryView.parse_types_from_source_file` doesn't exist.                       | Used `parse_types_from_string(f'#include "{path}"', options=[...])`.                                                                   |
| **Binja API (Structs)** | `Type.structureType` is invalid; `StructureBuilder` crashed on `.build()`.     | Use `struct_builder.immutable_copy()` directly without invalid wrappers.                                                               |
| **Binja API (Padding)** | 1-byte glitches on string arrays and structs.                                  | Set `StructureBuilder.packed = True` and use `Type.array(Type.char(), size)`.                                                          |
| **Nuitka Constants**    | Desynchronized parser during `CodeObject` tag (`C`) reading.                   | Updated bitmasks to Python 3.14 specs: `128` (QUALNAME), `256` (FREE_VARS), `512` (KW_ONLY), `1024` (POS_ONLY).                        |
| **Nuitka Functions**    | Functions are not statically named; strings are loaded via `mod_consts` array. | Parsed `constant_bin` to recreate `mod_consts`, tracked `loadConstantsBlob` BSS address, and dereferenced it in `Nuitka_Function_New`. |
| **HLIL Data Flow**      | Extracting `arg.value.value` crashed on non-constant `Undetermined` variables. | Wrapped extraction in `extract_address_from_expr` with `getattr` safety checks.                                                        |

## 4. Test

Once written, you should amend your code with:
* format your code with `ruff format src/`
* run `ruff check --fix src/` and correct any advice given by the latter command
* apply any lints given from `pylint src/` and `pyright src/`
* format your code with `ruff format src/`


Then test your code with `python tests/test.py`. This command will run a headless analysis of each
`.so` file created into `tests/` directory. Scan the output for errors and fix them if the exit
value is not 0.
