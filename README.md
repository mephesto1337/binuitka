# Binuitka

Deobfuscate Nuitka-compiled Python extension modules and executables. This is a Binary Ninja plugin that recovers Nuitka's serialized constants blob, injects CPython and Nuitka C-API types, and uses HLIL behavioral analysis to rename stripped C implementations back to their original Python names.

## Installation

Clone into your Binary Ninja plugins directory as `binuitka`:
- Linux: Clone into your Binary Ninja plugins directory as 'binuitka'.
- Darwin: Clone into your Binary Ninja plugins directory as 'binuitka'.
- Windows: Clone into your Binary Ninja plugins directory as 'binuitka'.

## How it works internally

- **Blob Specification**: BlobTag and CodeFlag enums plus anon/special/float-special tables. Cross-checked against Nuitka's `constants_blob_spec.h`.
- **Blob Parsing**: Pure Python, no Binary Ninja dependency. Mirrors Nuitka's `HelpersConstantsBlob.c`.
- **Type Injection**: Injects a faithful `Nuitka_FunctionObject`. Auto-discovers and parses `Python.h` to extract structs, prototypes mapped to PLT imports, and extern globals.
- **Constants Blob Extraction**: Locates `constant_bin` by scanning for `.bytecode\0` and validating. Builds Binary Ninja structures with `StructureBuilder`. Recursion depth for collections is capped.
- **HLIL Behavioral Analysis**: Recursively walks the IL AST. Finds calls indicative of `Nuitka_Function_New`. Extracts addresses to map `mod_consts` and `global_constants` arrays to parsed Python strings, linking dynamically assigned names to static C implementations.
- **Prototypes and signatures**: Every recovered implementation is given the C prototype Nuitka generates for it, and a comment carrying the Python declaration it was compiled from — including its docstring and annotations, e.g. `def SampleClass.__init__(self, parameter: str) -> None`. Annotations survive because Nuitka stores PEP 649 `__annotate__` as marshalled bytecode rather than compiling it; they are read statically, never executed. Reading them still means unmarshalling data from the binary under analysis, and Python's `marshal` is not hardened against malformed input, so this is **off by default** — enable the `binuitka.decodeAnnotations` setting to turn it on. Docstrings and signatures work either way. Default values are not recoverable.

- **Python stub reconstruction**: Rebuilds a `.pyi` for each compiled module — classes, methods, signatures, annotations and docstrings, in source order — from the constants blob. Function bodies were compiled to machine code and are gone, and default values are not stored in a code object, but everything around them comes back. Use the **Binuitka\\Export Python stubs** command.

## Running the test suite

There are two layers of tests; run the fast one constantly and the slow one before declaring anything done:

```bash
python tests/test_blob.py            # pure python, <1s, no Binary Ninja
python tests/test_blob.py --coverage # which blob tags and code flags are exercised
python tests/test.py                 # everything, ~1m40s
python tests/test.py --only hello --skip-blob    # iterate on one fixture
python tests/test.py --slow                      # also analyse the corpus (minutes each)
python tests/test.py --update-golden             # re-record after an intended change
```

## Extend this project

Once written, you should amend your code with:
* format your code with `ruff format src/`
* run `ruff check --fix src/` and correct any advice given by the latter command
* apply any lints given from `pylint src/` and `pyright src/`
* format your code with `ruff format src/`

### Known Scope (to be extended)
* Standalone-executable support needs a fixture.
* Rejection of non-Nuitka binaries like a Cython-built module.
* Expand from x86-64 Linux ELF.
