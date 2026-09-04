#! /usr/bin/env bash

set -o errexit
set -o nounset

NUITKA_VERS='4.2'

cd "$(dirname "${0}")"
pwd


need-compilation() {
    local src="${1}"
    local output=

    output="$(basename "${src%.py}").cpython-314-x86_64-linux-gnu.so"


    [[ -e "${output}" ]] || return 0

    local src_mtime output_mtime
    src_mtime="$(stat -c '%Y' "${src}")"
    output_mtime="$(stat -c '%Y' "${output}")"

    ((src_mtime >= output_mtime))
}

# The negative fixture is a plain CPython extension built with cc, not Nuitka.
# The plugin must recover nothing from it; see tests/negative/plain_ext.c.
build-negative() {
    local src='negative/plain_ext.c'
    local suffix include output

    suffix="$(python -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
    include="$(python -c 'import sysconfig; print(sysconfig.get_config_var("INCLUDEPY"))')"
    output="negative/plain_ext${suffix}"

    if [[ -e "${output}" ]] && [[ "${output}" -nt "${src}" ]]; then
        return 0
    fi

    cc -shared -fPIC -O2 -I"${include}" -o "${output}" "${src}"
    # Match the Nuitka fixtures, which ship stripped.
    strip "${output}"
    echo "built ${output}"
}

if [[ ! -d venv ]]; then
    python3 -m venv venv
fi
source 'venv/bin/activate'
pip install "nuitka[all]==${NUITKA_VERS}"

build-negative

# Corpus fixtures: stdlib modules compiled with Nuitka purely as blob input.
# Their value is the constants blob, which the pickle oracle checks in a
# fraction of a second; they are far too large to run Binary Ninja over in the
# default suite, so tests/test.py only analyses them under --slow.
#
# The sources come from the venv's own stdlib, so they are pinned to the same
# CPython as the rest of the fixtures and need no network access.  Nothing here
# is committed: tests/.gitignore excludes the whole corpus directory.
CORPUS_MODULES=(argparse dataclasses typing)
CORPUS_PACKAGES=(json)

build-corpus() {
    local name source

    for name in "${CORPUS_MODULES[@]}"; do
        source="$(python -c "import ${name}; print(${name}.__file__)")"
        mkdir -p "corpus/${name}"
        cp "${source}" "corpus/${name}/${name}.py"

        pushd "corpus/${name}" >/dev/null || continue
        if need-compilation "${name}.py"; then
            python -m nuitka --no-pyi-file --mode=module "${name}.py"
        fi
        popd >/dev/null || return 1
    done

    # A package build is the only way to get a blob with more than three
    # sections and with dotted module names, which the single-module fixtures
    # cannot exercise at all.
    for name in "${CORPUS_PACKAGES[@]}"; do
        source="$(python -c "import ${name}; print(${name}.__path__[0])")"
        mkdir -p "corpus/${name}"
        cp -r "${source}" "corpus/${name}/"

        find "corpus/${name}/${name}" -name '__pycache__' -type d -prune -exec rm -rf {} +

        pushd "corpus/${name}" >/dev/null || continue
        # need-compilation cannot be reused here: it derives the output name
        # from the source file, which for a package is __init__.py.
        if [[ ! -e "${name}.cpython-314-x86_64-linux-gnu.so" ]]; then
            python -m nuitka --no-pyi-file --mode=module "--include-package=${name}" "${name}"
        fi
        popd >/dev/null || return 1
    done
}

build-corpus

find '.' -mindepth 1 -maxdepth 1 -type d ! -path './venv' -print0 | while IFS=$'\0' read -r -d $'\0' dirname; do
    pushd "${dirname}" || continue
    find '.' -mindepth 1 -maxdepth 1 -name '*.py' -print0 | while IFS=$'\0' read -r -d $'\0' pyfile; do
        if need-compilation "${pyfile}"; then
            python -m nuitka --no-pyi-file --mode=module "${pyfile}"
        fi
    done
    popd
done
