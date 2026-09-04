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

find '.' -mindepth 1 -maxdepth 1 -type d ! -path './venv' -print0 | while IFS=$'\0' read -r -d $'\0' dirname; do
    pushd "${dirname}" || continue
    find '.' -mindepth 1 -maxdepth 1 -name '*.py' -print0 | while IFS=$'\0' read -r -d $'\0' pyfile; do
        if need-compilation "${pyfile}"; then
            python -m nuitka --no-pyi-file --mode=module "${pyfile}"
        fi
    done
    popd
done
