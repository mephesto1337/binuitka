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

if [[ ! -d venv ]]; then
    python3 -m venv venv
fi
source 'venv/bin/activate'
pip install "nuitka[all]==${NUITKA_VERS}"

find '.' -mindepth 1 -maxdepth 1 -type d ! -path './venv' -print0 | while IFS=$'\0' read -r -d $'\0' dirname; do
    pushd "${dirname}" || continue
    find '.' -mindepth 1 -maxdepth 1 -name '*.py' -print0 | while IFS=$'\0' read -r -d $'\0' pyfile; do
        if need-compilation "${pyfile}"; then
            python -m nuitka --no-pyi-file --mode=module "${pyfile}"
        fi
    done
    popd
done
