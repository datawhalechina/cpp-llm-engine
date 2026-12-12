#!/usr/bin/env bash
set -euo pipefail
trap 'echo "Foundation metadata check failed at line ${LINENO}: ${id:-registry}" >&2' ERR
root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
foundation="${root_dir}/exercises/foundation"
index="${foundation}/README.md"
shopt -s nullglob
legacy=("${foundation}"/fq*.cpp "${foundation}"/problems/fq*/starter)
if [[ "${#legacy[@]}" -gt 0 ]]; then
  printf 'Legacy Foundation paths must be migrated: %s\n' "${legacy[@]}" >&2
  exit 1
fi
count=0
while read -r id topic kind mutation; do
  [[ "${id}" == \#* || -z "${id}" ]] && continue
  count=$((count + 1))
  expected="$(printf 'fq%02d' "${count}")"
  test "${id}" = "${expected}"
  name="${id}_${topic}"
  test -f "${foundation}/tests/${name}_test.cpp"
  grep -Fq "[\`${id^^}\`]" "${index}"
  grep -F "[\`${id^^}\`]" "${index}" | grep -Fq 'source/foundation/'
  if [[ "${kind}" == single ]]; then
    test -f "${foundation}/problems/${name}.cpp"
    test -f "${foundation}/solutions/${name}.cpp"
    test -f "${foundation}/tests/invalid/${mutation}.cpp"
    grep -Fq "${id^^}" "${foundation}/problems/${name}.cpp"
    grep -Fq "solve.sh ${id}" "${foundation}/problems/${name}.cpp"
    grep -Fq 'TODO:' "${foundation}/problems/${name}.cpp"
    grep -Fq "add_foundation_exercise(${name} solutions/${name}.cpp)" "${foundation}/CMakeLists.txt"
  elif [[ "${kind}" == project ]]; then
    for asset in README.md CMakeLists.txt app/main.cpp; do test -f "${foundation}/problems/${name}/${asset}"; done
    test -f "${foundation}/solutions/${name}/CMakeLists.txt"
    grep -Fq "solve.sh ${id}" "${foundation}/problems/${name}/README.md"
    grep -Fq "add_subdirectory(solutions/${name})" "${foundation}/CMakeLists.txt"
  else
    echo "Unknown Foundation exercise kind: ${kind}" >&2
    exit 1
  fi
done <"${foundation}/exercises.tsv"
test "${count}" -eq 23
assets=("${foundation}"/problems/fq*)
test "${#assets[@]}" -eq 23
test -f "${foundation}/extensions/fq10_vector_add.cu"
test -f "${foundation}/extensions/fq23_memory_pipeline.cu"
echo "Foundation metadata check passed: 23 independently graded exercises with registered answer commands."
