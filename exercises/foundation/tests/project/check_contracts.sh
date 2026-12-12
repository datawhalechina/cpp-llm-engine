#!/usr/bin/env bash
set -euo pipefail
foundation="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
checker="${foundation}/../../scripts/workflows/check_foundation_answer.sh"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/cpp-llm-project-contracts.XXXXXX")"
trap 'rm -rf "${tmp}"' EXIT
check() {
  local id="$1" answer="$2" expected="$3" marker="$4" status=0
  bash "${checker}" --exercise "${id}" "${answer}" >"${tmp}/report.log" 2>&1 || status=$?
  if [[ "${status}" -ne "${expected}" ]] || ! grep -Fq "${marker}" "${tmp}/report.log"; then
    cat "${tmp}/report.log" >&2
    echo "Project grading contract failed: ${id}: ${status}, expected ${expected}: ${marker}" >&2
    exit 1
  fi
}
for spec in 'fq04 cmake_ctest fq04_test' 'fq17 minimal_project engine_test'; do
  read -r id topic executable <<<"${spec}"
  reference="${foundation}/solutions/${id}_${topic}"
  check "${id}" "${reference}" 0 "Foundation independent validation passed: ${id}"
  check "${id}" "${foundation}/problems/${id}_${topic}" 1 "FAIL ${id} /"
  for fault in no_tests disabled unrelated stale_test empty_test wrong_demo; do
    project="${tmp}/${id}-${fault}"
    cp -R "${reference}" "${project}"
    case "${fault}" in
      no_tests) sed -i '/add_test(/d;/set_tests_properties(/d' "${project}/CMakeLists.txt" ;;
      disabled) printf '\nset_tests_properties(%s_%s PROPERTIES DISABLED TRUE)\n' "${id}" "${topic}" >>"${project}/CMakeLists.txt" ;;
      unrelated) sed -i "s/COMMAND ${executable}/COMMAND cmake -E true/" "${project}/CMakeLists.txt" ;;
      stale_test)
        cp "$(type -P true)" "${project}/${executable}"
        sed -i "s|COMMAND ${executable}|COMMAND \"${project}/${executable}\"|" "${project}/CMakeLists.txt" ;;
      empty_test)
        if [[ "${id}" == fq04 ]]; then
          printf 'int main() { return 0; }\n' >"${project}/tests/arithmetic_test.cpp"
          sed -i 's/return left + right/(void)left; (void)right; return 42/' "${project}/src/arithmetic.cpp"
        else
          printf 'int main() { return 0; }\n' >"${project}/tests/engine_test.cpp"
          sed -i 's/return workspace_.at(0) + 1/return 42/' "${project}/src/engine.cpp"
        fi ;;
      wrong_demo)
        printf '#include <iostream>\nint main() { std::cout << "result: 99\\n"; }\n' >"${project}/app/main.cpp" ;;
    esac
    marker="FAIL ${id} / registration"
    if [[ "${fault}" == empty_test ]]; then marker="FAIL ${id} / independent_tests"; fi
    if [[ "${fault}" == wrong_demo ]]; then marker="FAIL ${id} / demo"; fi
    check "${id}" "${project}" 1 "${marker}"
  done
done
echo "Foundation project contract passed: references accepted; zero tests, disabled tests, unrelated commands and unchecked wrong libraries rejected."
