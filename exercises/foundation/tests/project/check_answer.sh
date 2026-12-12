#!/usr/bin/env bash
# Validate a learner project, then link repository tests to its actual library.
set -euo pipefail
exercise="$1"
answer="$2"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
build="$(mktemp -d "${TMPDIR:-/tmp}/cpp-llm-foundation-project.XXXXXX")"
trap 'rm -rf "${build}"' EXIT
timeout_seconds="${FOUNDATION_ANSWER_TIMEOUT_SECONDS:-10}"
if [[ ! "${timeout_seconds}" =~ ^[1-9][0-9]*$ ]]; then exit 2; fi
flags="-Wall -Wextra -Wpedantic -Werror -UNDEBUG"
link_flags=""
case "${FOUNDATION_ANSWER_SANITIZERS:-0}" in
  0) ;;
  1)
    flags+=" -fsanitize=address,undefined -fno-omit-frame-pointer"
    link_flags="-fsanitize=address,undefined"
    if [[ "$(uname -s)" == Linux ]]; then flags+=" -fno-pie"; link_flags+=" -no-pie"; fi
    export ASAN_OPTIONS="${ASAN_OPTIONS:-detect_leaks=1}"
    export UBSAN_OPTIONS="${UBSAN_OPTIONS:-halt_on_error=1:print_stacktrace=1}"
    ;;
  *) echo "FOUNDATION_ANSWER_SANITIZERS must be 0 or 1" >&2; exit 2 ;;
esac
phase() {
  local label="$1" status=0
  shift
  echo "RUN ${exercise} / ${label}"
  timeout --kill-after=2s 60s "$@" >"${build}/phase.log" 2>&1 || status=$?
  if [[ "${status}" -ne 0 ]]; then
    cat "${build}/phase.log" >&2
    echo "FAIL ${exercise} / ${label}" >&2
    if [[ "${status}" -eq 124 || "${status}" -eq 137 ]]; then exit 124; fi
    exit 1
  fi
  cat "${build}/phase.log"
  echo "PASS ${exercise} / ${label}"
}
common=(-DCMAKE_BUILD_TYPE=Release "-DCMAKE_CXX_FLAGS=${flags}" "-DCMAKE_EXE_LINKER_FLAGS=${link_flags}")
phase configure cmake -S "${answer}" -B "${build}/learner" "${common[@]}"
phase build cmake --build "${build}/learner" --parallel 2
phase targets cmake -S "${here}" -B "${build}/grader" "-DANSWER_DIR=${answer}" \
  "-DEXERCISE=${exercise}" "${common[@]}"
phase registration cmake "-DBUILD_DIR=${build}/learner" \
  "-DEXPECTED_FILE=${build}/grader/expected-test.txt" -P "${here}/check_registration.cmake"
phase self_tests ctest --test-dir "${build}/learner" --no-tests=error --timeout "${timeout_seconds}" --output-on-failure
demo_target=fq04_demo
if [[ "${exercise}" == fq17 ]]; then demo_target=engine_demo; fi
phase acceptance_build cmake --build "${build}/grader" --target foundation_project_acceptance "${demo_target}" --parallel 2
echo "RUN ${exercise} / demo"
status=0
timeout --kill-after=2s "${timeout_seconds}s" "$(<"${build}/grader/expected-demo.txt")" \
  >"${build}/demo.log" 2>&1 || status=$?
if [[ "${status}" -ne 0 ]] || ! grep -Fxq 'result: 42' "${build}/demo.log"; then
  cat "${build}/demo.log" >&2
  echo "FAIL ${exercise} / demo: expected result: 42" >&2
  if [[ "${status}" -eq 124 || "${status}" -eq 137 ]]; then exit 124; fi
  exit 1
fi
echo "PASS ${exercise} / demo"
phase independent_tests ctest --test-dir "${build}/grader" -R '^foundation_project_acceptance$' \
  --no-tests=error --timeout "${timeout_seconds}" -V
echo "Foundation independent validation passed: ${exercise}"
