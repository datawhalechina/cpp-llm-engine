#!/usr/bin/env bash
# Verify every answer path, including wrong implementations and grading feedback.
set -euo pipefail
ulimit -c 0
root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
foundation="${root_dir}/exercises/foundation"
checker="${root_dir}/scripts/workflows/check_foundation_answer.sh"
tmp_dir="$(mktemp -d "${TMPDIR:-/tmp}/cpp-llm-foundation-starters.XXXXXX")"
trap 'rm -rf "${tmp_dir}"' EXIT
fixtures="${foundation}/tests/fixtures"
invalid="${foundation}/tests/invalid"

report() {
  local id="$1" answer="$2" expected="$3" status=0
  shift 3
  bash "${checker}" --exercise "${id}" "${answer}" >"${tmp_dir}/report.log" 2>&1 || status=$?
  if [[ "${status}" -ne "${expected}" ]]; then
    cat "${tmp_dir}/report.log" >&2
    echo "Unexpected answer status: ${id}: ${status}, expected ${expected}" >&2
    exit 1
  fi
  for marker in "$@"; do
    if ! grep -Fq -- "${marker}" "${tmp_dir}/report.log"; then
      cat "${tmp_dir}/report.log" >&2
      echo "Missing grading feedback: ${marker}" >&2
      exit 1
    fi
  done
}
complete() {
  awk -v fixtures="${fixtures}" -f "${foundation}/tests/complete_starter.awk" "$1" >"$2"
}
singles=0
while read -r id topic kind mutation; do
  [[ "${id}" == \#* || -z "${id}" ]] && continue
  [[ "${kind}" == project ]] && continue
  starter="${foundation}/problems/${id}_${topic}.cpp"
  solution="${foundation}/solutions/${id}_${topic}.cpp"
  "${CXX:-c++}" -std=c++17 -Wall -Wextra -Wpedantic -Werror -UNDEBUG -pthread "${starter}" -o "${tmp_dir}/starter"
  status=0
  timeout --kill-after=2s 10s "${tmp_dir}/starter" >"${tmp_dir}/self.log" 2>&1 || status=$?
  if [[ "${status}" -eq 0 || "${status}" -eq 124 || "${status}" -eq 137 ]]; then
    echo "Unfinished starter unexpectedly passed or timed out: ${id}" >&2
    exit 1
  fi
  report "${id}" "${solution}" 0 "0 项失败" "Foundation independent validation passed: ${id}"
  report "${id}" "${starter}" 1 "FAIL ${id} /"
  report "${id}" "${invalid}/empty.cpp" 1 'FAIL / 编译与接口'
  report "${id}" "${invalid}/${mutation}.cpp" 1 "FAIL ${id} /"
  complete "${starter}" "${tmp_dir}/${id}-completed.cpp"
  report "${id}" "${tmp_dir}/${id}-completed.cpp" 0 "0 项失败"
  bash "${checker}" "${tmp_dir}/${id}-completed.cpp" >"${tmp_dir}/self.log" 2>&1
  singles=$((singles + 1))
done <"${foundation}/exercises.tsv"
test "${singles}" -eq 21
echo "Foundation starter contract passed: 21 single-file TODO completions accepted and invalid answers rejected."

bash "${foundation}/tests/project/check_contracts.sh"
for spec in 'fq04 cmake_ctest' 'fq17 minimal_project'; do
  read -r id topic <<<"${spec}"
  completed="${tmp_dir}/${id}-completed"
  cp -R "${foundation}/problems/${id}_${topic}" "${completed}"
  complete "${completed}/CMakeLists.txt" "${tmp_dir}/CMakeLists.txt"
  mv "${tmp_dir}/CMakeLists.txt" "${completed}/CMakeLists.txt"
  if [[ "${id}" == fq17 ]]; then
    complete "${completed}/src/engine.cpp" "${tmp_dir}/engine.cpp"
    mv "${tmp_dir}/engine.cpp" "${completed}/src/engine.cpp"
  fi
  report "${id}" "${completed}" 0 "Foundation independent validation passed: ${id}"
done

# Keep diagnostic regressions separate from each exercise's behavior assertions.
for spec in \
  'fq01 buffer_source_size.cpp 检查源长度是否清零' \
  'fq01 buffer_self_move.cpp FAIL' \
  'fq01 buffer_contents.cpp 数组位置：1' \
  'fq01 buffer_copy.cpp Buffer' \
  'fq02 shape_unchecked.cpp std::overflow_error' \
  'fq02 shape_wrong_exception.cpp std::runtime_error' \
  'fq02 shape_late_zero.cpp zero_after_overflow' \
  'fq03 view_boundary.cpp logical_boundary' \
  'fq03 view_unchecked_offset.cpp offset_overflow' \
  'fq03 view_copy.cpp write_through' \
  'fq03 view_wrong_exception.cpp std::logic_error' \
  'fq03 view_null_order.cpp null_before_index' \
  'fq05 read_wrong_value.cpp middle_element' \
  'fq05 read_wrong_exception.cpp std::invalid_argument' \
  'fq06 matmul_row_offset.cpp 位置：C[1,0]' \
  'fq06 matmul_nonfinite.cpp 实际：nan' \
  'fq06 matmul_no_exception.cpp 实际：未抛出异常' \
  'fq06 matmul_wrong_exception.cpp std::runtime_error' \
  'fq07 queue_no_remove.cpp single_token' \
  'fq07 queue_empty.cpp empty_pop' \
  'fq08 tensor_nested_offset.cpp nested_slice' \
  'fq08 tensor_index.cpp index_boundary' \
  'fq08 tensor_unchecked_range.cpp overflowing_offset' \
  'fq08 tensor_weak_view.cpp root_dies_before_view' \
  'fq12 workspace_zero.cpp zero_size' \
  'fq21 benchmark_zero_time.cpp controlled_clock' \
  'fq22 worker_start_only.cpp live_submit_and_wakeup'; do
  read -r id file marker <<<"${spec}"
  report "${id}" "${invalid}/${file}" 1 "${marker}"
done
FOUNDATION_ANSWER_TIMEOUT_SECONDS=1 report fq06 "${invalid}/matmul_hang.cpp" 124 'TIMEOUT / 运行'
report fq06 "${invalid}/matmul_crash.cpp" 134 'FAIL / 异常退出'

if [[ "${CPP_LLM_ENABLE_ASAN:-0}" == 1 ]]; then
  for id in fq01 fq08 fq12 fq17 fq22; do
    answer="${tmp_dir}/${id}-completed.cpp"
    if [[ "${id}" == fq17 ]]; then answer="${tmp_dir}/fq17-completed"; fi
    ASAN_OPTIONS=detect_leaks=1 FOUNDATION_ANSWER_SANITIZERS=1 report "${id}" "${answer}" 0 '0 项失败'
  done
  ASAN_OPTIONS=detect_leaks=1 FOUNDATION_ANSWER_SANITIZERS=1 report fq01 "${invalid}/buffer_leak.cpp" 1 'LeakSanitizer: detected memory leaks'
  ASAN_OPTIONS=detect_leaks=1 FOUNDATION_ANSWER_SANITIZERS=1 report fq08 "${invalid}/tensor_leak.cpp" 1 'LeakSanitizer: detected memory leaks'
  echo "Foundation memory contract passed: valid ownership accepted, behavior-correct leaks rejected."
fi

# Use an isolated checkout, including paths with spaces, never real learner files.
solve_repo="${tmp_dir}/solve repo"
solve_foundation="${solve_repo}/exercises/foundation"
mkdir -p "${solve_foundation}" "${solve_repo}/scripts/workflows"
cp "${foundation}/solve.sh" "${foundation}/exercises.tsv" "${solve_foundation}/"
cp -R "${foundation}/problems" "${foundation}/solutions" "${foundation}/tests" "${solve_foundation}/"
cp "${checker}" "${solve_repo}/scripts/workflows/check_foundation_answer.sh"
solve() {
  local expected="$1" status=0
  shift
  (cd "${tmp_dir}"; bash "${solve_foundation}/solve.sh" "$@") >"${tmp_dir}/solve.log" 2>&1 || status=$?
  if [[ "${status}" -ne "${expected}" ]]; then
    cat "${tmp_dir}/solve.log" >&2
    echo "Unexpected solve status: $*: ${status}, expected ${expected}" >&2
    exit 1
  fi
}
solve 2
solve 2 fq99
solve 2 fq06 extra
test ! -e "${solve_foundation}/answers"
while read -r id topic kind mutation; do
  [[ "${id}" == \#* || -z "${id}" ]] && continue
  answer="${solve_foundation}/answers/${id}.cpp"
  starter="${foundation}/problems/${id}_${topic}.cpp"
  completed="${tmp_dir}/${id}-completed.cpp"
  if [[ "${kind}" == project ]]; then
    answer="${solve_foundation}/answers/${id}"
    starter="${foundation}/problems/${id}_${topic}"
    completed="${tmp_dir}/${id}-completed"
  fi
  solve 3 "${id}"
  if grep -Fq 'independent validation passed' "${tmp_dir}/solve.log"; then exit 1; fi
  diff -r "${starter}" "${answer}"
  solve 1 "${id}"
  diff -r "${starter}" "${answer}"
  if [[ "${kind}" == project ]]; then cp -R "${completed}/." "${answer}/"; else cp "${completed}" "${answer}"; fi
  solve 0 "${id}"
  solve 0 "${id}"
  diff -r "${completed}" "${answer}"
  if [[ "${kind}" == single ]]; then
    sed "s|../../solutions/|${solve_foundation}/solutions/|g" "${invalid}/${mutation}.cpp" >"${answer}"
    solve 1 "${id}"
    grep -Fq "FAIL ${id} /" "${tmp_dir}/solve.log"
    cp "${invalid}/empty.cpp" "${answer}"
    solve 1 "${id}"
    grep -Fq 'FAIL / 编译与接口' "${tmp_dir}/solve.log"
  else
    sed -i '/add_test(/d;/set_tests_properties(/d' "${answer}/CMakeLists.txt"
    solve 1 "${id}"
    grep -Fq 'registration' "${tmp_dir}/solve.log"
  fi
  diff -r "${starter}" "${solve_foundation}/problems/${id}_${topic}$([[ "${kind}" == single ]] && printf '.cpp' || true)"
  git -C "${root_dir}" check-ignore -q "exercises/foundation/answers/${id}$([[ "${kind}" == single ]] && printf '.cpp' || printf '/CMakeLists.txt')"
done <"${foundation}/exercises.tsv"
mv "${solve_foundation}/answers/fq06.cpp" "${solve_foundation}/answers/saved.cpp"
mkdir "${solve_foundation}/answers/fq06.cpp"
solve 2 fq06
mv "${solve_foundation}/answers/fq04" "${solve_foundation}/answers/saved-project"
cp "${invalid}/empty.cpp" "${solve_foundation}/answers/fq04"
solve 2 fq04
echo "Foundation solve contract passed: all 23 exercises independently graded, initialized once and never overwritten."
