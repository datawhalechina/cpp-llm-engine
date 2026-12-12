#!/usr/bin/env bash
# Foundation：编译并运行学习者完成的单文件 C++ 答案。
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
exercise=""
while [[ "$#" -gt 0 ]]; do
  case "$1" in
    --exercise)
      if [[ "$#" -lt 2 ]]; then echo "missing value for $1" >&2; exit 2; fi
      exercise="$2"
      shift 2 ;;
    --*) echo "unknown option: $1" >&2; exit 2 ;;
    *) break ;;
  esac
done
if [[ "$#" -ne 1 ]]; then
  echo "usage: $0 [--exercise <fqXX>] <answer.cpp>" >&2
  exit 2
fi

answer="$1"
if [[ "${exercise}" == fq04 || "${exercise}" == fq17 ]]; then
  if [[ ! -f "${answer}/CMakeLists.txt" ]]; then
    echo "project answer not found: ${answer}/CMakeLists.txt" >&2
    exit 2
  fi
  exec bash "${root_dir}/exercises/foundation/tests/project/check_answer.sh" \
    "${exercise}" "$(realpath "${answer}")"
fi
if [[ ! -f "${answer}" ]]; then
  echo "answer not found: ${answer}" >&2
  exit 2
fi
answer="$(realpath "${answer}")"

output="$(mktemp "${TMPDIR:-/tmp}/cpp-llm-foundation-answer.XXXXXX")"
trap 'rm -f "${output}"' EXIT

timeout_seconds="${FOUNDATION_ANSWER_TIMEOUT_SECONDS:-10}"
if [[ ! "${timeout_seconds}" =~ ^[1-9][0-9]*$ ]]; then
  echo "FOUNDATION_ANSWER_TIMEOUT_SECONDS must be a positive integer" >&2
  exit 2
fi
flags=(-std=c++17 -Wall -Wextra -Wpedantic -Werror -UNDEBUG -pthread)
compiler="${CXX:-c++}"
case "${FOUNDATION_ANSWER_SANITIZERS:-0}" in
  0) ;;
  1)
    flags+=(-fsanitize=address,undefined -fno-omit-frame-pointer)
    # Use a fixed executable layout for Linux sanitizer test runs.
    if [[ "$(uname -s)" == "Linux" ]]; then flags+=(-fno-pie -no-pie); fi
    export ASAN_OPTIONS="${ASAN_OPTIONS:-detect_leaks=1}"
    export UBSAN_OPTIONS="${UBSAN_OPTIONS:-halt_on_error=1:print_stacktrace=1}"
    ;;
  *) echo "FOUNDATION_ANSWER_SANITIZERS must be 0 or 1" >&2; exit 2 ;;
esac
if [[ -n "${exercise}" ]]; then
  test_name=""
  while read -r id topic kind mutation; do
    if [[ "${id}" == "${exercise}" && "${kind}" == single ]]; then test_name="${id}_${topic}"; break; fi
  done <"${root_dir}/exercises/foundation/exercises.tsv"
  if [[ -z "${test_name}" ]]; then echo "independent validation unavailable: ${exercise}" >&2; exit 2; fi
  compile=("${compiler}" "${flags[@]}" -DFOUNDATION_NO_MAIN \
    "-DFOUNDATION_ANSWER_FILE=\"${answer}\"" \
    "${root_dir}/exercises/foundation/tests/${test_name}_test.cpp" -o "${output}")
else
  echo "Self-test only: use --exercise <fqXX> for supported independent validation." >&2
  compile=("${compiler}" "${flags[@]}" "${answer}" -o "${output}")
fi
status=0
timeout --kill-after=2s 60s "${compile[@]}" || status=$?
if [[ "${status}" -ne 0 ]]; then
  if [[ "${status}" -eq 124 ]]; then
    echo "TIMEOUT / 编译：超过 60 秒，尚未运行行为测试。" >&2
  else
    echo "FAIL / 编译与接口：请先检查上方编译器错误、函数签名和 FOUNDATION_NO_MAIN 保护，尚未运行行为测试。" >&2
  fi
  exit "${status}"
fi
status=0
timeout --kill-after=2s "${timeout_seconds}s" "${output}" || status=$?
if [[ "${status}" -ne 0 ]]; then
  if [[ "${status}" -eq 124 || "${status}" -eq 137 ]]; then
    echo "TIMEOUT / 运行：超过 ${timeout_seconds} 秒或被强制终止；有 RUN 输出时请定位最后一个用例。" >&2
  elif [[ "${status}" -gt 128 ]]; then
    echo "FAIL / 异常退出：信号 $((status - 128))；有 RUN 输出时请定位最后一个用例，检查越界或主动终止。" >&2
  else
    echo "FAIL / 行为验收：请查看上方失败用例；仅自测模式下请检查答案自己的 main()。" >&2
  fi
  exit "${status}"
fi
if [[ -n "${exercise}" ]]; then
  echo "Foundation independent validation passed: ${exercise}"
fi
