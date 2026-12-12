#!/usr/bin/env bash
# Prepare a local answer once, then run the repository-owned behavior tests.
set -euo pipefail

foundation_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${foundation_dir}/../.." && pwd)"
if [[ "$#" -ne 1 ]]; then
  echo "usage: bash exercises/foundation/solve.sh <fqXX>" >&2
  exit 2
fi

exercise="$1"
topic=""
while read -r id name kind mutation; do
  if [[ "${id}" == "${exercise}" ]]; then topic="${name}"; break; fi
done <"${foundation_dir}/exercises.tsv"
if [[ -z "${topic}" ]]; then echo "unsupported exercise: ${exercise}" >&2; exit 2; fi

answer="${foundation_dir}/answers/${exercise}.cpp"
if [[ "${exercise}" == fq04 || "${exercise}" == fq17 ]]; then
  answer="${foundation_dir}/answers/${exercise}"
  if [[ ! -e "${answer}" && ! -L "${answer}" ]]; then
    mkdir -p "${foundation_dir}/answers"
    cp -R "${foundation_dir}/problems/${exercise}_${topic}" "${answer}"
    echo "已准备答案工程：${answer}"
    echo "补全 TODO 后，再运行同一命令检查。"
    exit 3
  fi
  if [[ ! -d "${answer}" ]]; then echo "答案路径不是工程目录：${answer}；现有内容已保留。" >&2; exit 2; fi
  exec bash "${repo_root}/scripts/workflows/check_foundation_answer.sh" --exercise "${exercise}" "${answer}"
fi
if [[ ! -e "${answer}" && ! -L "${answer}" ]]; then
  mkdir -p "${foundation_dir}/answers"
  cp -n "${foundation_dir}/problems/${exercise}_${topic}.cpp" "${answer}"
  echo "已准备答案：${answer}"
  echo "补全 TODO 后，再运行同一命令检查。"
  # Preparing an answer is not a successful behavior check.
  exit 3
fi

if [[ ! -f "${answer}" ]]; then
  echo "答案路径不是文件：${answer}；请检查，现有内容已保留。" >&2
  exit 2
fi

echo "检查答案：${answer}"
exec bash "${repo_root}/scripts/workflows/check_foundation_answer.sh" \
  --exercise "${exercise}" "${answer}"
