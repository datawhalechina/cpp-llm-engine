#!/usr/bin/env bash
# Chapter09：反向顺序比较 SmolVLM 视觉 Q8_0 通用路径与单 Warp 路径。
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/../../.." && pwd)"
cuda_home="${CUDA_HOME:-/usr/local/cuda-12.8}"
build_dir="${CHAPTER09_SMOLVLM_Q8_WARP_BUILD_DIR:-${TMPDIR:-/tmp}/cpp-llm-smolvlm-q8-warp-build}"
result_dir="${CHAPTER09_SMOLVLM_Q8_WARP_RESULT_DIR:-${TMPDIR:-/tmp}/cpp-llm-smolvlm-q8-warp-ab}"
batches="${CHAPTER09_SMOLVLM_Q8_WARP_BATCHES:-1,2,4}"
iterations="${CHAPTER09_SMOLVLM_Q8_WARP_ITERATIONS:-2}"
mmproj="${SMOLVLM_MMPROJ_PATH:-${repo_root}/llama.cpp/models/smolvlm-500m/mmproj-SmolVLM-500M-Instruct-Q8_0.gguf}"
model="${SMOLVLM_MODEL_PATH:-${repo_root}/llama.cpp/models/smolvlm-500m/SmolVLM-500M-Instruct-Q8_0.gguf}"
image="${SMOLVLM_IMAGE_PATH:-${repo_root}/llama.cpp/tools/mtmd/test-1.jpeg}"
question="${SMOLVLM_QUESTION:-What historic event is shown?}"

if ! [[ "${batches}" =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ ]] ||
   ! [[ "${iterations}" =~ ^[1-9][0-9]*$ ]]; then
    echo "batches and iterations must contain positive integers" >&2
    exit 2
fi
for asset in "${mmproj}" "${model}" "${image}"; do
    if [[ ! -f "${asset}" ]]; then
        echo "required asset not found: ${asset}" >&2
        exit 2
    fi
done

field() {
    local name="$1"
    local path="$2"
    awk -v key="${name}:" '$1 == key { print $2; exit }' "${path}"
}

mkdir -p "${result_dir}"
CUDA_HOME="${cuda_home}" \
MULTIMODAL_CUDA_BUILD_DIR="${build_dir}" \
bash "${repo_root}/code/multimodal/scripts/run_cuda_smolvlm_context.sh" \
    "${mmproj}" "${model}" "${image}" mixed-service "${question}" 1 adaptive \
    >"${result_dir}/build-and-smoke.txt" \
    2>"${result_dir}/build-and-smoke.stderr"
grep -q '^cpu_cuda_match: true$' "${result_dir}/build-and-smoke.txt"

executable="${build_dir}/multimodal_cuda_smolvlm_context_inspect"
printf '%s\n' \
    $'run\tpath\tbatch\tvision_ms\tend_to_end_ms\tcpu_cuda_match\tservice_metrics_match' \
    >"${result_dir}/paired.tsv"
IFS=',' read -r -a batch_values <<<"${batches}"

run_cell() {
    local run="$1"
    local path="$2"
    local batch="$3"
    local output="${result_dir}/run-${run}-${path}-b${batch}.txt"
    echo "smolvlm_q8_warp_cell run=${run} path=${path} batch=${batch}"
    "${executable}" "${mmproj}" "${model}" "${image}" \
        --mixed-service "${question}" --service-batch "${batch}" \
        --vision-gemv "${path}" >"${output}" 2>"${output%.txt}.stderr"
    grep -q '^cpu_cuda_match: true$' "${output}"
    grep -q '^service_metrics_match: true$' "${output}"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "${run}" "${path}" "${batch}" \
        "$(field service_vision_ms "${output}")" \
        "$(field service_end_to_end_ms "${output}")" \
        "$(field cpu_cuda_match "${output}")" \
        "$(field service_metrics_match "${output}")" \
        >>"${result_dir}/paired.tsv"
}

for ((run = 1; run <= iterations; ++run)); do
    if ((run % 2 == 1)); then
        paths=(adaptive q8-warp)
    else
        paths=(q8-warp adaptive)
    fi
    for batch in "${batch_values[@]}"; do
        for path in "${paths[@]}"; do
            run_cell "${run}" "${path}" "${batch}"
        done
    done
done

awk -F '\t' '
    NR > 1 {
        key = $2 FS $3
        count[key] += 1
        vision[key] += $4
        end_to_end[key] += $5
    }
    END {
        print "batch\tadaptive_vision_ms\tq8_warp_vision_ms\tvision_ratio\tadaptive_end_to_end_ms\tq8_warp_end_to_end_ms\tend_to_end_ratio"
        for (batch = 1; batch <= 16; batch *= 2) {
            adaptive = "adaptive" FS batch
            candidate = "q8-warp" FS batch
            if (count[adaptive] == 0 || count[candidate] == 0) continue
            adaptive_vision = vision[adaptive] / count[adaptive]
            candidate_vision = vision[candidate] / count[candidate]
            adaptive_end_to_end = end_to_end[adaptive] / count[adaptive]
            candidate_end_to_end = end_to_end[candidate] / count[candidate]
            printf "%d\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\n", \
                batch, adaptive_vision, candidate_vision, \
                candidate_vision / adaptive_vision, adaptive_end_to_end, \
                candidate_end_to_end, candidate_end_to_end / adaptive_end_to_end
        }
    }
' "${result_dir}/paired.tsv" >"${result_dir}/summary.tsv"

cat >"${result_dir}/metadata.txt" <<EOF
experiment=smolvlm-cuda-q8-warp-ab
workload=fixed image and question with four generated tokens per request
batches=${batches}
iterations=${iterations}
order=adaptive-first,q8-warp-first
baseline=adaptive Q8_0 256-thread tile 1/2/4
candidate=Q8_0 single-warp tile 1/2/4/8
correctness=CPU/CUDA token match, service lifecycle, request isolation
model_asset=${model##*/}
mmproj_asset=${mmproj##*/}
image_asset=${image##*/}
decision=adopt q8-warp for the SmolVLM vision entry point when every configured batch improves
EOF

echo "smolvlm_cuda_q8_warp_result_dir=${result_dir}"
echo "smolvlm_cuda_q8_warp_ab=PASS"
