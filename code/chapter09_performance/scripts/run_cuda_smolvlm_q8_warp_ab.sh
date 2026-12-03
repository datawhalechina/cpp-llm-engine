#!/usr/bin/env bash
# Chapter09：分别对视觉或语言 Q8_0 执行反向顺序配对实验。
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/../../.." && pwd)"
cuda_home="${CUDA_HOME:-/usr/local/cuda-12.8}"
build_dir="${CHAPTER09_SMOLVLM_Q8_WARP_BUILD_DIR:-${TMPDIR:-/tmp}/cpp-llm-smolvlm-q8-warp-build}"
target="${CHAPTER09_SMOLVLM_Q8_WARP_TARGET:-vision}"
result_dir="${CHAPTER09_SMOLVLM_Q8_WARP_RESULT_DIR:-${TMPDIR:-/tmp}/cpp-llm-smolvlm-${target}-q8-warp-ab}"
batches="${CHAPTER09_SMOLVLM_Q8_WARP_BATCHES:-1,2,4}"
iterations="${CHAPTER09_SMOLVLM_Q8_WARP_ITERATIONS:-2}"
mmproj="${SMOLVLM_MMPROJ_PATH:-${repo_root}/llama.cpp/models/smolvlm-500m/mmproj-SmolVLM-500M-Instruct-Q8_0.gguf}"
model="${SMOLVLM_MODEL_PATH:-${repo_root}/llama.cpp/models/smolvlm-500m/SmolVLM-500M-Instruct-Q8_0.gguf}"
image="${SMOLVLM_IMAGE_PATH:-${repo_root}/llama.cpp/tools/mtmd/test-1.jpeg}"
question="${SMOLVLM_QUESTION:-What historic event is shown?}"
if [[ "${target}" != "vision" && "${target}" != "language" ]]; then
    echo "CHAPTER09_SMOLVLM_Q8_WARP_TARGET must be vision or language" >&2
    exit 2
fi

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
    "${mmproj}" "${model}" "${image}" mixed-service "${question}" 1 adaptive adaptive \
    >"${result_dir}/build-and-smoke.txt" \
    2>"${result_dir}/build-and-smoke.stderr"
grep -q '^cpu_cuda_match: true$' "${result_dir}/build-and-smoke.txt"

executable="${build_dir}/multimodal_cuda_smolvlm_context_inspect"
printf '%s\n' \
    $'run\tpath\tbatch\tvision_ms\tend_to_end_ms\tcpu_cuda_match\tservice_metrics_match\tlanguage_prefill_ms\tlanguage_decode_ms' \
    >"${result_dir}/paired.tsv"
IFS=',' read -r -a batch_values <<<"${batches}"

run_cell() {
    local run="$1"
    local path="$2"
    local batch="$3"
    local output="${result_dir}/run-${run}-${path}-b${batch}.txt"
    local vision_path="${path}"
    local language_path=adaptive
    if [[ "${target}" == "language" ]]; then
        vision_path=q8-warp
        language_path="${path}"
    fi
    echo "smolvlm_q8_warp_cell run=${run} path=${path} batch=${batch}"
    "${executable}" "${mmproj}" "${model}" "${image}" \
        --mixed-service "${question}" --service-batch "${batch}" \
        --vision-gemv "${vision_path}" --language-gemv "${language_path}" \
        >"${output}" 2>"${output%.txt}.stderr"
    grep -q '^cpu_cuda_match: true$' "${output}"
    grep -q '^service_metrics_match: true$' "${output}"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "${run}" "${path}" "${batch}" \
        "$(field service_vision_ms "${output}")" \
        "$(field service_end_to_end_ms "${output}")" \
        "$(field cpu_cuda_match "${output}")" \
        "$(field service_metrics_match "${output}")" \
        "$(field service_language_prefill_ms "${output}")" \
        "$(field service_language_decode_ms "${output}")" \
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

for batch in "${batch_values[@]}"; do
    for ((run = 1; run <= iterations; ++run)); do
        baseline="${result_dir}/run-${run}-adaptive-b${batch}.txt"
        candidate="${result_dir}/run-${run}-q8-warp-b${batch}.txt"
        if [[ "$(field runtime_generated_tokens "${baseline}")" != \
              "$(field runtime_generated_tokens "${candidate}")" ]]; then
            echo "paired generated tokens differ: run=${run} batch=${batch}" >&2
            exit 1
        fi
    done
done

awk -F '\t' -v batches="${batches}" '
    NR > 1 {
        key = $2 FS $3
        count[key] += 1
        vision[key] += $4
        end_to_end[key] += $5
        prefill[key] += $8
        decode[key] += $9
    }
    END {
        print "batch\tadaptive_vision_ms\tq8_warp_vision_ms\tvision_ratio\tadaptive_end_to_end_ms\tq8_warp_end_to_end_ms\tend_to_end_ratio\tadaptive_prefill_ms\tq8_warp_prefill_ms\tprefill_ratio\tadaptive_decode_ms\tq8_warp_decode_ms\tdecode_ratio"
        dimensions = split(batches, values, ",")
        for (dimension = 1; dimension <= dimensions; ++dimension) {
            batch = values[dimension]
            adaptive = "adaptive" FS batch
            candidate = "q8-warp" FS batch
            if (count[adaptive] == 0 || count[candidate] == 0) continue
            adaptive_vision = vision[adaptive] / count[adaptive]
            candidate_vision = vision[candidate] / count[candidate]
            adaptive_end_to_end = end_to_end[adaptive] / count[adaptive]
            candidate_end_to_end = end_to_end[candidate] / count[candidate]
            adaptive_prefill = prefill[adaptive] / count[adaptive]
            candidate_prefill = prefill[candidate] / count[candidate]
            adaptive_decode = decode[adaptive] / count[adaptive]
            candidate_decode = decode[candidate] / count[candidate]
            printf "%d\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\n", \
                batch, adaptive_vision, candidate_vision, \
                candidate_vision / adaptive_vision, adaptive_end_to_end, \
                candidate_end_to_end, candidate_end_to_end / adaptive_end_to_end, \
                adaptive_prefill, candidate_prefill, candidate_prefill / adaptive_prefill, \
                adaptive_decode, candidate_decode, candidate_decode / adaptive_decode
        }
    }
' "${result_dir}/paired.tsv" >"${result_dir}/summary.tsv"

cat >"${result_dir}/metadata.txt" <<EOF
experiment=smolvlm-cuda-q8-warp-ab
target=${target}
workload=fixed image and question with four generated tokens per request
batches=${batches}
iterations=${iterations}
order=adaptive-first,q8-warp-first
baseline=adaptive Q8_0 256-thread tile 1/2/4 for the selected target
candidate=Q8_0 single-warp tile 1/2/4/8
correctness=CPU/CUDA token match, service lifecycle, request isolation
model_asset=${model##*/}
mmproj_asset=${mmproj##*/}
image_asset=${image##*/}
decision=execution and token checks only; inspect paired stage and end-to-end times before adoption
EOF

echo "smolvlm_cuda_q8_warp_result_dir=${result_dir}"
echo "smolvlm_cuda_q8_warp_ab=PASS"
