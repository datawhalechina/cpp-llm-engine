#!/usr/bin/env bash
# Chapter09：按请求 batch 与文本长度采集 SmolVLM CUDA 服务阶段耗时。
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/../../.." && pwd)"
cuda_home="${CUDA_HOME:-/usr/local/cuda-12.8}"
build_dir="${CHAPTER09_SMOLVLM_PIPELINE_BUILD_DIR:-${TMPDIR:-/tmp}/cpp-llm-smolvlm-pipeline-build}"
result_dir="${CHAPTER09_SMOLVLM_PIPELINE_RESULT_DIR:-${TMPDIR:-/tmp}/cpp-llm-smolvlm-pipeline-matrix}"
batches="${CHAPTER09_SMOLVLM_PIPELINE_BATCHES:-1,2,4}"
text_repeats="${CHAPTER09_SMOLVLM_PIPELINE_TEXT_REPEATS:-1,4}"
iterations="${CHAPTER09_SMOLVLM_PIPELINE_ITERATIONS:-2}"
vision_gemv_path="${CHAPTER09_SMOLVLM_PIPELINE_VISION_GEMV_PATH:-adaptive}"
language_gemv_path="${CHAPTER09_SMOLVLM_PIPELINE_LANGUAGE_GEMV_PATH:-adaptive}"
mmproj="${SMOLVLM_MMPROJ_PATH:-${repo_root}/llama.cpp/models/smolvlm-500m/mmproj-SmolVLM-500M-Instruct-Q8_0.gguf}"
model="${SMOLVLM_MODEL_PATH:-${repo_root}/llama.cpp/models/smolvlm-500m/SmolVLM-500M-Instruct-Q8_0.gguf}"
image="${SMOLVLM_IMAGE_PATH:-${repo_root}/llama.cpp/tools/mtmd/test-1.jpeg}"
base_question="${SMOLVLM_QUESTION:-What historic event is shown?}"

validate_list() {
    local name="$1"
    local value="$2"
    if ! [[ "${value}" =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ ]]; then
        echo "${name} must be a comma-separated list of positive integers" >&2
        exit 2
    fi
}

field() {
    local name="$1"
    local path="$2"
    awk -v key="${name}:" '$1 == key { print $2; exit }' "${path}"
}

validate_list CHAPTER09_SMOLVLM_PIPELINE_BATCHES "${batches}"
validate_list CHAPTER09_SMOLVLM_PIPELINE_TEXT_REPEATS "${text_repeats}"
if ! [[ "${iterations}" =~ ^[1-9][0-9]*$ ]]; then
    echo "CHAPTER09_SMOLVLM_PIPELINE_ITERATIONS must be a positive integer" >&2
    exit 2
fi
if [[ "${vision_gemv_path}" != "adaptive" &&
      "${vision_gemv_path}" != "q8-warp" ]]; then
    echo "CHAPTER09_SMOLVLM_PIPELINE_VISION_GEMV_PATH must be adaptive or q8-warp" >&2
    exit 2
fi
for asset in "${mmproj}" "${model}" "${image}"; do
    if [[ ! -f "${asset}" ]]; then
        echo "required asset not found: ${asset}" >&2
        exit 2
    fi
done
if [[ "${language_gemv_path}" != "adaptive" &&
      "${language_gemv_path}" != "q8-warp" ]]; then
    echo "CHAPTER09_SMOLVLM_PIPELINE_LANGUAGE_GEMV_PATH must be adaptive or q8-warp" >&2
    exit 2
fi

mkdir -p "${result_dir}"
CUDA_HOME="${cuda_home}" \
MULTIMODAL_CUDA_BUILD_DIR="${build_dir}" \
bash "${repo_root}/code/multimodal/scripts/run_cuda_smolvlm_context.sh" \
    "${mmproj}" "${model}" "${image}" mixed-service "${base_question}" 1 \
    "${vision_gemv_path}" "${language_gemv_path}" \
    >"${result_dir}/build-and-smoke.txt" 2>"${result_dir}/build-and-smoke.stderr"
grep -q '^cpu_cuda_match: true$' "${result_dir}/build-and-smoke.txt"
grep -q '^service_metrics_match: true$' "${result_dir}/build-and-smoke.txt"

executable="${build_dir}/multimodal_cuda_smolvlm_context_inspect"
printf '%s\n' \
    $'run\tbatch\ttext_repeat\ttext_tokens\tsequence_tokens\trequest_parse_image_decode_ms\tpreprocess_ms\tvision_ms\tembedding_composition_ms\tlanguage_prefill_ms\tlanguage_decode_ms\tend_to_end_ms' \
    >"${result_dir}/matrix.tsv"

IFS=',' read -r -a batch_values <<<"${batches}"
IFS=',' read -r -a repeat_values <<<"${text_repeats}"
for ((run = 1; run <= iterations; ++run)); do
    for batch in "${batch_values[@]}"; do
        for repeat in "${repeat_values[@]}"; do
            question=""
            for ((part = 0; part < repeat; ++part)); do
                question+="${base_question} "
            done
            output="${result_dir}/run-${run}-b${batch}-t${repeat}.txt"
            echo "matrix_cell run=${run} batch=${batch} text_repeat=${repeat}"
            "${executable}" "${mmproj}" "${model}" "${image}" \
                --mixed-service "${question}" --service-batch "${batch}" \
                --vision-gemv "${vision_gemv_path}" --language-gemv "${language_gemv_path}" \
                >"${output}" 2>"${output%.txt}.stderr"
            grep -q '^cpu_cuda_match: true$' "${output}"
            grep -q '^service_metrics_match: true$' "${output}"
            grep -q "^service_batch_size: ${batch}$" "${output}"
            printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
                "${run}" "${batch}" "${repeat}" \
                "$(field text_tokens "${output}")" \
                "$(field sequence_tokens "${output}")" \
                "$(field service_request_parse_image_decode_ms "${output}")" \
                "$(field service_preprocess_ms "${output}")" \
                "$(field service_vision_ms "${output}")" \
                "$(field service_embedding_composition_ms "${output}")" \
                "$(field service_language_prefill_ms "${output}")" \
                "$(field service_language_decode_ms "${output}")" \
                "$(field service_end_to_end_ms "${output}")" \
                >>"${result_dir}/matrix.tsv"
        done
    done
done

awk -F '\t' '
    NR > 1 {
        key = $2 FS $3
        count[key] += 1
        text_tokens[key] += $4
        sequence_tokens[key] += $5
        decode_ms[key] += $6
        preprocess_ms[key] += $7
        vision_ms[key] += $8
        composition_ms[key] += $9
        prefill_ms[key] += $10
        generation_ms[key] += $11
        end_to_end_ms[key] += $12
    }
    END {
        print "batch\ttext_repeat\tsamples\ttext_tokens\tsequence_tokens\trequest_parse_image_decode_ms\tpreprocess_ms\tvision_ms\tembedding_composition_ms\tlanguage_prefill_ms\tlanguage_decode_ms\tend_to_end_ms\tend_to_end_per_request_ms\tvision_share_percent"
        for (key in count) {
            split(key, dimensions, FS)
            n = count[key]
            batch = dimensions[1]
            printf "%d\t%d\t%d\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.2f\n", \
                batch, dimensions[2], n, text_tokens[key] / n, \
                sequence_tokens[key] / n, decode_ms[key] / n, \
                preprocess_ms[key] / n, vision_ms[key] / n, \
                composition_ms[key] / n, prefill_ms[key] / n, \
                generation_ms[key] / n, end_to_end_ms[key] / n, \
                end_to_end_ms[key] / n / batch, \
                100.0 * vision_ms[key] / end_to_end_ms[key]
        }
    }
' "${result_dir}/matrix.tsv" | {
    IFS= read -r header
    printf '%s\n' "${header}"
    sort -t $'\t' -k1,1n -k2,2n
} >"${result_dir}/summary.tsv"

cat >"${result_dir}/metadata.txt" <<EOF
experiment=smolvlm-cuda-service-stage-matrix
workload=fixed image grid with variable request batch and repeated question text
batches=${batches}
text_repeats=${text_repeats}
iterations=${iterations}
generated_tokens_per_request=4
vision_gemv_path=${vision_gemv_path}
language_gemv_path=${language_gemv_path}
model_asset=${model##*/}
mmproj_asset=${mmproj##*/}
image_asset=${image##*/}
correctness=CPU/CUDA token match, service lifecycle, request isolation
note=matrix.tsv stores raw samples and summary.tsv stores arithmetic means; use a paired A/B before changing a default path
EOF

echo "smolvlm_cuda_pipeline_matrix_result_dir=${result_dir}"
echo "smolvlm_cuda_pipeline_matrix=PASS"
