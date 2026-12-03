#!/usr/bin/env bash
# Chapter09：比较 SmolVLM CUDA 服务在不同请求 batch 下的计算核与搬运。
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/../../.." && pwd)"
cuda_home="${CUDA_HOME:-/usr/local/cuda-12.8}"
build_dir="${CHAPTER09_SMOLVLM_PIPELINE_PROFILE_BUILD_DIR:-${TMPDIR:-/tmp}/cpp-llm-smolvlm-pipeline-profile-build}"
result_dir="${CHAPTER09_SMOLVLM_PIPELINE_PROFILE_RESULT_DIR:-${TMPDIR:-/tmp}/cpp-llm-smolvlm-pipeline-profile}"
batches="${CHAPTER09_SMOLVLM_PIPELINE_PROFILE_BATCHES:-1,4}"
vision_gemv_path="${CHAPTER09_SMOLVLM_PIPELINE_PROFILE_VISION_GEMV_PATH:-adaptive}"
language_gemv_path="${CHAPTER09_SMOLVLM_PIPELINE_PROFILE_LANGUAGE_GEMV_PATH:-adaptive}"
vision_attention_path="${CHAPTER09_SMOLVLM_PIPELINE_PROFILE_ATTENTION_PATH:-three-stage}"
mmproj="${SMOLVLM_MMPROJ_PATH:-${repo_root}/llama.cpp/models/smolvlm-500m/mmproj-SmolVLM-500M-Instruct-Q8_0.gguf}"
model="${SMOLVLM_MODEL_PATH:-${repo_root}/llama.cpp/models/smolvlm-500m/SmolVLM-500M-Instruct-Q8_0.gguf}"
image="${SMOLVLM_IMAGE_PATH:-${repo_root}/llama.cpp/tools/mtmd/test-1.jpeg}"
question="${SMOLVLM_QUESTION:-What historic event is shown?}"

if [[ ! "${batches}" =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ ]]; then
    echo "CHAPTER09_SMOLVLM_PIPELINE_PROFILE_BATCHES must contain positive integers" >&2
    exit 2
fi
if [[ "${vision_gemv_path}" != "adaptive" &&
      "${vision_gemv_path}" != "q8-warp" ]]; then
    echo "CHAPTER09_SMOLVLM_PIPELINE_PROFILE_VISION_GEMV_PATH must be adaptive or q8-warp" >&2
    exit 2
fi
if [[ ! -x "${cuda_home}/bin/nsys" ]]; then
    echo "nsys not found under ${cuda_home}" >&2
    exit 2
fi
if [[ "${language_gemv_path}" != "adaptive" &&
      "${language_gemv_path}" != "q8-warp" ]]; then
    echo "CHAPTER09_SMOLVLM_PIPELINE_PROFILE_LANGUAGE_GEMV_PATH must be adaptive or q8-warp" >&2
    exit 2
fi
mkdir -p "${result_dir}"
case "${vision_attention_path}" in
    three-stage|warp-softmax|cooperative) ;;
    *) echo "invalid vision attention path: ${vision_attention_path}" >&2; exit 2 ;;
esac

CUDA_HOME="${cuda_home}" \
MULTIMODAL_CUDA_BUILD_DIR="${build_dir}" \
bash "${repo_root}/code/multimodal/scripts/run_cuda_smolvlm_context.sh" \
    "${mmproj}" "${model}" "${image}" mixed-service "${question}" 1 \
    "${vision_gemv_path}" "${language_gemv_path}" "${vision_attention_path}" \
    >"${result_dir}/build-and-smoke.txt" 2>"${result_dir}/build-and-smoke.stderr"
grep -q '^service_metrics_match: true$' "${result_dir}/build-and-smoke.txt"

executable="${build_dir}/multimodal_cuda_smolvlm_context_inspect"
IFS=',' read -r -a batch_values <<<"${batches}"
for batch in "${batch_values[@]}"; do
    profile_base="${result_dir}/service-batch-${batch}"
    "${cuda_home}/bin/nsys" profile \
        --trace=cuda,osrt \
        --sample=none \
        --cpuctxsw=none \
        --capture-range=cudaProfilerApi \
        --capture-range-end=stop \
        --force-overwrite=true \
        --output="${profile_base}" \
        "${executable}" "${mmproj}" "${model}" "${image}" \
        --mixed-service "${question}" --service-batch "${batch}" \
        --vision-gemv "${vision_gemv_path}" --language-gemv "${language_gemv_path}" \
        --vision-attention "${vision_attention_path}" \
        >"${result_dir}/program-output-b${batch}.txt" \
        2>"${result_dir}/program-output-b${batch}.stderr"
    grep -q '^service_metrics_match: true$' \
        "${result_dir}/program-output-b${batch}.txt"

    "${cuda_home}/bin/nsys" stats --force-export=true \
        --report cuda_gpu_kern_sum --format csv "${profile_base}.nsys-rep" |
        sed -n '/^Time (%)/,$p' | sed -e 's/[[:space:]]*$//' -e '/^$/d' \
        >"${result_dir}/kernel-summary-b${batch}.csv"
    "${cuda_home}/bin/nsys" stats --force-export=true \
        --report cuda_api_sum --format csv "${profile_base}.nsys-rep" |
        sed -n '/^Time (%)/,$p' | sed -e 's/[[:space:]]*$//' -e '/^$/d' \
        >"${result_dir}/cuda-api-summary-b${batch}.csv"
    "${cuda_home}/bin/nsys" stats --force-export=true \
        --report cuda_gpu_mem_time_sum --format csv "${profile_base}.nsys-rep" |
        sed -n '/^Time (%)/,$p' | sed -e 's/[[:space:]]*$//' -e '/^$/d' \
        >"${result_dir}/memory-time-summary-b${batch}.csv"
    "${cuda_home}/bin/nsys" stats --force-export=true \
        --report cuda_gpu_mem_size_sum --format csv "${profile_base}.nsys-rep" |
        sed -n '/^Total/,$p' | sed -e 's/[[:space:]]*$//' -e '/^$/d' \
        >"${result_dir}/memory-size-summary-b${batch}.csv"
    rm -f "${profile_base}.nsys-rep" "${profile_base}.sqlite"
done

cat >"${result_dir}/metadata.txt" <<EOF
experiment=smolvlm-cuda-service-pipeline-profile
workload=fixed image, question and four generated tokens per request
batches=${batches}
capture_range=HTTP preparation through generation completion
vision_gemv_path=${vision_gemv_path}
language_gemv_path=${language_gemv_path}
vision_attention_path=${vision_attention_path}
model_asset=${model##*/}
mmproj_asset=${mmproj##*/}
image_asset=${image##*/}
profiler=Nsight Systems
correctness=PASS
EOF
"${cuda_home}/bin/nsys" --version >>"${result_dir}/metadata.txt"

echo "smolvlm_cuda_pipeline_profile_result_dir=${result_dir}"
echo "smolvlm_cuda_pipeline_profile=PASS"
