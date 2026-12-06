#!/usr/bin/env bash
# 多模态 CUDA：把真实视觉 embedding 送入 SmolVLM CUDA 语言 Context。
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source_dir="$(cd "${script_dir}/.." && pwd)"
repo_root="$(cd "${source_dir}/../.." && pwd)"
cuda_home="${CUDA_HOME:-/usr/local/cuda-12.8}"
mmproj="${1:-${repo_root}/llama.cpp/models/smolvlm-500m/mmproj-SmolVLM-500M-Instruct-Q8_0.gguf}"
model="${2:-${repo_root}/llama.cpp/models/smolvlm-500m/SmolVLM-500M-Instruct-Q8_0.gguf}"
image="${3:-${source_dir}/tests/fixtures/two_by_two.ppm}"
mode="${4:-single-row}"
question="${5:-What historic event is shown? Answer in one short sentence.}"
service_batch="${6:-2}"
vision_gemv_path="${7:-q8-warp}"
language_gemv_path="${8:-q8-warp}"
vision_attention_path="${9:-three-stage}"
validation_runs="${10:-1}"
service_rounds="${MULTIMODAL_CUDA_SERVICE_ROUNDS:-1}"
generation_tokens="${MULTIMODAL_CUDA_GENERATION_TOKENS:-4}"
mixed_length_rounds="${MULTIMODAL_CUDA_MIXED_LENGTH_ROUNDS:-0}"
mixed_capacity="${MULTIMODAL_CUDA_MIXED_CONTEXT_CAPACITY:-shared}"
alternate_question="${MULTIMODAL_CUDA_SERVICE_ALTERNATE_QUESTION:-}"
alternate_image="${MULTIMODAL_CUDA_SERVICE_ALTERNATE_IMAGE:-}"
lifecycle_rounds="${MULTIMODAL_CUDA_LIFECYCLE_ROUNDS:-0}"
http_stop_token="${MULTIMODAL_CUDA_HTTP_STOP_TOKEN:-}"
http_refill="${MULTIMODAL_CUDA_HTTP_REFILL:-0}"
http_options=()
mixed_options=()
build_dir="${MULTIMODAL_CUDA_BUILD_DIR:-${TMPDIR:-/tmp}/cpp-llm-multimodal-cuda}"
llama_cpp_root="${LLAMA_CPP_ROOT:-${repo_root}/llama.cpp}"
llama_cpp_build_dir="${LLAMA_CPP_BUILD_DIR:-${llama_cpp_root}/build}"

if ! [[ "${generation_tokens}" =~ ^([4-9]|[12][0-9]|3[0-2])$ ]]; then
    echo "generation tokens must be between 4 and 32" >&2
    exit 2
fi
if [[ "${generation_tokens}" != 4 && "${mode}" != mixed-prompt && "${mode}" != mixed-service ]]; then
    echo "generation tokens requires mixed-prompt or mixed-service" >&2
    exit 2
fi
if ! [[ "${mixed_length_rounds}" =~ ^([0-9]|1[0-6])$ ]]; then
    echo "mixed length rounds must be between 0 and 16" >&2
    exit 2
fi
if [[ "${mixed_capacity}" != shared && "${mixed_capacity}" != per-request ]]; then
    echo "mixed context capacity must be shared or per-request" >&2
    exit 2
fi
if [[ "${mixed_capacity}" == per-request && "${mixed_length_rounds}" == 0 ]]; then
    echo "per-request capacity requires mixed length validation" >&2
    exit 2
fi
if [[ "${mixed_length_rounds}" != 0 ]]; then
    if [[ "${mode}" != mixed-service ]]; then
        echo "mixed length validation requires mixed-service" >&2
        exit 2
    fi
    mixed_options=(--mixed-length-rounds "${mixed_length_rounds}" --mixed-context-capacity "${mixed_capacity}")
fi
for asset in "${mmproj}" "${model}" "${image}"; do
    if [[ ! -f "${asset}" ]]; then
        echo "required asset not found: ${asset}" >&2
        exit 2
    fi
done
if [[ -n "${alternate_question}" ]]; then
    if [[ "${mode}" != mixed-service || "${service_batch}" != 2 ||
          ! "${service_rounds}" =~ ^([4-9]|1[0-6])$ || "${mixed_length_rounds}" != 0 ||
          "${alternate_question}" == "${question}" ]]; then
        echo "alternate question requires mixed-service, batch 2, 4..16 service rounds, distinct questions and no prefix-mixed mode" >&2
        exit 2
    fi
    http_options=(--service-alternate-question "${alternate_question}")
fi
if [[ -n "${alternate_image}" ]]; then
    if [[ "${mode}" != mixed-service || "${service_batch}" != 2 ||
          ! "${service_rounds}" =~ ^([4-9]|1[0-6])$ || "${mixed_length_rounds}" != 0 ||
          -n "${alternate_question}" || ! -f "${alternate_image}" ]]; then
        echo "alternate image requires an existing file, mixed-service, batch 2, 4..16 rounds, a fixed question and no prefix-mixed mode" >&2
        exit 2
    fi
    http_options=(--service-alternate-image "${alternate_image}")
fi
if [[ "${lifecycle_rounds}" != 0 ]]; then
    if [[ ! "${lifecycle_rounds}" =~ ^([2-9]|1[0-6])$ || -z "${alternate_image}" || "${generation_tokens}" -lt 8 ]]; then
        echo "lifecycle rounds requires 2..16, alternate images and at least eight generation tokens" >&2
        exit 2
    fi
    http_options+=(--lifecycle-rounds "${lifecycle_rounds}")
fi
if [[ -n "${http_stop_token}" ]]; then
    if [[ ! "${http_stop_token}" =~ ^[0-9]+$ || -z "${alternate_image}" || "${generation_tokens}" -lt 8 ]]; then
        echo "HTTP stop token requires a nonnegative token ID, alternate images and at least eight generation tokens" >&2
        exit 2
    fi
    http_options+=(--http-stop-token "${http_stop_token}")
fi
if [[ "${http_refill}" != 0 ]]; then
    if [[ "${http_refill}" != 1 || -z "${http_stop_token}" ]]; then
        echo "HTTP refill requires 0/1 and an explicit HTTP stop token" >&2
        exit 2
    fi
    http_options+=(--http-refill)
fi
if ! [[ "${validation_runs}" =~ ^([1-9]|1[0-6])$ ]]; then
    echo "validation runs must be between 1 and 16" >&2
    exit 2
fi
if [[ "${validation_runs}" != 1 && "${mode}" != "mixed-service" ]]; then
    echo "repeated validation through this script requires mixed-service" >&2
    exit 2
fi
if ! [[ "${service_rounds}" =~ ^([1-9]|1[0-6])$ ]]; then
    echo "service rounds must be between 1 and 16" >&2
    exit 2
fi
if [[ "${service_rounds}" != 1 && "${mode}" != "mixed-service" ]]; then
    echo "service rounds requires mixed-service" >&2
    exit 2
fi
if [[ "${mode}" != "single-row" && "${mode}" != "full-tile" && \
      "${mode}" != "mixed-prompt" && "${mode}" != "mixed-service" ]]; then
    echo "context mode must be single-row, full-tile, mixed-prompt, or mixed-service" >&2
    exit 2
fi
if [[ "${language_gemv_path}" != "adaptive" &&
      "${language_gemv_path}" != "q8-warp" ]]; then
    echo "language GEMV path must be adaptive or q8-warp" >&2
    exit 2
fi
if [[ "${vision_gemv_path}" != "adaptive" &&
      "${vision_gemv_path}" != "q8-warp" ]]; then
    echo "vision GEMV path must be adaptive or q8-warp" >&2
    exit 2
fi

cmake_options=(
    -DMULTIMODAL_ENABLE_CUDA=ON
    -DCMAKE_CUDA_COMPILER="${cuda_home}/bin/nvcc"
    -DMULTIMODAL_CUDA_SMOLVLM_MMPROJ="${mmproj}"
    -DMULTIMODAL_CUDA_SMOLVLM_MODEL="${model}"
    -DMULTIMODAL_CUDA_SMOLVLM_IMAGE="${image}"
    -DCMAKE_BUILD_TYPE=Release
)
case "${vision_attention_path}" in
    three-stage|warp-softmax|cooperative) ;;
    *) echo "invalid vision attention path: ${vision_attention_path}" >&2; exit 2 ;;
esac
if [[ "${mode}" == "mixed-prompt" || "${mode}" == "mixed-service" ]]; then
    if [[ ! -f "${llama_cpp_root}/include/llama.h" || \
          ! -d "${llama_cpp_build_dir}/bin" ]]; then
        echo "mixed-prompt requires a built llama.cpp checkout" >&2
        exit 2
    fi
    cmake_options+=(
        -DMULTIMODAL_ENABLE_LLAMA_CPP_TOKENIZER=ON
        -DLLAMA_CPP_ROOT="${llama_cpp_root}"
        -DLLAMA_CPP_BUILD_DIR="${llama_cpp_build_dir}"
    )
fi
if [[ "${mode}" == "mixed-service" ]]; then
    cmake_options+=(
        -DMULTIMODAL_ENABLE_SERVICE_INTEGRATION=ON
    )
fi

cmake -S "${source_dir}" -B "${build_dir}" \
    "${cmake_options[@]}"
cmake --build "${build_dir}" \
    --target multimodal_cuda_smolvlm_context_inspect -j2
if [[ "${mode}" == "mixed-prompt" ]]; then
    "${build_dir}/multimodal_cuda_smolvlm_context_inspect" \
        "${mmproj}" "${model}" "${image}" --mixed-prompt "${question}" \
        --generation-tokens "${generation_tokens}" \
        --vision-gemv "${vision_gemv_path}" --language-gemv "${language_gemv_path}" \
        --vision-attention "${vision_attention_path}"
elif [[ "${mode}" == "mixed-service" ]]; then
    "${build_dir}/multimodal_cuda_smolvlm_context_inspect" \
        "${mmproj}" "${model}" "${image}" --mixed-service "${question}" \
        --service-batch "${service_batch}" \
        --validation-runs "${validation_runs}" \
        --service-rounds "${service_rounds}" \
        --generation-tokens "${generation_tokens}" \
        "${mixed_options[@]}" \
        "${http_options[@]}" \
        --vision-gemv "${vision_gemv_path}" --language-gemv "${language_gemv_path}" \
        --vision-attention "${vision_attention_path}"
elif [[ "${mode}" == "full-tile" ]]; then
    "${build_dir}/multimodal_cuda_smolvlm_context_inspect" \
        "${mmproj}" "${model}" "${image}" --full-tile \
        --vision-gemv "${vision_gemv_path}" --language-gemv "${language_gemv_path}" \
        --vision-attention "${vision_attention_path}"
else
    ctest --test-dir "${build_dir}" \
        -R '^multimodal_cuda_smolvlm_context_test$' --output-on-failure
fi
