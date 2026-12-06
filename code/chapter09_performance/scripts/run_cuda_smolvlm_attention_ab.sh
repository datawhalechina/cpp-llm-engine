#!/usr/bin/env bash
# Chapter09：固定 GEMV，比较视觉 Attention 的三种线程组织。
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
build_dir="${CHAPTER09_SMOLVLM_ATTENTION_BUILD_DIR:-/tmp/cpp-llm-multimodal-cuda}"
result_dir="${CHAPTER09_SMOLVLM_ATTENTION_RESULT_DIR:-/tmp/cpp-llm-smolvlm-attention-ab}"
batches="${CHAPTER09_SMOLVLM_ATTENTION_BATCHES:-1,2,4}"
rounds="${CHAPTER09_SMOLVLM_ATTENTION_ROUNDS:-2}"
stability_rounds="${CHAPTER09_SMOLVLM_ATTENTION_STABILITY_ROUNDS:-4}"
generation_tokens="${CHAPTER09_SMOLVLM_ATTENTION_GENERATION_TOKENS:-4}"
stability_only="${CHAPTER09_SMOLVLM_ATTENTION_STABILITY_ONLY:-0}"
mmproj="${SMOLVLM_MMPROJ_PATH:-${repo_root}/llama.cpp/models/smolvlm-500m/mmproj-SmolVLM-500M-Instruct-Q8_0.gguf}"
model="${SMOLVLM_MODEL_PATH:-${repo_root}/llama.cpp/models/smolvlm-500m/SmolVLM-500M-Instruct-Q8_0.gguf}"
image="${SMOLVLM_IMAGE_PATH:-${repo_root}/llama.cpp/tools/mtmd/test-1.jpeg}"
question="${SMOLVLM_QUESTION:-What is in the picture?}"
if ! command -v node >/dev/null; then
    echo "Node.js is required to record the source snapshot" >&2
    exit 2
fi
if ! [[ "${batches}" =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ ]] ||
   ! [[ "${rounds}" =~ ^[1-9][0-9]*$ ]] || ((rounds < 2)); then
    echo "batches must be positive integers; rounds must be at least 2" >&2
    exit 2
fi
IFS=',' read -r -a batch_values <<<"${batches}"
if ! [[ "${generation_tokens}" =~ ^([4-9]|[12][0-9]|3[0-2])$ ]] ||
   ! [[ "${stability_only}" =~ ^[01]$ ]]; then
    echo "generation tokens must be 4..32; stability only must be 0 or 1" >&2
    exit 2
fi
if ! [[ "${stability_rounds}" =~ ^([2-9]|1[0-6])$ ]]; then
    echo "stability rounds must be between 2 and 16" >&2
    exit 2
fi
for batch in "${batch_values[@]}"; do
    if ((batch > 16)); then echo "batch must be at most 16" >&2; exit 2; fi
done

if [[ -d "${result_dir}" ]] && [[ -n "$(ls -A "${result_dir}")" ]]; then
    echo "result directory must be empty; preserve earlier failures: ${result_dir}" >&2
    exit 2
fi
mkdir -p "${result_dir}"
MULTIMODAL_CUDA_BUILD_DIR="${build_dir}" \
MULTIMODAL_CUDA_SERVICE_ROUNDS=1 \
MULTIMODAL_CUDA_MIXED_LENGTH_ROUNDS=0 \
MULTIMODAL_CUDA_MIXED_CONTEXT_CAPACITY=shared \
MULTIMODAL_CUDA_SERVICE_ALTERNATE_QUESTION= \
MULTIMODAL_CUDA_SERVICE_ALTERNATE_IMAGE= \
MULTIMODAL_CUDA_LIFECYCLE_ROUNDS=0 \
MULTIMODAL_CUDA_HTTP_STOP_TOKEN= \
MULTIMODAL_CUDA_HTTP_REFILL=0 \
MULTIMODAL_CUDA_GENERATION_TOKENS="${generation_tokens}" \
bash "${repo_root}/code/multimodal/scripts/run_cuda_smolvlm_context.sh" \
    "${mmproj}" "${model}" "${image}" mixed-service "${question}" 1 \
    q8-warp q8-warp three-stage \
    >"${result_dir}/build-and-smoke.txt" 2>"${result_dir}/build-and-smoke.stderr"
executable="${build_dir}/multimodal_cuda_smolvlm_context_inspect"
cuda_home="${CUDA_HOME:-/usr/local/cuda-12.8}"
"${cuda_home}/bin/cuobjdump" --list-elf "${executable}" >"${result_dir}/device-code.txt"
capability="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '.[:space:]')"
if [[ -z "${capability}" ]] ||
   ! grep -q "sm_${capability}\\.cubin" "${result_dir}/device-code.txt"; then
    echo "executable has no native cubin for this GPU; rebuild CUDA objects before timing" >&2
    exit 2
fi
git -C "${repo_root}" rev-parse HEAD >"${result_dir}/revision.txt"
git -C "${repo_root}" diff -- code/cuda code/engine code/multimodal |
    node --input-type=module -e '
        let diff = "";
        process.stdin.setEncoding("utf8");
        for await (const chunk of process.stdin) diff += chunk;
        process.stdout.write(JSON.stringify({diff}, null, 2) + "\n");
    ' >"${result_dir}/source-diff.json"
sha256sum "${executable}" >"${result_dir}/executable.sha256"
field() { awk -v key="$1:" '$1 == key { print $2; exit }' "$2"; }
sha256sum "${model}" "${mmproj}" "${image}" >"${result_dir}/assets.sha256"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv >"${result_dir}/gpu.csv"
"${cuda_home}/bin/nvcc" --version >"${result_dir}/nvcc.txt"
printf '%s\n' "rounds=${rounds}" "batches=${batches}" \
    "generation_tokens=${generation_tokens}" "stability_only=${stability_only}" \
    "stability_rounds=${stability_rounds}" "image=${image}" "question=${question}" \
    'timing_service_rounds=1' 'status=started; no adoption decision' \
    >"${result_dir}/preflight-metadata.txt"
for batch in "${batch_values[@]}"; do
    for path in three-stage warp-softmax; do
        echo "attention_stability path=${path} batch=${batch} rounds=${stability_rounds}"
        output="${result_dir}/stability-${path}-b${batch}.txt"
        "${executable}" "${mmproj}" "${model}" "${image}" \
            --mixed-service "${question}" --service-batch "${batch}" \
            --vision-gemv q8-warp --language-gemv q8-warp \
            --vision-attention "${path}" --service-rounds "${stability_rounds}" \
            --generation-tokens "${generation_tokens}" \
            >"${output}" 2>"${output%.txt}.stderr"
        for check in cpu_cuda_match service_sync_match service_stream_match \
            service_metrics_match service_batch_match service_batch_released service_rejections_match; do
            grep -q "^${check}: true$" "${output}"
        done
        test "$(grep -c '^service_round: .* status=PASS$' "${output}")" = "${stability_rounds}"
    done
    test -n "$(field runtime_generated_tokens "${result_dir}/stability-three-stage-b${batch}.txt")"
    test "$(field runtime_generated_tokens "${result_dir}/stability-three-stage-b${batch}.txt")" = \
        "$(field runtime_generated_tokens "${result_dir}/stability-warp-softmax-b${batch}.txt")"
done
if [[ "${stability_only}" == 1 ]]; then
    echo "smolvlm_attention_result_dir=${result_dir}"
    echo "smolvlm_attention_stability=PASS"
    exit 0
fi
printf 'round\tpath\tbatch\tvision_ms\tprefill_ms\tdecode_ms\tend_to_end_ms\tvision_max_error\n' >"${result_dir}/paired.tsv"
for ((round = 1; round <= rounds; ++round)); do
    paths=(three-stage warp-softmax cooperative)
    if ((round % 2 == 0)); then paths=(cooperative warp-softmax three-stage); fi
    for batch in "${batch_values[@]}"; do
        for path in "${paths[@]}"; do
            echo "attention_cell round=${round} path=${path} batch=${batch}"
            output="${result_dir}/round-${round}-${path}-b${batch}.txt"
            "${executable}" "${mmproj}" "${model}" "${image}" \
                --mixed-service "${question}" --service-batch "${batch}" \
                --vision-gemv q8-warp --language-gemv q8-warp \
                --vision-attention "${path}" --service-rounds 1 \
                --generation-tokens "${generation_tokens}" >"${output}" 2>"${output%.txt}.stderr"
            for check in cpu_cuda_match service_sync_match service_stream_match \
                service_metrics_match service_batch_match service_batch_released service_rejections_match; do
                grep -q "^${check}: true$" "${output}"
            done
            printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
                "${round}" "${path}" "${batch}" \
                "$(field service_vision_ms "${output}")" \
                "$(field service_language_prefill_ms "${output}")" \
                "$(field service_language_decode_ms "${output}")" \
                "$(field service_end_to_end_ms "${output}")" \
                "$(field vision_reference_max_error "${output}")" >>"${result_dir}/paired.tsv"
        done
        baseline="${result_dir}/round-${round}-three-stage-b${batch}.txt"
        for path in warp-softmax cooperative; do
            candidate="${result_dir}/round-${round}-${path}-b${batch}.txt"
            test -n "$(field runtime_generated_tokens "${baseline}")"
            test "$(field runtime_generated_tokens "${baseline}")" = \
                "$(field runtime_generated_tokens "${candidate}")"
        done
    done
done
awk -F '\t' 'NR > 1 { for (i=4; i<=8; i++) {
    if ($i !~ /^[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?$/ || (i<8 && $i<=0)) exit 1
} }' "${result_dir}/paired.tsv"
awk -F '\t' '
    NR > 1 {
        key=$2 SUBSEP $3; n[key]++; vision[key]+=$4; wall[key]+=$7
        batches[$3]=1
    }
    END {
        print "batch\tpath\tmean_vision_ms\tvision_ratio\tmean_end_to_end_ms\tend_to_end_ratio"
        for (batch in batches) {
            base="three-stage" SUBSEP batch
            split("three-stage warp-softmax cooperative", paths, " ")
            for (i=1; i<=3; i++) {
                key=paths[i] SUBSEP batch
                printf "%d\t%s\t%.3f\t%.4f\t%.3f\t%.4f\n", batch, paths[i],
                    vision[key]/n[key], (vision[key]/n[key])/(vision[base]/n[base]),
                    wall[key]/n[key], (wall[key]/n[key])/(wall[base]/n[base])
            }
        }
    }
' "${result_dir}/paired.tsv" >"${result_dir}/summary.tsv"
printf '%s\n' "rounds=${rounds}" "batches=${batches}" \
    "stability_rounds=${stability_rounds}" 'timing_service_rounds=1' \
    "generation_tokens=${generation_tokens}" \
    'order=three-stage,warp-softmax,cooperative; reversed on even rounds' \
    'vision_gemv=q8-warp' 'language_gemv=q8-warp' \
    'correctness=CPU/CUDA tokens, cross-path tokens, sync/SSE, release' \
    'timing=service wall-clock; initial numerical checks outside timed interval' \
    'decision=execution only; inspect per-round and aggregate ratios before adoption' \
    "model=${model}" "mmproj=${mmproj}" "image=${image}" "question=${question}" \
    >"${result_dir}/metadata.txt"
echo "smolvlm_attention_result_dir=${result_dir}"
git -C "${repo_root}" rev-parse HEAD >"${result_dir}/revision.txt"
sha256sum "${model}" "${mmproj}" "${image}" >"${result_dir}/assets.sha256"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv \
    >"${result_dir}/gpu.csv"
"${CUDA_HOME:-/usr/local/cuda-12.8}/bin/nvcc" --version >"${result_dir}/nvcc.txt"
echo "smolvlm_attention_execution=PASS"
