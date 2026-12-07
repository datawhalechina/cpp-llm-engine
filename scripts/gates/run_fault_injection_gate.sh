#!/usr/bin/env bash
# 故障注入专项门：用严格警告和 Sanitizer 验证注入器、事务回滚与终态释放。
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
quality_gate="${repo_root}/scripts/gates/run_cpp_quality_gate.sh"

echo "[fault-injection] testing infrastructure"
bash "${quality_gate}" \
    code/testing \
    '^cpp_llm_testing_self_test$'

echo "[fault-injection] scheduler transaction rollback"
bash "${quality_gate}" \
    code/chapter08_scheduling \
    '^chapter08_cache_transaction_test$'

echo "[fault-injection] paged allocation and prefix cleanup retry"
bash "${quality_gate}" \
    code/chapter07_kv_cache \
    '^(chapter07_block_pool_test|chapter07_radix_prefix_cache_test)$'

echo "[fault-injection] serving terminal release"
bash "${quality_gate}" \
    code/chapter10_serving \
    '^(chapter10_service_core_test|chapter10_terminal_release_test|chapter10_http_contract_test|chapter10_async_service_test|chapter10_request_preparer_test)$'

echo "[fault-injection] passed"
