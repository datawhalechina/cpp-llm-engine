#include "case_runner.h"
#include FOUNDATION_ANSWER_FILE

int main() {
  using foundation_test::require;
  using foundation_test::expect_exception;
  foundation_test::Suite tests("fq23");
  tests.run("layout_and_metrics", [] {
    const std::vector<std::vector<float>> rows{{1, 2}, {-3, 4}, {0, 0.5F}}; const auto before = rows;
    const auto a = transfer_rows_baseline(rows); MemoryPipeline pipeline; const auto b = pipeline.transfer_packed(rows);
    require(a.values == std::vector<float>({1, 2, -3, 4, 0, 0.5F}) && b.values == a.values && rows == before, "期望：保持逐行顺序与输入。");
    require(a.metrics.allocation_events == 3 && a.metrics.transfer_calls == 3 && b.metrics.allocation_events == 1 && b.metrics.transfer_calls == 1, "期望：逐行3次，对比打包1次。");
    require(a.metrics.packing_bytes == 6 * sizeof(float) && b.metrics.packing_bytes == 6 * sizeof(float) && a.metrics.transfer_bytes == 6 * sizeof(float) && b.metrics.transfer_bytes == 6 * sizeof(float), "期望：打包与传输字节守恒。");
    require(a.metrics.peak_live_bytes == 2 * sizeof(float) && b.metrics.peak_live_bytes == 6 * sizeof(float) && pipeline.workspace_growths() == 1, "期望：报告缓冲区高水位。");
  });
  tests.run("workspace_reuse_and_growth", [] {
    MemoryPipeline pipeline;
    pipeline.transfer_packed({{1, 2}, {3, 4}});
    const auto same = pipeline.transfer_packed({{5, 6}, {7, 8}}), small = pipeline.transfer_packed({{9}});
    require(same.values == std::vector<float>({5, 6, 7, 8}) && small.values == std::vector<float>({9}) && same.metrics.allocation_events == 0 && small.metrics.allocation_events == 0, "期望：相同或较小负载复用并只返回有效数据。");
    require(pipeline.workspace_capacity_bytes() == 4 * sizeof(float) && small.metrics.peak_live_bytes == 4 * sizeof(float) && small.metrics.transfer_bytes == sizeof(float), "期望：区分高水位与本次传输字节。");
    const auto large = pipeline.transfer_packed({{1, 2, 3}, {4, 5, 6}});
    require(large.metrics.allocation_events == 1 && pipeline.workspace_growths() == 2 && pipeline.workspace_capacity_bytes() == 6 * sizeof(float), "期望：更大负载只增长一次。");
  });
  tests.run("invalid_rows_and_recovery", [] {
    MemoryPipeline pipeline; pipeline.transfer_packed({{1, 2}});
    for (const auto& rows : std::vector<std::vector<std::vector<float>>>{{}, {{}}, {{1}, {2, 3}}, {{1}, {}}}) {
      expect_exception<std::invalid_argument>("std::invalid_argument", [&] { transfer_rows_baseline(rows); });
      expect_exception<std::invalid_argument>("std::invalid_argument", [&] { pipeline.transfer_packed(rows); });
    }
    require(pipeline.workspace_growths() == 1 && pipeline.workspace_capacity_bytes() == 2 * sizeof(float) && pipeline.transfer_packed({{7}}).values == std::vector<float>({7}), "期望：失败不破坏已有工作区。");
  });
  tests.run("single_row", [] {
    MemoryPipeline pipeline; const auto a = transfer_rows_baseline({{2}}), b = pipeline.transfer_packed({{2}});
    require(a.values == b.values && a.metrics.transfer_calls == 1 && b.metrics.transfer_calls == 1 && b.metrics.transfer_bytes == sizeof(float), "期望：单元素路径也可用。");
  });
  return tests.finish();
}
