#include <cstddef>
#include <iostream>
#include <vector>

struct MemoryMetrics {
  std::size_t allocation_events = 0;
  std::size_t packing_bytes = 0;
  std::size_t transfer_calls = 0;
  std::size_t transfer_bytes = 0;
  std::size_t peak_live_bytes = 0;
};

struct PipelineResult {
  std::vector<float> values;
  MemoryMetrics metrics;
};

PipelineResult transfer_rows_baseline(
    const std::vector<std::vector<float>>& rows) {
  (void)rows;
  // TODO: copy each row through a temporary buffer and record all metrics.
  return {};
}

class MemoryPipeline {
 public:
  PipelineResult transfer_packed(
      const std::vector<std::vector<float>>& rows) {
    (void)rows;
    // TODO: grow persistent workspace, pack rows, and transfer once.
    return {};
  }

  std::size_t workspace_growths() const { return 0; }
  std::size_t workspace_capacity_bytes() const { return 0; }
};

int main() {
  const std::vector<std::vector<float>> rows = {
      {1.0F, 2.0F}, {3.0F, 4.0F}, {5.0F, 6.0F}};
  const auto baseline = transfer_rows_baseline(rows);
  MemoryPipeline pipeline;
  const auto packed = pipeline.transfer_packed(rows);
  const auto reused = pipeline.transfer_packed({{7.0F, 8.0F}});
  const bool valid =
      packed.values == baseline.values && packed.values.size() == 6 &&
      baseline.metrics.transfer_calls == 3 &&
      packed.metrics.transfer_calls == 1 &&
      packed.metrics.transfer_bytes == baseline.metrics.transfer_bytes &&
      packed.metrics.allocation_events == 1 &&
      reused.metrics.allocation_events == 0 &&
      pipeline.workspace_growths() == 1 &&
      pipeline.workspace_capacity_bytes() == 6 * sizeof(float);
  if (!valid) {
    std::cerr << "complete the memory pipeline and its metrics\n";
    return 1;
  }
  return 0;
}
