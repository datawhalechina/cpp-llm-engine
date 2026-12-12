// Complete reference solution for FQ23.
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <stdexcept>
#include <utility>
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

void validate_rows(const std::vector<std::vector<float>>& rows) {
  if (rows.empty() || rows.front().empty()) {
    throw std::invalid_argument("rows must not be empty");
  }
  const std::size_t width = rows.front().size();
  for (const auto& row : rows) {
    if (row.size() != width) {
      throw std::invalid_argument("rows must have equal width");
    }
  }
}

class TransferSink {
 public:
  void transfer(const float* values, std::size_t count) {
    if (values == nullptr || count == 0) {
      throw std::invalid_argument("transfer must not be empty");
    }
    values_.insert(values_.end(), values, values + count);
    ++calls_;
    bytes_ += count * sizeof(float);
  }

  std::vector<float> take() { return std::move(values_); }
  std::size_t calls() const { return calls_; }
  std::size_t bytes() const { return bytes_; }

 private:
  std::vector<float> values_;
  std::size_t calls_ = 0;
  std::size_t bytes_ = 0;
};

PipelineResult transfer_rows_baseline(
    const std::vector<std::vector<float>>& rows) {
  validate_rows(rows);
  TransferSink sink;
  MemoryMetrics metrics;
  for (const auto& row : rows) {
    std::vector<float> temporary(row);
    ++metrics.allocation_events;
    metrics.packing_bytes += temporary.size() * sizeof(float);
    metrics.peak_live_bytes =
        std::max(metrics.peak_live_bytes, temporary.size() * sizeof(float));
    sink.transfer(temporary.data(), temporary.size());
  }
  metrics.transfer_calls = sink.calls();
  metrics.transfer_bytes = sink.bytes();
  return {sink.take(), metrics};
}

class MemoryPipeline {
 public:
  PipelineResult transfer_packed(
      const std::vector<std::vector<float>>& rows) {
    validate_rows(rows);
    const std::size_t element_count = rows.size() * rows.front().size();
    MemoryMetrics metrics;
    if (workspace_.size() < element_count) {
      workspace_.resize(element_count);
      ++workspace_growths_;
      ++metrics.allocation_events;
    }

    std::size_t offset = 0;
    for (const auto& row : rows) {
      std::copy(row.begin(), row.end(), workspace_.begin() + offset);
      offset += row.size();
    }
    metrics.packing_bytes = element_count * sizeof(float);
    metrics.peak_live_bytes = workspace_.size() * sizeof(float);

    TransferSink sink;
    sink.transfer(workspace_.data(), element_count);
    metrics.transfer_calls = sink.calls();
    metrics.transfer_bytes = sink.bytes();
    return {sink.take(), metrics};
  }

  std::size_t workspace_growths() const { return workspace_growths_; }
  std::size_t workspace_capacity_bytes() const {
    return workspace_.size() * sizeof(float);
  }

 private:
  std::vector<float> workspace_;
  std::size_t workspace_growths_ = 0;
};

#ifndef FOUNDATION_NO_MAIN
int main() {
  const std::vector<std::vector<float>> rows = {
      {1.0F, 2.0F}, {3.0F, 4.0F}, {5.0F, 6.0F}};
  const auto baseline = transfer_rows_baseline(rows);

  MemoryPipeline pipeline;
  const auto packed = pipeline.transfer_packed(rows);
  assert(packed.values == baseline.values);
  assert(baseline.metrics.allocation_events == 3);
  assert(baseline.metrics.transfer_calls == 3);
  assert(baseline.metrics.packing_bytes == 6 * sizeof(float));
  assert(baseline.metrics.transfer_bytes == 6 * sizeof(float));
  assert(baseline.metrics.peak_live_bytes == 2 * sizeof(float));
  assert(packed.metrics.allocation_events == 1);
  assert(packed.metrics.transfer_calls == 1);
  assert(packed.metrics.packing_bytes == baseline.metrics.packing_bytes);
  assert(packed.metrics.transfer_bytes == baseline.metrics.transfer_bytes);
  assert(packed.metrics.peak_live_bytes == 6 * sizeof(float));
  assert(pipeline.workspace_growths() == 1);

  const auto reused = pipeline.transfer_packed({{7.0F, 8.0F}});
  assert((reused.values == std::vector<float>{7.0F, 8.0F}));
  assert(reused.metrics.allocation_events == 0);
  assert(reused.metrics.transfer_calls == 1);
  assert(pipeline.workspace_growths() == 1);
  assert(pipeline.workspace_capacity_bytes() == 6 * sizeof(float));

  bool rejected = false;
  try {
    (void)pipeline.transfer_packed({{1.0F}, {2.0F, 3.0F}});
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);
  return 0;
}
#endif
