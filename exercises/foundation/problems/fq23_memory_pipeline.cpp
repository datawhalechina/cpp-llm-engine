/*
FQ23：内存打包流水线

补全 transfer_rows_baseline() 和 transfer_packed()。
基线逐行创建临时数组并传输；打包路径使用可增长、可复用的工作区，只传输一次。
输出均按行展开；空输入、空行、宽度不一致抛 std::invalid_argument。
记录本次工作区分配次数、打包字节、传输次数/字节和缓冲区高水位。
计数只描述临时缓冲区模型，不包括输入、传输接收器和返回数组的分配。
相同或更小的后续输入不增长工作区；validate_rows() 已提供，在两路径开始时调用。CUDA扩展见题库说明。
作答：bash exercises/foundation/solve.sh fq23
*/
#include <iostream>
#include <stdexcept>
#include <algorithm>
#include <cassert>
#include <cstddef>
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
    (void)rows;
    // TODO: fq23-baseline
    throw std::logic_error("请完成 fq23-baseline");
  }

class MemoryPipeline {
 public:
  PipelineResult transfer_packed(
      const std::vector<std::vector<float>>& rows) {
    (void)rows; (void)workspace_growths_;
    // TODO: fq23-packed
    throw std::logic_error("请完成 fq23-packed");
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
  try {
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
  } catch (const std::exception& error) {
    std::cerr << "自测失败：" << error.what() << '\n';
    return 1;
  }
}
#endif
