#include "case_runner.h"
#include <limits>
#include FOUNDATION_ANSWER_FILE

int main() {
  using foundation_test::require;
  using foundation_test::expect_exception;
  foundation_test::Suite tests("fq13");
  tests.run("zero_capacity", [] { expect_exception<std::invalid_argument>("std::invalid_argument", [] { BatchLayout batch(0); }); });
  tests.run("empty_layout", [] {
    BatchLayout batch(3);
    require(batch.batch_size() == 0 && batch.active_tokens() == 0 && batch.padded_tokens() == 0 && batch.max_sequence_length() == 0, "期望：空批次的计数均为0。");
    expect_exception<std::out_of_range>("std::out_of_range", [&] { batch.row_offset(0); });
  });
  tests.run("ragged_layout", [] {
    BatchLayout batch(3); require(batch.add(5) && batch.add(2) && batch.add(4), "期望：接收合法序列。");
    require(batch.batch_size() == 3 && batch.active_tokens() == 11 && batch.padded_tokens() == 15 && batch.max_sequence_length() == 5, "期望：有效词元11，补齐词元15。");
    for (std::size_t i = 0; i < 3; ++i) require(batch.row_offset(i) == i * 5, "期望：每行按最长长度寻址。");
    require(batch.valid_tokens_in_row(1) == 2, "期望：保留各行真实长度。");
  });
  tests.run("longer_row_updates_offsets", [] {
    BatchLayout batch(3); batch.add(2); batch.add(1); require(batch.row_offset(1) == 2, "期望：初始行距2。");
    batch.add(7); require(batch.row_offset(1) == 7 && batch.row_offset(2) == 14 && batch.padded_tokens() == 21, "期望：新增长序列更新行距。");
  });
  tests.run("rejected_add_preserves_layout", [] {
    BatchLayout batch(2); require(!batch.add(0) && batch.batch_size() == 0, "期望：拒绝长度0。");
    batch.add(3); batch.add(1); require(!batch.add(9) && batch.max_sequence_length() == 3 && batch.active_tokens() == 4, "期望：满批次失败不改布局。");
  });
  tests.run("invalid_rows", [] {
    BatchLayout batch(1); batch.add(2);
    expect_exception<std::out_of_range>("std::out_of_range", [&] { batch.row_offset(1); });
    expect_exception<std::out_of_range>("std::out_of_range", [&] { batch.valid_tokens_in_row(1); });
  });
  tests.run("overflow", [] {
    BatchLayout batch(3); const auto max = std::numeric_limits<std::size_t>::max();
    batch.add(max); require(batch.padded_tokens() == max && batch.row_offset(0) == 0, "期望：最大合法值可表示。");
    batch.add(1);
    expect_exception<std::overflow_error>("std::overflow_error", [&] { batch.padded_tokens(); });
    expect_exception<std::overflow_error>("std::overflow_error", [&] { batch.active_tokens(); });
    require(batch.row_offset(1) == max, "期望：行1偏移仍可表示。");
    batch.add(1);
    expect_exception<std::overflow_error>("std::overflow_error", [&] { batch.row_offset(2); });
  });
  return tests.finish();
}
