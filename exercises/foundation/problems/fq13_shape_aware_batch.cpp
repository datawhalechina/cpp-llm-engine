/*
FQ13：批次内存布局

补全 add(length)、padded_tokens() 和 row_offset(row)。
长度0或批次已满时 add 返回false且保持原状；构造容量0抛 std::invalid_argument。
每行补齐到当前最长序列，行偏移为 row * 最长长度；非法行抛 std::out_of_range。
总长度或偏移无法用 size_t 表示时抛 std::overflow_error，检查乘法的函数已提供。
示例：长度{5,2,4}的有效词元11个，补齐后15个，行偏移{0,5,10}。
作答：bash exercises/foundation/solve.sh fq13
*/
#include <iostream>
#include <stdexcept>
#include <cassert>
#include <cstddef>
#include <vector>
#include <limits>

std::size_t checked_layout_product(std::size_t a, std::size_t b) {
  if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) throw std::overflow_error("layout product");
  return a * b;
}

class BatchLayout {
 public:
  explicit BatchLayout(std::size_t capacity) : capacity_(capacity) {
    if (capacity == 0) throw std::invalid_argument("batch capacity must not be zero");
  }

  bool add(std::size_t sequence_length) {
    (void)sequence_length; (void)capacity_;
    // TODO: fq13-add
    throw std::logic_error("请完成 fq13-add");
  }

  std::size_t batch_size() const { return lengths_.size(); }

  std::size_t max_sequence_length() const {
    std::size_t result = 0;
    for (std::size_t length : lengths_) {
      if (length > result) result = length;
    }
    return result;
  }

  std::size_t padded_tokens() const {

    // TODO: fq13-padded
    throw std::logic_error("请完成 fq13-padded");
  }

  std::size_t active_tokens() const {
    std::size_t result = 0;
    for (std::size_t length : lengths_) {
      if (length > std::numeric_limits<std::size_t>::max() - result) throw std::overflow_error("active tokens");
      result += length;
    }
    return result;
  }

  std::size_t row_offset(std::size_t row) const {
    (void)row;
    // TODO: fq13-offset
    throw std::logic_error("请完成 fq13-offset");
  }

  std::size_t valid_tokens_in_row(std::size_t row) const {
    if (row >= batch_size()) throw std::out_of_range("batch row");
    return lengths_[row];
  }

 private:
  std::size_t capacity_;
  std::vector<std::size_t> lengths_;
};

#ifndef FOUNDATION_NO_MAIN
int main() {
  try {
  BatchLayout batch(3);
  assert(batch.add(5));
  assert(batch.add(2));
  assert(batch.add(4));
  assert(!batch.add(3));
  assert(!batch.add(0));
  assert(batch.batch_size() == 3);
  assert(batch.max_sequence_length() == 5);
  assert(batch.active_tokens() == 11);
  assert(batch.padded_tokens() == 15);
  assert(batch.row_offset(0) == 0);
  assert(batch.row_offset(1) == 5);
  assert(batch.row_offset(2) == 10);
  assert(batch.valid_tokens_in_row(1) == 2);

  bool rejected = false;
  try {
    (void)batch.row_offset(3);
  } catch (const std::out_of_range&) {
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
