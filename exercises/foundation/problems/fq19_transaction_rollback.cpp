/*
FQ19：两槽写入事务

补全 write_pair()。同时预留两个空闲槽，写入两值后一起提交。
fail_after_first_write 为true时模拟首个写入后的失败，回滚两槽并清零，返回false。
同一槽、越界槽或已占用槽返回false且保持原状；成功返回true。
release() 与状态计数已提供，用它们验证预留、提交、回滚和复用。
作答：bash exercises/foundation/solve.sh fq19
*/
#include <iostream>
#include <stdexcept>
#include <cassert>
#include <cstddef>
#include <vector>

class TransactionalSlots {
 public:
  explicit TransactionalSlots(std::size_t count)
      : states_(count, State::Free), values_(count, 0) {
    if (count == 0) throw std::invalid_argument("slot count must not be zero");
  }

  bool write_pair(std::size_t first, std::size_t second, int first_value,
                  int second_value, bool fail_after_first_write) {
    (void)first; (void)second; (void)first_value; (void)second_value; (void)fail_after_first_write;
    // TODO: fq19-pair
    throw std::logic_error("请完成 fq19-pair");
  }

  bool release(std::size_t index) {
    if (index >= states_.size() || states_[index] != State::Committed) return false;
    states_[index] = State::Free;
    values_[index] = 0;
    return true;
  }

  std::size_t free_count() const { return count(State::Free); }
  std::size_t reserved_count() const { return count(State::Reserved); }
  std::size_t committed_count() const { return count(State::Committed); }
  int value(std::size_t index) const { return values_.at(index); }

 private:
  enum class State { Free, Reserved, Committed };

  void reserve(std::size_t index) { states_[index] = State::Reserved; }
  void commit(std::size_t index) { states_[index] = State::Committed; }
  void rollback(std::size_t index) {
    states_[index] = State::Free;
    values_[index] = 0;
  }
  std::size_t count(State state) const {
    std::size_t result = 0;
    for (State current : states_) {
      if (current == state) ++result;
    }
    return result;
  }

  std::vector<State> states_;
  std::vector<int> values_;
};

#ifndef FOUNDATION_NO_MAIN
int main() {
  try {
  TransactionalSlots slots(4);
  assert(!slots.write_pair(0, 1, 10, 20, true));
  assert(slots.free_count() == 4);
  assert(slots.reserved_count() == 0);
  assert(slots.committed_count() == 0);
  assert(slots.value(0) == 0);

  assert(slots.write_pair(0, 1, 10, 20, false));
  assert(slots.free_count() == 2);
  assert(slots.committed_count() == 2);
  assert(slots.value(0) == 10);
  assert(slots.value(1) == 20);
  assert(!slots.write_pair(0, 2, 30, 40, false));
  assert(slots.free_count() == 2);

  assert(slots.release(0));
  assert(slots.release(1));
  assert(slots.free_count() == 4);
  assert(!slots.release(1));
  return 0;
  } catch (const std::exception& error) {
    std::cerr << "自测失败：" << error.what() << '\n';
    return 1;
  }
}
#endif
