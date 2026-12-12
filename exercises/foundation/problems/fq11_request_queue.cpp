/*
FQ11：有界请求队列

补全 admit(id)、cancel(id) 和 pop()，维护先入先出的待处理队列。
容量满时 admit 返回false；容量0表示不接收请求。
cancel 删除最早匹配的编号，成功返回true；未知编号返回false。
pop 返回并移除队首，空队列返回 std::nullopt。编号允许重复。
作答：bash exercises/foundation/solve.sh fq11
*/
#include <iostream>
#include <stdexcept>
#include <cassert>
#include <cstddef>
#include <deque>
#include <optional>

class RequestQueue {
 public:
  explicit RequestQueue(std::size_t capacity) : capacity_(capacity) {}

  bool admit(int request_id) {
    (void)request_id; (void)capacity_;
    // TODO: fq11-admit
    throw std::logic_error("请完成 fq11-admit");
  }

  bool cancel(int request_id) {
    (void)request_id;
    // TODO: fq11-cancel
    throw std::logic_error("请完成 fq11-cancel");
  }

  std::optional<int> pop() {

    // TODO: fq11-pop
    throw std::logic_error("请完成 fq11-pop");
  }

  std::size_t size() const { return queue_.size(); }

 private:
  std::size_t capacity_ = 0;
  std::deque<int> queue_;
};

#ifndef FOUNDATION_NO_MAIN
int main() {
  try {
  RequestQueue queue(2);
  assert(queue.admit(10));
  assert(queue.admit(11));
  assert(!queue.admit(12));
  assert(queue.cancel(10));
  assert(queue.admit(12));
  assert(queue.pop() == 11);
  assert(queue.pop() == 12);
  assert(!queue.pop().has_value());
  assert(!queue.cancel(99));
  return 0;
  } catch (const std::exception& error) {
    std::cerr << "自测失败：" << error.what() << '\n';
    return 1;
  }
}
#endif
