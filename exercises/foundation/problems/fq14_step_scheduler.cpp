/*
FQ14：单步轮转调度

补全 run_step(max_batch,token_budget)。按队首顺序每项最多生成一个词元，
将未完成项放回队尾，完成项移除。一次只遍历调用开始时已有的队列项。
最多选 max_batch 个请求、消耗 token_budget 个词元；任一预算0时返回空结果。
admit 的剩余词元0时不入队。示例：{10:2,11:1,12:2}每步选2项，得到{10,11}、{12,10}、{12}。
作答：bash exercises/foundation/solve.sh fq14
*/
#include <iostream>
#include <stdexcept>
#include <cassert>
#include <cstddef>
#include <deque>
#include <vector>

struct StepResult {
  std::vector<int> request_ids;
  std::size_t tokens = 0;
};

class StepScheduler {
 public:
  void admit(int request_id, std::size_t remaining_tokens) {
    if (remaining_tokens == 0) return;
    queue_.push_back({request_id, remaining_tokens});
  }

  StepResult run_step(std::size_t max_batch, std::size_t token_budget) {
    (void)max_batch; (void)token_budget;
    // TODO: fq14-step
    throw std::logic_error("请完成 fq14-step");
  }

  bool empty() const { return queue_.empty(); }

 private:
  struct Entry {
    int id;
    std::size_t remaining_tokens;
  };
  std::deque<Entry> queue_;
};

#ifndef FOUNDATION_NO_MAIN
int main() {
  try {
  StepScheduler scheduler;
  scheduler.admit(10, 2);
  scheduler.admit(11, 1);
  scheduler.admit(12, 2);

  StepResult first = scheduler.run_step(2, 2);
  assert((first.request_ids == std::vector<int>{10, 11}));
  assert(first.tokens == 2);

  StepResult second = scheduler.run_step(2, 2);
  assert((second.request_ids == std::vector<int>{12, 10}));
  assert(second.tokens == 2);

  StepResult third = scheduler.run_step(2, 2);
  assert((third.request_ids == std::vector<int>{12}));
  assert(third.tokens == 1);
  assert(scheduler.empty());
  return 0;
  } catch (const std::exception& error) {
    std::cerr << "自测失败：" << error.what() << '\n';
    return 1;
  }
}
#endif
