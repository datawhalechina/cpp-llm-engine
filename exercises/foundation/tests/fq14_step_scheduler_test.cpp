#include "case_runner.h"
#include FOUNDATION_ANSWER_FILE

int main() {
  using foundation_test::require;
  foundation_test::Suite tests("fq14");
  tests.run("empty_and_zero_work", [] {
    StepScheduler scheduler; scheduler.admit(1, 0);
    require(scheduler.empty() && scheduler.run_step(3, 3).request_ids.empty(), "期望：空任务不入队。");
  });
  tests.run("round_robin", [] {
    StepScheduler scheduler; scheduler.admit(10, 2); scheduler.admit(11, 1); scheduler.admit(12, 2);
    const auto a = scheduler.run_step(2, 2), b = scheduler.run_step(2, 2), c = scheduler.run_step(2, 2);
    require(a.request_ids == std::vector<int>({10, 11}) && b.request_ids == std::vector<int>({12, 10}) && c.request_ids == std::vector<int>({12}), "期望：FIFO选取，未完成项放回队尾。");
    require(a.tokens == 2 && b.tokens == 2 && c.tokens == 1 && scheduler.empty(), "期望：计数与完成状态一致。");
  });
  tests.run("budgets", [] {
    StepScheduler scheduler; scheduler.admit(1, 2); scheduler.admit(2, 2);
    require(scheduler.run_step(0, 8).tokens == 0 && scheduler.run_step(8, 0).tokens == 0, "期望：零预算不消耗任务。");
    require(scheduler.run_step(8, 1).request_ids == std::vector<int>({1}), "期望：遵守词元预算。");
    require(scheduler.run_step(1, 8).request_ids == std::vector<int>({2}), "期望：遵守请求数预算。");
  });
  tests.run("one_token_per_entry", [] {
    StepScheduler scheduler; scheduler.admit(7, 3);
    for (int i = 0; i < 3; ++i) {
      const auto step = scheduler.run_step(8, 8);
      require(step.tokens == 1 && step.request_ids == std::vector<int>({7}), "期望：单次不重复选取刚放回的同一队列项。");
    }
    require(scheduler.empty(), "期望：3步后移除已完成项。");
  });
  tests.run("refill_and_conservation", [] {
    StepScheduler scheduler; scheduler.admit(1, 2); scheduler.run_step(1, 1); scheduler.admit(2, 3);
    std::size_t total = 0;
    for (int i = 0; i < 5; ++i) { const auto step = scheduler.run_step(2, 2); require(step.tokens == step.request_ids.size(), "期望：每项消耗1词元。"); total += step.tokens; }
    require(total == 4 && scheduler.empty(), "期望：补入后总工作量守恒。");
  });
  return tests.finish();
}
