#include "case_runner.h"
#include FOUNDATION_ANSWER_FILE

int main() {
  using foundation_test::require;
  foundation_test::Suite tests("fq11");
  tests.run("zero_capacity", [] { RequestQueue queue(0); require(!queue.admit(1) && !queue.pop() && queue.size() == 0, "期望：零容量不接收请求。"); });
  tests.run("capacity_and_fifo", [] {
    RequestQueue queue(2);
    require(queue.admit(1) && queue.admit(2) && !queue.admit(3) && queue.size() == 2, "期望：拒绝超容量请求且保持已有队列。");
    require(queue.pop() == 1 && queue.pop() == 2 && !queue.pop(), "期望：按FIFO取出且空队列返回nullopt。");
  });
  tests.run("cancel_head_middle_tail", [] {
    for (int id : {1, 2, 3}) {
      RequestQueue queue(3); queue.admit(1); queue.admit(2); queue.admit(3);
      require(queue.cancel(id) && queue.size() == 2 && !queue.cancel(id), "期望：移除指定请求且只移除一次。");
      for (int expected : {1, 2, 3}) if (expected != id) require(queue.pop() == expected, "期望：取消保持剩余顺序。");
    }
  });
  tests.run("unknown_cancel", [] {
    RequestQueue queue(2); queue.admit(1);
    require(!queue.cancel(9) && queue.size() == 1 && queue.pop() == 1, "期望：未知取消不影响队列。");
  });
  tests.run("duplicates", [] {
    RequestQueue queue(3); queue.admit(7); queue.admit(2); queue.admit(7);
    require(queue.cancel(7) && queue.pop() == 2 && queue.pop() == 7 && !queue.pop(), "期望：取消最早匹配项。");
  });
  tests.run("refill", [] {
    RequestQueue queue(2);
    for (int i = 0; i < 32; ++i) {
      require(queue.admit(i) && queue.admit(-i) && !queue.admit(99), "期望：复用时仍检查容量。");
      require(queue.pop() == i && queue.cancel(-i) && queue.size() == 0, "期望：取出与取消都释放容量。");
    }
  });
  return tests.finish();
}
