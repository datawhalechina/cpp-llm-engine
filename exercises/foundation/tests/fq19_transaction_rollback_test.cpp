#include "case_runner.h"
#include FOUNDATION_ANSWER_FILE

int main() {
  using foundation_test::require;
  using foundation_test::expect_exception;
  foundation_test::Suite tests("fq19");
  tests.run("zero_slots", [] { expect_exception<std::invalid_argument>("std::invalid_argument", [] { TransactionalSlots slots(0); }); });
  tests.run("commit_pair", [] {
    TransactionalSlots slots(4);
    require(slots.write_pair(0, 2, -3, 7, false), "期望：两个空闲槽一起提交。");
    require(slots.free_count() == 2 && slots.reserved_count() == 0 && slots.committed_count() == 2 && slots.value(0) == -3 && slots.value(2) == 7, "期望：提交状态与数值一致。");
  });
  tests.run("rollback_pair", [] {
    TransactionalSlots slots(4);
    for (int i = 0; i < 8; ++i) {
      require(!slots.write_pair(1, 3, 4, 5, true), "期望：注入故障后返回false。");
      require(slots.free_count() == 4 && slots.reserved_count() == 0 && slots.committed_count() == 0 && slots.value(1) == 0 && slots.value(3) == 0, "期望：回滚两槽的状态和数据。");
    }
    require(slots.write_pair(1, 3, 8, 9, false), "期望：失败后可重试。");
  });
  tests.run("invalid_pair_preserves_existing", [] {
    TransactionalSlots slots(4); slots.write_pair(0, 1, 10, 11, false);
    require(!slots.write_pair(2, 2, 1, 2, false) && !slots.write_pair(2, 4, 1, 2, false) && !slots.write_pair(4, 2, 1, 2, false) && !slots.write_pair(1, 2, 1, 2, false), "期望：拒绝同槽、越界或占用槽。");
    require(slots.free_count() == 2 && slots.committed_count() == 2 && slots.value(0) == 10 && slots.value(1) == 11 && slots.value(2) == 0, "期望：非法操作无副作用。");
    require(!slots.write_pair(2, 3, 4, 5, true) && slots.value(0) == 10 && slots.value(1) == 11, "期望：另一事务失败不影响已提交值。");
  });
  tests.run("release_and_reuse", [] {
    TransactionalSlots slots(2); require(!slots.release(0) && !slots.release(2), "期望：拒绝空闲或越界释放。");
    for (int i = 0; i < 12; ++i) {
      require(slots.write_pair(0, 1, i, -i, false) && slots.release(0) && slots.release(1) && !slots.release(1), "期望：正确提交、释放和防重复释放。");
      require(slots.free_count() == 2 && slots.reserved_count() == 0 && slots.value(0) == 0 && slots.value(1) == 0, "期望：完整回收并清零。");
    }
  });
  return tests.finish();
}
