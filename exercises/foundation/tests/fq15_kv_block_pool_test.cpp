#include "case_runner.h"
#include <limits>
#include FOUNDATION_ANSWER_FILE

int main() {
  using foundation_test::require;
  using foundation_test::expect_exception;
  foundation_test::Suite tests("fq15");
  tests.run("zero_pool", [] { expect_exception<std::invalid_argument>("std::invalid_argument", [] { KvBlockPool pool(0); }); });
  tests.run("allocate_and_release", [] {
    KvBlockPool pool(5); require(pool.allocate(1, 2) && pool.allocate(2, 3), "期望：分配全部5块。");
    require(pool.free_count() == 0 && pool.blocks_for(1) == 2 && pool.blocks_for(2) == 3, "期望：空闲与所有权守恒。");
    require(pool.release(1) && pool.free_count() == 2 && pool.blocks_for(1) == 0, "期望：归还请求1全部块。");
    require(pool.release(2) && pool.free_count() == 5, "期望：全部归还可复用。");
  });
  tests.run("rejected_allocation_is_atomic", [] {
    KvBlockPool pool(4); pool.allocate(1, 2);
    require(!pool.allocate(1, 1) && !pool.allocate(2, 0) && !pool.allocate(2, 3) && !pool.allocate(3, std::numeric_limits<std::size_t>::max()), "期望：拒绝重复、零块和容量不足。");
    require(pool.free_count() == 2 && pool.blocks_for(1) == 2 && pool.blocks_for(2) == 0 && pool.blocks_for(3) == 0, "期望：失败保持原分配。");
    require(pool.allocate(2, 2), "期望：失败未占用剩余块。");
  });
  tests.run("unknown_and_double_release", [] {
    KvBlockPool pool(2); require(!pool.release(1) && pool.free_count() == 2, "期望：未知释放无副作用。");
    pool.allocate(1, 2); require(pool.release(1) && !pool.release(1) && pool.free_count() == 2, "期望：重复释放不增加空闲块。");
  });
  tests.run("fragmentation_and_reuse", [] {
    KvBlockPool pool(6); pool.allocate(1, 2); pool.allocate(2, 2); pool.allocate(3, 2);
    require(pool.release(1) && pool.release(3) && pool.allocate(4, 4), "期望：跨空闲区重新分配。");
    require(pool.free_count() == 0 && pool.blocks_for(2) == 2 && pool.blocks_for(4) == 4, "期望：保留其他请求分配。");
    pool.release(2); pool.release(4);
    for (int i = 0; i < 20; ++i) require(pool.allocate(i, 6) && pool.release(i) && pool.free_count() == 6, "期望：反复复用守恒。");
  });
  return tests.finish();
}
