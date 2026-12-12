/*
FQ15：K/V 物理块池

补全 allocate(id,count) 和 release(id)。构造块数0抛 std::invalid_argument。
申请0块、重复编号或空闲块不足时返回false，已有分配保持不变。
释放已知请求归还全部块，返回true；未知或重复释放返回false。
块分配失败不能留下半次分配，成功后 free_count 与各请求块数之和等于总块数。
作答：bash exercises/foundation/solve.sh fq15
*/
#include <iostream>
#include <stdexcept>
#include <cassert>
#include <cstddef>
#include <unordered_map>
#include <utility>
#include <vector>

class KvBlockPool {
 public:
  explicit KvBlockPool(std::size_t block_count) : free_(block_count, true) {
    if (block_count == 0) throw std::invalid_argument("block pool must not be empty");
  }

  bool allocate(int request_id, std::size_t block_count) {
    (void)request_id; (void)block_count;
    // TODO: fq15-allocate
    throw std::logic_error("请完成 fq15-allocate");
  }

  bool release(int request_id) {
    (void)request_id;
    // TODO: fq15-release
    throw std::logic_error("请完成 fq15-release");
  }

  std::size_t free_count() const {
    std::size_t result = 0;
    for (bool free : free_) {
      if (free) ++result;
    }
    return result;
  }

  std::size_t blocks_for(int request_id) const {
    const auto it = owners_.find(request_id);
    return it == owners_.end() ? 0 : it->second.size();
  }

 private:
  std::vector<bool> free_;
  std::unordered_map<int, std::vector<std::size_t>> owners_;
};

#ifndef FOUNDATION_NO_MAIN
int main() {
  try {
  KvBlockPool pool(4);
  assert(pool.free_count() == 4);
  assert(pool.allocate(10, 2));
  assert(pool.blocks_for(10) == 2);
  assert(!pool.allocate(10, 1));
  assert(!pool.allocate(11, 3));
  assert(pool.allocate(11, 2));
  assert(pool.free_count() == 0);
  assert(!pool.release(99));
  assert(pool.release(10));
  assert(pool.free_count() == 2);
  assert(pool.allocate(12, 1));
  assert(pool.blocks_for(12) == 1);
  assert(pool.release(11));
  assert(pool.release(12));
  assert(pool.free_count() == 4);
  return 0;
  } catch (const std::exception& error) {
    std::cerr << "自测失败：" << error.what() << '\n';
    return 1;
  }
}
#endif
