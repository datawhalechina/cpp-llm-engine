#define KvBlockPool ReferencePool
#include "../../solutions/fq15_kv_block_pool.cpp"
#undef KvBlockPool
class KvBlockPool : public ReferencePool {
 public:
  using ReferencePool::ReferencePool;
  bool release(int) { return false; }
};
