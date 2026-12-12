#define TransactionalSlots ReferenceSlots
#include "../../solutions/fq19_transaction_rollback.cpp"
#undef TransactionalSlots
class TransactionalSlots : public ReferenceSlots {
 public:
  using ReferenceSlots::ReferenceSlots;
  bool write_pair(std::size_t a, std::size_t b, int x, int y, bool) {
    return ReferenceSlots::write_pair(a, b, x, y, false);
  }
};
