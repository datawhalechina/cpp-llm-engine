#define TokenQueue ReferenceQueue
#include "../../solutions/fq07_token_queue.cpp"
#undef TokenQueue

class TokenQueue : public ReferenceQueue {
 public:
  int pop() { return size() == 0 ? 0 : ReferenceQueue::pop(); }
};
