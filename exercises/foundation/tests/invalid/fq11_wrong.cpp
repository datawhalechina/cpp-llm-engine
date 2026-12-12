#define RequestQueue ReferenceQueue
#include "../../solutions/fq11_request_queue.cpp"
#undef RequestQueue
class RequestQueue : public ReferenceQueue {
 public:
  using ReferenceQueue::ReferenceQueue;
  bool cancel(int) { return false; }
};
