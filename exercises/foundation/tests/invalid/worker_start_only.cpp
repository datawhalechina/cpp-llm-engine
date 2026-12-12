#define BoundedWorker ReferenceWorker
#include "../../solutions/fq22_bounded_worker.cpp"
#undef BoundedWorker

class BoundedWorker {
 public:
  explicit BoundedWorker(std::size_t capacity) : worker_(capacity) {}
  bool submit(int id, std::function<int()> work) {
    return !started_ && worker_.submit(id, std::move(work));
  }
  bool cancel(int id) { return worker_.cancel(id); }
  void start() { worker_.start(); started_ = true; }
  void stop() { worker_.stop(); }
  std::vector<Completion> completions() { return worker_.completions(); }

 private:
  ReferenceWorker worker_;
  bool started_ = false;
};
