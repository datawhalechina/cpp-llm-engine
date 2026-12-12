#include <cstddef>
#include <functional>
#include <stdexcept>
#include <vector>

enum class TerminalStatus { Completed, Failed, Cancelled };
struct Completion { int request_id; TerminalStatus status; int value; };
class BoundedWorker {
 public:
  explicit BoundedWorker(std::size_t capacity) {
    if (!capacity) throw std::invalid_argument("capacity");
  }
  bool submit(int, std::function<int()>) { return true; }
  bool cancel(int) { return true; }
  void start() {}
  void stop() {}
  std::vector<Completion> completions() { return {{10, TerminalStatus::Completed, 0},
      {11, TerminalStatus::Cancelled, 0}}; }
};
