/*
FQ22：有界工作线程

补全 submit(id,work) 和 cancel(id)。线程启动、等待、执行、停止和自动回收已提供。
容量约束待处理队列；重复的在途编号、队列已满、停止后提交返回false。
取消仅作用于排队任务：移除它、释放容量、记录唯一 Cancelled 终态并通知等待者。
未知、已完成或正在执行的任务不能取消。运行时接收的新任务需要通知工作线程。
任务在锁外执行；执行结果和异常分别记录 Completed、Failed 终态。
作答：bash exercises/foundation/solve.sh fq22
*/
#include <iostream>
#include <stdexcept>
#include <algorithm>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

enum class TerminalStatus { Completed, Failed, Cancelled };

struct Completion {
  int request_id = 0;
  TerminalStatus status = TerminalStatus::Failed;
  int value = 0;
};

class BoundedWorker {
 public:
  explicit BoundedWorker(std::size_t capacity) : capacity_(capacity) {
    if (capacity_ == 0) throw std::invalid_argument("capacity must not be zero");
  }

  ~BoundedWorker() { stop(); }
  BoundedWorker(const BoundedWorker&) = delete;
  BoundedWorker& operator=(const BoundedWorker&) = delete;

  bool submit(int request_id, std::function<int()> work) {
    (void)request_id; (void)work;
    // TODO: fq22-submit
    throw std::logic_error("请完成 fq22-submit");
  }

  bool cancel(int request_id) {
    (void)request_id;
    // TODO: fq22-cancel
    throw std::logic_error("请完成 fq22-cancel");
  }

  void start() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (started_ || stopping_) throw std::logic_error("worker cannot start");
    started_ = true;
    worker_ = std::thread([this] { run(); });
  }

  void stop() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_ = true;
      work_ready_.notify_all();
    }
    if (worker_.joinable()) worker_.join();
  }

  void wait_for_terminals(std::size_t count) {
    std::unique_lock<std::mutex> lock(mutex_);
    terminal_ready_.wait(lock, [this, count] { return completions_.size() >= count; });
  }

  template <class Rep, class Period>
  bool wait_for_terminals_for(
      std::size_t count,
      const std::chrono::duration<Rep, Period>& timeout) {
    std::unique_lock<std::mutex> lock(mutex_);
    return terminal_ready_.wait_for(
        lock, timeout, [this, count] { return completions_.size() >= count; });
  }

  std::vector<Completion> completions() {
    std::lock_guard<std::mutex> lock(mutex_);
    return completions_;
  }

 private:
  struct Task {
    int request_id;
    std::function<int()> work;
  };

  void run() {
    while (true) {
      Task task;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        work_ready_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
        if (stopping_ && queue_.empty()) return;
        task = std::move(queue_.front());
        queue_.pop_front();
      }

      Completion completion{task.request_id, TerminalStatus::Completed, 0};
      try {
        completion.value = task.work();
      } catch (...) {
        completion.status = TerminalStatus::Failed;
      }

      {
        std::lock_guard<std::mutex> lock(mutex_);
        active_ids_.erase(task.request_id);
        completions_.push_back(completion);
        terminal_ready_.notify_all();
      }
    }
  }

  const std::size_t capacity_;
  std::mutex mutex_;
  std::condition_variable work_ready_;
  std::condition_variable terminal_ready_;
  std::deque<Task> queue_;
  std::unordered_set<int> active_ids_;
  std::vector<Completion> completions_;
  std::thread worker_;
  bool started_ = false;
  bool stopping_ = false;
};

#ifndef FOUNDATION_NO_MAIN
int main() {
  try {
  BoundedWorker worker(3);
  assert(worker.submit(10, [] { return 11; }));
  assert(worker.submit(11, [] { return 12; }));
  assert(worker.submit(12, []() -> int { throw std::runtime_error("failed"); }));
  assert(!worker.submit(10, [] { return 0; }));
  assert(!worker.submit(13, [] { return 14; }));
  assert(worker.cancel(11));
  assert(worker.submit(13, [] { return 14; }));

  worker.start();
  worker.wait_for_terminals(4);
  assert(worker.wait_for_terminals_for(4, std::chrono::milliseconds(1)));
  assert(!worker.wait_for_terminals_for(5, std::chrono::milliseconds(5)));
  worker.stop();
  assert(!worker.submit(14, [] { return 15; }));
  assert(!worker.cancel(99));

  const auto completions = worker.completions();
  assert(completions.size() == 4);
  for (int request_id : {10, 11, 12, 13}) {
    assert(std::count_if(completions.begin(), completions.end(),
                         [request_id](const Completion& completion) {
                           return completion.request_id == request_id;
                         }) == 1);
  }
  const auto status_for = [&completions](int request_id) {
    return std::find_if(completions.begin(), completions.end(),
                        [request_id](const Completion& completion) {
                          return completion.request_id == request_id;
                        })->status;
  };
  assert(status_for(10) == TerminalStatus::Completed);
  assert(status_for(11) == TerminalStatus::Cancelled);
  assert(status_for(12) == TerminalStatus::Failed);
  assert(status_for(13) == TerminalStatus::Completed);
  return 0;
  } catch (const std::exception& error) {
    std::cerr << "自测失败：" << error.what() << '\n';
    return 1;
  }
}
#endif
