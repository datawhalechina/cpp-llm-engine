#include "case_runner.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <future>
#include <thread>
#include FOUNDATION_ANSWER_FILE

namespace {

using foundation_test::require;
using foundation_test::expect_exception;

void await(std::future<void>& signal) {
  require(signal.wait_for(std::chrono::seconds(1)) == std::future_status::ready,
          "期望：已启动的工作线程在有限时间内处理新任务。");
  signal.get();
}

void terminal(const std::vector<Completion>& results, int id, TerminalStatus status, int value = 0) {
  require(std::count_if(results.begin(), results.end(), [id](const Completion& c) {
    return c.request_id == id;
  }) == 1, "期望：每个已接收请求只有一个终态。");
  const auto found = std::find_if(results.begin(), results.end(), [id](const Completion& c) {
    return c.request_id == id;
  });
  require(found->status == status && found->value == value, "期望：终态与执行结果相符。");
}

struct ReleaseTask {
  std::promise<void>& release;
  bool released = false;
  void resume() {
    if (!released) { release.set_value(); released = true; }
  }
  ~ReleaseTask() { resume(); }
};

}  // namespace

int main() {
  foundation_test::Suite tests("fq22");
  tests.run("zero_capacity", [] {
    expect_exception<std::invalid_argument>("std::invalid_argument", [] { BoundedWorker worker(0); });
  });
  tests.run("pending_capacity_and_cancel", [] {
    BoundedWorker worker(2);
    std::atomic<int> calls{0};
    std::thread::id execution_thread;
    require(worker.submit(1, [&] { execution_thread = std::this_thread::get_id(); ++calls; return 17; }), "期望：接收请求1。");
    require(!worker.submit(1, [] { return 0; }), "期望：拒绝重复编号。");
    require(worker.submit(2, [&] { ++calls; return 99; }), "期望：接收请求2。");
    require(!worker.submit(3, [] { return 0; }), "期望：队列已满时拒绝提交。");
    require(worker.cancel(2) && !worker.cancel(2), "期望：待处理请求只能取消一次。");
    require(worker.submit(3, []() -> int { throw std::runtime_error("task failure"); }), "期望：取消释放容量。");
    require(calls.load() == 0, "期望：启动前只排队，不执行任务。");
    worker.start();
    worker.stop();
    worker.stop();
    require(!worker.submit(4, [] { return 0; }) && !worker.cancel(1), "期望：停止后拒绝提交，已完成请求无法取消。");
    require(calls.load() == 1 && execution_thread != std::this_thread::get_id(), "期望：任务在工作线程执行，取消任务不执行。");
    const auto results = worker.completions();
    require(results.size() == 3, "期望：3个已接收请求各有终态。");
    terminal(results, 1, TerminalStatus::Completed, 17);
    terminal(results, 2, TerminalStatus::Cancelled);
    terminal(results, 3, TerminalStatus::Failed);
  });
  tests.run("live_submit_and_wakeup", [] {
    std::promise<void> first, second;
    auto first_done = first.get_future();
    auto second_done = second.get_future();
    BoundedWorker worker(1);
    worker.start();
    require(worker.submit(10, [&] { first.set_value(); return 10; }), "期望：启动后接收新任务。");
    await(first_done);
    require(worker.submit(11, [&] { second.set_value(); return 11; }), "期望：处理首个任务后继续接收任务。");
    await(second_done);
    worker.stop();
    const auto results = worker.completions();
    require(results.size() == 2, "期望：两次提交都完成。");
    terminal(results, 10, TerminalStatus::Completed, 10);
    terminal(results, 11, TerminalStatus::Completed, 11);
  });
  tests.run("running_identity_and_capacity", [] {
    std::promise<void> entered, release;
    auto started = entered.get_future();
    auto resume = release.get_future().share();
    BoundedWorker worker(2);
    // Unblock before worker destruction, including on test failure.
    ReleaseTask unblock{release};
    worker.start();
    require(worker.submit(1, [&] { entered.set_value(); resume.wait(); return 7; }), "期望：启动后接收任务。");
    await(started);
    require(!worker.submit(1, [] { return 0; }), "期望：拒绝正在执行的重复编号。");
    require(!worker.cancel(1), "期望：只能取消待处理任务，不强制中断运行中的函数。");
    require(worker.submit(2, [] { return 2; }) && worker.submit(3, [] { return 3; }), "期望：容量约束待处理队列，执行中的任务不占队列位置。");
    require(!worker.submit(4, [] { return 4; }), "期望：运行期间也检查队列容量。");
    require(worker.cancel(2), "期望：运行期间可以取消排队任务。");
    require(worker.submit(4, [] { return 4; }), "期望：取消后可补入新任务。");
    unblock.resume();
    worker.stop();
    const auto results = worker.completions();
    require(results.size() == 4, "期望：补入任务后仍保持终态唯一。");
    terminal(results, 1, TerminalStatus::Completed, 7);
    terminal(results, 2, TerminalStatus::Cancelled);
    terminal(results, 3, TerminalStatus::Completed, 3);
    terminal(results, 4, TerminalStatus::Completed, 4);
  });
  tests.run("stop_drains_pending", [] {
    BoundedWorker worker(3);
    for (int id = 1; id <= 3; ++id) {
      require(worker.submit(id, [id] { return id * 2; }), "期望：接收排空测试任务。");
    }
    worker.start();
    worker.stop();
    const auto results = worker.completions();
    require(results.size() == 3, "期望：停止时排空所有已接收任务。");
    for (int id = 1; id <= 3; ++id) terminal(results, id, TerminalStatus::Completed, id * 2);
  });
  tests.run("stop_idle", [] {
    BoundedWorker worker(1);
    worker.start();
    worker.stop();
    worker.stop();
    require(worker.completions().empty(), "期望：空闲停止不会制造终态。");
    require(!worker.submit(1, [] { return 0; }), "期望：停止后关闭入口。");
  });
  tests.run("destructor_drains", [] {
    std::atomic<int> calls{0};
    {
      BoundedWorker worker(1);
      require(worker.submit(1, [&] { ++calls; return 0; }), "期望：接收析构测试任务。");
      worker.start();
    }
    require(calls.load() == 1, "期望：析构前完成已接收任务并回收线程。");
  });
  tests.run("start_twice", [] {
    BoundedWorker worker(1);
    worker.start();
    expect_exception<std::logic_error>("std::logic_error", [&] { worker.start(); });
    worker.stop();
  });
  tests.run("start_after_stop", [] {
    BoundedWorker worker(1);
    worker.start();
    worker.stop();
    expect_exception<std::logic_error>("std::logic_error", [&] { worker.start(); });
  });
  return tests.finish();
}
