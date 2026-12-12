#include "case_runner.h"
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>
#include FOUNDATION_ANSWER_FILE

static_assert(std::is_same_v<decltype(std::declval<TokenQueue&>().pop()), int>, "pop must return int");
static_assert(std::is_same_v<decltype(std::declval<const TokenQueue&>().size()), std::size_t>,
              "size must be const and return std::size_t");

namespace {
using foundation_test::require;
using foundation_test::expect_exception;

void drain(TokenQueue& queue, const std::vector<int>& expected) {
  require(queue.size() == expected.size(), "期望：队列长度与待取出的词元数量一致。");
  for (std::size_t i = 0; i < expected.size(); ++i) {
    const int actual = queue.pop();
    require(actual == expected[i], "取出位置：" + std::to_string(i) +
        "；期望：" + std::to_string(expected[i]) + "；实际：" + std::to_string(actual));
    require(queue.size() == expected.size() - i - 1, "期望：每次 pop() 将长度减1。");
  }
}
}  // namespace

int main() {
  foundation_test::Suite tests("fq07");
  tests.run("fresh_queue", [] { TokenQueue queue; require(queue.size() == 0, "期望：新队列为空。"); });
  tests.run("single_token", [] { TokenQueue queue; queue.push(42); drain(queue, {42}); });
  tests.run("fifo_order", [] {
    TokenQueue queue;
    for (int token : {11, 12, 13}) queue.push(token);
    drain(queue, {11, 12, 13});
  });
  tests.run("duplicate_tokens", [] {
    TokenQueue queue;
    for (int token : {7, 7, 3, 7}) queue.push(token);
    drain(queue, {7, 7, 3, 7});
  });
  tests.run("zero_and_negative", [] {
    TokenQueue queue;
    for (int token : {0, -2, 1}) queue.push(token);
    drain(queue, {0, -2, 1});
  });
  tests.run("integer_extremes", [] {
    TokenQueue queue;
    queue.push(std::numeric_limits<int>::min());
    queue.push(std::numeric_limits<int>::max());
    drain(queue, {std::numeric_limits<int>::min(), std::numeric_limits<int>::max()});
  });
  tests.run("size_after_push", [] {
    TokenQueue queue;
    for (int i = 0; i < 10; ++i) {
      queue.push(i);
      require(queue.size() == static_cast<std::size_t>(i + 1), "期望：每次 push() 将长度加1。");
    }
  });
  tests.run("interleaved_operations", [] {
    TokenQueue queue;
    queue.push(1); queue.push(2);
    require(queue.pop() == 1, "期望：先取出最早的1。");
    queue.push(3); queue.push(4);
    drain(queue, {2, 3, 4});
  });
  tests.run("empty_pop", [] {
    TokenQueue queue;
    expect_exception<std::out_of_range>("std::out_of_range", [&] { (void)queue.pop(); });
    require(queue.size() == 0, "期望：空队列失败后长度仍为0。");
  });
  tests.run("recovery_after_empty", [] {
    TokenQueue queue;
    expect_exception<std::out_of_range>("std::out_of_range", [&] { (void)queue.pop(); });
    queue.push(9); drain(queue, {9});
    expect_exception<std::out_of_range>("std::out_of_range", [&] { (void)queue.pop(); });
  });
  tests.run("reuse_after_drain", [] {
    TokenQueue queue;
    for (int cycle = 0; cycle < 20; ++cycle) {
      queue.push(cycle); queue.push(-cycle);
      drain(queue, {cycle, -cycle});
    }
  });
  tests.run("many_tokens", [] {
    TokenQueue queue;
    std::vector<int> expected;
    for (int i = 0; i < 257; ++i) { queue.push(i - 128); expected.push_back(i - 128); }
    drain(queue, expected);
  });
  return tests.finish();
}
