#include "case_runner.h"
#include "engine.h"
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

static_assert(!std::is_copy_constructible_v<Workspace> && !std::is_copy_assignable_v<Workspace>, "Workspace must disable copying");
static_assert(std::is_nothrow_move_constructible_v<Workspace> && std::is_nothrow_move_assignable_v<Workspace>, "Workspace moves must be noexcept");

int main() {
  using foundation_test::require;
  using foundation_test::expect_exception;
  foundation_test::Suite tests("fq17");
  tests.run("empty_workspace", [] {
    expect_exception<std::invalid_argument>("std::invalid_argument", [] { Workspace value(0); });
  });
  tests.run("initialized_storage", [] {
    Workspace value(6);
    require(value.size() == 6, "期望：保留工作区长度。");
    for (std::size_t i = 0; i < 6; ++i) require(value.at(i) == 0, "期望：数组初始化为0。");
  });
  tests.run("indexed_writes", [] {
    Workspace value(6);
    for (std::size_t i = 0; i < 6; ++i) value.at(i) = static_cast<int>(i) - 3;
    for (std::size_t i = 0; i < 6; ++i) require(value.at(i) == static_cast<int>(i) - 3, "期望：每个索引保留各自数值。");
  });
  tests.run("bounds_and_recovery", [] {
    Workspace value(2);
    value.at(1) = 7;
    expect_exception<std::out_of_range>("std::out_of_range", [&] { (void)value.at(2); });
    expect_exception<std::out_of_range>("std::out_of_range", [&] { (void)value.at(std::numeric_limits<std::size_t>::max()); });
    require(value.at(1) == 7, "期望：访问失败后数据不变。");
  });
  tests.run("move_construction", [] {
    Workspace source(6);
    for (std::size_t i = 0; i < 6; ++i) source.at(i) = static_cast<int>(i) + 1;
    int* pointer = &source.at(0);
    Workspace target(std::move(source));
    require(source.size() == 0 && target.size() == 6 && &target.at(0) == pointer, "期望：转移原数组并清空源状态。");
    for (std::size_t i = 0; i < 6; ++i) require(target.at(i) == static_cast<int>(i) + 1, "期望：所有元素保持不变。");
    expect_exception<std::out_of_range>("std::out_of_range", [&] { (void)source.at(0); });
  });
  tests.run("move_assignment", [] {
    Workspace source(5), target(2);
    for (std::size_t i = 0; i < 5; ++i) source.at(i) = static_cast<int>(i) - 5;
    int* pointer = &source.at(0);
    require(&(target = std::move(source)) == &target, "期望：赋值返回自身引用。");
    require(source.size() == 0 && target.size() == 5 && &target.at(0) == pointer, "期望：接管原数组与长度。");
    for (std::size_t i = 0; i < 5; ++i) require(target.at(i) == static_cast<int>(i) - 5, "期望：赋值保留所有元素。");
  });
  tests.run("self_move", [] {
    Workspace value(3);
    value.at(1) = 9;
    Workspace& alias = value;
    value = std::move(alias);
    require(value.size() == 3 && value.at(1) == 9, "期望：自移动不改变数据。");
  });
  tests.run("source_destruction", [] {
    Workspace target(1);
    { Workspace source(3); source.at(2) = 8; target = std::move(source); }
    require(target.size() == 3 && target.at(2) == 8, "期望：源对象销毁后目标仍有效。");
  });
  tests.run("step_values", [] {
    EngineStep step(2);
    for (int input : {-8, -1, 0, 1, 41, 99}) require(step.run(input) == input + 1, "期望：实际调用引擎实现，返回输入加1。");
  });
  tests.run("repeated_steps", [] {
    EngineStep step(1);
    for (int input = 0; input < 32; ++input) require(step.run(input) == input + 1, "期望：同一引擎支持连续执行。");
  });
  tests.run("empty_engine", [] {
    expect_exception<std::invalid_argument>("std::invalid_argument", [] { EngineStep step(0); });
  });
  tests.run("step_overflow", [] {
    EngineStep step(1);
    expect_exception<std::overflow_error>("std::overflow_error", [&] { (void)step.run(std::numeric_limits<int>::max()); });
    require(step.run(1) == 2, "期望：失败后可继续执行。");
  });
  return tests.finish();
}
