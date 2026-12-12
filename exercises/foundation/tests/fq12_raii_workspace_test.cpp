#include "case_runner.h"
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>
#include FOUNDATION_ANSWER_FILE

static_assert(!std::is_copy_constructible_v<Workspace> && !std::is_copy_assignable_v<Workspace>,
              "Workspace must disable copying");
static_assert(std::is_nothrow_move_constructible_v<Workspace> && std::is_nothrow_move_assignable_v<Workspace>,
              "Workspace moves must be noexcept");
static_assert(std::is_same_v<decltype(std::declval<Workspace&>().at(0)), float&>, "at must return float&");

namespace {
using foundation_test::require;
using foundation_test::expect_exception;

std::vector<float> fill(Workspace& workspace) {
  std::vector<float> values(workspace.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    values[i] = static_cast<float>(i) * 0.5F - 3;
    workspace.at(i) = values[i];
  }
  return values;
}

void values_match(Workspace& workspace, const std::vector<float>& expected) {
  require(workspace.valid() && workspace.size() == expected.size(), "期望：工作区保留长度和存储。");
  for (std::size_t i = 0; i < expected.size(); ++i) {
    const auto actual = workspace.at(i);
    require(actual == expected[i], "工作区位置：" + std::to_string(i) +
        "；期望：" + std::to_string(expected[i]) + "；实际：" + std::to_string(actual));
  }
}

void empty(Workspace& workspace) {
  require(!workspace.valid() && workspace.size() == 0, "期望：移动源的长度为0且不持有数组。");
  expect_exception<std::out_of_range>("std::out_of_range", [&] { (void)workspace.at(0); });
}
}  // namespace

int main() {
  foundation_test::Suite tests("fq12");
  tests.run("zero_size", [] {
    expect_exception<std::invalid_argument>("std::invalid_argument", [] { Workspace workspace(0); });
  });
  tests.run("zero_initialized", [] {
    Workspace workspace(7);
    values_match(workspace, std::vector<float>(7, 0));
  });
  tests.run("write_reference", [] {
    Workspace workspace(5);
    const auto expected = fill(workspace);
    values_match(workspace, expected);
    float& element = workspace.at(2);
    element = 9;
    require(workspace.at(2) == 9, "期望：at() 返回底层元素引用。");
  });
  tests.run("index_boundary", [] {
    Workspace workspace(3);
    expect_exception<std::out_of_range>("std::out_of_range", [&] { (void)workspace.at(3); });
  });
  tests.run("large_index", [] {
    Workspace workspace(3);
    expect_exception<std::out_of_range>("std::out_of_range", [&] {
      (void)workspace.at(std::numeric_limits<std::size_t>::max());
    });
  });
  tests.run("recovery_after_failure", [] {
    Workspace workspace(5);
    const auto expected = fill(workspace);
    expect_exception<std::out_of_range>("std::out_of_range", [&] { (void)workspace.at(5); });
    values_match(workspace, expected);
    workspace.at(1) = 6;
    require(workspace.at(1) == 6, "期望：访问失败后仍可写入。");
  });
  tests.run("move_construction", [] {
    Workspace source(6);
    const auto expected = fill(source);
    float* pointer = &source.at(0);
    Workspace target(std::move(source));
    empty(source); values_match(target, expected);
    require(&target.at(0) == pointer, "期望：移动接管原数组，而不是复制。");
  });
  tests.run("moved_from_access", [] {
    Workspace source(2);
    Workspace target(std::move(source));
    empty(source);
    expect_exception<std::out_of_range>("std::out_of_range", [&] { (void)source.at(1); });
    require(target.valid(), "期望：源对象报错不影响目标。");
  });
  tests.run("move_assignment", [] {
    Workspace source(6), target(2);
    const auto expected = fill(source);
    float* pointer = &source.at(0);
    require(&(target = std::move(source)) == &target, "期望：移动赋值返回自身引用。");
    empty(source); values_match(target, expected);
    require(&target.at(0) == pointer, "期望：移动赋值接管原数组。");
  });
  tests.run("assign_empty_source", [] {
    Workspace source(3), target(2);
    Workspace owner(std::move(source));
    target = std::move(source);
    empty(source); empty(target);
    require(owner.valid(), "期望：空源赋值不影响先前持有者。");
  });
  tests.run("self_move", [] {
    Workspace workspace(6);
    const auto expected = fill(workspace);
    float* pointer = &workspace.at(0);
    Workspace& alias = workspace;
    workspace = std::move(alias);
    values_match(workspace, expected);
    require(&workspace.at(0) == pointer, "期望：自移动保持原存储。");
  });
  tests.run("move_chain", [] {
    Workspace first(6);
    const auto expected = fill(first);
    Workspace second(std::move(first)), third(std::move(second));
    empty(first); empty(second); values_match(third, expected);
  });
  tests.run("reuse_moved_source", [] {
    Workspace source(6);
    const auto expected = fill(source);
    Workspace target(std::move(source));
    source = Workspace(2);
    values_match(source, {0, 0}); values_match(target, expected);
  });
  tests.run("source_destruction", [] {
    Workspace target(1);
    std::vector<float> expected;
    {
      Workspace source(6);
      expected = fill(source);
      target = std::move(source);
    }
    values_match(target, expected);
  });
  tests.run("exception_unwind", [] {
    Workspace outer(6);
    const auto expected = fill(outer);
    expect_exception<std::runtime_error>("std::runtime_error", [] {
      Workspace local(16);
      local.at(0) = 1;
      throw std::runtime_error("simulated step failure");
    });
    values_match(outer, expected);
  });
  tests.run("repeated_assignment", [] {
    Workspace target(1);
    for (std::size_t n = 1; n <= 32; ++n) {
      Workspace source(n);
      const auto expected = fill(source);
      target = std::move(source);
      empty(source); values_match(target, expected);
    }
  });
  return tests.finish();
}
