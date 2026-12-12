#include "case_runner.h"
#include <cmath>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>
#include FOUNDATION_ANSWER_FILE

static_assert(std::is_same_v<decltype(read_checked(std::declval<const std::vector<float>&>(), 0)), float>,
              "read_checked must return float");

int main() {
  using foundation_test::require;
  using foundation_test::expect_exception;
  foundation_test::Suite tests("fq05");
  const auto value = [&](const char* name, std::vector<float> input, std::size_t index) {
    tests.run(name, [&] {
      const auto before = input;
      const float actual = read_checked(input, index);
      require(actual == before[index], "期望：索引" + std::to_string(index) +
          "返回" + std::to_string(before[index]) + "；实际：" + std::to_string(actual));
      require(input == before, "期望：读取不修改输入数组。");
    });
  };
  value("single_element", {7}, 0);
  value("first_element", {1, 2, 3}, 0);
  value("middle_element", {1, 2, 3}, 1);
  value("last_element", {1, 2, 3}, 2);
  value("negative_value", {-5, 2, 3}, 0);
  value("fractional_value", {1, 0.125F, -3}, 1);
  tests.run("repeated_reads", [&] {
    const std::vector<float> input{1, -2, 0.5F, 4};
    for (int repeat = 0; repeat < 8; ++repeat) {
      for (std::size_t i = 0; i < input.size(); ++i) {
        require(read_checked(input, i) == input[i], "期望：重复读取始终返回对应原值。");
      }
    }
  });
  tests.run("boundary", [] {
    expect_exception<std::out_of_range>("std::out_of_range", [] { (void)read_checked({1, 2}, 2); });
  });
  tests.run("empty_input", [] {
    expect_exception<std::out_of_range>("std::out_of_range", [] { (void)read_checked({}, 0); });
  });
  tests.run("large_index", [] {
    expect_exception<std::out_of_range>("std::out_of_range", [] {
      (void)read_checked({1}, std::numeric_limits<std::size_t>::max());
    });
  });
  tests.run("recovery_after_failure", [] {
    const std::vector<float> input{1, -2, 0.5F};
    const auto before = input;
    expect_exception<std::out_of_range>("std::out_of_range", [&] { (void)read_checked(input, 3); });
    require(input == before && read_checked(input, 2) == 0.5F,
            "期望：越界失败后输入不变，合法读取仍可进行。");
  });
  tests.run("nonfinite_values", [] {
    const auto inf = std::numeric_limits<float>::infinity();
    const std::vector<float> input{inf, -inf, std::numeric_limits<float>::quiet_NaN()};
    require(read_checked(input, 0) == inf && read_checked(input, 1) == -inf &&
            std::isnan(read_checked(input, 2)), "期望：读取原值，不改变或过滤浮点数据。");
  });
  return tests.finish();
}
