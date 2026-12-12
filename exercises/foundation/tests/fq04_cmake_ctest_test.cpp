#include "case_runner.h"
#include "arithmetic.h"
#include <limits>

int main() {
  foundation_test::Suite tests("fq04");
  const auto pair = [&](const char* name, int a, int b, int expected) {
    tests.run(name, [&] {
      const int actual = add(a, b);
      foundation_test::require(actual == expected, "输入：" + std::to_string(a) + "," +
          std::to_string(b) + "；期望：" + std::to_string(expected) + "；实际：" + std::to_string(actual));
    });
  };
  pair("positive", 20, 22, 42);
  pair("negative", -2, -3, -5);
  pair("mixed_sign", -20, 3, -17);
  pair("zeros", 0, 0, 0);
  pair("left_zero", 0, 7, 7);
  pair("right_zero", -8, 0, -8);
  pair("maximum", std::numeric_limits<int>::max() - 1, 1, std::numeric_limits<int>::max());
  pair("minimum", std::numeric_limits<int>::min() + 1, -1, std::numeric_limits<int>::min());
  return tests.finish();
}
