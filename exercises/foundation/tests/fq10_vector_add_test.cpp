#include "case_runner.h"
#include <vector>
#include FOUNDATION_ANSWER_FILE

int main() {
  using foundation_test::require;
  using foundation_test::expect_exception;
  foundation_test::Suite tests("fq10");
  tests.run("values_and_inputs", [] {
    const std::vector<float> a{1, -2, 0.5F, 0}, b{4, 2, 0.25F, -1}; const auto ac = a, bc = b;
    require(vector_add(a, b) == std::vector<float>({5, 0, 0.75F, -1}) && a == ac && b == bc, "期望：逐元素相加并保持输入不变。");
  });
  tests.run("empty", [] { require(vector_add({}, {}).empty(), "期望：空向量返回空结果。"); });
  tests.run("shape_mismatch", [] {
    expect_exception<std::invalid_argument>("std::invalid_argument", [] { vector_add({1}, {1, 2}); });
    expect_exception<std::invalid_argument>("std::invalid_argument", [] { vector_add({}, {1}); });
    expect_exception<std::invalid_argument>("std::invalid_argument", [] { vector_add({1}, {}); });
  });
  tests.run("many_elements_and_reuse", [] {
    std::vector<float> a(257), b(257), expected(257);
    for (std::size_t i = 0; i < a.size(); ++i) { a[i] = static_cast<float>(i) * 0.125F; b[i] = -static_cast<float>(i) * 0.25F; expected[i] = -static_cast<float>(i) * 0.125F; }
    require(vector_add(a, b) == expected && vector_add({2}, {3}) == std::vector<float>({5}), "期望：处理全部索引，调用间无残留数据。");
  });
  return tests.finish();
}
