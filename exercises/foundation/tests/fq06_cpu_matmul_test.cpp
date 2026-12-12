#include <algorithm>
#include <cmath>
#include <exception>
#include <iostream>
#include <limits>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include FOUNDATION_ANSWER_FILE

namespace {

class TestFailure : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

std::string describe_exception(const std::exception& error) {
  const char* type = dynamic_cast<const std::overflow_error*>(&error) ? "std::overflow_error"
      : dynamic_cast<const std::invalid_argument*>(&error) ? "std::invalid_argument"
      : dynamic_cast<const std::out_of_range*>(&error) ? "std::out_of_range"
      : dynamic_cast<const std::length_error*>(&error) ? "std::length_error"
      : dynamic_cast<const std::bad_alloc*>(&error) ? "std::bad_alloc"
      : dynamic_cast<const std::runtime_error*>(&error) ? "std::runtime_error"
      : dynamic_cast<const std::logic_error*>(&error) ? "std::logic_error"
      : "std::exception";
  return std::string(type) + ": " + error.what();
}

class MatmulTests {
 public:
  template <class Function>
  void run(const std::string& name, const std::string& input,
           const std::string& hint, Function check) {
    ++total_;
    // Flush before calling learner code so a crash/timeout retains its case name.
    std::cout << "RUN fq06 / " << name << '\n' << "输入：" << input << std::endl;
    try {
      check();
      std::cout << "PASS fq06 / " << name << '\n';
      return;
    } catch (const TestFailure& error) {
      std::cout << "FAIL fq06 / " << name << '\n' << error.what() << '\n';
    } catch (const std::exception& error) {
      std::cout << "FAIL fq06 / " << name << "\n期望：正常返回矩阵结果\n实际：未预期异常 "
                << describe_exception(error) << '\n';
    } catch (...) {
      std::cout << "FAIL fq06 / " << name << "\n实际：未预期的非标准异常\n";
    }
    ++failed_;
    std::cout << "排查提示：" << hint << '\n';
  }

  void matrix(const std::string& name, std::vector<float> a, std::size_t m,
              std::size_t k, std::vector<float> b, std::size_t n,
              const std::vector<float>& expected, const std::string& hint) {
    const std::string input = "A[" + std::to_string(m) + "," + std::to_string(k) +
        "] × B[" + std::to_string(k) + "," + std::to_string(n) + "]";
    run(name, input, hint, [&] {
      const auto a_before = a, b_before = b;
      const auto actual = matmul(a, m, k, b, n);
      if (a != a_before || b != b_before) {
        throw TestFailure("期望：输入保持不变\n实际：A 或 B 被修改");
      }
      if (actual.size() != expected.size()) {
        throw TestFailure("期望：输出元素数 " + std::to_string(expected.size()) +
                          "\n实际：输出元素数 " + std::to_string(actual.size()));
      }
      for (std::size_t i = 0; i < expected.size(); ++i) {
        const float tolerance = 1e-6F + 1e-5F * std::abs(expected[i]);
        if (!std::isfinite(actual[i]) || std::abs(actual[i] - expected[i]) > tolerance) {
          std::ostringstream message;
          message << "位置：C[" << i / n << ',' << i % n << "]\n期望：" << expected[i]
                  << "\n实际：" << actual[i] << "\n允许绝对误差：" << tolerance;
          throw TestFailure(message.str());
        }
      }
    });
  }

  template <class Exception, class Function>
  void exception(const std::string& name, const std::string& input,
                 const std::string& expected, const std::string& hint, Function operation) {
    run(name, input, hint, [&] {
      try { operation(); }
      catch (const Exception&) { return; }
      catch (const std::exception& error) {
        throw TestFailure("期望异常：" + expected + "\n实际异常：" + describe_exception(error));
      }
      catch (...) { throw TestFailure("期望异常：" + expected + "\n实际：非标准异常"); }
      throw TestFailure("期望异常：" + expected + "\n实际：未抛出异常");
    });
  }

  int finish() const {
    std::cout << "fq06 汇总：" << total_ - failed_ << '/' << total_ << " 通过，"
              << failed_ << " 项失败\n";
    return failed_ == 0 ? 0 : 1;
  }

 private:
  std::size_t total_ = 0;
  std::size_t failed_ = 0;
};

}  // namespace

int main() {
  MatmulTests tests;
  const std::string layout_hint = "检查 A 的行偏移、B 的列索引，以及输出元素是否独立累加。";
  tests.matrix("one_element", {2}, 1, 1, {3}, 1, {6}, layout_hint);
  tests.matrix("single_row", {1, 2, 3}, 1, 3, {1, 0, 0, 1, 1, 1}, 2, {4, 5}, layout_hint);
  tests.matrix("single_column", {1, 2, 3}, 3, 1, {4}, 1, {4, 8, 12}, layout_hint);
  tests.matrix("non_square_matrix", {1, 2, 3, 4, 5, 6}, 2, 3,
               {7, 8, 9, 10, 11, 12}, 2, {58, 64, 139, 154}, layout_hint);
  tests.matrix("negative_values", {-2, 3}, 1, 2, {4, -1}, 1, {-11}, layout_hint);
  tests.matrix("fractional_values", {0.1F, 0.2F}, 1, 2, {0.3F, 0.4F}, 1, {0.11F},
               "检查是否误用整数存储中间结果，以及误差是否超过显示的容差。");
  tests.matrix("empty_output", {}, 0, 2, {1, 2}, 1, {}, "检查零行数对应的输出长度。");
  tests.matrix("empty_columns", {1, 2}, 1, 2, {}, 0, {}, "检查零列数对应的输出长度。");
  tests.matrix("empty_inner_dimension", {}, 2, 0, {}, 3, std::vector<float>(6, 0),
               "K=0 时输出仍有 M*N 个元素，每个元素的空和为零。");
  tests.matrix("large_empty_output", {}, std::numeric_limits<std::size_t>::max(), 0,
               {}, 0, {}, "完成尺寸和长度检查后，空输出应直接返回，避免遍历没有元素的行。");
  const std::string length_hint = "在访问数组前，分别比较 A、B 长度与对应的形状乘积。";
  tests.exception<std::invalid_argument>("short_a", "A[2,1] 只有 1 个元素", "std::invalid_argument",
      length_hint, [] { matmul({1}, 2, 1, {1}, 1); });
  tests.exception<std::invalid_argument>("short_b", "B[1,1] 只有 0 个元素", "std::invalid_argument",
      length_hint, [] { matmul({1}, 1, 1, {}, 1); });
  tests.exception<std::invalid_argument>("extra_a", "A[1,1] 有 2 个元素", "std::invalid_argument",
      length_hint, [] { matmul({1, 2}, 1, 1, {1}, 1); });
  tests.exception<std::invalid_argument>("extra_b", "B[1,1] 有 2 个元素", "std::invalid_argument",
      length_hint, [] { matmul({1}, 1, 1, {1, 2}, 1); });
  const auto huge = std::numeric_limits<std::size_t>::max();
  const std::string overflow_hint = "先检查乘法能否用 size_t 表示，再计算乘积、检查长度或分配输出。";
  tests.exception<std::overflow_error>("overflow_a", "M=2, K=SIZE_MAX/2+1, N=2", "std::overflow_error",
      overflow_hint, [&] { matmul({}, 2, huge / 2 + 1, {}, 2); });
  tests.exception<std::overflow_error>("overflow_b", "M=0, K=SIZE_MAX/2+1, N=2", "std::overflow_error",
      overflow_hint, [&] { matmul({}, 0, huge / 2 + 1, {}, 2); });
  tests.exception<std::overflow_error>("overflow_output", "M=SIZE_MAX, K=0, N=2", "std::overflow_error",
      overflow_hint, [&] { matmul({}, huge, 0, {}, 2); });
  return tests.finish();
}
