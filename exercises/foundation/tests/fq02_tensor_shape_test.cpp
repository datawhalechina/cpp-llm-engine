#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include FOUNDATION_ANSWER_FILE

static_assert(std::is_same_v<decltype(numel(std::declval<const std::vector<std::size_t>&>())),
                             std::size_t>, "numel must return std::size_t");

namespace {

std::string exception_name(const std::exception& error) {
  if (dynamic_cast<const std::overflow_error*>(&error)) return "std::overflow_error";
  if (dynamic_cast<const std::invalid_argument*>(&error)) return "std::invalid_argument";
  if (dynamic_cast<const std::runtime_error*>(&error)) return "std::runtime_error";
  return "std::exception";
}

class ShapeTests {
 public:
  template <class Function>
  void run(const char* name, std::vector<std::size_t> shape, Function check) {
    ++total_;
    std::cout << "RUN fq02 / " << name << "\nshape：{";
    for (std::size_t i = 0; i < shape.size(); ++i) {
      if (i != 0) std::cout << ',';
      std::cout << shape[i];
    }
    std::cout << '}' << std::endl;
    const auto before = shape;
    try {
      check(shape);
      if (shape != before) throw std::runtime_error("期望：输入 shape 保持不变。");
      std::cout << "PASS fq02 / " << name << '\n';
    } catch (const std::exception& error) {
      ++failed_;
      std::cout << "FAIL fq02 / " << name << '\n' << exception_name(error)
                << ": " << error.what() << '\n';
    } catch (...) {
      ++failed_;
      std::cout << "FAIL fq02 / " << name << "\n实际：未预期的非标准异常\n";
    }
  }

  void value(const char* name, std::vector<std::size_t> shape, std::size_t expected) {
    run(name, std::move(shape), [expected](const auto& input) {
      const auto actual = numel(input);
      if (actual != expected) {
        throw std::runtime_error("期望元素数：" + std::to_string(expected) +
                                 "\n实际元素数：" + std::to_string(actual));
      }
    });
  }

  template <class Exception>
  void rejects(const char* name, std::vector<std::size_t> shape, const char* type) {
    run(name, std::move(shape), [type](const auto& input) {
      try { (void)numel(input); }
      catch (const Exception&) { return; }
      catch (const std::exception& error) {
        throw std::runtime_error(std::string("期望异常：") + type +
                                 "\n实际异常：" + exception_name(error));
      }
      throw std::runtime_error(std::string("期望异常：") + type + "\n实际：未抛出异常");
    });
  }

  int finish() const {
    std::cout << "fq02 汇总：" << total_ - failed_ << '/' << total_ << " 通过，"
              << failed_ << " 项失败" << std::endl;
    return failed_ == 0 ? 0 : 1;
  }

 private:
  int total_ = 0;
  int failed_ = 0;
};

}  // namespace

int main() {
  ShapeTests tests;
  const auto huge = std::numeric_limits<std::size_t>::max();
  tests.value("single_dimension", {7}, 7);
  tests.value("one_element", {1}, 1);
  tests.value("matrix_shape", {2, 3}, 6);
  tests.value("three_dimensions", {2, 3, 4}, 24);
  tests.value("unit_dimensions", {1, 1, 1, 1}, 1);
  tests.value("mixed_unit_dimensions", {1, 2, 1, 3, 1}, 6);
  tests.value("high_rank", std::vector<std::size_t>(64, 1), 1);
  tests.value("maximum_count", {huge}, huge);
  tests.value("maximum_with_units", {1, huge, 1}, huge);
  tests.value("fitting_boundary", {huge / 2, 2}, huge - 1);
  tests.value("four_dimensions", {2, 2, 2, 2}, 16);
  tests.rejects<std::invalid_argument>("empty_shape", {}, "std::invalid_argument");
  tests.rejects<std::invalid_argument>("zero_dimension", {0}, "std::invalid_argument");
  tests.rejects<std::invalid_argument>("leading_zero", {0, 2, 3}, "std::invalid_argument");
  tests.rejects<std::invalid_argument>("middle_zero", {2, 0, 3}, "std::invalid_argument");
  tests.rejects<std::invalid_argument>("trailing_zero", {2, 3, 0}, "std::invalid_argument");
  tests.rejects<std::invalid_argument>("zero_after_overflow", {huge, 2, 0}, "std::invalid_argument");
  tests.rejects<std::invalid_argument>("zero_before_overflow", {0, huge, 2}, "std::invalid_argument");
  tests.rejects<std::overflow_error>("overflow_product", {huge, 2}, "std::overflow_error");
  tests.rejects<std::overflow_error>("overflow_to_zero", {huge / 2 + 1, 2}, "std::overflow_error");
  return tests.finish();
}
