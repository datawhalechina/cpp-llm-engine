#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include FOUNDATION_ANSWER_FILE

static_assert(!std::is_copy_constructible_v<Buffer>, "Buffer must disable copy construction");
static_assert(!std::is_copy_assignable_v<Buffer>, "Buffer must disable copy assignment");
static_assert(std::is_nothrow_move_constructible_v<Buffer>, "Buffer move construction must be noexcept");
static_assert(std::is_nothrow_move_assignable_v<Buffer>, "Buffer move assignment must be noexcept");
static_assert(std::is_same_v<decltype(std::declval<Buffer&>() = std::declval<Buffer&&>()), Buffer&>,
              "Buffer move assignment must return Buffer&");

namespace {

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

class BufferTests {
 public:
  template <class Function>
  void run(const char* name, Function check) {
    ++total_;
    // Preserve the case name even if learner code crashes or hangs.
    std::cout << "RUN fq01 / " << name << std::endl;
    try {
      check();
      std::cout << "PASS fq01 / " << name << '\n';
    } catch (const std::exception& error) {
      ++failed_;
      std::cout << "FAIL fq01 / " << name << '\n' << error.what() << '\n';
    } catch (...) {
      ++failed_;
      std::cout << "FAIL fq01 / " << name << "\n实际：未预期的非标准异常\n";
    }
  }

  int finish() const {
    std::cout << "fq01 汇总：" << total_ - failed_ << '/' << total_ << " 通过，"
              << failed_ << " 项失败" << std::endl;
    return failed_ == 0 ? 0 : 1;
  }

 private:
  int total_ = 0;
  int failed_ = 0;
};

void require_empty(Buffer& buffer) {
  require(buffer.size() == 0, "期望：空对象 size() 为 0；检查源长度是否清零。");
  require(buffer.data() == nullptr, "期望：空对象 data() 为空；检查数组所有权是否转移。");
}

std::vector<float> fill_buffer(Buffer& buffer) {
  std::vector<float> values(buffer.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    values[i] = static_cast<float>(i) * 0.5F - 3.0F;
    buffer.data()[i] = values[i];
  }
  return values;
}

void require_values(Buffer& buffer, const std::vector<float>& expected) {
  require(buffer.size() == expected.size(), "期望：移动后数组长度不变。");
  require(buffer.data() != nullptr, "期望：移动后仍持有数组。");
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (buffer.data()[i] != expected[i]) {
      throw std::runtime_error("数组位置：" + std::to_string(i) +
          "；期望：" + std::to_string(expected[i]) +
          "；实际：" + std::to_string(buffer.data()[i]));
    }
  }
}

}  // namespace

int main() {
  BufferTests tests;
  tests.run("empty_construction", [] {
    Buffer buffer(0);
    require_empty(buffer);
  });
  tests.run("initialized_storage", [] {
    Buffer buffer(4);
    require(buffer.size() == 4, "期望：构造长度为 4。");
    require(buffer.data() != nullptr, "期望：非空缓冲区有可用数组。");
    for (std::size_t i = 0; i < 4; ++i) {
      require(buffer.data()[i] == 0.0F, "期望：已提供的构造函数将数组清零。");
    }
  });
  tests.run("move_construction", [] {
    Buffer source(4);
    const auto expected = fill_buffer(source);
    float* original = source.data();
    Buffer target(std::move(source));
    require_empty(source);
    require(target.size() == 4, "期望：移动构造保留原长度 4。");
    require(target.data() == original, "期望：接管原指针，而不是重新分配或复制数组。");
    require_values(target, expected);
  });
  tests.run("move_assignment", [] {
    Buffer source(5);
    const auto expected = fill_buffer(source);
    float* original = source.data();
    Buffer target(2);
    Buffer& result = (target = std::move(source));
    require(&result == &target, "期望：移动赋值返回目标对象的引用。");
    require_empty(source);
    require(target.size() == 5, "期望：移动赋值同时更新目标长度。");
    require(target.data() == original, "期望：移动赋值接管源数组指针。");
    require_values(target, expected);
  });
  tests.run("empty_move_construction", [] {
    Buffer source(0);
    Buffer target(std::move(source));
    require_empty(source);
    require_empty(target);
  });
  tests.run("assign_empty_source", [] {
    Buffer source(0);
    Buffer target(3);
    target = std::move(source);
    require_empty(source);
    require_empty(target);
  });
  tests.run("assign_into_empty", [] {
    Buffer source(2);
    const auto expected = fill_buffer(source);
    float* original = source.data();
    Buffer target(0);
    target = std::move(source);
    require_empty(source);
    require(target.size() == 2 && target.data() == original, "期望：空目标接管长度和指针。");
    require_values(target, expected);
  });
  tests.run("self_move", [] {
    Buffer buffer(5);
    const auto expected = fill_buffer(buffer);
    float* original = buffer.data();
    Buffer& alias = buffer;
    Buffer& result = (buffer = std::move(alias));
    require(&result == &buffer, "期望：自移动返回自身引用。");
    require(buffer.size() == 5 && buffer.data() == original, "期望：自移动保持长度和指针不变。");
    require_values(buffer, expected);
  });
  tests.run("empty_self_move", [] {
    Buffer buffer(0);
    Buffer& alias = buffer;
    buffer = std::move(alias);
    require_empty(buffer);
  });
  tests.run("reuse_moved_source", [] {
    Buffer source(3);
    const auto expected = fill_buffer(source);
    float* original = source.data();
    Buffer target(std::move(source));
    require_empty(source);
    source = Buffer(2);
    require(source.size() == 2 && source.data() != nullptr, "期望：移动后的源对象可以重新接管资源。");
    require(target.size() == 3 && target.data() == original, "期望：重用源对象不改变先前的目标。");
    require_values(target, expected);
  });
  tests.run("move_chain", [] {
    Buffer first(5);
    const auto expected = fill_buffer(first);
    float* original = first.data();
    Buffer second(std::move(first));
    Buffer third(std::move(second));
    require_empty(first);
    require_empty(second);
    require(third.size() == 5 && third.data() == original, "期望：连续移动始终转移同一个数组。");
    require_values(third, expected);
  });
  tests.run("repeated_assignment", [] {
    Buffer target(1);
    for (std::size_t n = 1; n <= 16; ++n) {
      Buffer source(n);
      const auto expected = fill_buffer(source);
      float* original = source.data();
      target = std::move(source);
      require_empty(source);
      require(target.size() == n && target.data() == original, "期望：每次赋值接管新数组及长度。");
      require_values(target, expected);
    }
  });
  tests.run("source_destruction", [] {
    Buffer target(0);
    std::vector<float> expected;
    {
      Buffer source(5);
      expected = fill_buffer(source);
      target = std::move(source);
      require_empty(source);
    }
    require(target.size() == 5 && target.data() != nullptr, "期望：源对象销毁后目标仍持有数组。");
    require_values(target, expected);
  });
  return tests.finish();
}
