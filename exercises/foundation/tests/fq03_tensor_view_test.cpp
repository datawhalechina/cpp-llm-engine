#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <vector>
#include FOUNDATION_ANSWER_FILE

static_assert(std::is_same_v<decltype(std::declval<TensorView&>().at(std::size_t{0})), float&>,
              "TensorView::at must return float&");

namespace {

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

std::string exception_name(const std::exception& error) {
  if (dynamic_cast<const std::out_of_range*>(&error)) return "std::out_of_range";
  if (dynamic_cast<const std::overflow_error*>(&error)) return "std::overflow_error";
  if (dynamic_cast<const std::invalid_argument*>(&error)) return "std::invalid_argument";
  if (dynamic_cast<const std::logic_error*>(&error)) return "std::logic_error";
  return "std::exception";
}

template <class Exception>
void expect_error(TensorView view, std::size_t index, const char* type) {
  try { (void)view.at(index); }
  catch (const Exception& error) {
    if (typeid(error) == typeid(Exception)) return;
    throw std::runtime_error(std::string("期望异常：") + type +
                             "\n实际异常：" + exception_name(error));
  }
  catch (const std::exception& error) {
    throw std::runtime_error(std::string("期望异常：") + type +
                             "\n实际异常：" + exception_name(error));
  }
  throw std::runtime_error(std::string("期望异常：") + type + "\n实际：未抛出异常");
}

class ViewTests {
 public:
  template <class Function>
  void run(const char* name, Function check) {
    ++total_;
    std::cout << "RUN fq03 / " << name << std::endl;
    try {
      check();
      std::cout << "PASS fq03 / " << name << '\n';
    } catch (const std::exception& error) {
      ++failed_;
      std::cout << "FAIL fq03 / " << name << '\n' << error.what() << '\n';
    } catch (...) {
      ++failed_;
      std::cout << "FAIL fq03 / " << name << "\n实际：未预期的非标准异常\n";
    }
  }

  int finish() const {
    std::cout << "fq03 汇总：" << total_ - failed_ << '/' << total_ << " 通过，"
              << failed_ << " 项失败" << std::endl;
    return failed_ == 0 ? 0 : 1;
  }

 private:
  int total_ = 0;
  int failed_ = 0;
};

}  // namespace

int main() {
  ViewTests tests;
  const auto huge = std::numeric_limits<std::size_t>::max();
  tests.run("zero_offset", [] {
    std::vector<float> storage{10, 20, 30};
    TensorView view{storage.data(), 3, 0};
    for (std::size_t i = 0; i < 3; ++i) {
      require(&view.at(i) == &storage[i], "期望：返回对应底层元素的引用。");
    }
  });
  tests.run("nonzero_offset", [] {
    std::vector<float> storage{0, 1, 2, 3, 4, 5};
    TensorView view{storage.data(), 3, 2};
    for (std::size_t i = 0; i < 3; ++i) {
      require(&view.at(i) == &storage[2 + i], "期望：地址由 offset + index 确定。");
    }
  });
  tests.run("single_element", [] {
    std::vector<float> storage{1, 2, 3, 4};
    TensorView view{storage.data(), 1, 3};
    require(&view.at(0) == &storage[3] && view.at(0) == 4, "期望：单元素视图保留偏移。");
  });
  tests.run("write_through", [] {
    std::vector<float> storage{-2, 0.5F, 3, 4, 5, 6};
    TensorView view{storage.data(), 3, 1};
    view.at(1) = -9.5F;
    require(storage == std::vector<float>({-2, 0.5F, -9.5F, 4, 5, 6}),
            "期望：写入直接修改底层数组，其他元素保持不变。");
  });
  tests.run("storage_updates", [] {
    std::vector<float> storage{1, 2, 3, 4};
    TensorView view{storage.data(), 2, 1};
    storage[2] = 8.5F;
    require(view.at(1) == 8.5F, "期望：底层数组的更新通过视图可见。");
  });
  tests.run("overlapping_views", [] {
    std::vector<float> storage{0, 1, 2, 3, 4};
    TensorView first{storage.data(), 3, 1};
    TensorView second{storage.data(), 2, 2};
    first.at(1) = 17;
    require(&first.at(1) == &second.at(0) && second.at(0) == 17,
            "期望：重叠视图引用同一个底层元素。");
  });
  tests.run("copied_view", [] {
    std::vector<float> storage{0, 1, 2, 3};
    TensorView original{storage.data(), 2, 1};
    TensorView copy = original;
    copy.at(0) = 18;
    require(storage[1] == 18 && &copy.at(0) == &original.at(0),
            "期望：复制视图仍借用原数组，而非复制数值。");
  });
  tests.run("repeat_access", [] {
    std::vector<float> storage{0, 1, 2, 3, 4, 5};
    TensorView view{storage.data(), 3, 2};
    for (int repeat = 0; repeat < 8; ++repeat) {
      for (std::size_t i = 0; i < 3; ++i) {
        require(&view.at(i) == &storage[2 + i], "期望：重复访问始终使用相同偏移。");
      }
    }
    require(view.data == storage.data() && view.length == 3 && view.offset == 2,
            "期望：访问不修改视图的指针、长度或偏移。");
  });
  tests.run("storage_survives_view", [] {
    std::vector<float> storage{0, 1, 2, 3};
    {
      TensorView view{storage.data(), 2, 1};
      view.at(0) = 19;
    }
    require(storage == std::vector<float>({0, 19, 2, 3}), "期望：销毁视图不释放底层数组。");
  });
  tests.run("single_element_boundary", [] {
    float storage[4]{};
    expect_error<std::out_of_range>({storage, 1, 1}, 1, "std::out_of_range");
  });
  tests.run("logical_boundary", [] {
    float storage[8]{};
    expect_error<std::out_of_range>({storage, 3, 2}, 3, "std::out_of_range");
  });
  tests.run("large_index", [] {
    float storage[8]{};
    expect_error<std::out_of_range>({storage, 3, 0}, huge, "std::out_of_range");
  });
  tests.run("empty_borrow", [] {
    float storage[4]{};
    expect_error<std::out_of_range>({storage, 0, 2}, 0, "std::out_of_range");
  });
  tests.run("default_view", [] {
    expect_error<std::logic_error>({}, 0, "std::logic_error");
  });
  tests.run("null_storage", [] {
    expect_error<std::logic_error>({nullptr, 3, 0}, 0, "std::logic_error");
  });
  tests.run("null_before_index", [] {
    expect_error<std::logic_error>({nullptr, 0, 0}, 1, "std::logic_error");
  });
  tests.run("offset_overflow", [] {
    float storage[8]{};
    expect_error<std::overflow_error>({storage, 2, huge}, 1, "std::overflow_error");
  });
  tests.run("large_offset_overflow", [] {
    float storage[8]{};
    expect_error<std::overflow_error>({storage, huge, huge - 1}, 2, "std::overflow_error");
  });
  tests.run("index_before_overflow", [] {
    float storage[4]{};
    expect_error<std::out_of_range>({storage, 1, huge}, 1, "std::out_of_range");
  });
  tests.run("disjoint_views", [] {
    std::vector<float> storage{0, 1, 2, 3, 4, 5};
    TensorView first{storage.data(), 2, 0};
    TensorView second{storage.data(), 2, 4};
    first.at(1) = 20;
    second.at(0) = 21;
    require(storage == std::vector<float>({0, 20, 2, 3, 21, 5}),
            "期望：互不重叠的视图分别写入自己的区域。");
  });
  return tests.finish();
}
