#include <exception>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include FOUNDATION_ANSWER_FILE

static_assert(std::is_same_v<decltype(std::declval<MiniTensor&>().at(std::size_t{0})), float&>,
              "MiniTensor::at must return float&");
static_assert(std::is_same_v<decltype(std::declval<const MiniTensor&>().slice(0, 0)), MiniTensor>,
              "MiniTensor::slice must be const and return MiniTensor");
static_assert(!std::is_constructible_v<MiniTensor, std::shared_ptr<float[]>,
                                     std::size_t, std::size_t>,
              "The shared-storage view constructor must be private");

namespace {

constexpr auto max_size = std::numeric_limits<std::size_t>::max();

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

class TensorTests {
 public:
  template <class Function>
  void run(const char* name, Function check) {
    ++total_;
    std::cout << "RUN fq08 / " << name << std::endl;
    try {
      check();
      std::cout << "PASS fq08 / " << name << '\n';
    } catch (const std::exception& error) {
      ++failed_;
      std::cout << "FAIL fq08 / " << name << '\n' << error.what() << '\n';
    } catch (...) {
      ++failed_;
      std::cout << "FAIL fq08 / " << name << "\n实际：未预期的非标准异常\n";
    }
  }

  int finish() const {
    std::cout << "fq08 汇总：" << total_ - failed_ << '/' << total_ << " 通过，"
              << failed_ << " 项失败" << std::endl;
    return failed_ == 0 ? 0 : 1;
  }

 private:
  int total_ = 0;
  int failed_ = 0;
};

template <class Exception, class Function>
void expect_error(const char* type, Function operation) {
  try { operation(); }
  catch (const Exception& error) {
    if (typeid(error) == typeid(Exception)) return;
    throw std::runtime_error(std::string("期望异常：") + type + "；实际异常类型不符。");
  }
  catch (const std::exception& error) {
    throw std::runtime_error(std::string("期望异常：") + type + "；实际异常：" + error.what());
  }
  throw std::runtime_error(std::string("期望异常：") + type + "；实际：未抛出异常。");
}

MiniTensor filled(std::size_t size) {
  MiniTensor tensor(size);
  for (std::size_t i = 0; i < size; ++i) tensor.at(i) = static_cast<float>(i);
  return tensor;
}

void require_alias(MiniTensor& view, MiniTensor& root, std::size_t offset, std::size_t size) {
  for (std::size_t i = 0; i < size; ++i) {
    require(&view.at(i) == &root.at(offset + i), "期望：切片共享原元素地址，而不是复制数据。");
    require(view.at(i) == root.at(offset + i), "期望：切片与原数组的值一致。");
  }
}

}  // namespace

int main() {
  TensorTests tests;
  tests.run("root_storage", [] {
    auto root = filled(5);
    for (std::size_t i = 0; i < 5; ++i) {
      require(root.at(i) == static_cast<float>(i), "期望：每个索引分别读写对应元素。");
    }
  });
  tests.run("zero_root", [] {
    expect_error<std::invalid_argument>("std::invalid_argument", [] { (void)MiniTensor(0); });
  });
  tests.run("index_boundary", [] {
    MiniTensor root(3);
    expect_error<std::out_of_range>("std::out_of_range", [&] { (void)root.at(3); });
  });
  tests.run("large_index", [] {
    MiniTensor root(3);
    expect_error<std::out_of_range>("std::out_of_range", [&] { (void)root.at(max_size); });
  });
  tests.run("full_slice", [] {
    auto root = filled(6);
    auto view = root.slice(0, 6);
    require_alias(view, root, 0, 6);
  });
  tests.run("middle_slice", [] {
    auto root = filled(6);
    auto view = root.slice(2, 3);
    require_alias(view, root, 2, 3);
  });
  tests.run("tail_slice", [] {
    auto root = filled(6);
    auto view = root.slice(4, 2);
    require_alias(view, root, 4, 2);
  });
  tests.run("view_writes", [] {
    auto root = filled(6);
    auto view = root.slice(2, 3);
    view.at(1) = 30;
    for (std::size_t i = 0; i < 6; ++i) {
      require(root.at(i) == (i == 3 ? 30.0F : static_cast<float>(i)),
              "期望：切片写入只改变原数组的对应元素。");
    }
  });
  tests.run("root_writes", [] {
    auto root = filled(6);
    auto view = root.slice(2, 3);
    root.at(4) = 40;
    require(view.at(2) == 40, "期望：根张量修改通过已有切片可见。");
  });
  tests.run("overlapping_views", [] {
    auto root = filled(6);
    auto first = root.slice(1, 3);
    auto second = root.slice(2, 3);
    first.at(1) = 20;
    require(&first.at(1) == &second.at(0) && second.at(0) == 20,
            "期望：重叠切片共享同一个元素。");
  });
  tests.run("disjoint_views", [] {
    auto root = filled(6);
    auto first = root.slice(0, 2);
    auto second = root.slice(4, 2);
    first.at(1) = 10;
    second.at(0) = 40;
    for (std::size_t i = 0; i < 6; ++i) {
      const float expected = i == 1 ? 10.0F : i == 4 ? 40.0F : static_cast<float>(i);
      require(root.at(i) == expected, "期望：互不重叠的切片分别写入自己的区域。");
    }
  });
  tests.run("nested_slice", [] {
    auto root = filled(8);
    auto parent = root.slice(2, 5);
    auto child = parent.slice(1, 3);
    require_alias(child, root, 3, 3);
  });
  tests.run("nested_write", [] {
    auto root = filled(8);
    auto child = root.slice(2, 5).slice(1, 3);
    child.at(2) = 50;
    for (std::size_t i = 0; i < 8; ++i) {
      require(root.at(i) == (i == 5 ? 50.0F : static_cast<float>(i)),
              "期望：嵌套切片累积父偏移后写入原数组。");
    }
  });
  tests.run("parent_boundary", [] {
    auto root = filled(8);
    auto parent = root.slice(2, 2);
    expect_error<std::out_of_range>("std::out_of_range", [&] { (void)parent.slice(1, 2); });
  });
  tests.run("empty_start", [] {
    MiniTensor root(6);
    auto empty = root.slice(0, 0);
    expect_error<std::out_of_range>("std::out_of_range", [&] { (void)empty.at(0); });
  });
  tests.run("empty_end", [] {
    MiniTensor root(6);
    auto empty = root.slice(6, 0);
    expect_error<std::out_of_range>("std::out_of_range", [&] { (void)empty.at(0); });
  });
  tests.run("empty_nested", [] {
    MiniTensor root(6);
    auto empty = root.slice(1, 3).slice(3, 0);
    expect_error<std::out_of_range>("std::out_of_range", [&] { (void)empty.at(0); });
  });
  tests.run("empty_child", [] {
    MiniTensor root(6);
    auto empty = root.slice(6, 0).slice(0, 0);
    expect_error<std::out_of_range>("std::out_of_range", [&] { (void)empty.at(0); });
  });
  tests.run("offset_outside", [] {
    MiniTensor root(6);
    expect_error<std::out_of_range>("std::out_of_range", [&] { (void)root.slice(7, 0); });
  });
  tests.run("length_outside", [] {
    MiniTensor root(6);
    expect_error<std::out_of_range>("std::out_of_range", [&] { (void)root.slice(1, 6); });
  });
  tests.run("overflowing_offset", [] {
    MiniTensor root(6);
    expect_error<std::out_of_range>("std::out_of_range", [&] { (void)root.slice(max_size, 2); });
  });
  tests.run("overflowing_size", [] {
    MiniTensor root(6);
    expect_error<std::out_of_range>("std::out_of_range", [&] { (void)root.slice(2, max_size); });
  });
  tests.run("nested_overflow", [] {
    MiniTensor root(8);
    auto parent = root.slice(2, 4);
    expect_error<std::out_of_range>("std::out_of_range", [&] { (void)parent.slice(max_size, 2); });
  });
  tests.run("root_dies_before_view", [] {
    auto view = [] {
      auto root = filled(5);
      return root.slice(1, 3);
    }();
    for (std::size_t i = 0; i < 3; ++i) {
      require(view.at(i) == static_cast<float>(i + 1), "期望：根对象销毁后切片仍持有原数组。");
    }
  });
  tests.run("nested_owners_die", [] {
    auto child = [] {
      auto root = filled(7);
      auto parent = root.slice(2, 4);
      return parent.slice(1, 2);
    }();
    require(child.at(0) == 3 && child.at(1) == 4, "期望：根对象和父切片销毁后子切片仍有效。");
  });
  tests.run("root_reassigned", [] {
    auto root = filled(6);
    auto view = root.slice(2, 3);
    float* original = &view.at(0);
    root = MiniTensor(2);
    root.at(0) = 90;
    require(&view.at(0) == original && view.at(0) == 2 && view.at(2) == 4,
            "期望：根对象改持新数组后，旧切片继续持有原数组。");
  });
  tests.run("copy_alias", [] {
    auto root = filled(4);
    MiniTensor copy = root;
    require_alias(copy, root, 0, 4);
    copy.at(1) = 18;
    require(root.at(1) == 18, "期望：复制张量句柄共享存储。");
  });
  tests.run("assigned_view_survives", [] {
    auto survivor = [] {
      auto root = filled(5);
      auto view = root.slice(1, 3);
      MiniTensor assigned(1);
      assigned = view;
      return assigned;
    }();
    for (std::size_t i = 0; i < 3; ++i) {
      require(survivor.at(i) == static_cast<float>(i + 1), "期望：赋值接管共享句柄后继续持有数组。");
    }
  });
  return tests.finish();
}
