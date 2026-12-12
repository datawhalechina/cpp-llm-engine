#pragma once

#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <typeinfo>

namespace foundation_test {

inline void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

inline std::string exception_name(const std::exception& error) {
  if (dynamic_cast<const std::out_of_range*>(&error)) return "std::out_of_range";
  if (dynamic_cast<const std::invalid_argument*>(&error)) return "std::invalid_argument";
  if (dynamic_cast<const std::overflow_error*>(&error)) return "std::overflow_error";
  if (dynamic_cast<const std::logic_error*>(&error)) return "std::logic_error";
  if (dynamic_cast<const std::runtime_error*>(&error)) return "std::runtime_error";
  return typeid(error).name();
}

template <class Exception, class Function>
void expect_exception(const char* type, Function operation) {
  try { operation(); }
  catch (const Exception& error) {
    if (typeid(error) == typeid(Exception)) return;
    throw std::runtime_error(std::string("期望异常：") + type + "；实际异常：" + exception_name(error));
  }
  catch (const std::exception& error) {
    throw std::runtime_error(std::string("期望异常：") + type + "；实际异常：" + exception_name(error) + "；" + error.what());
  }
  throw std::runtime_error(std::string("期望异常：") + type + "；实际：未抛出异常。");
}

class Suite {
 public:
  explicit Suite(const char* id) : id_(id) {}

  template <class Function>
  void run(const char* name, Function check) {
    ++total_;
    std::cout << "RUN " << id_ << " / " << name << std::endl;
    try {
      check();
      std::cout << "PASS " << id_ << " / " << name << '\n';
    } catch (const std::exception& error) {
      ++failed_;
      std::cout << "FAIL " << id_ << " / " << name << '\n' << error.what() << '\n';
    } catch (...) {
      ++failed_;
      std::cout << "FAIL " << id_ << " / " << name << "\n实际：未预期的非标准异常\n";
    }
  }

  int finish() const {
    std::cout << id_ << " 汇总：" << total_ - failed_ << '/' << total_ << " 通过，"
              << failed_ << " 项失败" << std::endl;
    return failed_ == 0 ? 0 : 1;
  }

 private:
  const char* id_;
  int total_ = 0;
  int failed_ = 0;
};

}  // namespace foundation_test
