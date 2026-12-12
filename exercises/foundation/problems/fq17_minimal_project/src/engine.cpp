#include "engine.h"

#include <stdexcept>
#include <limits>
#include <utility>

Workspace::Workspace(std::size_t size) {
  if (size == 0) throw std::invalid_argument("empty workspace");
  data_ = std::make_unique<int[]>(size);
  size_ = size;
}

Workspace::Workspace(Workspace&& other) noexcept
    : data_(std::move(other.data_)), size_(other.size_) {
  other.size_ = 0;
}

Workspace& Workspace::operator=(Workspace&& other) noexcept {
  if (this != &other) {
    data_ = std::move(other.data_);
    size_ = other.size_;
    other.size_ = 0;
  }
  return *this;
}

Workspace::~Workspace() = default;

int& Workspace::at(std::size_t index) {
  if (index >= size_) throw std::out_of_range("workspace index");
  return data_[index];
}

std::size_t Workspace::size() const {
  return size_;
}

EngineStep::EngineStep(std::size_t workspace_size) : workspace_(workspace_size) {}

int EngineStep::run(int input) {
  if (input == std::numeric_limits<int>::max()) throw std::overflow_error("step result");
  workspace_.at(0) = input;
  // TODO: fq17-step
  throw std::logic_error("请完成 EngineStep::run()");
}
