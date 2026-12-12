/*
FQ20：设备流水线状态

此题在CPU上模拟设备执行顺序，不需要GPU。
补全 launch_scale(scale)、wait_event() 和 fail_and_reset()。
顺序为 upload → launch_scale → record_event → wait_event → download。
运算逐元素乘scale；错误阶段抛 std::logic_error，输入空数组抛 std::invalid_argument。
失败复位清除在途数据并记录reset，但保留工作区；空闲或下载完成时不能复位。
操作日志、状态检查与工作区增长函数已提供。
作答：bash exercises/foundation/solve.sh fq20
*/
#include <iostream>
#include <stdexcept>
#include <cassert>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

class DevicePipeline {
 public:
  void upload(std::vector<float> input) {
    if (stage_ != Stage::Idle && stage_ != Stage::Downloaded) {
      throw std::logic_error("previous device work is incomplete");
    }
    if (input.empty()) throw std::invalid_argument("input must not be empty");
    ensure_workspace(input.size());
    device_values_ = std::move(input);
    operations_.push_back("H2D");
    stage_ = Stage::Uploaded;
  }

  void launch_scale(float scale) {
    (void)scale;
    // TODO: fq20-scale
    throw std::logic_error("请完成 fq20-scale");
  }

  void record_event() {
    require(Stage::KernelQueued, "event requires queued kernel work");
    operations_.push_back("event");
    stage_ = Stage::EventRecorded;
  }

  void wait_event() {

    // TODO: fq20-wait
    throw std::logic_error("请完成 fq20-wait");
  }

  std::vector<float> download() {
    require(Stage::Complete, "D2H requires completed kernel work");
    operations_.push_back("D2H");
    stage_ = Stage::Downloaded;
    return device_values_;
  }

  void fail_and_reset() {

    // TODO: fq20-reset
    throw std::logic_error("请完成 fq20-reset");
  }

  std::size_t workspace_capacity() const { return workspace_.size(); }
  std::size_t workspace_growths() const { return workspace_growths_; }
  const std::vector<std::string>& operations() const { return operations_; }

 private:
  enum class Stage {
    Idle,
    Uploaded,
    KernelQueued,
    EventRecorded,
    Complete,
    Downloaded
  };

  void require(Stage expected, const char* message) const {
    if (stage_ != expected) throw std::logic_error(message);
  }
  void ensure_workspace(std::size_t size) {
    if (workspace_.size() >= size) return;
    workspace_.resize(size);
    ++workspace_growths_;
  }

  Stage stage_ = Stage::Idle;
  std::vector<float> device_values_;
  std::vector<float> workspace_;
  std::vector<std::string> operations_;
  std::size_t workspace_growths_ = 0;
};

#ifndef FOUNDATION_NO_MAIN
int main() {
  try {
  DevicePipeline pipeline;
  bool rejected = false;
  try {
    pipeline.launch_scale(2.0F);
  } catch (const std::logic_error&) {
    rejected = true;
  }
  assert(rejected);

  pipeline.upload({1.0F, 2.0F, 3.0F});
  pipeline.launch_scale(2.0F);
  bool reuse_rejected = false;
  try {
    pipeline.upload({4.0F});
  } catch (const std::logic_error&) {
    reuse_rejected = true;
  }
  assert(reuse_rejected);
  pipeline.record_event();
  bool early_download_rejected = false;
  try {
    (void)pipeline.download();
  } catch (const std::logic_error&) {
    early_download_rejected = true;
  }
  assert(early_download_rejected);
  pipeline.wait_event();
  assert((pipeline.download() == std::vector<float>{2.0F, 4.0F, 6.0F}));
  assert((pipeline.operations() ==
          std::vector<std::string>{"H2D", "kernel", "event", "wait", "D2H"}));
  assert(pipeline.workspace_capacity() == 3);
  assert(pipeline.workspace_growths() == 1);

  pipeline.upload({4.0F, 5.0F});
  pipeline.launch_scale(0.5F);
  pipeline.fail_and_reset();
  assert(pipeline.workspace_capacity() == 3);
  assert(pipeline.workspace_growths() == 1);

  pipeline.upload({4.0F, 5.0F});
  pipeline.launch_scale(0.5F);
  pipeline.record_event();
  pipeline.wait_event();
  assert((pipeline.download() == std::vector<float>{2.0F, 2.5F}));
  assert(pipeline.workspace_capacity() == 3);
  assert(pipeline.workspace_growths() == 1);
  return 0;
  } catch (const std::exception& error) {
    std::cerr << "自测失败：" << error.what() << '\n';
    return 1;
  }
}
#endif
