#include "case_runner.h"
#include FOUNDATION_ANSWER_FILE

int main() {
  using foundation_test::require;
  using foundation_test::expect_exception;
  foundation_test::Suite tests("fq20");
  tests.run("operation_order_and_values", [] {
    DevicePipeline pipeline; pipeline.upload({-2, 0, 3}); pipeline.launch_scale(0.5F); pipeline.record_event(); pipeline.wait_event();
    require(pipeline.download() == std::vector<float>({-1, 0, 1.5F}), "期望：逐元素执行缩放。");
    require(pipeline.operations() == std::vector<std::string>({"H2D", "kernel", "event", "wait", "D2H"}), "期望：日志遵守传输、执行、事件与等待顺序。");
  });
  tests.run("idle_guards", [] {
    DevicePipeline pipeline;
    expect_exception<std::logic_error>("std::logic_error", [&] { pipeline.launch_scale(1); });
    expect_exception<std::logic_error>("std::logic_error", [&] { pipeline.record_event(); });
    expect_exception<std::logic_error>("std::logic_error", [&] { pipeline.wait_event(); });
    expect_exception<std::logic_error>("std::logic_error", [&] { pipeline.download(); });
    expect_exception<std::logic_error>("std::logic_error", [&] { pipeline.fail_and_reset(); });
    expect_exception<std::invalid_argument>("std::invalid_argument", [&] { pipeline.upload({}); });
    require(pipeline.operations().empty() && pipeline.workspace_growths() == 0, "期望：失败不产生操作或增长。");
  });
  tests.run("inflight_guards", [] {
    DevicePipeline pipeline; pipeline.upload({1});
    expect_exception<std::logic_error>("std::logic_error", [&] { pipeline.upload({2}); });
    expect_exception<std::logic_error>("std::logic_error", [&] { pipeline.record_event(); });
    expect_exception<std::logic_error>("std::logic_error", [&] { pipeline.wait_event(); });
    pipeline.launch_scale(3);
    expect_exception<std::logic_error>("std::logic_error", [&] { pipeline.download(); });
    expect_exception<std::logic_error>("std::logic_error", [&] { pipeline.launch_scale(2); });
    pipeline.record_event();
    expect_exception<std::logic_error>("std::logic_error", [&] { pipeline.download(); });
    pipeline.wait_event();
    require(pipeline.download() == std::vector<float>({3}), "期望：非法操作未改变有效数据。");
    expect_exception<std::logic_error>("std::logic_error", [&] { pipeline.download(); });
  });
  tests.run("reset_each_inflight_stage", [] {
    for (int stage = 0; stage < 4; ++stage) {
      DevicePipeline pipeline; pipeline.upload({1, 2, 3});
      if (stage >= 1) pipeline.launch_scale(2);
      if (stage >= 2) pipeline.record_event();
      if (stage >= 3) pipeline.wait_event();
      pipeline.fail_and_reset();
      require(pipeline.operations().back() == "reset" && pipeline.workspace_capacity() == 3 && pipeline.workspace_growths() == 1, "期望：复位保留工作区并记录日志。");
      pipeline.upload({4}); pipeline.launch_scale(-1); pipeline.record_event(); pipeline.wait_event();
      require(pipeline.download() == std::vector<float>({-4}) && pipeline.workspace_growths() == 1, "期望：复位后无旧数据残留且可复用。");
    }
  });
  tests.run("workspace_high_water", [] {
    DevicePipeline pipeline;
    for (std::size_t n : {3U, 2U, 5U, 1U}) {
      pipeline.upload(std::vector<float>(n, 2)); pipeline.launch_scale(2); pipeline.record_event(); pipeline.wait_event();
      require(pipeline.download() == std::vector<float>(n, 4), "期望：仅返回有效数据。");
    }
    require(pipeline.workspace_capacity() == 5 && pipeline.workspace_growths() == 2, "期望：只在超出高水位时增长。");
  });
  return tests.finish();
}
