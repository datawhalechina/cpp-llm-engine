#include "case_runner.h"
#include <vector>
#include FOUNDATION_ANSWER_FILE

int main() {
  using foundation_test::require;
  using foundation_test::expect_exception;
  foundation_test::Suite tests("fq09");
  tests.run("invalid_limits", [] {
    expect_exception<std::invalid_argument>("std::invalid_argument", [] { RequestState state(0, 1); });
    expect_exception<std::invalid_argument>("std::invalid_argument", [] { RequestState state(1, 0); });
  });
  tests.run("normal_sequence", [] {
    RequestState state(3, 3);
    require(state.phase() == RequestPhase::Waiting && state.generated_size() == 0, "期望：新请求等待且无生成词元。");
    state.admit(); require(state.phase() == RequestPhase::Prefill, "期望：接收后预填充。");
    state.finish_prefill();
    require(!state.append_generated(-1) && !state.append_generated(0) && state.append_generated(9), "期望：达到上限才返回true。");
    require(state.phase() == RequestPhase::Finished && state.generated_tokens() == std::vector<int>({-1, 0, 9}), "期望：词元顺序、数值和完成状态一致。");
  });
  tests.run("one_token_limit", [] {
    RequestState state(1, 1); state.admit(); state.finish_prefill();
    require(state.append_generated(42) && state.generated_size() == 1, "期望：上限1时首个词元即完成。");
  });
  tests.run("invalid_transitions", [] {
    RequestState state(2, 2);
    expect_exception<std::logic_error>("std::logic_error", [&] { state.finish_prefill(); });
    expect_exception<std::logic_error>("std::logic_error", [&] { (void)state.append_generated(1); });
    require(state.phase() == RequestPhase::Waiting && state.generated_size() == 0, "期望：失败不推进状态。");
    state.admit();
    expect_exception<std::logic_error>("std::logic_error", [&] { state.admit(); });
    expect_exception<std::logic_error>("std::logic_error", [&] { (void)state.append_generated(1); });
    state.finish_prefill();
    expect_exception<std::logic_error>("std::logic_error", [&] { state.finish_prefill(); });
  });
  tests.run("terminal_is_immutable", [] {
    RequestState state(1, 1); state.admit(); state.finish_prefill(); state.append_generated(7);
    expect_exception<std::logic_error>("std::logic_error", [&] { (void)state.append_generated(8); });
    expect_exception<std::logic_error>("std::logic_error", [&] { state.abort(); });
    require(state.generated_tokens() == std::vector<int>({7}) && state.phase() == RequestPhase::Finished, "期望：完成后不再写入或取消。");
  });
  tests.run("cancel_each_stage", [] {
    for (int stage = 0; stage < 3; ++stage) {
      RequestState state(1, 3);
      if (stage >= 1) state.admit();
      if (stage == 2) { state.finish_prefill(); state.append_generated(5); }
      const auto before = state.generated_tokens();
      state.abort();
      require(state.phase() == RequestPhase::Aborted && state.generated_tokens() == before, "期望：取消保留已有历史。");
      expect_exception<std::logic_error>("std::logic_error", [&] { state.abort(); });
      expect_exception<std::logic_error>("std::logic_error", [&] { state.admit(); });
      expect_exception<std::logic_error>("std::logic_error", [&] { state.finish_prefill(); });
      expect_exception<std::logic_error>("std::logic_error", [&] { (void)state.append_generated(2); });
    }
  });
  return tests.finish();
}
