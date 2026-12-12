#include "case_runner.h"
#include FOUNDATION_ANSWER_FILE

int main() {
  using foundation_test::require;
  using foundation_test::expect_exception;
  foundation_test::Suite tests("fq16");
  tests.run("zero_limit", [] { expect_exception<std::invalid_argument>("std::invalid_argument", [] { GenerationState state(0); }); });
  tests.run("stages_and_count", [] {
    GenerationState state(3);
    require(state.phase() == Phase::Waiting && state.generated_tokens() == 0, "期望：等待状态与零计数。");
    state.admit(); require(state.phase() == Phase::Prefill, "期望：先进入预填充。");
    state.finish_prefill(); require(state.phase() == Phase::Decode && state.generated_tokens() == 0, "期望：预填充不计生成数。");
    for (std::size_t i = 1; i <= 3; ++i) {
      require(state.append_decode_token() == (i == 3) && state.generated_tokens() == i, "期望：逐词元计数并恰好在上限完成。");
    }
    require(state.phase() == Phase::Finished, "期望：达到上限进入Finished。");
  });
  tests.run("one_token", [] {
    GenerationState state(1); state.admit(); state.finish_prefill();
    require(state.append_decode_token() && state.generated_tokens() == 1, "期望：上限1正确完成。");
  });
  tests.run("invalid_order", [] {
    GenerationState state(2);
    expect_exception<std::logic_error>("std::logic_error", [&] { state.finish_prefill(); });
    expect_exception<std::logic_error>("std::logic_error", [&] { state.append_decode_token(); });
    state.admit();
    expect_exception<std::logic_error>("std::logic_error", [&] { state.admit(); });
    expect_exception<std::logic_error>("std::logic_error", [&] { state.append_decode_token(); });
    require(state.phase() == Phase::Prefill && state.generated_tokens() == 0, "期望：非法操作保持阶段和计数。");
  });
  tests.run("terminal_guards", [] {
    GenerationState state(1); state.admit(); state.finish_prefill(); state.append_decode_token();
    expect_exception<std::logic_error>("std::logic_error", [&] { state.append_decode_token(); });
    expect_exception<std::logic_error>("std::logic_error", [&] { state.finish_prefill(); });
    expect_exception<std::logic_error>("std::logic_error", [&] { state.abort(); });
    require(state.generated_tokens() == 1 && state.phase() == Phase::Finished, "期望：完成后保持原状。");
  });
  tests.run("cancel_each_stage", [] {
    for (int stage = 0; stage < 3; ++stage) {
      GenerationState state(3);
      if (stage >= 1) state.admit();
      if (stage == 2) { state.finish_prefill(); state.append_decode_token(); }
      const auto count = state.generated_tokens(); state.abort();
      require(state.phase() == Phase::Aborted && state.generated_tokens() == count, "期望：取消不制造生成词元。");
      expect_exception<std::logic_error>("std::logic_error", [&] { state.abort(); });
      expect_exception<std::logic_error>("std::logic_error", [&] { state.append_decode_token(); });
    }
  });
  return tests.finish();
}
