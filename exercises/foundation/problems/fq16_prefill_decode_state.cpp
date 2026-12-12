/*
FQ16：预填充与解码阶段

补全 finish_prefill() 和 append_decode_token()。预填充完成后才可解码，
每次解码将计数加1，恰好达到生成上限时进入 Finished 并返回true。
其余正常解码返回false；非法阶段调用抛 std::logic_error并保持原状。
构造上限0抛 std::invalid_argument。此题记录阶段和数量；FQ09还保存词元内容。
作答：bash exercises/foundation/solve.sh fq16
*/
#include <iostream>
#include <stdexcept>
#include <cassert>
#include <cstddef>

enum class Phase { Waiting, Prefill, Decode, Finished, Aborted };

class GenerationState {
 public:
  explicit GenerationState(std::size_t max_new_tokens)
      : max_new_tokens_(max_new_tokens) {
    if (max_new_tokens == 0) throw std::invalid_argument("generation limit must not be zero");
  }

  Phase phase() const { return phase_; }
  std::size_t generated_tokens() const { return generated_tokens_; }

  void admit() {
    require(Phase::Waiting);
    phase_ = Phase::Prefill;
  }

  void finish_prefill() {

    // TODO: fq16-prefill
    throw std::logic_error("请完成 fq16-prefill");
  }

  bool append_decode_token() {
    (void)max_new_tokens_;
    // TODO: fq16-decode
    throw std::logic_error("请完成 fq16-decode");
  }

  void abort() {
    if (phase_ == Phase::Finished || phase_ == Phase::Aborted) {
      throw std::logic_error("request is already terminal");
    }
    phase_ = Phase::Aborted;
  }

 private:
  void require(Phase expected) const {
    if (phase_ != expected) throw std::logic_error("invalid generation transition");
  }

  std::size_t max_new_tokens_;
  std::size_t generated_tokens_ = 0;
  Phase phase_ = Phase::Waiting;
};

#ifndef FOUNDATION_NO_MAIN
int main() {
  try {
  GenerationState request(2);
  assert(request.phase() == Phase::Waiting);
  request.admit();
  assert(request.phase() == Phase::Prefill);
  request.finish_prefill();
  assert(request.phase() == Phase::Decode);
  assert(!request.append_decode_token());
  assert(request.append_decode_token());
  assert(request.phase() == Phase::Finished);

  GenerationState cancelled(3);
  cancelled.admit();
  cancelled.abort();
  assert(cancelled.phase() == Phase::Aborted);

  bool rejected = false;
  try {
    cancelled.finish_prefill();
  } catch (const std::logic_error&) {
    rejected = true;
  }
  assert(rejected);
  return 0;
  } catch (const std::exception& error) {
    std::cerr << "自测失败：" << error.what() << '\n';
    return 1;
  }
}
#endif
