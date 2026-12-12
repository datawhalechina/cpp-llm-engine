/*
FQ09：请求生命周期

补全 append_generated(token) 和 abort()。有效请求从 Waiting → Prefill → Running，
生成达到上限时进入 Finished；终态前可取消为 Aborted。
空 prompt 或生成上限为0抛 std::invalid_argument；非法状态操作抛 std::logic_error。
保留生成词元的值与顺序，失败操作不改变已有状态。接收与预填充迁移已提供。
作答：bash exercises/foundation/solve.sh fq09
*/
#include <iostream>
#include <stdexcept>
#include <cassert>
#include <cstddef>
#include <vector>

enum class RequestPhase { Waiting, Prefill, Running, Finished, Aborted };

class RequestState {
 public:
  RequestState(std::size_t prompt_size, std::size_t max_new_tokens)
      : prompt_size_(prompt_size), max_new_tokens_(max_new_tokens) {
    if (prompt_size_ == 0 || max_new_tokens_ == 0) throw std::invalid_argument("empty request");
  }

  RequestPhase phase() const { return phase_; }
  std::size_t generated_size() const { return generated_.size(); }
  const std::vector<int>& generated_tokens() const { return generated_; }

  void admit() {
    require(RequestPhase::Waiting);
    phase_ = RequestPhase::Prefill;
  }

  void finish_prefill() {
    require(RequestPhase::Prefill);
    phase_ = RequestPhase::Running;
  }

  bool append_generated(int token) {
    (void)token;
    // TODO: fq09-append
    throw std::logic_error("请完成 fq09-append");
  }

  void abort() {

    // TODO: fq09-abort
    throw std::logic_error("请完成 fq09-abort");
  }

 private:
  void require(RequestPhase expected) const {
    if (phase_ != expected) throw std::logic_error("invalid request transition");
  }

  std::size_t prompt_size_ = 0;
  std::size_t max_new_tokens_ = 0;
  std::vector<int> generated_;
  RequestPhase phase_ = RequestPhase::Waiting;
};

#ifndef FOUNDATION_NO_MAIN
int main() {
  try {
  RequestState request(3, 2);
  assert(request.phase() == RequestPhase::Waiting);
  request.admit();
  request.finish_prefill();
  assert(!request.append_generated(7));
  assert(request.append_generated(8));
  assert(request.phase() == RequestPhase::Finished);
  assert(request.generated_size() == 2);

  RequestState cancelled(1, 4);
  cancelled.admit();
  cancelled.abort();
  assert(cancelled.phase() == RequestPhase::Aborted);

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
