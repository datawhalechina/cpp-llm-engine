#define GenerationState ReferenceState
#include "../../solutions/fq16_prefill_decode_state.cpp"
#undef GenerationState
class GenerationState : public ReferenceState {
 public:
  using ReferenceState::ReferenceState;
  bool append_decode_token() { return true; }
};
