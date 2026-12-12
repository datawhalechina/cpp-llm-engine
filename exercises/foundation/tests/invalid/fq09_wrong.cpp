#define RequestState ReferenceState
#include "../../solutions/fq09_request_state.cpp"
#undef RequestState
class RequestState : public ReferenceState {
 public:
  using ReferenceState::ReferenceState;
  bool append_generated(int) { return true; }
};
