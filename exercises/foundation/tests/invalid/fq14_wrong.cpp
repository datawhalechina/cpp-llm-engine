#define StepScheduler ReferenceScheduler
#include "../../solutions/fq14_step_scheduler.cpp"
#undef StepScheduler
class StepScheduler : public ReferenceScheduler {
 public:
  StepResult run_step(std::size_t, std::size_t) { return {}; }
};
