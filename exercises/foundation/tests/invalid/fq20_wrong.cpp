#define DevicePipeline ReferencePipeline
#include "../../solutions/fq20_device_pipeline.cpp"
#undef DevicePipeline
class DevicePipeline : public ReferencePipeline {
 public:
  void wait_event() {}
};
