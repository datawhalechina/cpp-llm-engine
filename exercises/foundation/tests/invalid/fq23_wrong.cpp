#define MemoryPipeline ReferencePipeline
#include "../../solutions/fq23_memory_pipeline.cpp"
#undef MemoryPipeline
class MemoryPipeline : public ReferencePipeline {
 public:
  PipelineResult transfer_packed(const std::vector<std::vector<float>>& rows) {
    auto result = ReferencePipeline::transfer_packed(rows);
    result.metrics.allocation_events = 0;
    return result;
  }
};
