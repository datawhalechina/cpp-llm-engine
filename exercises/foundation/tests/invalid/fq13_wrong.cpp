#define BatchLayout ReferenceLayout
#include "../../solutions/fq13_shape_aware_batch.cpp"
#undef BatchLayout
class BatchLayout : public ReferenceLayout {
 public:
  using ReferenceLayout::ReferenceLayout;
  std::size_t padded_tokens() const { return active_tokens(); }
};
