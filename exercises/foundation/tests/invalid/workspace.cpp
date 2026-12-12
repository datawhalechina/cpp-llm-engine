#define Workspace ReferenceWorkspace
#include "../../solutions/fq12_raii_workspace.cpp"
#undef Workspace

class Workspace : public ReferenceWorkspace {
 public:
  using ReferenceWorkspace::ReferenceWorkspace;
  float& at(std::size_t) { return ReferenceWorkspace::at(0); }
};
