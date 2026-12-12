#define Workspace ReferenceWorkspace
#include "../../solutions/fq12_raii_workspace.cpp"
#undef Workspace

class Workspace : public ReferenceWorkspace {
 public:
  explicit Workspace(std::size_t size) : ReferenceWorkspace(size == 0 ? 1 : size) {}
};
