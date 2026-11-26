#include <cuda_runtime.h>

#include <iostream>

bool run_packed_h2d_exercise() {
  // TODO: allocate a reusable pinned host slot and device buffer, pack rows,
  // issue one cudaMemcpyAsync, and protect slot reuse with a CUDA Event.
  return false;
}

int main() {
  if (!run_packed_h2d_exercise()) {
    std::cerr << "complete the optional pinned-memory H2D pipeline\n";
    return 1;
  }
  return 0;
}
