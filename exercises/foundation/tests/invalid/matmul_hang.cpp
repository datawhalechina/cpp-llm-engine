#include <chrono>
#include <cstddef>
#include <thread>
#include <vector>

std::vector<float> matmul(const std::vector<float>&, std::size_t, std::size_t,
                          const std::vector<float>&, std::size_t) {
  for (;;) std::this_thread::sleep_for(std::chrono::seconds(1));
}
