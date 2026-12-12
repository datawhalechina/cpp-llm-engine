#include <cstddef>
#include <vector>

float read_checked(const std::vector<float>& values, std::size_t index) {
  return index < values.size() ? values[index] : 0;
}
