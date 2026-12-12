#include "engine.h"

#include <utility>

int main() {
  EngineStep step(1);
  if (step.run(41) != 42) return 1;

  Workspace first(2);
  Workspace second = std::move(first);
  if (first.size() != 0 || second.size() != 2) return 1;
  second.at(1) = 7;
  if (second.at(1) != 7) return 1;
  return 0;
}
