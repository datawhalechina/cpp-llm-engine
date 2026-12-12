/*
FQ18：数值比较与稳定 Softmax

补全最大绝对误差、均方根误差、余弦相似度和稳定 Softmax。
向量比较要求长度相同且非空；余弦还要求两向量范数非零。
无效输入及NaN/Inf抛 std::invalid_argument；有限输入运算溢出抛 std::overflow_error。
输入检查函数已提供。Softmax 先减去最大值，再取指数并归一化。
示例：{1,2}与{1,4}的最大误差2、RMSE为sqrt(2)；用容差判断浮点结果。
作答：bash exercises/foundation/solve.sh fq18
*/
#include <iostream>
#include <stdexcept>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <vector>

void require_finite(const std::vector<double>& values) {
  for (double value : values) {
    if (!std::isfinite(value)) throw std::invalid_argument("inputs must be finite");
  }
}

double finite_result(double value) {
  if (!std::isfinite(value)) throw std::overflow_error("numerical calculation overflow");
  return value;
}

double max_abs_error(const std::vector<double>& actual,
                     const std::vector<double>& expected) {
    (void)actual; (void)expected;
    // TODO: fq18-max
    throw std::logic_error("请完成 fq18-max");
  }

double root_mean_square_error(const std::vector<double>& actual,
                              const std::vector<double>& expected) {
    (void)actual; (void)expected;
    // TODO: fq18-rmse
    throw std::logic_error("请完成 fq18-rmse");
  }

double cosine_similarity(const std::vector<double>& lhs,
                         const std::vector<double>& rhs) {
    (void)lhs; (void)rhs;
    // TODO: fq18-cosine
    throw std::logic_error("请完成 fq18-cosine");
  }

std::vector<double> stable_softmax(const std::vector<double>& logits) {
    (void)logits;
    // TODO: fq18-softmax
    throw std::logic_error("请完成 fq18-softmax");
  }

#ifndef FOUNDATION_NO_MAIN
int main() {
  try {
  const std::vector<double> expected{1.0, 2.0, 3.0};
  const std::vector<double> actual{1.001, 1.998, 3.001};
  assert(std::abs(max_abs_error(actual, expected) - 0.002) < 1e-12);
  assert(root_mean_square_error(actual, expected) < 0.0015);
  assert(cosine_similarity(actual, expected) > 0.999999);

  const auto probabilities = stable_softmax({1000.0, 1001.0, 1002.0});
  assert(probabilities[2] > probabilities[1]);
  assert(probabilities[1] > probabilities[0]);
  assert(std::abs(std::accumulate(probabilities.begin(), probabilities.end(), 0.0) -
                  1.0) < 1e-12);

  bool rejected = false;
  try {
    (void)max_abs_error({1.0}, {1.0, 2.0});
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);

  bool rmse_rejected = false;
  try {
    (void)root_mean_square_error({}, {});
  } catch (const std::invalid_argument&) {
    rmse_rejected = true;
  }
  assert(rmse_rejected);
  bool cosine_rejected = false;
  try {
    (void)cosine_similarity({0.0, 0.0}, {1.0, 2.0});
  } catch (const std::invalid_argument&) {
    cosine_rejected = true;
  }
  assert(cosine_rejected);
  bool softmax_rejected = false;
  try {
    (void)stable_softmax({});
  } catch (const std::invalid_argument&) {
    softmax_rejected = true;
  }
  assert(softmax_rejected);
  return 0;
  } catch (const std::exception& error) {
    std::cerr << "自测失败：" << error.what() << '\n';
    return 1;
  }
}
#endif
