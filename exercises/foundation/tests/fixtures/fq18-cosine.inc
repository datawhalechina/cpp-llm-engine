if (lhs.size() != rhs.size() || lhs.empty()) {
    throw std::invalid_argument("vectors must have the same non-zero size");
  }
  double dot = 0.0;
  require_finite(lhs);
  require_finite(rhs);
  double lhs_norm = 0.0;
  double rhs_norm = 0.0;
  for (std::size_t index = 0; index < lhs.size(); ++index) {
    dot = finite_result(dot + lhs[index] * rhs[index]);
    lhs_norm = finite_result(lhs_norm + lhs[index] * lhs[index]);
    rhs_norm = finite_result(rhs_norm + rhs[index] * rhs[index]);
  }
  if (lhs_norm == 0.0 || rhs_norm == 0.0) {
    throw std::invalid_argument("cosine similarity needs non-zero vectors");
  }
  return finite_result(dot / std::sqrt(finite_result(lhs_norm * rhs_norm)));
