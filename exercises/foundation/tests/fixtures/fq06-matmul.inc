  for (std::size_t row = 0; row < m; ++row) {
    for (std::size_t col = 0; col < n; ++col) {
      for (std::size_t inner = 0; inner < k; ++inner) {
        c[row * n + col] += a[row * k + inner] * b[inner * n + col];
      }
    }
  }
