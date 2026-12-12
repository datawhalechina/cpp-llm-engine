    if (data == nullptr) throw std::logic_error("view has no storage");
    if (index >= length) throw std::out_of_range("view index");
    if (index > std::numeric_limits<std::size_t>::max() - offset) {
      throw std::overflow_error("view offset overflow");
    }
    return data[offset + index];
