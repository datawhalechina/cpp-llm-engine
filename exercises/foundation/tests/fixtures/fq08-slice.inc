    if (offset > size_ || size > size_ - offset) {
      throw std::out_of_range("slice out of range");
    }
    return MiniTensor(storage_, size, offset_ + offset);
