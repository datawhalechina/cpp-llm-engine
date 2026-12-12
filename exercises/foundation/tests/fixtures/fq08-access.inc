    if (index >= size_) throw std::out_of_range("tensor index out of range");
    return storage_[offset_ + index];
