    if (size == 0) throw std::invalid_argument("workspace must not be empty");
    storage_ = std::make_unique<float[]>(size);
    size_ = size;
