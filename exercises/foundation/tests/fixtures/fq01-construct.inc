    size_ = other.size_;
    data_ = std::move(other.data_);
    other.size_ = 0;
