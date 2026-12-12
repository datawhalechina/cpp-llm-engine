    if (index >= size_) throw std::out_of_range("workspace index");
    return storage_[index];
