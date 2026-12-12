if (queue_.empty()) return std::nullopt;
    const int request_id = queue_.front();
    queue_.pop_front();
    return request_id;
