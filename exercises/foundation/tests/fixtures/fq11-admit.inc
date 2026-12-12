if (queue_.size() >= capacity_) return false;
    queue_.push_back(request_id);
    return true;
