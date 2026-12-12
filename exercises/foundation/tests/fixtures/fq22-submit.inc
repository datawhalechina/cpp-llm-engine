std::lock_guard<std::mutex> lock(mutex_);
    if (stopping_ || queue_.size() >= capacity_ || active_ids_.count(request_id) != 0) {
      return false;
    }
    queue_.push_back({request_id, std::move(work)});
    active_ids_.insert(request_id);
    work_ready_.notify_one();
    return true;
