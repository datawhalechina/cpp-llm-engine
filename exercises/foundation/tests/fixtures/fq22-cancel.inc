std::lock_guard<std::mutex> lock(mutex_);
    const auto task = std::find_if(queue_.begin(), queue_.end(),
                                   [request_id](const Task& value) {
                                     return value.request_id == request_id;
                                   });
    if (task == queue_.end()) return false;
    queue_.erase(task);
    active_ids_.erase(request_id);
    completions_.push_back({request_id, TerminalStatus::Cancelled, 0});
    terminal_ready_.notify_all();
    return true;
