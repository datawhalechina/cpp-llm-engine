for (auto it = queue_.begin(); it != queue_.end(); ++it) {
      if (*it == request_id) {
        queue_.erase(it);
        return true;
      }
    }
    return false;
