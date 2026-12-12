const auto it = owners_.find(request_id);
    if (it == owners_.end()) return false;
    for (std::size_t block : it->second) free_[block] = true;
    owners_.erase(it);
    return true;
