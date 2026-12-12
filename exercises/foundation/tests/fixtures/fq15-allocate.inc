if (block_count == 0 || owners_.count(request_id) != 0 || free_count() < block_count) return false;
    std::vector<std::size_t> blocks;
    blocks.reserve(block_count);
    for (std::size_t i = 0; i < free_.size() && blocks.size() < block_count; ++i) {
      if (free_[i]) blocks.push_back(i);
    }
    const auto owner = owners_.emplace(request_id, std::move(blocks)).first;
    for (std::size_t block : owner->second) free_[block] = false;
    return true;
