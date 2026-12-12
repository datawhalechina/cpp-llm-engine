StepResult result;
    if (max_batch == 0 || token_budget == 0) return result;

    const std::size_t selected = queue_.size();
    for (std::size_t i = 0; i < selected && result.request_ids.size() < max_batch &&
                              result.tokens < token_budget;
         ++i) {
      Entry entry = queue_.front();
      queue_.pop_front();
      result.request_ids.push_back(entry.id);
      ++result.tokens;
      --entry.remaining_tokens;
      if (entry.remaining_tokens > 0) queue_.push_back(entry);
    }
    return result;
