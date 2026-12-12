require(RequestPhase::Running);
    generated_.push_back(token);
    if (generated_.size() >= max_new_tokens_) phase_ = RequestPhase::Finished;
    return phase_ == RequestPhase::Finished;
