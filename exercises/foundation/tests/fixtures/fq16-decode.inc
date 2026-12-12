require(Phase::Decode);
    ++generated_tokens_;
    if (generated_tokens_ == max_new_tokens_) phase_ = Phase::Finished;
    return phase_ == Phase::Finished;
