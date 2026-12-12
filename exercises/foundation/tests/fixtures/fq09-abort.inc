if (phase_ == RequestPhase::Finished || phase_ == RequestPhase::Aborted) {
      throw std::logic_error("request is already terminal");
    }
    phase_ = RequestPhase::Aborted;
