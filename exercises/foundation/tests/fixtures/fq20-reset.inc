if (stage_ == Stage::Idle || stage_ == Stage::Downloaded) {
      throw std::logic_error("no in-flight work to reset");
    }
    device_values_.clear();
    operations_.push_back("reset");
    stage_ = Stage::Idle;
