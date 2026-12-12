if (sequence_length == 0 || lengths_.size() == capacity_) return false;
    lengths_.push_back(sequence_length);
    return true;
