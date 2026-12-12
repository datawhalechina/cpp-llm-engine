if (first == second || first >= states_.size() || second >= states_.size() ||
        states_[first] != State::Free || states_[second] != State::Free) {
      return false;
    }

    reserve(first);
    reserve(second);
    values_[first] = first_value;
    if (fail_after_first_write) {
      rollback(first);
      rollback(second);
      return false;
    }
    values_[second] = second_value;
    commit(first);
    commit(second);
    return true;
