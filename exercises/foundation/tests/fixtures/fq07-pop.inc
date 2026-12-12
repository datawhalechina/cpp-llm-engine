    if (tokens_.empty()) throw std::out_of_range("token queue is empty");
    const int token = tokens_.front();
    tokens_.pop_front();
    return token;
