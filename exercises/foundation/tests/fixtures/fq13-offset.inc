if (row >= batch_size()) throw std::out_of_range("batch row");
    return checked_layout_product(row, max_sequence_length());
