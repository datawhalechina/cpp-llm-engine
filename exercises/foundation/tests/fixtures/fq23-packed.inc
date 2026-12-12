validate_rows(rows);
    const std::size_t element_count = rows.size() * rows.front().size();
    MemoryMetrics metrics;
    if (workspace_.size() < element_count) {
      workspace_.resize(element_count);
      ++workspace_growths_;
      ++metrics.allocation_events;
    }

    std::size_t offset = 0;
    for (const auto& row : rows) {
      std::copy(row.begin(), row.end(), workspace_.begin() + offset);
      offset += row.size();
    }
    metrics.packing_bytes = element_count * sizeof(float);
    metrics.peak_live_bytes = workspace_.size() * sizeof(float);

    TransferSink sink;
    sink.transfer(workspace_.data(), element_count);
    metrics.transfer_calls = sink.calls();
    metrics.transfer_bytes = sink.bytes();
    return {sink.take(), metrics};
