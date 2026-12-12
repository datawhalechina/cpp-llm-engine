validate_rows(rows);
  TransferSink sink;
  MemoryMetrics metrics;
  for (const auto& row : rows) {
    std::vector<float> temporary(row);
    ++metrics.allocation_events;
    metrics.packing_bytes += temporary.size() * sizeof(float);
    metrics.peak_live_bytes =
        std::max(metrics.peak_live_bytes, temporary.size() * sizeof(float));
    sink.transfer(temporary.data(), temporary.size());
  }
  metrics.transfer_calls = sink.calls();
  metrics.transfer_bytes = sink.bytes();
  return {sink.take(), metrics};
