require(Stage::Uploaded, "kernel launch requires uploaded input");
    for (float& value : device_values_) value *= scale;
    operations_.push_back("kernel");
    stage_ = Stage::KernelQueued;
