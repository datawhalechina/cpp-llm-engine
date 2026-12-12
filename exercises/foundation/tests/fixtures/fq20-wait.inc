require(Stage::EventRecorded, "wait requires a recorded event");
    operations_.push_back("wait");
    stage_ = Stage::Complete;
