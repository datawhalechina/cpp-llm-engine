// Chapter 10: verify asynchronous admission, event delivery and terminal cleanup.
#include "chapter10_serving/async_service.h"
#include "chapter10_serving/http_adapter.h"

#include "chapter06_generation/embedding.h"
#include "chapter06_generation/position_encoding.h"
#include "chapter06_generation/runtime.h"
#include "chapter06_generation/sampler.h"
#include "chapter06_generation/transformer.h"
#include "cpp_llm_engine/testing/test.h"

#include <cstddef>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <stdexcept>
#include <thread>
#include <utility>

namespace {

class FailingExecutor final : public chapter06_generation::RequestModelExecutor {
public:
    explicit FailingExecutor(int mode) : mode_(mode) {}
    bool prefill(const chapter06_generation::TokenSequence&,
                 chapter06_generation::Logits* logits, std::string* error) override {
        if (mode_ == 2) throw std::runtime_error("injected dispatch failure");
        if (mode_ == 0) {
            *error = "injected prefill failure";
            return false;
        }
        *logits = {0.0F, 1.0F};
        return true;
    }
    bool decode(chapter06_generation::TokenId,
                chapter06_generation::Logits*, std::string* error) override {
        *error = "injected decode failure";
        return false;
    }
private:
    int mode_;
};

struct PrefillGate {
    std::mutex mutex;
    std::condition_variable changed;
    bool entered = false;
    bool open = false;
};

class BlockingPrefillExecutor final : public chapter06_generation::RequestModelExecutor {
public:
    explicit BlockingPrefillExecutor(std::shared_ptr<PrefillGate> gate) : gate_(std::move(gate)) {}
    bool prefill(const chapter06_generation::TokenSequence&,
                 chapter06_generation::Logits* logits, std::string* error) override {
        std::unique_lock<std::mutex> lock(gate_->mutex);
        gate_->entered = true;
        gate_->changed.notify_all();
        if (!gate_->changed.wait_for(lock, std::chrono::seconds(30), [&] { return gate_->open; })) {
            if (error) *error = "test prefill gate timed out";
            return false;
        }
        *logits = {1.0F, 0.0F};
        return true;
    }
    bool decode(chapter06_generation::TokenId, chapter06_generation::Logits*, std::string*) override { return false; }
private:
    std::shared_ptr<PrefillGate> gate_;
};

class RecordingWriter final : public chapter10_serving::ResponseWriter {
public:
    bool write_headers(const chapter10_serving::ResponseHead&) override {
        headers = true;
        return true;
    }
    chapter10_serving::WriteResult write_event(std::string_view value) override {
        body.append(value);
        return chapter10_serving::WriteResult::ok;
    }
    void finish() override { finished = true; }
    bool client_connected() const override { return true; }

    std::string body;
    bool headers = false;
    bool finished = false;
};

class LifecycleRunner final : public chapter06_generation::ExecutorBatchRunner {
public:
    int failure = 0;
    std::optional<std::size_t> throw_on_adopt;
    mutable std::size_t releases = 0;
    bool bind_request(const std::shared_ptr<chapter06_generation::RequestModelExecutor>&,
                      std::size_t, std::string*) const override {
        if (failure == 1) throw std::runtime_error("binding failure");
        return true;
    }
    std::size_t estimate_cached_prefix(const chapter06_generation::Request&) const override {
        if (failure == 2) throw std::runtime_error("estimate failure");
        return 0;
    }
    bool adopt_cached_prefix(const std::shared_ptr<chapter06_generation::RequestModelExecutor>&,
                             std::size_t id, chapter06_generation::Request&, std::string*) const override {
        if (throw_on_adopt == id) throw std::runtime_error("prefix adoption failure");
        if (failure == 5) return false;
        return true;
    }
    void publish_cached_prefix(std::size_t, const chapter06_generation::Request&) const override {
        if (failure == 3) throw std::runtime_error("publication failure");
    }
    void release_request(std::size_t) const override {
        ++releases;
        if (failure == 4) throw std::runtime_error("release failure");
    }
    bool decode_batch(const std::vector<std::shared_ptr<chapter06_generation::RequestModelExecutor>>&,
                      const chapter06_generation::TokenSequence&, const std::vector<std::size_t>&,
                      const std::vector<std::size_t>&, std::vector<chapter06_generation::Logits>*,
                      std::string*) const override { return false; }
};

}  // namespace

int main() {
    using namespace chapter06_generation;
    using namespace chapter10_serving;
    cpp_llm_engine::testing::TestSuite suite("chapter10_async_service");

    suite.run("invalid generation and submission budgets are rejected before starting a worker", [&] {
        GenerationConfig config; config.max_new_tokens = 0;
        Runtime runtime(config); GreedySampler sampler; ServiceCore service(2, 2);
        bool rejected = false;
        try { AsyncServiceLoop loop(service, runtime, sampler); }
        catch (const std::invalid_argument&) { rejected = true; }
        CPP_LLM_CHECK(suite, rejected);
        config.max_new_tokens = 1;
        Runtime ready(config);
        rejected = false;
        try { AsyncServiceLoop loop(service, ready, sampler, 8, 0, {}, {0, 2}); }
        catch (const std::invalid_argument&) { rejected = true; }
        CPP_LLM_CHECK(suite, rejected);
    });

    suite.run("lifecycle exceptions stay inside the service and release is attempted once", [&] {
        for (int mode = 1; mode <= 5; ++mode) {
            GenerationConfig config; config.max_new_tokens = 1;
            Transformer transformer(2, Embedding(32), PositionEncoding(16));
            Runtime runtime(config, transformer); GreedySampler sampler;
            LifecycleRunner runner; runner.failure = mode;
            ServiceCore service(2, 2, {}, {}, {}, &runner);
            AsyncServiceLoop loop(service, runtime, sampler, 8);
            // Mode 1 succeeds at prefill and only fails if a decode is attempted.
            const auto result = loop.submit(500, {1, 2}, std::make_shared<FailingExecutor>(1)).wait();
            CPP_LLM_CHECK_EQ(suite, runner.releases, 1U);
            if (mode <= 2) {
                CPP_LLM_CHECK(suite, result.admission == AdmissionStatus::executor_unavailable);
                CPP_LLM_CHECK_EQ(suite, loop.snapshot().metrics.accepted_total, 0U);
            } else if (mode == 4) {
                CPP_LLM_CHECK(suite, result.status == AsyncCompletionStatus::failed);
                CPP_LLM_CHECK(suite, !service.healthy());
                HttpAdapter adapter(service, runtime, sampler, {}, {}, {}, &loop);
                CPP_LLM_CHECK_EQ(suite, adapter.handle({"GET", "/health", {}}).status_code, 503);
                CPP_LLM_CHECK(suite, loop.submit(501, {1}).wait().admission == AdmissionStatus::executor_unavailable);
            } else if (mode == 5) {
                CPP_LLM_CHECK(suite, result.status == AsyncCompletionStatus::failed);
            } else {
                CPP_LLM_CHECK(suite, result.status == AsyncCompletionStatus::completed);
                CPP_LLM_CHECK_EQ(suite, loop.snapshot().metrics.cleanup_errors_total, 1U);
            }
        }
    });

    suite.run("a prefix adoption exception does not fail the next waiting request", [&] {
        GenerationConfig config; config.max_new_tokens = 1;
        Runtime runtime(config); GreedySampler sampler;
        LifecycleRunner runner;
        runner.throw_on_adopt = 2;
        ServiceCore service(2, 1, {}, {}, {}, &runner);
        AsyncServiceLoop loop(service, runtime, sampler, 8);

        // Hold the worker until both requests are queued for the same dispatch.
        const auto gate = std::make_shared<PrefillGate>();
        const auto first = loop.submit(1, {1, 2}, std::make_shared<BlockingPrefillExecutor>(gate));
        {
            std::unique_lock<std::mutex> lock(gate->mutex);
            CPP_LLM_REQUIRE(suite, gate->changed.wait_for(
                lock, std::chrono::seconds(10), [&] { return gate->entered; }));
        }
        const auto bad = loop.submit(2, {1, 2}, std::make_shared<FailingExecutor>(1));
        const auto good = loop.submit(3, {1, 3}, std::make_shared<FailingExecutor>(1));
        { const std::lock_guard<std::mutex> lock(gate->mutex); gate->open = true; }
        gate->changed.notify_all();

        CPP_LLM_CHECK(suite, first.wait().status == AsyncCompletionStatus::completed);
        const auto failed = bad.wait();
        CPP_LLM_CHECK(suite, failed.status == AsyncCompletionStatus::failed);
        CPP_LLM_CHECK_EQ(suite, failed.error, "prefix adoption failure");
        CPP_LLM_CHECK(suite, good.wait().status == AsyncCompletionStatus::completed);
        const auto snapshot = loop.snapshot();
        CPP_LLM_CHECK_EQ(suite, snapshot.metrics.failed_total, 1U);
        CPP_LLM_CHECK_EQ(suite, snapshot.metrics.completed_total, 2U);
        CPP_LLM_CHECK_EQ(suite, snapshot.metrics.released_total, 3U);
        CPP_LLM_CHECK_EQ(suite, runner.releases, 3U);
    });

    suite.run("oversized unchunked prefill fails instead of busy looping", [&] {
        GenerationConfig config; config.max_new_tokens = 1;
        Runtime runtime(config); GreedySampler sampler; ServiceCore service(2, 2);
        AsyncServiceLoop loop(service, runtime, sampler, 8);
        const auto result = loop.submit(1, TokenSequence(9, 1), std::make_shared<FailingExecutor>(1)).wait();
        CPP_LLM_CHECK(suite, result.status == AsyncCompletionStatus::failed);
        CPP_LLM_CHECK_EQ(suite, loop.snapshot().metrics.failed_total, 1U);
    });

    suite.run("a cancelled running request frees a slot without failing its waiting successor", [&] {
        GenerationConfig config; config.max_new_tokens = 2;
        Transformer transformer(2, Embedding(32), PositionEncoding(16));
        Runtime runtime(config, transformer); GreedySampler sampler; ServiceCore service(2, 1);
        AsyncServiceLoop loop(service, runtime, sampler, 8);
        const auto gate = std::make_shared<PrefillGate>();
        auto first = loop.submit(1, {1, 2}, std::make_shared<BlockingPrefillExecutor>(gate));
        { std::unique_lock<std::mutex> lock(gate->mutex); gate->changed.wait(lock, [&] { return gate->entered; }); }
        const auto second = loop.submit(2, {1, 2});
        loop.cancel(first);
        { const std::lock_guard<std::mutex> lock(gate->mutex); gate->open = true; }
        gate->changed.notify_all();
        CPP_LLM_CHECK(suite, first.wait().status == AsyncCompletionStatus::cancelled);
        CPP_LLM_CHECK(suite, second.wait().status == AsyncCompletionStatus::completed);
        CPP_LLM_CHECK_EQ(suite, loop.snapshot().metrics.failed_total, 0U);
    });

    suite.run("late controls cannot cancel a replacement request with the same ID", [&] {
        for (bool use_timeout : {false, true}) {
            GenerationConfig config; config.max_new_tokens = 1;
            Runtime runtime(config); GreedySampler sampler; ServiceCore service(2, 2);
            AsyncServiceLoop loop(service, runtime, sampler, 8);
            const auto gate = std::make_shared<PrefillGate>();
            auto first = loop.submit(7, {1, 2}, std::make_shared<BlockingPrefillExecutor>(gate));
            {
                std::unique_lock<std::mutex> lock(gate->mutex);
                gate->changed.wait(lock, [&] { return gate->entered; });
            }
            if (use_timeout) loop.timeout(7); else loop.cancel(7);
            auto second = loop.submit(7, {1, 2}, std::make_shared<FailingExecutor>(1));
            { const std::lock_guard<std::mutex> lock(gate->mutex); gate->open = true; }
            gate->changed.notify_all();
            CPP_LLM_CHECK(suite, first.wait().status == AsyncCompletionStatus::completed);
            loop.cancel(first);
            CPP_LLM_CHECK(suite, second.wait().status == AsyncCompletionStatus::completed);
        }
    });

    suite.run("submission count and token capacity reject without allocating another executor slot", [&] {
        GenerationConfig config; config.max_new_tokens = 1;
        Runtime runtime(config); GreedySampler sampler; ServiceCore service(4, 4);
        AsyncServiceLoop loop(service, runtime, sampler, 8, 0, {}, {1, 2});
        auto gate = std::make_shared<PrefillGate>();
        const auto first = loop.submit(1, {1}, std::make_shared<BlockingPrefillExecutor>(gate));
        { std::unique_lock<std::mutex> lock(gate->mutex); gate->changed.wait(lock, [&] { return gate->entered; }); }
        const auto too_many_tokens = loop.submit(2, {1, 2, 3}).wait();
        const auto queued = loop.submit(3, {1, 2}, std::make_shared<FailingExecutor>(1));
        const auto full = loop.submit(4, {1}).wait();
        CPP_LLM_CHECK(suite, too_many_tokens.admission == AdmissionStatus::queue_full);
        CPP_LLM_CHECK(suite, full.admission == AdmissionStatus::queue_full);
        CPP_LLM_CHECK_EQ(suite, loop.snapshot().submission_rejections, 2U);
        { const std::lock_guard<std::mutex> lock(gate->mutex); gate->open = true; }
        gate->changed.notify_all();
        CPP_LLM_CHECK(suite, first.wait().status == AsyncCompletionStatus::completed);
        CPP_LLM_CHECK(suite, queued.wait().status == AsyncCompletionStatus::completed);
    });

    suite.run("runtime rejections are included in the accepted terminal ledger", [&] {
        GenerationConfig config; config.max_new_tokens = 1; config.max_context_tokens = 2;
        Transformer transformer(2, Embedding(32), PositionEncoding(16));
        Runtime runtime(config, transformer); GreedySampler sampler; ServiceCore service(2, 2);
        Request request({1, 2});
        CPP_LLM_CHECK(suite, service.admit(1, request, sampler).accepted());
        service.dispatch_step(runtime, 8);
        service.release_terminal();
        CPP_LLM_CHECK_EQ(suite, service.metrics().rejected_total, 1U);
        CPP_LLM_CHECK_EQ(suite, service.metrics().released_total, 1U);
    });

    suite.run("snapshot separates queued submissions from admitted requests", [&] {
        GenerationConfig config;
        config.max_new_tokens = 1;
        Transformer transformer(2, Embedding(32), PositionEncoding(16));
        Runtime runtime(config, transformer);
        GreedySampler sampler;
        ServiceCore service(2, 2);
        AsyncServiceLoop loop(service, runtime, sampler, 8);
        const auto gate = std::make_shared<PrefillGate>();
        const auto first = loop.submit(501, {1, 2}, std::make_shared<BlockingPrefillExecutor>(gate));
        bool entered = false;
        {
            std::unique_lock<std::mutex> lock(gate->mutex);
            entered = gate->changed.wait_for(lock, std::chrono::seconds(30), [&] { return gate->entered; });
        }
        const auto second = loop.submit(502, {1, 2});
        const auto queued = loop.snapshot().queued_submissions;
        { const std::lock_guard<std::mutex> lock(gate->mutex); gate->open = true; }
        gate->changed.notify_all();
        CPP_LLM_CHECK(suite, entered);
        CPP_LLM_CHECK_EQ(suite, queued, 1U);
        CPP_LLM_CHECK(suite, first.wait().status == AsyncCompletionStatus::completed);
        CPP_LLM_CHECK(suite, second.wait().status == AsyncCompletionStatus::completed);
        const auto drained = loop.snapshot();
        CPP_LLM_CHECK_EQ(suite, drained.queued_submissions, 0U);
        CPP_LLM_CHECK_EQ(suite, drained.metrics.accepted_total, 2U);
        CPP_LLM_CHECK_EQ(suite, drained.metrics.released_total, 2U);
    });

    suite.run("failure diagnostics survive release without poisoning the next request", [&] {
        GenerationConfig config;
        config.max_new_tokens = 3;
        Transformer transformer(2, Embedding(32), PositionEncoding(16));
        Runtime runtime(config, transformer);
        GreedySampler sampler;
        ServiceCore service(2, 2);
        AsyncServiceLoop loop(service, runtime, sampler, 8);
        for (int mode = 0; mode < 3; ++mode) {
            const auto id = static_cast<std::size_t>(100 + mode);
            auto executor = std::make_shared<FailingExecutor>(mode);
            std::weak_ptr<FailingExecutor> lifetime = executor;
            const auto handle = loop.submit(id, {1, 2}, std::move(executor));
            const auto result = handle.wait();
            CPP_LLM_CHECK(suite, result.status == AsyncCompletionStatus::failed);
            const std::string expected = mode == 0 ? "injected prefill failure"
                : mode == 1 ? "injected decode failure"
                : "injected dispatch failure";
            CPP_LLM_CHECK_EQ(suite, result.error, expected);
            CPP_LLM_CHECK_EQ(suite, result.generated.size(), mode == 1 ? 1U : 0U);
            const auto snapshot = loop.snapshot();
            CPP_LLM_CHECK(suite, snapshot.last_failure.has_value());
            if (snapshot.last_failure) {
                CPP_LLM_CHECK_EQ(suite, snapshot.last_failure->request_id, id);
                CPP_LLM_CHECK_EQ(suite, snapshot.last_failure->reason, expected);
            }
            CPP_LLM_CHECK(suite, lifetime.expired());
            CPP_LLM_CHECK_EQ(suite, snapshot.running, 0U);
            CPP_LLM_CHECK_EQ(suite, snapshot.waiting, 0U);
            CPP_LLM_CHECK_EQ(suite, snapshot.metrics.failed_total, mode + 1U);
            CPP_LLM_CHECK_EQ(suite, snapshot.metrics.released_total, mode + 1U);
        }
        const auto next = loop.submit(200, {1, 2}).wait();
        CPP_LLM_CHECK(suite, next.status == AsyncCompletionStatus::completed);
        CPP_LLM_CHECK_EQ(suite, loop.snapshot().metrics.released_total, 4U);
        const auto after_success = loop.snapshot();
        CPP_LLM_CHECK(suite, after_success.last_failure.has_value());
        if (after_success.last_failure) {
            CPP_LLM_CHECK_EQ(suite, after_success.last_failure->request_id, 102U);
        }
    });

    suite.run("HTTP errors stay generic while server diagnostics keep the cause", [&] {
        GenerationConfig config;
        config.max_new_tokens = 3;
        Transformer transformer(2, Embedding(32), PositionEncoding(16));
        Runtime runtime(config, transformer);
        GreedySampler sampler;
        ServiceCore service(2, 2);
        AsyncServiceLoop loop(service, runtime, sampler, 8);
        HttpAdapter adapter(service, runtime, sampler,
            [] { return std::make_shared<FailingExecutor>(1); }, {}, {}, &loop);
        CPP_LLM_CHECK(suite, !loop.snapshot().last_failure.has_value());
        const auto response = adapter.handle({"POST", "/v1/completions",
            "{\"request_id\":301,\"prompt_tokens\":[1,2]}"});
        CPP_LLM_CHECK_EQ(suite, response.status_code, 500);
        CPP_LLM_CHECK(suite, response.body.find("injected") == std::string::npos);
        RecordingWriter writer;
        const auto stream = adapter.handle_stream({"POST", "/v1/completions",
            "{\"request_id\":302,\"prompt_tokens\":[1,2]}"}, writer);
        CPP_LLM_CHECK_EQ(suite, stream.status_code, 500);
        CPP_LLM_CHECK(suite, writer.finished);
        CPP_LLM_CHECK(suite, writer.body.find("runtime_error") != std::string::npos);
        CPP_LLM_CHECK(suite, writer.body.find("injected") == std::string::npos);
        const auto snapshot = loop.snapshot();
        CPP_LLM_CHECK(suite, snapshot.last_failure.has_value());
        if (snapshot.last_failure) {
            CPP_LLM_CHECK_EQ(suite, snapshot.last_failure->request_id, 302U);
            CPP_LLM_CHECK_EQ(suite, snapshot.last_failure->reason,
                             std::string("injected decode failure"));
        }
        CPP_LLM_CHECK_EQ(suite, snapshot.metrics.failed_total, 2U);
        CPP_LLM_CHECK_EQ(suite, snapshot.metrics.released_total, 2U);
        CPP_LLM_CHECK_EQ(suite, snapshot.running, 0U);
    });

    suite.run("network-side handles observe independently owned requests", [&] {
        GenerationConfig config;
        config.max_new_tokens = 3;
        config.max_context_tokens = 32;
        Transformer transformer(2, Embedding(32), PositionEncoding(16));
        Runtime runtime(config, transformer);
        GreedySampler sampler;
        ServiceCore service(4, 4);
        AsyncServiceLoop loop(service, runtime, sampler, 8);

        const AsyncRequestHandle first = loop.submit(10, {1, 2});
        const AsyncRequestHandle second = loop.submit(11, {3, 4});
        std::size_t first_cursor = 0;
        std::size_t second_cursor = 0;
        AsyncTokenEvent event;
        std::size_t first_events = 0;
        std::size_t second_events = 0;
        while (first.wait_next(&first_cursor, &event)) ++first_events;
        while (second.wait_next(&second_cursor, &event)) ++second_events;
        const AsyncRequestResult first_result = first.wait();
        const AsyncRequestResult second_result = second.wait();

        CPP_LLM_CHECK(
            suite, first_result.status == AsyncCompletionStatus::completed);
        CPP_LLM_CHECK(
            suite, second_result.status == AsyncCompletionStatus::completed);
        CPP_LLM_CHECK_EQ(suite, first_events, 3U);
        CPP_LLM_CHECK_EQ(suite, second_events, 3U);
        CPP_LLM_CHECK_EQ(suite, first_result.generated.size(), 3U);
        CPP_LLM_CHECK_EQ(suite, second_result.generated.size(), 3U);
        const AsyncServiceSnapshot snapshot = loop.snapshot();
        CPP_LLM_CHECK_EQ(suite, snapshot.waiting, 0U);
        CPP_LLM_CHECK_EQ(suite, snapshot.running, 0U);
        CPP_LLM_CHECK_EQ(suite, snapshot.metrics.completed_total, 2U);
        CPP_LLM_CHECK_EQ(suite, snapshot.metrics.released_total, 2U);
    });

    suite.run("HTTP callers submit concurrently without owning ServiceCore", [&] {
        GenerationConfig config;
        config.max_new_tokens = 2;
        Transformer transformer(2, Embedding(32), PositionEncoding(16));
        Runtime runtime(config, transformer);
        GreedySampler sampler;
        ServiceCore service(8, 4);
        AsyncServiceLoop loop(service, runtime, sampler, 8);
        HttpAdapter adapter(service, runtime, sampler, {}, {}, {}, &loop);
        HttpResponse first;
        HttpResponse second;
        std::thread first_client([&] {
            first = adapter.handle({
                "POST", "/v1/completions",
                "{\"request_id\":30,\"prompt_tokens\":[1,2]}"});
        });
        std::thread second_client([&] {
            second = adapter.handle({
                "POST", "/v1/completions",
                "{\"request_id\":31,\"prompt_tokens\":[3,4]}"});
        });
        first_client.join();
        second_client.join();
        CPP_LLM_CHECK_EQ(suite, first.status_code, 200);
        CPP_LLM_CHECK_EQ(suite, second.status_code, 200);
        CPP_LLM_CHECK(
            suite, first.body.find("finish_reason\":\"stop") != std::string::npos);
        CPP_LLM_CHECK(
            suite, second.body.find("finish_reason\":\"stop") != std::string::npos);

        RecordingWriter writer;
        const HttpResponse streamed = adapter.handle_stream({
            "POST", "/v1/completions",
            "{\"request_id\":32,\"prompt_tokens\":[5]}"}, writer);
        CPP_LLM_CHECK_EQ(suite, streamed.status_code, 200);
        CPP_LLM_CHECK(suite, writer.headers && writer.finished);
        CPP_LLM_CHECK(
            suite, writer.body.find("\"step\":0") != std::string::npos);
        CPP_LLM_CHECK(
            suite, writer.body.find("finish_reason\":\"stop") != std::string::npos);
        const HttpResponse metrics = adapter.handle({"GET", "/metrics", {}});
        CPP_LLM_CHECK(
            suite, metrics.body.find("serving_completed_total 3") != std::string::npos);
    });

    suite.run("collection window admits one submission batch", [&] {
        GenerationConfig config;
        config.max_new_tokens = 1;
        Transformer transformer(2, Embedding(32), PositionEncoding(16));
        Runtime runtime(config, transformer);
        GreedySampler sampler;
        ServiceCore service(4, 4);
        AsyncServiceLoop loop(
            service, runtime, sampler, 8, 0, std::chrono::milliseconds(5));

        const AsyncRequestHandle first = loop.submit(40, {1, 2});
        const AsyncRequestHandle second = loop.submit(41, {3, 4});
        CPP_LLM_CHECK(
            suite, first.wait().status == AsyncCompletionStatus::completed);
        CPP_LLM_CHECK(
            suite, second.wait().status == AsyncCompletionStatus::completed);
        const AsyncServiceSnapshot snapshot = loop.snapshot();
        CPP_LLM_CHECK_EQ(suite, snapshot.submission_batches, 1U);
        CPP_LLM_CHECK_EQ(suite, snapshot.max_submission_batch_size, 2U);
    });

    return suite.finish();
}
