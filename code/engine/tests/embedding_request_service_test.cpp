// Engine 集成测试：验证预计算 embedding 复用 Chapter10 同步与 SSE 服务链路。
// 覆盖：每请求 Executor、提前 EOS、token 一致性、失败终态和 Context 释放。
// 依赖：使用合成 Decoder Context，不依赖模型、图片、socket、Python 或 GPU。
// 运行：由 Engine CTest 执行 embedding_request_service_test。
#include "cpp_llm_engine/embedding_request_executor.h"

#include "chapter06_generation/runtime.h"
#include "chapter06_generation/sampler.h"
#include "chapter10_serving/http_adapter.h"
#include "cpp_llm_engine/testing/test.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

struct ContextState {
    std::size_t embedding_prefill_calls = 0;
    std::size_t decode_calls = 0;
    std::size_t final_position = 0;
    bool destroyed = false;
};

class ServiceEmbeddingContext final
    : public cpp_llm_engine::core::DecoderExecutionContext {
public:
    ServiceEmbeddingContext(
        std::shared_ptr<ContextState> state, bool fail_prefill, std::size_t eos_after = 2,
        std::size_t non_eos_token = 2)
        : state_(std::move(state)), fail_prefill_(fail_prefill), eos_after_(eos_after),
          non_eos_token_(non_eos_token) {}

    ~ServiceEmbeddingContext() override { state_->destroyed = true; }

    void reset() override { token_count_ = 0; }

    cpp_llm_engine::core::Status prefill_tokens(
        const cpp_llm_engine::core::DecoderTokenSequence&,
        cpp_llm_engine::core::DecoderLogits*) override {
        return cpp_llm_engine::core::Status::error("token prefill is not expected");
    }

    cpp_llm_engine::core::Status prefill_embeddings(
        const cpp_llm_engine::core::DecoderEmbeddingSequence& embeddings,
        cpp_llm_engine::core::DecoderLogits* logits) override {
        ++state_->embedding_prefill_calls;
        if (fail_prefill_) {
            return cpp_llm_engine::core::Status::error("synthetic visual prefill failure");
        }
        token_count_ = embeddings.token_count;
        state_->final_position = token_count_;
        logits->assign(5, 0.0f);
        (*logits)[eos_after_ == 1 ? 4 : non_eos_token_] = 1.0f;
        return cpp_llm_engine::core::Status::ok();
    }

    cpp_llm_engine::core::Status decode_token(
        cpp_llm_engine::core::DecoderTokenId,
        cpp_llm_engine::core::DecoderLogits* logits) override {
        ++state_->decode_calls;
        ++token_count_;
        state_->final_position = token_count_;
        logits->assign(5, 0.0f);
        (*logits)[state_->decode_calls + 1 >= eos_after_ ? 4 : non_eos_token_] = 1.0f;
        return cpp_llm_engine::core::Status::ok();
    }

    std::size_t token_count() const override { return token_count_; }

    cpp_llm_engine::core::DecoderModelContract model_contract() const override {
        cpp_llm_engine::core::DecoderLayerContract layer;
        layer.hidden_size = 4;
        layer.ffn_hidden_size = 8;
        layer.query_head_count = 1;
        layer.kv_head_count = 1;
        layer.head_dimension = 4;
        return {5, 2, 16, layer};
    }

private:
    std::shared_ptr<ContextState> state_;
    bool fail_prefill_ = false;
    std::size_t eos_after_ = 2;
    std::size_t non_eos_token_ = 2;
    std::size_t token_count_ = 0;
};

class RecordingWriter final : public chapter10_serving::ResponseWriter {
public:
    bool write_headers(const chapter10_serving::ResponseHead& value) override {
        head = value;
        return true;
    }

    chapter10_serving::WriteResult write_event(std::string_view event) override {
        body += event;
        return chapter10_serving::WriteResult::ok;
    }

    void finish() override { finished = true; }
    bool client_connected() const override { return true; }

    chapter10_serving::ResponseHead head;
    std::string body;
    bool finished = false;
};

cpp_llm_engine::core::DecoderEmbeddingSequence make_embeddings() {
    return {3, 4, {1.0f, 2.0f, 3.0f, 4.0f,
                   5.0f, 6.0f, 7.0f, 8.0f,
                   9.0f, 10.0f, 11.0f, 12.0f}};
}

std::shared_ptr<chapter06_generation::RequestModelExecutor> make_executor(
    bool fail_prefill,
    std::vector<std::weak_ptr<ContextState>>* observed_states) {
    auto state = std::make_shared<ContextState>();
    observed_states->push_back(state);
    auto context = std::make_unique<ServiceEmbeddingContext>(state, fail_prefill);
    std::string error;
    auto executor = cpp_llm_engine::EmbeddingRequestExecutor::create(
        std::move(context), make_embeddings(), &error);
    if (executor == nullptr || !error.empty()) {
        throw std::runtime_error("failed to create embedding request executor: " + error);
    }
    return executor;
}

}  // namespace

int main() {
    cpp_llm_engine::testing::TestSuite suite("embedding_request_service");
    chapter06_generation::GenerationConfig config;
    config.max_new_tokens = 2;
    config.max_context_tokens = 16;
    config.eos_token_id = 4;
    chapter06_generation::Runtime runtime(config);
    chapter06_generation::GreedySampler sampler;
    suite.run("EOS before the token limit stops sync and asynchronous services", [&] {
        auto early_config = config;
        early_config.max_new_tokens = 8;
        chapter06_generation::Runtime early_runtime(early_config);
        for (const bool asynchronous : {false, true}) {
            for (const std::size_t eos_after : {1U, 2U, 5U}) {
                chapter10_serving::ServiceCore service(2, 2);
                std::unique_ptr<chapter10_serving::AsyncServiceLoop> loop;
                if (asynchronous) {
                    loop = std::make_unique<chapter10_serving::AsyncServiceLoop>(
                        service, early_runtime, sampler);
                }
                std::vector<std::shared_ptr<ContextState>> observations;
                std::weak_ptr<chapter06_generation::RequestModelExecutor> last_executor;
                chapter10_serving::HttpAdapter adapter(
                    service, early_runtime, sampler,
                    [&]() -> std::shared_ptr<chapter06_generation::RequestModelExecutor> {
                        auto state = std::make_shared<ContextState>();
                        observations.push_back(state);
                        auto executor = cpp_llm_engine::EmbeddingRequestExecutor::create(
                            std::make_unique<ServiceEmbeddingContext>(state, false, eos_after),
                            make_embeddings());
                        last_executor = executor;
                        return executor;
                    }, {}, {}, loop.get());
                for (std::size_t protocol = 0; protocol < 2; ++protocol) {
                    const std::string body = "{\"request_id\":" +
                        std::to_string(8000 + eos_after * 10 + protocol) +
                        ",\"prompt_tokens\":[0,0,0]}";
                    if (protocol == 0) {
                        const auto response = adapter.handle({"POST", "/v1/completions", body});
                        CPP_LLM_CHECK_EQ(suite, response.status_code, 200);
                        std::string tokens = "\"generated_token_ids\":[";
                        for (std::size_t index = 1; index < eos_after; ++index) tokens += "2,";
                        tokens += "4]";
                        CPP_LLM_CHECK(suite, response.body.find(tokens) != std::string::npos);
                    } else {
                        RecordingWriter writer;
                        const auto response = adapter.handle_stream(
                            {"POST", "/v1/completions", body}, writer);
                        CPP_LLM_CHECK_EQ(suite, response.status_code, 200);
                        CPP_LLM_CHECK_EQ(suite, writer.head.status_code, 200);
                        CPP_LLM_CHECK(suite, writer.finished);
                        std::size_t cursor = 0;
                        for (std::size_t index = 0; index < eos_after; ++index) {
                            const auto event = "data: {\"token\":" +
                                std::to_string(index + 1 == eos_after ? 4 : 2) +
                                ",\"step\":" + std::to_string(index) + "}";
                            const auto found = writer.body.find(event, cursor);
                            CPP_LLM_REQUIRE(suite, found != std::string::npos);
                            cursor = found + event.size();
                        }
                        CPP_LLM_CHECK(suite, writer.body.find("data: {\"token\":", cursor) ==
                            std::string::npos);
                        CPP_LLM_CHECK(suite, writer.body.find("finish_reason\":\"stop") !=
                            std::string::npos);
                    }
                    CPP_LLM_REQUIRE(suite, observations.size() == protocol + 1);
                    const auto& state = *observations.back();
                    CPP_LLM_CHECK_EQ(suite, state.embedding_prefill_calls, 1U);
                    CPP_LLM_CHECK_EQ(suite, state.decode_calls, eos_after - 1);
                    CPP_LLM_CHECK_EQ(suite, state.final_position, 3 + eos_after - 1);
                    CPP_LLM_CHECK(suite, state.destroyed);
                    CPP_LLM_CHECK(suite, last_executor.expired());
                    const auto snapshot = loop ? loop->snapshot() : chapter10_serving::AsyncServiceSnapshot{};
                    const auto metrics = loop ? snapshot.metrics : service.metrics();
                    CPP_LLM_CHECK_EQ(suite, metrics.accepted_total, protocol + 1);
                    CPP_LLM_CHECK_EQ(suite, metrics.completed_total, protocol + 1);
                    CPP_LLM_CHECK_EQ(suite, metrics.released_total, protocol + 1);
                    CPP_LLM_CHECK_EQ(suite, metrics.generated_tokens_total, (protocol + 1) * eos_after);
                    CPP_LLM_CHECK_EQ(suite, metrics.failed_total, 0U);
                    CPP_LLM_CHECK_EQ(suite, metrics.cancelled_total, 0U);
                    CPP_LLM_CHECK_EQ(suite, metrics.timed_out_total, 0U);
                    if (loop) {
                        CPP_LLM_CHECK_EQ(suite, snapshot.waiting, 0U);
                        CPP_LLM_CHECK_EQ(suite, snapshot.running, 0U);
                        CPP_LLM_CHECK(suite, !snapshot.last_failure);
                    } else {
                        CPP_LLM_CHECK_EQ(suite, service.inflight_size(), 0U);
                    }
                }
            }
        }
    });
    suite.run("asynchronous HTTP preserves different stop lengths across Completion and SSE", [&] {
        auto mixed_config = config;
        mixed_config.max_new_tokens = 8;
        chapter06_generation::Runtime mixed_runtime(mixed_config);
        chapter10_serving::ServiceCore service(2, 2);
        chapter10_serving::AsyncServiceLoop loop(service, mixed_runtime, sampler);
        for (std::size_t round = 0; round < 4; ++round) {
            const std::string bodies[]{
                "{\"request_id\":" + std::to_string(10000 + round * 2) + ",\"prompt_tokens\":[0,0,0]}",
                "{\"request_id\":" + std::to_string(10001 + round * 2) + ",\"prompt_tokens\":[0,0,0]}"};
            std::vector<std::shared_ptr<ContextState>> states(2);
            std::vector<std::weak_ptr<chapter06_generation::RequestModelExecutor>> executors(2);
            chapter10_serving::CompletionRequestCollector collector(
                [&](const std::vector<chapter10_serving::HttpRequest>& requests,
                    std::vector<chapter10_serving::CompletionPreparationResult>* results) {
                    results->assign(requests.size(), {});
                    for (std::size_t index = 0; index < requests.size(); ++index) {
                        const std::size_t variant = requests[index].body == bodies[0] ? 0 : 1;
                        states[variant] = std::make_shared<ContextState>();
                        auto executor = cpp_llm_engine::EmbeddingRequestExecutor::create(
                            std::make_unique<ServiceEmbeddingContext>(states[variant], false,
                                variant == 0 ? 3 : 100, variant == 0 ? 2 : 1), make_embeddings());
                        executors[variant] = executor;
                        (*results)[index].prepared.executor = std::move(executor);
                        (*results)[index].prepared.prompt_positions = {0, 0, 0};
                        (*results)[index].status = chapter10_serving::CompletionPrepareStatus::ready;
                    }
                }, 2);
            chapter10_serving::HttpAdapter adapter(service, mixed_runtime, sampler, {}, {}, {}, &loop, &collector);
            chapter10_serving::HttpResponse responses[2];
            RecordingWriter writer;
            const auto stream_variant = round % 2;
            std::thread first([&] {
                responses[0] = stream_variant == 0
                    ? adapter.handle_stream({"POST", "/v1/completions", bodies[0]}, writer)
                    : adapter.handle({"POST", "/v1/completions", bodies[0]});
            });
            std::thread second([&] {
                responses[1] = stream_variant == 1
                    ? adapter.handle_stream({"POST", "/v1/completions", bodies[1]}, writer)
                    : adapter.handle({"POST", "/v1/completions", bodies[1]});
            });
            first.join();
            second.join();
            const auto sync_variant = 1 - stream_variant;
            const std::string expected_sync = sync_variant == 0 ? "[2,2,4]" : "[1,1,1,1,1,1,1,1]";
            CPP_LLM_CHECK_EQ(suite, responses[0].status_code, 200);
            CPP_LLM_CHECK_EQ(suite, responses[1].status_code, 200);
            CPP_LLM_CHECK(suite, responses[sync_variant].body.find("\"generated_token_ids\":" + expected_sync) != std::string::npos);
            CPP_LLM_CHECK(suite, responses[sync_variant].body.find("\"request_id\":" +
                std::to_string(10000 + round * 2 + sync_variant) + ",") != std::string::npos);
            const std::size_t output_count = stream_variant == 0 ? 3 : 8;
            std::size_t cursor = 0;
            for (std::size_t step = 0; step < output_count; ++step) {
                const auto token = stream_variant == 1 ? 1 : (step == 2 ? 4 : 2);
                const auto marker = "data: {\"token\":" + std::to_string(token) + ",\"step\":" + std::to_string(step) + "}";
                const auto found = writer.body.find(marker, cursor);
                CPP_LLM_CHECK(suite, found != std::string::npos);
                if (found != std::string::npos) cursor = found + marker.size();
            }
            std::size_t event_count = 0;
            cursor = 0;
            while ((cursor = writer.body.find("data: {\"token\":", cursor)) != std::string::npos) { ++event_count; ++cursor; }
            CPP_LLM_CHECK_EQ(suite, event_count, output_count);
            CPP_LLM_CHECK(suite, writer.finished && writer.head.content_type == "text/event-stream");
            CPP_LLM_CHECK(suite, writer.body.find("\"finish_reason\":\"stop\"") != std::string::npos);
            for (std::size_t variant = 0; variant < 2; ++variant) {
                CPP_LLM_REQUIRE(suite, states[variant] != nullptr);
                CPP_LLM_CHECK(suite, states[variant]->destroyed && executors[variant].expired());
                CPP_LLM_CHECK_EQ(suite, states[variant]->decode_calls, variant == 0 ? 2U : 7U);
                CPP_LLM_CHECK_EQ(suite, states[variant]->final_position, variant == 0 ? 5U : 10U);
            }
            const auto snapshot = loop.snapshot();
            CPP_LLM_CHECK_EQ(suite, snapshot.metrics.accepted_total, (round + 1) * 2);
            CPP_LLM_CHECK_EQ(suite, snapshot.metrics.completed_total, (round + 1) * 2);
            CPP_LLM_CHECK_EQ(suite, snapshot.metrics.released_total, (round + 1) * 2);
            CPP_LLM_CHECK_EQ(suite, snapshot.metrics.generated_tokens_total, (round + 1) * 11);
            CPP_LLM_CHECK_EQ(suite, snapshot.metrics.failed_total, 0U);
            CPP_LLM_CHECK_EQ(suite, snapshot.metrics.cancelled_total, 0U);
            CPP_LLM_CHECK_EQ(suite, snapshot.waiting, 0U);
            CPP_LLM_CHECK_EQ(suite, snapshot.running, 0U);
        }
    });
    suite.run("short requests refill slots while long embedding requests keep decoding", [&] {
        auto mixed_config = config;
        mixed_config.max_new_tokens = 8;
        chapter06_generation::Runtime mixed_runtime(mixed_config);
        chapter10_serving::ServiceCore service(2, 2);
        constexpr std::size_t lengths[] = {1, 7, 2, 6};
        constexpr std::size_t stops[] = {1, 5, 2, 4};
        constexpr std::size_t tokens[] = {0, 1, 2, 3};
        constexpr std::size_t waves = 8;
        for (std::size_t wave = 0; wave < waves; ++wave) {
            std::vector<std::unique_ptr<chapter06_generation::Request>> requests;
            std::vector<std::shared_ptr<ContextState>> observations;
            std::vector<std::weak_ptr<chapter06_generation::RequestModelExecutor>> executors;
            for (std::size_t index = 0; index < 4; ++index) {
                requests.push_back(std::make_unique<chapter06_generation::Request>(
                    chapter06_generation::TokenSequence(lengths[index], 0)));
                observations.push_back(std::make_shared<ContextState>());
                executors.emplace_back();
            }
            const auto admit = [&](std::size_t index) {
                cpp_llm_engine::core::DecoderEmbeddingSequence embeddings{
                    lengths[index], 4, std::vector<float>(lengths[index] * 4, float(index + 1))};
                auto executor = cpp_llm_engine::EmbeddingRequestExecutor::create(
                    std::make_unique<ServiceEmbeddingContext>(
                        observations[index], false, stops[index], tokens[index]),
                    std::move(embeddings));
                CPP_LLM_REQUIRE(suite, executor != nullptr);
                executors[index] = executor;
                CPP_LLM_REQUIRE(suite, service.admit(
                    9000 + wave * 4 + index, *requests[index], sampler, executor).accepted());
            };
            admit(0);
            admit(1);
            const auto first = service.dispatch_step(mixed_runtime, 64);
            CPP_LLM_CHECK_EQ(suite, first.scheduled_requests, 2U);
            CPP_LLM_CHECK_EQ(suite, first.model_batch_calls, 0U);
            CPP_LLM_REQUIRE(suite, requests[0]->finished());
            CPP_LLM_REQUIRE(suite, !requests[1]->terminal());
            CPP_LLM_CHECK_EQ(suite, service.release_terminal(), 1U);
            CPP_LLM_CHECK(suite, executors[0].expired());
            CPP_LLM_CHECK(suite, !executors[1].expired());
            admit(2);
            bool fourth_admitted = false;
            bool replacement_overlapped = false;
            for (std::size_t step = 0; step < 16 && service.inflight_size() != 0; ++step) {
                const auto dispatched = service.dispatch_step(mixed_runtime, 64);
                CPP_LLM_REQUIRE(suite, dispatched.scheduled_requests > 0);
                CPP_LLM_CHECK(suite, dispatched.scheduled_requests <= 2);
                CPP_LLM_CHECK_EQ(suite, dispatched.model_batch_calls, 0U);
                const bool refill = requests[2]->finished() && !fourth_admitted;
                if (refill) {
                    replacement_overlapped = !requests[1]->terminal();
                }
                service.release_terminal();
                if (refill) {
                    CPP_LLM_CHECK(suite, executors[2].expired());
                    CPP_LLM_CHECK(suite, !executors[1].expired());
                    admit(3);
                    fourth_admitted = true;
                }
            }
            CPP_LLM_CHECK(suite, replacement_overlapped);
            CPP_LLM_CHECK(suite, fourth_admitted);
            CPP_LLM_CHECK_EQ(suite, service.inflight_size(), 0U);
            for (std::size_t index = 0; index < 4; ++index) {
                chapter06_generation::TokenSequence expected(stops[index], tokens[index]);
                expected.back() = 4;
                CPP_LLM_CHECK(suite, requests[index]->finished());
                CPP_LLM_CHECK(suite, requests[index]->generated() == expected);
                CPP_LLM_CHECK_EQ(suite, observations[index]->embedding_prefill_calls, 1U);
                CPP_LLM_CHECK_EQ(suite, observations[index]->decode_calls, stops[index] - 1);
                CPP_LLM_CHECK_EQ(suite, observations[index]->final_position,
                    lengths[index] + stops[index] - 1);
                CPP_LLM_CHECK(suite, observations[index]->destroyed);
                CPP_LLM_CHECK(suite, executors[index].expired());
            }
            const auto metrics = service.metrics();
            CPP_LLM_CHECK_EQ(suite, metrics.accepted_total, (wave + 1) * 4);
            CPP_LLM_CHECK_EQ(suite, metrics.completed_total, (wave + 1) * 4);
            CPP_LLM_CHECK_EQ(suite, metrics.released_total, (wave + 1) * 4);
            CPP_LLM_CHECK_EQ(suite, metrics.generated_tokens_total, (wave + 1) * 12);
            CPP_LLM_CHECK_EQ(suite, metrics.failed_total, 0U);
            CPP_LLM_CHECK_EQ(suite, metrics.cancelled_total, 0U);
            CPP_LLM_CHECK_EQ(suite, metrics.timed_out_total, 0U);
            CPP_LLM_CHECK_EQ(suite, metrics.queue_full_total, 0U);
        }
    });

    suite.run("sync and SSE requests release per-request contexts", [&] {
        chapter10_serving::ServiceCore service(2, 2);
        std::vector<std::weak_ptr<ContextState>> states;
        chapter10_serving::HttpAdapter adapter(
            service,
            runtime,
            sampler,
            [&states]() { return make_executor(false, &states); });

        const auto sync = adapter.handle({
            "POST", "/v1/completions",
            "{\"request_id\":71,\"prompt_tokens\":[0,0,0]}"});
        CPP_LLM_CHECK_EQ(suite, sync.status_code, 200);
        CPP_LLM_CHECK(
            suite, sync.body.find("\"generated_token_ids\":[2,4]") != std::string::npos);
        CPP_LLM_REQUIRE(suite, states.size() == 1);
        CPP_LLM_CHECK(suite, states[0].expired());

        RecordingWriter writer;
        const auto stream = adapter.handle_stream({
            "POST", "/v1/completions",
            "{\"request_id\":72,\"prompt_tokens\":[0,0,0]}"}, writer);
        CPP_LLM_CHECK_EQ(suite, stream.status_code, 200);
        CPP_LLM_CHECK_EQ(suite, writer.head.status_code, 200);
        CPP_LLM_CHECK(suite, writer.head.content_type == "text/event-stream");
        CPP_LLM_CHECK(
            suite, writer.body.find("data: {\"token\":2,\"step\":0}") != std::string::npos);
        CPP_LLM_CHECK(
            suite, writer.body.find("data: {\"token\":4,\"step\":1}") != std::string::npos);
        CPP_LLM_CHECK(suite, writer.body.find("finish_reason\":\"stop") != std::string::npos);
        CPP_LLM_CHECK(suite, writer.finished);
        CPP_LLM_REQUIRE(suite, states.size() == 2);
        CPP_LLM_CHECK(suite, states[1].expired());
        CPP_LLM_CHECK_EQ(suite, service.metrics().accepted_total, 2U);
        CPP_LLM_CHECK_EQ(suite, service.metrics().completed_total, 2U);
        CPP_LLM_CHECK_EQ(suite, service.metrics().released_total, 2U);
        CPP_LLM_CHECK_EQ(suite, service.metrics().generated_tokens_total, 4U);
    });

    suite.run("failed visual prefill reaches terminal state and releases context", [&] {
        chapter10_serving::ServiceCore service(1, 1);
        std::vector<std::weak_ptr<ContextState>> states;
        chapter10_serving::HttpAdapter adapter(
            service,
            runtime,
            sampler,
            [&states]() { return make_executor(true, &states); });
        const auto response = adapter.handle({
            "POST", "/v1/completions",
            "{\"request_id\":73,\"prompt_tokens\":[0,0,0]}"});
        CPP_LLM_CHECK_EQ(suite, response.status_code, 500);
        CPP_LLM_CHECK(
            suite, response.body.find("runtime_did_not_finish") != std::string::npos);
        CPP_LLM_CHECK_EQ(suite, service.metrics().failed_total, 1U);
        CPP_LLM_CHECK_EQ(suite, service.metrics().released_total, 1U);
        CPP_LLM_REQUIRE(suite, states.size() == 1);
        CPP_LLM_CHECK(suite, states[0].expired());
    });

    suite.run("request preparer binds visual positions and executor", [&] {
        chapter10_serving::ServiceCore service(2, 2);
        std::vector<std::weak_ptr<ContextState>> states;
        std::size_t prepare_calls = 0;
        chapter10_serving::HttpAdapter adapter(
            service,
            runtime,
            sampler,
            {},
            {},
            [&](const chapter10_serving::HttpRequest& request,
                chapter10_serving::PreparedCompletionRequest* prepared,
                std::string* error) {
                ++prepare_calls;
                if (request.body.find("\"image_base64\"") == std::string::npos) {
                    if (error != nullptr) *error = "image field is missing";
                    return chapter10_serving::CompletionPrepareStatus::invalid_request;
                }
                prepared->prompt_positions = {0, 0, 0};
                prepared->executor = make_executor(false, &states);
                return chapter10_serving::CompletionPrepareStatus::ready;
            });

        const auto response = adapter.handle({
            "POST",
            "/v1/completions",
            "{\"request_id\":74,\"prompt\":\"describe\","
            "\"image_base64\":\"synthetic\"}"});
        CPP_LLM_CHECK_EQ(suite, response.status_code, 200);
        CPP_LLM_CHECK(
            suite,
            response.body.find("\"generated_token_ids\":[2,4]") !=
                std::string::npos);
        CPP_LLM_CHECK_EQ(suite, prepare_calls, 1U);
        CPP_LLM_REQUIRE(suite, states.size() == 1);
        CPP_LLM_CHECK(suite, states[0].expired());

        const auto invalid = adapter.handle({
            "POST", "/v1/completions", "{\"request_id\":75,\"prompt\":\"x\"}"});
        CPP_LLM_CHECK_EQ(suite, invalid.status_code, 400);
        CPP_LLM_CHECK_EQ(suite, service.inflight_size(), 0U);
    });

    suite.run("mixed sync and SSE requests do not retain contexts", [&] {
        chapter10_serving::ServiceCore service(4, 4);
        std::vector<std::weak_ptr<ContextState>> states;
        chapter10_serving::HttpAdapter adapter(
            service,
            runtime,
            sampler,
            [&states]() { return make_executor(false, &states); });
        constexpr std::size_t kRequests = 32;
        for (std::size_t index = 0; index < kRequests; ++index) {
            const std::string body = "{\"request_id\":" +
                std::to_string(1000 + index) + ",\"prompt_tokens\":[0,0,0]}";
            if (index % 2 == 0) {
                const auto response = adapter.handle({"POST", "/v1/completions", body});
                CPP_LLM_CHECK_EQ(suite, response.status_code, 200);
                CPP_LLM_CHECK(
                    suite,
                    response.body.find("\"generated_token_ids\":[2,4]") !=
                        std::string::npos);
            } else {
                RecordingWriter writer;
                const auto response =
                    adapter.handle_stream({"POST", "/v1/completions", body}, writer);
                CPP_LLM_CHECK_EQ(suite, response.status_code, 200);
                CPP_LLM_CHECK(
                    suite,
                    writer.body.find("data: {\"token\":2,\"step\":0}") !=
                        std::string::npos);
                CPP_LLM_CHECK(
                    suite,
                    writer.body.find("data: {\"token\":4,\"step\":1}") !=
                        std::string::npos);
                CPP_LLM_CHECK(suite, writer.finished);
            }
            CPP_LLM_REQUIRE(suite, states.size() == index + 1);
            CPP_LLM_CHECK(suite, states.back().expired());
            CPP_LLM_CHECK_EQ(suite, service.inflight_size(), 0U);
        }
        CPP_LLM_CHECK_EQ(suite, service.metrics().accepted_total, kRequests);
        CPP_LLM_CHECK_EQ(suite, service.metrics().completed_total, kRequests);
        CPP_LLM_CHECK_EQ(suite, service.metrics().released_total, kRequests);
        CPP_LLM_CHECK_EQ(suite, service.metrics().generated_tokens_total, kRequests * 2);
    });

    suite.run("repeated failures release every context", [&] {
        chapter10_serving::ServiceCore service(2, 2);
        std::vector<std::weak_ptr<ContextState>> states;
        chapter10_serving::HttpAdapter adapter(
            service,
            runtime,
            sampler,
            [&states]() { return make_executor(true, &states); });
        constexpr std::size_t kRequests = 8;
        for (std::size_t index = 0; index < kRequests; ++index) {
            const std::string body = "{\"request_id\":" +
                std::to_string(2000 + index) + ",\"prompt_tokens\":[0,0,0]}";
            const auto response = adapter.handle({"POST", "/v1/completions", body});
            CPP_LLM_CHECK_EQ(suite, response.status_code, 500);
            CPP_LLM_REQUIRE(suite, states.size() == index + 1);
            CPP_LLM_CHECK(suite, states.back().expired());
            CPP_LLM_CHECK_EQ(suite, service.inflight_size(), 0U);
        }
        CPP_LLM_CHECK_EQ(suite, service.metrics().accepted_total, kRequests);
        CPP_LLM_CHECK_EQ(suite, service.metrics().failed_total, kRequests);
        CPP_LLM_CHECK_EQ(suite, service.metrics().released_total, kRequests);
    });

    suite.run("disconnect and timeout release terminal contexts", [&] {
        chapter10_serving::ServiceCore service(2, 2);
        std::vector<std::weak_ptr<ContextState>> states;
        chapter10_serving::HttpAdapter adapter(
            service,
            runtime,
            sampler,
            [&states]() { return make_executor(false, &states); });
        chapter10_serving::HttpRequest disconnected{
            "POST", "/v1/completions",
            "{\"request_id\":3001,\"prompt_tokens\":[0,0,0]}"};
        disconnected.disconnect_after_tokens = 1;
        CPP_LLM_CHECK_EQ(suite, adapter.handle(disconnected).status_code, 499);
        CPP_LLM_REQUIRE(suite, states.size() == 1);
        CPP_LLM_CHECK(suite, states.back().expired());

        chapter10_serving::HttpRequest timed_out{
            "POST", "/v1/completions",
            "{\"request_id\":3002,\"prompt_tokens\":[0,0,0]}"};
        timed_out.timeout_after_tokens = 1;
        CPP_LLM_CHECK_EQ(suite, adapter.handle(timed_out).status_code, 408);
        CPP_LLM_REQUIRE(suite, states.size() == 2);
        CPP_LLM_CHECK(suite, states.back().expired());
        CPP_LLM_CHECK_EQ(suite, service.metrics().cancelled_total, 1U);
        CPP_LLM_CHECK_EQ(suite, service.metrics().timed_out_total, 1U);
        CPP_LLM_CHECK_EQ(suite, service.metrics().released_total, 2U);
        CPP_LLM_CHECK_EQ(suite, service.inflight_size(), 0U);
    });
    return suite.finish();
}
