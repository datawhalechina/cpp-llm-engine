// Chapter 10: verify bounded request collection and per-request result delivery.
#include "chapter10_serving/http_adapter.h"
#include "chapter06_generation/runtime.h"
#include "chapter06_generation/sampler.h"

#include "cpp_llm_engine/testing/test.h"

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <thread>

int main() {
    using namespace chapter10_serving;
    cpp_llm_engine::testing::TestSuite suite("chapter10_request_preparer");

    suite.run("preparation capacity includes the active callback and recovers after completion", [&] {
        std::mutex mutex;
        std::condition_variable changed;
        bool entered = false, open = false;
        CompletionRequestCollector collector(
            [&](const std::vector<HttpRequest>& requests, std::vector<CompletionPreparationResult>* results) {
                std::unique_lock<std::mutex> lock(mutex);
                entered = true; changed.notify_all();
                changed.wait(lock, [&] { return open; });
                results->assign(requests.size(), {CompletionPrepareStatus::invalid_request, {}, {}});
            }, 1, {}, 1, 4);
        std::thread first([&] { (void)collector.prepare({"POST", "/v1/completions", "1234"}); });
        { std::unique_lock<std::mutex> lock(mutex); changed.wait(lock, [&] { return entered; }); }
        const auto rejected = collector.prepare({"POST", "/v1/completions", "x"});
        CPP_LLM_CHECK(suite, rejected.status == CompletionPrepareStatus::queue_full);
        CPP_LLM_CHECK_EQ(suite, collector.stats().inflight_requests, 1U);
        { const std::lock_guard<std::mutex> lock(mutex); open = true; }
        changed.notify_all(); first.join();
        CPP_LLM_CHECK_EQ(suite, collector.stats().inflight_body_bytes, 0U);
        CPP_LLM_CHECK(suite, collector.prepare({"POST", "/v1/completions", "12345"}).status == CompletionPrepareStatus::queue_full);
        CPP_LLM_CHECK(suite, collector.prepare({"POST", "/v1/completions", "ok"}).status == CompletionPrepareStatus::invalid_request);
        CPP_LLM_CHECK_EQ(suite, collector.stats().rejected_requests, 2U);
    });

    suite.run("HTTP validates every ready result and maps preparation saturation to 429", [&] {
        chapter06_generation::GenerationConfig config; config.max_new_tokens = 1;
        chapter06_generation::Runtime runtime(config);
        chapter06_generation::GreedySampler sampler;
        ServiceCore service(2, 2);
        for (int mode = 0; mode < 4; ++mode) {
            CompletionRequestCollector collector(
                [mode](const std::vector<HttpRequest>& requests, std::vector<CompletionPreparationResult>* results) {
                    results->assign(requests.size(), {
                        mode == 2 ? CompletionPrepareStatus::queue_full : CompletionPrepareStatus::ready,
                        {mode == 1 ? chapter06_generation::TokenSequence{} : chapter06_generation::TokenSequence{1}, {}}, {}});
                    if (mode == 3) throw std::runtime_error("preparation error");
                }, 1, {});
            HttpAdapter adapter(service, runtime, sampler, {}, {}, {}, nullptr, &collector);
            const auto response = adapter.handle({"POST", "/v1/completions", "{\"request_id\":1}"});
            CPP_LLM_CHECK_EQ(suite, response.status_code, mode == 1 ? 400 : mode == 2 ? 429 : 500);
            CPP_LLM_CHECK_EQ(suite, service.inflight_size(), 0U);
        }
    });

    suite.run("two concurrent preparations share one batch callback", [&] {
        CompletionRequestCollector collector(
            [](const std::vector<HttpRequest>& requests,
               std::vector<CompletionPreparationResult>* results) {
                results->clear();
                for (const HttpRequest& request : requests) {
                    results->push_back({
                        CompletionPrepareStatus::ready,
                        {{static_cast<int>(request.body.size())}, {}},
                        {},
                    });
                }
            },
            2,
            std::chrono::milliseconds(50));

        std::mutex start_mutex;
        std::condition_variable start_changed;
        std::size_t ready = 0;
        bool start = false;
        CompletionPreparationResult first;
        CompletionPreparationResult second;
        const auto run = [&](const char* body, CompletionPreparationResult* result) {
            {
                std::unique_lock<std::mutex> lock(start_mutex);
                ++ready;
                start_changed.notify_all();
                start_changed.wait(lock, [&] { return start; });
            }
            *result = collector.prepare({"POST", "/v1/completions", body});
        };
        std::thread first_thread(run, "one", &first);
        std::thread second_thread(run, "second", &second);
        {
            std::unique_lock<std::mutex> lock(start_mutex);
            start_changed.wait(lock, [&] { return ready == 2; });
            start = true;
        }
        start_changed.notify_all();
        first_thread.join();
        second_thread.join();

        CPP_LLM_CHECK(suite, first.status == CompletionPrepareStatus::ready);
        CPP_LLM_CHECK(suite, second.status == CompletionPrepareStatus::ready);
        CPP_LLM_CHECK_EQ(suite, first.prepared.prompt_positions.front(), 3);
        CPP_LLM_CHECK_EQ(suite, second.prepared.prompt_positions.front(), 6);
        const CompletionCollectorStats stats = collector.stats();
        CPP_LLM_CHECK_EQ(suite, stats.batch_calls, 1U);
        CPP_LLM_CHECK_EQ(suite, stats.prepared_requests, 2U);
        CPP_LLM_CHECK_EQ(suite, stats.max_batch_size, 2U);
    });

    suite.run("wrong callback cardinality fails every collected request", [&] {
        CompletionRequestCollector collector(
            [](const std::vector<HttpRequest>&,
               std::vector<CompletionPreparationResult>* results) {
                results->clear();
            },
            1,
            std::chrono::microseconds(0));
        const CompletionPreparationResult result = collector.prepare(
            {"POST", "/v1/completions", "one"});
        CPP_LLM_CHECK(
            suite,
            result.status == CompletionPrepareStatus::executor_unavailable);
        CPP_LLM_CHECK(
            suite,
            result.error.find("wrong result count") != std::string::npos);
    });

    return suite.finish();
}
