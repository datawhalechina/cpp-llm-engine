// Chapter 08：验证 overlap 预计算计划的等价、失效和同步回退。
// 职责：固定状态版本契约，不声称已经实现设备执行重叠。
// 验证入口：chapter08_overlap_scheduler_test。
#include "chapter08_scheduling/overlap_scheduler.h"

#include "chapter06_generation/request.h"
#include "chapter06_generation/runtime.h"
#include "chapter06_generation/sampler.h"
#include "cpp_llm_engine/testing/test.h"
#include "support/test_executors.h"

#include <memory>
#include <vector>

int main() {
    using namespace chapter06_generation;
    using namespace chapter08_scheduling;
    cpp_llm_engine::testing::TestSuite suite("chapter08_overlap_scheduler");

    suite.run("validated prepared steps match synchronous scheduling", [&] {
        GenerationConfig config;
        config.max_new_tokens = 2;
        Runtime sync_runtime(config);
        Runtime overlap_runtime(config);
        GreedySampler sampler;
        Request sync_request({1, 2});
        Request overlap_request({1, 2});
        auto sync_executor = std::make_shared<testing::ChunkedTokenExecutor>(5);
        auto overlap_executor = std::make_shared<testing::ChunkedTokenExecutor>(5);
        const std::vector<ScheduledRequest> sync_requests{
            {10, &sync_request, &sampler, sync_executor},
        };
        const std::vector<ScheduledRequest> overlap_requests{
            {10, &overlap_request, &sampler, overlap_executor},
        };
        OverlapScheduler overlap;

        while (!sync_request.terminal()) {
            ContinuousBatchScheduler{}.run_step(sync_runtime, sync_requests, 2);
            const auto prepared = overlap.prepare(overlap_requests, 2);
            const auto result = overlap.dispatch(
                overlap_runtime, overlap_requests, prepared);
            CPP_LLM_CHECK(suite, result.status == OverlapDispatchStatus::Executed);
        }
        CPP_LLM_CHECK(suite, overlap_request.generated() == sync_request.generated());
        CPP_LLM_CHECK(suite, overlap_request.token_history() == sync_request.token_history());
    });

    suite.run("cancellation invalidates a prepared batch", [&] {
        GenerationConfig config;
        config.max_new_tokens = 1;
        Runtime runtime(config);
        GreedySampler sampler;
        Request request({1, 2});
        auto executor = std::make_shared<testing::FixedTokenExecutor>(4);
        const std::vector<ScheduledRequest> requests{{20, &request, &sampler, executor}};
        OverlapScheduler overlap;
        const auto prepared = overlap.prepare(requests, 2);
        request.cancel();

        const auto result = overlap.dispatch(runtime, requests, prepared);
        CPP_LLM_CHECK(suite, result.status == OverlapDispatchStatus::Stale);
        CPP_LLM_CHECK(suite, executor->prefill_calls == 0);
    });

    suite.run("an earlier step invalidates another speculative plan", [&] {
        GenerationConfig config;
        config.max_new_tokens = 2;
        Runtime runtime(config);
        GreedySampler sampler;
        Request request({1, 2});
        auto executor = std::make_shared<testing::FixedTokenExecutor>(4);
        const std::vector<ScheduledRequest> requests{{30, &request, &sampler, executor}};
        OverlapScheduler overlap;
        const auto first = overlap.prepare(requests, 2);
        const auto speculative_next = overlap.prepare(requests, 1);

        CPP_LLM_CHECK(
            suite,
            overlap.dispatch(runtime, requests, first).status ==
                OverlapDispatchStatus::Executed);
        CPP_LLM_CHECK(
            suite,
            overlap.dispatch(runtime, requests, speculative_next).status ==
                OverlapDispatchStatus::Stale);
    });

    suite.run("dispatch executes the prepared candidate order", [&] {
        GenerationConfig config;
        config.max_new_tokens = 1;
        Runtime runtime(config);
        GreedySampler sampler;
        Request first_request({1});
        Request second_request({2});
        auto first_executor = std::make_shared<testing::FixedTokenExecutor>(4);
        auto second_executor = std::make_shared<testing::FixedTokenExecutor>(5);
        std::vector<ScheduledRequest> requests{
            {60, &first_request, &sampler, first_executor, {0, 0}},
            {61, &second_request, &sampler, second_executor, {0, 1}},
        };
        OverlapScheduler overlap;
        const auto prepared = overlap.prepare(requests, 1, 1);

        // Scheduling metadata is not execution state. Dispatch must use the prepared order.
        requests[1].scheduling.priority = 10;
        const auto result = overlap.dispatch(runtime, requests, prepared);

        CPP_LLM_CHECK(suite, result.status == OverlapDispatchStatus::Executed);
        CPP_LLM_CHECK(suite, first_request.finished());
        CPP_LLM_CHECK(suite, !second_request.prefilled());
    });

    suite.run("prepared batch IDs reject replay and out of order dispatch", [&] {
        GenerationConfig config;
        Runtime runtime(config);
        const std::vector<ScheduledRequest> requests;
        OverlapScheduler overlap;
        const auto older = overlap.prepare(requests, 1);
        const auto newer = overlap.prepare(requests, 1);

        CPP_LLM_CHECK(
            suite,
            overlap.dispatch(runtime, requests, newer).status ==
                OverlapDispatchStatus::Empty);
        CPP_LLM_CHECK(
            suite,
            overlap.dispatch(runtime, requests, older).status ==
                OverlapDispatchStatus::Stale);
        CPP_LLM_CHECK(
            suite,
            overlap.dispatch(runtime, requests, newer).status ==
                OverlapDispatchStatus::Stale);
    });

    suite.run("disabled overlap uses synchronous fallback", [&] {
        GenerationConfig config;
        config.max_new_tokens = 1;
        Runtime runtime(config);
        GreedySampler sampler;
        Request request({1});
        auto executor = std::make_shared<testing::FixedTokenExecutor>(3);
        const std::vector<ScheduledRequest> requests{{40, &request, &sampler, executor}};
        OverlapScheduler overlap(false);
        const auto prepared = overlap.prepare(requests, 1);

        const auto result = overlap.dispatch(runtime, requests, prepared);
        CPP_LLM_CHECK(
            suite, result.status == OverlapDispatchStatus::SynchronousFallback);
        CPP_LLM_CHECK(suite, request.finished());
    });

    suite.run("priority aging invalidates a prepared batch", [&] {
        GenerationConfig config;
        config.max_new_tokens = 1;
        Runtime runtime(config);
        GreedySampler sampler;
        Request request({1});
        auto executor = std::make_shared<testing::FixedTokenExecutor>(3);
        const std::vector<ScheduledRequest> requests{
            {50, &request, &sampler, executor, {0, 0}},
        };
        PriorityAgingPolicy policy;
        OverlapScheduler overlap;
        const auto prepared = overlap.prepare(requests, 1, 0, nullptr, 0, &policy);
        policy.finish_step(requests, {});

        const auto result = overlap.dispatch(
            runtime, requests, prepared, {}, nullptr, &policy);
        CPP_LLM_CHECK(suite, result.status == OverlapDispatchStatus::Stale);
        CPP_LLM_CHECK(suite, executor->prefill_calls == 0);
    });

    suite.run("executor sampler cache and policy replacements invalidate plans", [&] {
        for (int replacement = 0; replacement < 4; ++replacement) {
            Runtime runtime;
            GreedySampler sampler, other_sampler;
            Request request({1});
            auto executor = std::make_shared<testing::FixedTokenExecutor>(4);
            std::vector<ScheduledRequest> requests{{1, &request, &sampler, executor}};
            chapter07_kv_cache::KvBlockPool pool(4, 1), other_pool(4, 1);
            PriorityAgingPolicy policy, other_policy;
            OverlapScheduler overlap;
            auto prepared = overlap.prepare(requests, 1, 0, &pool, 0, &policy);
            if (replacement == 0) requests[0].executor = std::make_shared<testing::FixedTokenExecutor>(6);
            if (replacement == 1) requests[0].sampler = &other_sampler;
            const auto result = overlap.dispatch(runtime, requests, prepared, {},
                replacement == 2 ? &other_pool : &pool,
                replacement == 3 ? &other_policy : &policy);
            CPP_LLM_CHECK(suite, result.status == OverlapDispatchStatus::Stale);
            CPP_LLM_CHECK_EQ(suite, executor->prefill_calls, 0U);
            CPP_LLM_CHECK_EQ(suite, request.generated_size(), 0U);
        }
    });

    suite.run("release and rebind invalidates a plan even when physical blocks repeat", [&] {
        Runtime runtime;
        GreedySampler sampler;
        Request request({1});
        auto executor = std::make_shared<testing::FixedTokenExecutor>(4);
        const std::vector<ScheduledRequest> requests{{1, &request, &sampler, executor}};
        chapter07_kv_cache::KvBlockPool pool(2, 1);
        CPP_LLM_REQUIRE(suite, pool.reserve(1, 1));
        const auto blocks = pool.physical_blocks(1);
        OverlapScheduler overlap;
        const auto prepared = overlap.prepare(requests, 1, 0, &pool);
        CPP_LLM_REQUIRE(suite, pool.release(1));
        CPP_LLM_REQUIRE(suite, pool.reserve(1, 1));
        CPP_LLM_CHECK(suite, blocks == pool.physical_blocks(1));
        CPP_LLM_CHECK(suite, overlap.dispatch(runtime, requests, prepared, {}, &pool).status ==
            OverlapDispatchStatus::Stale);
        CPP_LLM_CHECK_EQ(suite, executor->prefill_calls, 0U);
    });

    suite.run("same length prompt replacement and foreign scheduler plans are stale", [&] {
        Runtime runtime;
        GreedySampler sampler;
        Request request({1});
        auto executor = std::make_shared<testing::FixedTokenExecutor>(4);
        const std::vector<ScheduledRequest> requests{{1, &request, &sampler, executor}};
        OverlapScheduler first, second;
        const auto prepared = first.prepare(requests, 1);
        CPP_LLM_CHECK(suite, second.dispatch(runtime, requests, prepared).status ==
            OverlapDispatchStatus::Stale);
        request = Request({2});
        CPP_LLM_CHECK(suite, first.dispatch(runtime, requests, prepared).status ==
            OverlapDispatchStatus::Stale);
        CPP_LLM_CHECK_EQ(suite, executor->prefill_calls, 0U);
    });

    return suite.finish();
}
