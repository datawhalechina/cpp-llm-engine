// Chapter 08：验证调度、模型状态与 Chapter07 BlockTable 的跨章事务。
// 职责：检查预留槽位、提交计数和执行失败回滚。
// 验证入口：chapter08_cache_transaction_test。
#include "chapter08_scheduling/step_scheduler.h"

#include "chapter06_generation/request.h"
#include "chapter06_generation/runtime.h"
#include "chapter06_generation/sampler.h"
#include "chapter07_kv_cache/block_table.h"
#include "chapter07_kv_cache/paged_kv_cache.h"
#include "cpp_llm_engine/testing/test.h"
#include "cpp_llm_engine/testing/fault_injector.h"
#include "support/test_executors.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

class ThrowingExecutor final : public chapter06_generation::RequestModelExecutor {
public:
    bool prefill(const chapter06_generation::TokenSequence&,
                 chapter06_generation::Logits*, std::string*) override {
        throw std::runtime_error("injected executor exception");
    }
    bool decode(chapter06_generation::TokenId,
                chapter06_generation::Logits*, std::string*) override {
        throw std::runtime_error("injected decode exception");
    }
};

class ThrowingSampler final : public chapter06_generation::Sampler {
public:
    chapter06_generation::TokenId sample(const std::vector<float>&) const override {
        throw std::runtime_error("injected sampler exception");
    }
};

class AdvancingRunner final : public chapter06_generation::ExecutorBatchRunner {
public:
    bool supports_prefill_batch() const override { return true; }
    bool prefill_batch(
        const std::vector<std::shared_ptr<chapter06_generation::RequestModelExecutor>>& executors,
        const std::vector<chapter06_generation::TokenSequence>& prompts,
        const std::vector<std::size_t>&,
        std::vector<chapter06_generation::Logits>* logits, std::string* error) const override {
        if (throws) throw std::runtime_error("injected runner exception");
        logits->resize(executors.size());
        for (std::size_t i = 0; i < executors.size(); ++i) {
            if (!executors[i]->prefill(prompts[i], &(*logits)[i], error)) return false;
        }
        return true;
    }
    bool decode_batch(
        const std::vector<std::shared_ptr<chapter06_generation::RequestModelExecutor>>& executors,
        const chapter06_generation::TokenSequence& tokens,
        const std::vector<std::size_t>&, const std::vector<std::size_t>&,
        std::vector<chapter06_generation::Logits>* logits, std::string* error) const override {
        if (throws) throw std::runtime_error("injected runner exception");
        logits->resize(executors.size());
        for (std::size_t i = 0; i < executors.size(); ++i) {
            if (!executors[i]->decode(tokens[i], &(*logits)[i], error)) return false;
        }
        return true;
    }
    bool throws = false;
};

class FailingPool final : public chapter07_kv_cache::KvCacheTransaction {
public:
    std::size_t revision() const override { return pool.revision(); }
    std::size_t total_blocks() const override { return pool.total_blocks(); }
    std::size_t free_blocks() const override { return pool.free_blocks(); }
    std::size_t used_blocks() const override { return pool.used_blocks(); }
    std::size_t block_size() const override { return pool.block_size(); }
    bool contains(std::size_t id) const override { return pool.contains(id); }
    std::size_t block_count(std::size_t id) const override { return pool.block_count(id); }
    std::size_t token_count(std::size_t id) const override { return pool.token_count(id); }
    std::size_t capacity_tokens(std::size_t id) const override { return pool.capacity_tokens(id); }
    std::vector<std::size_t> physical_blocks(std::size_t id) const override {
        return pool.physical_blocks(id);
    }
    bool reserve(std::size_t id, std::size_t tokens) override { return pool.reserve(id, tokens); }
    bool commit_tokens(std::size_t id, std::size_t tokens) override {
        return ++commit_calls != fail_commit && pool.commit_tokens(id, tokens);
    }
    bool trim_to_tokens(std::size_t id, std::size_t tokens) override {
        return !fail_trim && pool.trim_to_tokens(id, tokens);
    }
    bool release(std::size_t id) override { return pool.release(id); }
    chapter07_kv_cache::BlockLocation locate(std::size_t id, std::size_t token) const override {
        return pool.locate(id, token);
    }
    chapter07_kv_cache::BlockLocation locate_reserved(std::size_t id, std::size_t token) const override {
        return pool.locate_reserved(id, token);
    }
    chapter07_kv_cache::KvBlockPool pool{8, 1};
    std::size_t commit_calls = 0;
    std::size_t fail_commit = 0;
    bool fail_trim = false;
};

class PartialPagedWriteFailure final
    : public chapter06_generation::ExecutorBatchRunner {
public:
    explicit PartialPagedWriteFailure(
        chapter07_kv_cache::CpuPagedKvCache* cache,
        cpp_llm_engine::testing::FaultInjector* faults)
        : cache_(cache), faults_(faults) {}

    bool decode_batch(
        const std::vector<std::shared_ptr<chapter06_generation::RequestModelExecutor>>&,
        const chapter06_generation::TokenSequence&,
        const std::vector<std::size_t>& expected_positions,
        const std::vector<std::size_t>& request_ids,
        std::vector<chapter06_generation::Logits>*,
        std::string* error) const override {
        const float key[] = {1.0f, 0.0f};
        const float value[] = {10.0f, 1.0f};
        if (cache_ == nullptr || expected_positions.size() != 1 ||
            request_ids.size() != 1 ||
            !cache_->write_token(
                request_ids.front(),
                0,
                expected_positions.front(),
                key,
                value,
                2,
                error)) {
            return false;
        }
        if (faults_ != nullptr && faults_->hit("paged_kv.after_write")) {
            if (error != nullptr) *error = "synthetic paged decode failure";
            return false;
        }
        return true;
    }

private:
    chapter07_kv_cache::CpuPagedKvCache* cache_;
    cpp_llm_engine::testing::FaultInjector* faults_;
};

class CountingBatchRunner final : public chapter06_generation::ExecutorBatchRunner {
public:
    bool decode_batch(
        const std::vector<std::shared_ptr<chapter06_generation::RequestModelExecutor>>&,
        const chapter06_generation::TokenSequence&,
        const std::vector<std::size_t>&,
        const std::vector<std::size_t>&,
        std::vector<chapter06_generation::Logits>*,
        std::string*) const override {
        ++calls;
        return true;
    }

    mutable std::size_t calls = 0;
};

void write_all_layers(
    cpp_llm_engine::testing::TestSuite& suite,
    chapter07_kv_cache::CpuPagedKvCache& cache,
    std::size_t request_id,
    std::size_t token) {
    const float key[] = {1.0f, 0.0f};
    const float value[] = {10.0f, 1.0f};
    for (std::size_t layer = 0; layer < cache.layer_count(); ++layer) {
        CPP_LLM_CHECK(
            suite,
            cache.write_token(request_id, layer, token, key, value, 2));
    }
}

}  // namespace

int main() {
    using namespace chapter06_generation;
    using namespace chapter08_scheduling;
    cpp_llm_engine::testing::TestSuite suite("chapter08_cache_transaction");

    suite.run("decode input requires a reserved write slot", [&] {
        GenerationConfig config;
        config.max_new_tokens = 2;
        config.max_context_tokens = 16;
        Runtime runtime(config);
        GreedySampler sampler;
        Request request({1, 2});
        auto executor = std::make_shared<testing::ChunkedTokenExecutor>(6);
        chapter07_kv_cache::KvBlockPool pool(2, 2);
        const std::vector<ScheduledRequest> requests{{45, &request, &sampler, executor}};
        const ContinuousBatchScheduler scheduler;

        CPP_LLM_CHECK(
            suite, scheduler.run_step(runtime, requests, 2, 0, {}, &pool).generated_tokens == 1);
        const auto after_prefill = inspect_request_execution_state(
            45, request, executor.get(), &pool);
        CPP_LLM_CHECK(suite, after_prefill.consistent());
        CPP_LLM_CHECK(suite, after_prefill.model.committed_tokens == 2);

        const auto plan = StepBatchPlanner{}.build(requests, 1);
        ExecutorBatchInput input;
        std::string error;
        CPP_LLM_CHECK(
            suite, !build_decode_executor_batch_input(plan, requests, pool, &input, &error));
        CPP_LLM_CHECK(suite, error == "decode batch has no reserved KV write slot");

        CPP_LLM_CHECK(suite, pool.reserve(45, 3));
        CPP_LLM_CHECK(
            suite, build_decode_executor_batch_input(plan, requests, pool, &input, &error));
        CPP_LLM_REQUIRE(suite, input.tokens.size() == 1);
        CPP_LLM_CHECK(suite, input.tokens.front().position == 2);
        CPP_LLM_CHECK(suite, input.tokens.front().kv_write.slot == 0);
    });

    suite.run("failed prefill rolls back block reservation", [&] {
        GenerationConfig config;
        config.max_new_tokens = 1;
        Runtime runtime(config);
        GreedySampler sampler;
        Request request({1, 2, 3, 4});
        cpp_llm_engine::testing::FaultInjector faults;
        faults.arm("executor.prefill_chunk");
        auto executor = std::make_shared<testing::ChunkedTokenExecutor>(6, &faults);
        chapter07_kv_cache::KvBlockPool pool(2, 2);

        const auto failed = ContinuousBatchScheduler{}.run_step(
            runtime, {{50, &request, &sampler, executor}}, 2, 0, {}, &pool);
        CPP_LLM_CHECK(suite, failed.generated_tokens == 0);
        CPP_LLM_CHECK(suite, failed.scheduled_requests == 1);
        CPP_LLM_CHECK(suite, failed.advanced_requests == 0);
        CPP_LLM_CHECK(suite, failed.advanced_tokens == 0);
        CPP_LLM_CHECK(suite, request.failed());
        CPP_LLM_CHECK(suite, !pool.contains(50));
        CPP_LLM_CHECK(suite, pool.free_blocks() == 2);
        CPP_LLM_CHECK_EQ(suite, faults.calls("executor.prefill_chunk"), 1U);
        CPP_LLM_CHECK_EQ(suite, faults.failures("executor.prefill_chunk"), 1U);
        CPP_LLM_CHECK(
            suite, inspect_request_execution_state(50, request, executor.get(), &pool).consistent());
    });

    suite.run("invalid decode input preserves the previous batch", [&] {
        GenerationConfig config;
        config.max_new_tokens = 2;
        Runtime runtime(config);
        GreedySampler sampler;
        Request request({1, 2});
        auto executor = std::make_shared<testing::ChunkedTokenExecutor>(6);
        chapter07_kv_cache::KvBlockPool pool(2, 2);
        const std::vector<ScheduledRequest> requests{{60, &request, &sampler, executor}};
        const ContinuousBatchScheduler scheduler;
        CPP_LLM_CHECK(
            suite, scheduler.run_step(runtime, requests, 2, 0, {}, &pool).generated_tokens == 1);

        const StepBatchPlan plan = StepBatchPlanner{}.build(requests, 1);
        ExecutorBatchInput input;
        input.tokens.push_back({99, 99, 99, 99, {1, 1}});
        std::string error;
        CPP_LLM_CHECK(
            suite, !build_decode_executor_batch_input(plan, requests, pool, &input, &error));
        CPP_LLM_REQUIRE(suite, input.tokens.size() == 1);
        CPP_LLM_CHECK(suite, input.tokens.front().request_id == 99);
        CPP_LLM_CHECK(suite, error == "decode batch has no reserved KV write slot");
    });

    suite.run("duplicate request IDs are rejected before model execution", [&] {
        GenerationConfig config;
        config.max_new_tokens = 2;
        Runtime runtime(config);
        GreedySampler sampler;
        Request request_a({1});
        Request request_b({2});
        auto executor_a = std::make_shared<testing::FixedTokenExecutor>(5);
        auto executor_b = std::make_shared<testing::FixedTokenExecutor>(6);
        CPP_LLM_REQUIRE(
            suite,
            runtime.prefill_chunk(request_a, sampler, *executor_a, 1).generated_tokens == 1);
        CPP_LLM_REQUIRE(
            suite,
            runtime.prefill_chunk(request_b, sampler, *executor_b, 1).generated_tokens == 1);

        chapter07_kv_cache::KvBlockPool pool(2, 2);
        CPP_LLM_REQUIRE(suite, pool.reserve(65, 1));
        CPP_LLM_REQUIRE(suite, pool.commit_tokens(65, 1));
        CountingBatchRunner batch_runner;

        const auto failed = ContinuousBatchScheduler{}.run_step(
            runtime,
            {{65, &request_a, &sampler, executor_a},
             {65, &request_b, &sampler, executor_b}},
            2,
            0,
            {},
            &pool,
            0,
            nullptr,
            &batch_runner);

        CPP_LLM_CHECK(suite, batch_runner.calls == 0);
        CPP_LLM_CHECK(suite, failed.generated_tokens == 0);
        CPP_LLM_CHECK(suite, failed.model_batch_calls == 0);
        CPP_LLM_CHECK(suite, request_a.failed() && request_b.failed());
        CPP_LLM_CHECK(suite, pool.token_count(65) == 1);
        CPP_LLM_CHECK(suite, pool.capacity_tokens(65) == 2);
    });

    suite.run("failed scheduler step clears partial paged payload", [&] {
        GenerationConfig config;
        config.max_new_tokens = 2;
        config.max_context_tokens = 16;
        Runtime runtime(config);
        GreedySampler sampler;
        Request request({1});
        auto executor = std::make_shared<testing::FixedTokenExecutor>(6);
        CPP_LLM_REQUIRE(
            suite,
            runtime.prefill_chunk(request, sampler, *executor, 1).generated_tokens == 1);

        chapter07_kv_cache::CpuPagedKvCache cache(2, 2, 1, 1, 2);
        CPP_LLM_REQUIRE(suite, cache.reserve(70, 1));
        write_all_layers(suite, cache, 70, 0);
        CPP_LLM_REQUIRE(suite, cache.commit_tokens(70, 1));
        cpp_llm_engine::testing::FaultInjector faults;
        faults.arm("paged_kv.after_write");
        PartialPagedWriteFailure batch_runner(&cache, &faults);

        const auto failed = ContinuousBatchScheduler{}.run_step(
            runtime,
            {{70, &request, &sampler, executor}},
            1,
            0,
            {},
            &cache,
            0,
            nullptr,
            &batch_runner);
        CPP_LLM_CHECK(suite, failed.generated_tokens == 0);
        CPP_LLM_CHECK(suite, request.failed());
        CPP_LLM_CHECK(suite, cache.token_count(70) == 1);
        CPP_LLM_CHECK(suite, cache.block_count(70) == 1);
        CPP_LLM_CHECK_EQ(suite, faults.calls("paged_kv.after_write"), 1U);
        CPP_LLM_CHECK_EQ(suite, faults.failures("paged_kv.after_write"), 1U);

        CPP_LLM_REQUIRE(suite, cache.reserve(71, 1));
        const float key[] = {0.0f, 1.0f};
        const float value[] = {2.0f, 20.0f};
        CPP_LLM_REQUIRE(suite, cache.write_token(71, 1, 0, key, value, 2));
        std::string error;
        CPP_LLM_CHECK(suite, !cache.commit_tokens(71, 1, &error));
        CPP_LLM_CHECK(suite, error.find("every layer") != std::string::npos);
    });

    suite.run("prefill rejects duplicate IDs and executor aliases before reservation", [&] {
        for (bool alias : {false, true}) {
            Runtime runtime;
            GreedySampler sampler;
            Request a({1}), b({2});
            auto first = std::make_shared<testing::FixedTokenExecutor>(5);
            auto second = alias ? first : std::make_shared<testing::FixedTokenExecutor>(6);
            chapter07_kv_cache::KvBlockPool pool(4, 1);
            const auto stats = ContinuousBatchScheduler{}.run_step(
                runtime, {{1, &a, &sampler, first}, {alias ? 2U : 1U, &b, &sampler, second}},
                2, 0, {}, &pool);
            CPP_LLM_CHECK(suite, a.failed() && b.failed());
            CPP_LLM_CHECK_EQ(suite, stats.generated_tokens, 0U);
            CPP_LLM_CHECK_EQ(suite, first->prefill_calls, 0U);
            CPP_LLM_CHECK_EQ(suite, pool.free_blocks(), 4U);
        }
    });

    suite.run("malformed public plans are rejected without indexing or execution", [&] {
        for (int mutation = 0; mutation < 4; ++mutation) {
            Runtime runtime;
            GreedySampler sampler;
            Request request({1});
            auto executor = std::make_shared<testing::FixedTokenExecutor>(5);
            const std::vector<ScheduledRequest> requests{{1, &request, &sampler, executor}};
            auto plan = StepBatchPlanner{}.build(requests, 1);
            if (mutation == 0) plan.candidates[0].scheduled_index = 99;
            if (mutation == 1) plan.candidates[0].request_id = 99;
            if (mutation == 2) plan.candidates[0].request = nullptr;
            if (mutation == 3) plan.scheduled_tokens = 0;
            const auto stats = ContinuousBatchScheduler{}.execute_plan(runtime, requests, plan);
            CPP_LLM_CHECK(suite, request.failed());
            CPP_LLM_CHECK_EQ(suite, stats.generated_tokens, 0U);
            CPP_LLM_CHECK_EQ(suite, executor->prefill_calls, 0U);
        }
    });

    suite.run("executor exceptions restore reservations and terminate the request", [&] {
        Runtime runtime;
        GreedySampler sampler;
        Request request({1, 2});
        FailingPool pool;
        const auto stats = ContinuousBatchScheduler{}.run_step(runtime,
            {{1, &request, &sampler, std::make_shared<ThrowingExecutor>()}}, 2, 0, {}, &pool);
        CPP_LLM_CHECK(suite, request.failed());
        CPP_LLM_CHECK_EQ(suite, stats.generated_tokens, 0U);
        CPP_LLM_CHECK_EQ(suite, pool.free_blocks(), 8U);
        CPP_LLM_CHECK_EQ(suite, request.prefill_offset(), 0U);
    });

    suite.run("batch failures publish neither partial Requests nor token events", [&] {
        for (bool prefill : {false, true}) {
            for (int fault = 0; fault < 4; ++fault) {
                GenerationConfig config;
                config.max_new_tokens = 3;
                Runtime runtime(config);
                GreedySampler sampler;
                ThrowingSampler throwing_sampler;
                Request a({1}), b({2});
                auto first = std::make_shared<testing::FixedTokenExecutor>(5);
                auto second = std::make_shared<testing::FixedTokenExecutor>(6);
                FailingPool pool;
                if (!prefill) {
                    runtime.prefill_chunk(a, sampler, *first, 1);
                    runtime.prefill_chunk(b, sampler, *second, 1);
                    for (std::size_t id : {1U, 2U}) {
                        CPP_LLM_REQUIRE(suite, pool.pool.reserve(id, 1));
                        CPP_LLM_REQUIRE(suite, pool.pool.commit_tokens(id, 1));
                    }
                }
                AdvancingRunner runner;
                runner.throws = fault == 1 || fault == 3;
                pool.fail_commit = fault == 2 ? 2 : 0;
                pool.fail_trim = fault == 3;
                std::size_t events = 0;
                const auto stats = ContinuousBatchScheduler{}.run_step(runtime,
                    {{1, &a, &sampler, first},
                     {2, &b, fault == 0 ? static_cast<const Sampler*>(&throwing_sampler) : &sampler, second}},
                    2, 0, [&](std::size_t, TokenId, std::size_t) { ++events; },
                    &pool, 0, nullptr, &runner);
                CPP_LLM_CHECK(suite, a.failed() && b.failed());
                CPP_LLM_CHECK_EQ(suite, stats.generated_tokens, 0U);
                CPP_LLM_CHECK_EQ(suite, events, 0U);
                CPP_LLM_CHECK_EQ(suite, a.generated_size(), prefill ? 0U : 1U);
                CPP_LLM_CHECK_EQ(suite, b.generated_size(), prefill ? 0U : 1U);
                if (fault == 3) {
                    CPP_LLM_CHECK(suite, a.failure_reason().find("KV rollback failed") != std::string::npos);
                } else {
                    CPP_LLM_CHECK_EQ(suite, pool.token_count(1), prefill ? 0U : 1U);
                    CPP_LLM_CHECK_EQ(suite, pool.token_count(2), prefill ? 0U : 1U);
                    CPP_LLM_CHECK_EQ(suite, pool.free_blocks(), prefill ? 8U : 6U);
                }
                const auto retry = ContinuousBatchScheduler{}.run_step(runtime,
                    {{1, &a, &sampler, first}, {2, &b, &sampler, second}}, 2);
                CPP_LLM_CHECK_EQ(suite, retry.scheduled_requests, 0U);
            }
        }
    });

    suite.run("second commit failure preserves shared prefixes until terminal release", [&] {
        GenerationConfig config;
        config.max_new_tokens = 3;
        Runtime runtime(config);
        GreedySampler sampler;
        Request a({1}), b({1});
        auto first = std::make_shared<testing::FixedTokenExecutor>(5);
        auto second = std::make_shared<testing::FixedTokenExecutor>(6);
        runtime.prefill_chunk(a, sampler, *first, 1);
        runtime.prefill_chunk(b, sampler, *second, 1);
        FailingPool pool;
        CPP_LLM_REQUIRE(suite, pool.reserve(99, 1));
        CPP_LLM_REQUIRE(suite, pool.commit_tokens(99, 1));
        const auto blocks = pool.physical_blocks(99);
        CPP_LLM_REQUIRE(suite, pool.pool.retain_blocks(blocks));
        for (std::size_t id : {1U, 2U}) {
            CPP_LLM_REQUIRE(suite, pool.pool.attach_shared_prefix(id, blocks, 1));
        }
        CPP_LLM_REQUIRE(suite, pool.release(99));
        pool.fail_commit = pool.commit_calls + 2;
        AdvancingRunner runner;
        std::size_t events = 0;
        const auto stats = ContinuousBatchScheduler{}.run_step(runtime,
            {{1, &a, &sampler, first}, {2, &b, &sampler, second}}, 2, 0,
            [&](std::size_t, TokenId, std::size_t) { ++events; }, &pool, 0, nullptr, &runner);
        CPP_LLM_CHECK(suite, a.failed() && b.failed());
        CPP_LLM_CHECK_EQ(suite, stats.generated_tokens, 0U);
        CPP_LLM_CHECK_EQ(suite, events, 0U);
        CPP_LLM_CHECK_EQ(suite, pool.free_blocks(), 7U);
        CPP_LLM_CHECK_EQ(suite, pool.pool.block_ref_count(blocks.front()), 3U);
        for (std::size_t id : {1U, 2U}) {
            CPP_LLM_CHECK_EQ(suite, pool.token_count(id), 1U);
            CPP_LLM_CHECK_EQ(suite, pool.capacity_tokens(id), 1U);
            CPP_LLM_REQUIRE(suite, pool.release(id));
        }
        CPP_LLM_CHECK_EQ(suite, pool.pool.block_ref_count(blocks.front()), 1U);
        CPP_LLM_REQUIRE(suite, pool.pool.release_retained_blocks(blocks));
        CPP_LLM_CHECK_EQ(suite, pool.free_blocks(), pool.total_blocks());
    });

    suite.run("callback failure occurs after the entire group commits", [&] {
        GenerationConfig config;
        config.max_new_tokens = 3;
        Runtime runtime(config);
        GreedySampler sampler;
        Request a({1}), b({2});
        auto first = std::make_shared<testing::FixedTokenExecutor>(5);
        auto second = std::make_shared<testing::FixedTokenExecutor>(6);
        FailingPool pool;
        AdvancingRunner runner;
        std::size_t events = 0;
        const auto stats = ContinuousBatchScheduler{}.run_step(runtime,
            {{1, &a, &sampler, first}, {2, &b, &sampler, second}}, 2, 0,
            [&](std::size_t id, TokenId, std::size_t) {
                ++events;
                CPP_LLM_CHECK_EQ(suite, a.generated_size(), 1U);
                CPP_LLM_CHECK_EQ(suite, b.generated_size(), 1U);
                CPP_LLM_CHECK_EQ(suite, pool.token_count(2), 1U);
                if (id == 1) throw std::runtime_error("broken consumer");
            }, &pool, 0, nullptr, &runner);
        CPP_LLM_CHECK(suite, a.failed() && !b.terminal());
        CPP_LLM_CHECK_EQ(suite, events, 2U);
        CPP_LLM_CHECK_EQ(suite, stats.generated_tokens, 2U);
    });

    suite.run("callbacks can cancel a later scalar candidate without executing it", [&] {
        Runtime runtime;
        GreedySampler sampler;
        Request a({1}), b({2});
        auto first = std::make_shared<testing::FixedTokenExecutor>(5);
        auto second = std::make_shared<testing::FixedTokenExecutor>(6);
        const auto stats = ContinuousBatchScheduler{}.run_step(runtime,
            {{1, &a, &sampler, first}, {2, &b, &sampler, second}}, 2, 0,
            [&](std::size_t id, TokenId, std::size_t) { if (id == 1) b.cancel(); });
        CPP_LLM_CHECK(suite, b.cancelled());
        CPP_LLM_CHECK_EQ(suite, second->prefill_calls, 0U);
        CPP_LLM_CHECK_EQ(suite, stats.generated_tokens, 1U);
    });

    suite.run("duplicate Request pointers also reject a Prefill Runner group", [&] {
        Runtime runtime;
        GreedySampler sampler;
        Request request({1});
        auto first = std::make_shared<testing::FixedTokenExecutor>(5);
        auto second = std::make_shared<testing::FixedTokenExecutor>(6);
        AdvancingRunner runner;
        const auto stats = ContinuousBatchScheduler{}.run_step(runtime,
            {{1, &request, &sampler, first}, {2, &request, &sampler, second}},
            2, 0, {}, nullptr, 0, nullptr, &runner);
        CPP_LLM_CHECK(suite, request.failed());
        CPP_LLM_CHECK_EQ(suite, first->prefill_calls + second->prefill_calls, 0U);
        CPP_LLM_CHECK_EQ(suite, stats.generated_tokens, 0U);
    });

    return suite.finish();
}
