// Chapter 10：验证 waiting/running 的取消、完成和 K/V 释放使用同一路径。
// 职责：锁定幂等 release 与 Chapter07 BlockPool 容量恢复。
// 验证入口：chapter10_terminal_release_test。
#include "chapter10_serving/service_core.h"
#include "chapter10_serving/async_service.h"

#include "chapter06_generation/embedding.h"
#include "chapter06_generation/model_executor.h"
#include "chapter06_generation/position_encoding.h"
#include "chapter06_generation/request.h"
#include "chapter06_generation/runtime.h"
#include "chapter06_generation/sampler.h"
#include "chapter06_generation/transformer.h"
#include "chapter07_kv_cache/block_table.h"
#include "cpp_llm_engine/testing/test.h"
#include "cpp_llm_engine/testing/fault_injector.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

class ReleaseFaultPool final : public chapter07_kv_cache::KvCacheTransaction {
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
        return pool.commit_tokens(id, tokens);
    }
    bool trim_to_tokens(std::size_t id, std::size_t tokens) override {
        return pool.trim_to_tokens(id, tokens);
    }
    bool release(std::size_t id) override {
        ++release_calls;
        if (throw_release) throw std::runtime_error("injected release failure");
        return fail_release ? false : pool.release(id);
    }
    chapter07_kv_cache::BlockLocation locate(std::size_t id, std::size_t token) const override {
        return pool.locate(id, token);
    }
    chapter07_kv_cache::BlockLocation locate_reserved(std::size_t id, std::size_t token) const override {
        return pool.locate_reserved(id, token);
    }
    chapter07_kv_cache::KvBlockPool pool{2, 2};
    bool fail_release = false;
    bool throw_release = false;
    std::size_t release_calls = 0;
};

class FailingExecutor final : public chapter06_generation::RequestModelExecutor {
public:
    explicit FailingExecutor(cpp_llm_engine::testing::FaultInjector* faults)
        : faults_(faults) {}

    bool prefill(
        const chapter06_generation::TokenSequence&,
        chapter06_generation::Logits*,
        std::string* error) override {
        if (faults_ != nullptr && faults_->hit("executor.prefill")) {
            if (error != nullptr) *error = "intentional prefill failure";
            return false;
        }
        return true;
    }

    bool decode(
        chapter06_generation::TokenId,
        chapter06_generation::Logits*,
        std::string* error) override {
        if (error != nullptr) *error = "unexpected decode";
        return false;
    }

private:
    cpp_llm_engine::testing::FaultInjector* faults_;
};

}  // namespace

int main() {
    using namespace chapter06_generation;
    using namespace chapter10_serving;
    cpp_llm_engine::testing::TestSuite suite("chapter10_terminal_release");

    suite.run("waiting cancellation and running completion release together", [&] {
        GenerationConfig config;
        config.max_new_tokens = 1;
        config.max_context_tokens = 16;
        Transformer transformer(2, Embedding(32), PositionEncoding(16));
        Runtime runtime(config, transformer);
        GreedySampler sampler;
        auto pool = std::make_shared<chapter07_kv_cache::KvBlockPool>(2, 2);
        ServiceCore service(2, 1, ServiceNow{}, pool);
        Request running({1});
        Request waiting({2});
        CPP_LLM_REQUIRE(suite, service.admit(20, running, sampler).accepted());
        CPP_LLM_REQUIRE(suite, service.admit(21, waiting, sampler).accepted());
        CPP_LLM_REQUIRE(suite, pool->reserve(21, 1));
        CPP_LLM_REQUIRE(suite, pool->commit_tokens(21, 1));
        CPP_LLM_CHECK(suite, service.cancel(21));

        const auto step = service.dispatch_step(runtime, 2);
        CPP_LLM_CHECK_EQ(suite, step.generated_tokens, 1U);
        CPP_LLM_CHECK(suite, running.finished());
        CPP_LLM_CHECK(suite, waiting.cancelled());
        CPP_LLM_CHECK_EQ(suite, service.release_terminal(), 2U);
        CPP_LLM_CHECK_EQ(suite, service.release_terminal(), 0U);
        CPP_LLM_CHECK_EQ(suite, pool->free_blocks(), pool->total_blocks());
        CPP_LLM_CHECK_EQ(suite, service.inflight_size(), 0U);
        CPP_LLM_CHECK_EQ(suite, service.metrics().completed_total, 1U);
        CPP_LLM_CHECK_EQ(suite, service.metrics().cancelled_total, 1U);
        CPP_LLM_CHECK_EQ(suite, service.metrics().released_total, 2U);
    });

    suite.run("timeout remains owned until unified release", [&] {
        GreedySampler sampler;
        Request request({3});
        ServiceCore service(1, 1);
        CPP_LLM_REQUIRE(suite, service.admit(30, request, sampler).accepted());
        CPP_LLM_CHECK(suite, service.timeout(30));
        CPP_LLM_CHECK_EQ(suite, service.waiting_size(), 1U);
        CPP_LLM_CHECK_EQ(suite, service.release_terminal(), 1U);
        CPP_LLM_CHECK_EQ(suite, service.metrics().timed_out_total, 1U);
    });

    suite.run("executor failure releases the same service and cache ownership", [&] {
        GenerationConfig config;
        Runtime runtime(config);
        GreedySampler sampler;
        auto pool = std::make_shared<chapter07_kv_cache::KvBlockPool>(2, 2);
        ServiceCore service(1, 1, ServiceNow{}, pool);
        Request request({4});
        cpp_llm_engine::testing::FaultInjector faults;
        faults.arm("executor.prefill");
        CPP_LLM_REQUIRE(
            suite,
            service.admit(
                40, request, sampler, std::make_shared<FailingExecutor>(&faults))
                .accepted());
        CPP_LLM_REQUIRE(suite, pool->reserve(40, 1));
        CPP_LLM_REQUIRE(suite, pool->commit_tokens(40, 1));

        const auto step = service.dispatch_step(runtime, 1);
        CPP_LLM_CHECK_EQ(suite, step.generated_tokens, 0U);
        CPP_LLM_CHECK(suite, request.failed());
        CPP_LLM_CHECK_EQ(suite, service.release_terminal(), 1U);
        CPP_LLM_CHECK_EQ(suite, service.metrics().failed_total, 1U);
        CPP_LLM_CHECK_EQ(suite, service.metrics().released_total, 1U);
        CPP_LLM_CHECK_EQ(suite, pool->free_blocks(), pool->total_blocks());
        CPP_LLM_CHECK_EQ(suite, service.inflight_size(), 0U);
        CPP_LLM_CHECK_EQ(suite, faults.calls("executor.prefill"), 1U);
        CPP_LLM_CHECK_EQ(suite, faults.failures("executor.prefill"), 1U);
    });

    suite.run("release false and exceptions isolate the service without retrying ownership", [&] {
        for (bool throws : {false, true}) {
            GreedySampler sampler;
            auto pool = std::make_shared<ReleaseFaultPool>();
            ServiceCore service(2, 1, {}, pool);
            Request first({1}), later({2});
            CPP_LLM_REQUIRE(suite, service.admit(1, first, sampler).accepted());
            CPP_LLM_REQUIRE(suite, pool->reserve(1, 1));
            CPP_LLM_REQUIRE(suite, pool->commit_tokens(1, 1));
            service.cancel(1);
            pool->fail_release = true;
            pool->throw_release = throws;
            CPP_LLM_CHECK_EQ(suite, service.release_terminal(), 1U);
            CPP_LLM_CHECK(suite, !service.healthy());
            CPP_LLM_CHECK_EQ(suite, service.metrics().cleanup_errors_total, 1U);
            CPP_LLM_CHECK_EQ(suite, service.metrics().released_total, 1U);
            CPP_LLM_CHECK(suite, pool->contains(1));
            CPP_LLM_CHECK_EQ(suite, service.release_terminal(), 0U);
            CPP_LLM_CHECK_EQ(suite, pool->release_calls, 1U);
            CPP_LLM_CHECK(suite, service.admit(2, later, sampler).status ==
                AdmissionStatus::executor_unavailable);
        }
    });

    suite.run("asynchronous handles report cache release failure and reject successors", [&] {
        for (bool throws : {false, true}) {
            GenerationConfig config;
            Runtime runtime(config);
            GreedySampler sampler;
            auto pool = std::make_shared<ReleaseFaultPool>();
            CPP_LLM_REQUIRE(suite, pool->reserve(1, 1));
            CPP_LLM_REQUIRE(suite, pool->commit_tokens(1, 1));
            pool->fail_release = true;
            pool->throw_release = throws;
            ServiceCore service(2, 1, {}, pool);
            cpp_llm_engine::testing::FaultInjector faults;
            faults.arm("executor.prefill");
            AsyncServiceLoop loop(service, runtime, sampler, 2);
            const auto result = loop.submit(1, {1}, std::make_shared<FailingExecutor>(&faults)).wait();
            CPP_LLM_CHECK(suite, result.status == AsyncCompletionStatus::failed);
            CPP_LLM_CHECK_EQ(suite, result.error, std::string("service resource release failed"));
            const auto snapshot = loop.snapshot();
            CPP_LLM_CHECK(suite, !snapshot.healthy);
            CPP_LLM_CHECK_EQ(suite, snapshot.running + snapshot.waiting, 0U);
            CPP_LLM_CHECK_EQ(suite, snapshot.metrics.cleanup_errors_total, 1U);
            CPP_LLM_CHECK_EQ(suite, snapshot.metrics.released_total, 1U);
            CPP_LLM_CHECK(suite, loop.submit(2, {2}).wait().admission ==
                AdmissionStatus::executor_unavailable);
            CPP_LLM_CHECK_EQ(suite, pool->release_calls, 1U);
        }
    });

    suite.run("cancellation before reservation needs no cache release", [&] {
        GreedySampler sampler;
        auto pool = std::make_shared<ReleaseFaultPool>();
        ServiceCore service(1, 1, {}, pool);
        Request request({1});
        CPP_LLM_REQUIRE(suite, service.admit(1, request, sampler).accepted());
        service.cancel(1);
        CPP_LLM_CHECK_EQ(suite, service.release_terminal(), 1U);
        CPP_LLM_CHECK(suite, service.healthy());
        CPP_LLM_CHECK_EQ(suite, service.metrics().cleanup_errors_total, 0U);
        CPP_LLM_CHECK_EQ(suite, pool->release_calls, 0U);
    });

    return suite.finish();
}
