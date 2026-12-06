// Chapter 07：验证 Radix 最长前缀匹配、共享块所有权和私有后缀。
// 职责：固定 CPU 前缀缓存的匹配、所有权、统计和叶端淘汰语义。
// 验证入口：chapter07_radix_prefix_cache_test；调度优先级由 Chapter08 验证。
#include "chapter07_kv_cache/radix_prefix_cache.h"
#include "chapter07_kv_cache/paged_kv_cache.h"

#include "cpp_llm_engine/testing/test.h"
#include "cpp_llm_engine/testing/fault_injector.h"

#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

using chapter07_kv_cache::CpuPagedKvCache;
using chapter07_kv_cache::RadixPrefixCache;
using cpp_llm_engine::testing::TestSuite;

class FailingPrefixStore final : public chapter07_kv_cache::PrefixBlockStore {
public:
    CpuPagedKvCache cache{1, 4, 2, 1, 2};
    cpp_llm_engine::testing::FaultInjector faults;
    bool throw_release = false;
    std::size_t total_blocks() const override { return cache.total_blocks(); }
    std::size_t free_blocks() const override { return cache.free_blocks(); }
    std::size_t block_size() const override { return cache.block_size(); }
    std::size_t token_count(std::size_t id) const override { return cache.token_count(id); }
    std::vector<std::size_t> physical_blocks(std::size_t id) const override { return cache.physical_blocks(id); }
    std::size_t block_ref_count(std::size_t block) const override { return cache.block_ref_count(block); }
    bool attach_shared_prefix(std::size_t id, const std::vector<std::size_t>& blocks,
                              std::size_t tokens) override {
        return cache.attach_shared_prefix(id, blocks, tokens);
    }
    bool retain_prefix_blocks(const std::vector<std::size_t>& blocks) override {
        return !faults.hit("prefix.retain") && cache.retain_prefix_blocks(blocks);
    }
    bool release_prefix_blocks(const std::vector<std::size_t>& blocks) override {
        if (faults.hit("prefix.release")) {
            if (throw_release) throw std::runtime_error("injected prefix cleanup failure");
            return false;
        }
        return cache.release_prefix_blocks(blocks);
    }
};

void append_token(
    TestSuite& suite,
    CpuPagedKvCache& cache,
    std::size_t request_id,
    std::size_t token,
    float payload) {
    const float key[] = {payload, payload + 0.25f};
    const float value[] = {payload + 10.0f, payload + 20.0f};
    CPP_LLM_CHECK(suite, cache.write_token(
        request_id, 0, token, key, value, 2));
}

}  // namespace

int main() {
    TestSuite suite("chapter07_radix_prefix_cache");

    suite.run("longest match shares aligned blocks and preserves payload", [&] {
        CpuPagedKvCache cache(1, 5, 2, 1, 2);
        RadixPrefixCache prefixes(&cache);
        constexpr std::size_t source = 100;
        constexpr std::size_t target = 200;

        CPP_LLM_REQUIRE(suite, cache.reserve(source, 5));
        for (std::size_t token = 0; token < 5; ++token) {
            append_token(suite, cache, source, token, static_cast<float>(token));
        }
        CPP_LLM_REQUIRE(suite, cache.commit_tokens(source, 5));
        const auto source_blocks = cache.physical_blocks(source);
        CPP_LLM_REQUIRE(suite, source_blocks.size() == 3);

        CPP_LLM_CHECK(suite, prefixes.publish({1, 2, 3, 4, 5}, source));
        CPP_LLM_CHECK(suite, prefixes.cached_blocks() == 2);
        CPP_LLM_CHECK(suite, cache.block_ref_count(source_blocks[0]) == 2);
        CPP_LLM_CHECK(suite, cache.block_ref_count(source_blocks[1]) == 2);

        // 重复发布同一词元路径时，索引只保留一次规范块引用。
        CPP_LLM_CHECK(suite, prefixes.publish({1, 2, 3, 4, 5}, source));
        CPP_LLM_CHECK(suite, cache.block_ref_count(source_blocks[0]) == 2);

        const auto stats_before_estimate = prefixes.stats();
        const auto refs_before_estimate = cache.block_ref_count(source_blocks[0]);
        CPP_LLM_CHECK_EQ(
            suite, prefixes.estimate_prefix_tokens({1, 2, 3, 4, 9, 10}), 4U);
        CPP_LLM_CHECK_EQ(
            suite, prefixes.estimate_prefix_tokens({9, 9, 9, 9}), 0U);
        const auto stats_after_estimate = prefixes.stats();
        CPP_LLM_CHECK_EQ(
            suite, cache.block_ref_count(source_blocks[0]), refs_before_estimate);
        CPP_LLM_CHECK_EQ(suite, prefixes.cached_blocks(), 2U);
        CPP_LLM_CHECK_EQ(
            suite, stats_after_estimate.queries, stats_before_estimate.queries);
        CPP_LLM_CHECK_EQ(
            suite, stats_after_estimate.hits, stats_before_estimate.hits);
        CPP_LLM_CHECK_EQ(
            suite, stats_after_estimate.misses, stats_before_estimate.misses);
        CPP_LLM_CHECK_EQ(
            suite, stats_after_estimate.matched_tokens,
            stats_before_estimate.matched_tokens);

        const auto match = prefixes.longest_prefix({1, 2, 3, 4, 9, 10});
        CPP_LLM_REQUIRE(suite, match.token_count == 4);
        CPP_LLM_CHECK(suite, match.physical_blocks.size() == 2);
        CPP_LLM_REQUIRE(suite, prefixes.attach(target, match));
        CPP_LLM_CHECK(suite, cache.token_count(target) == 4);
        CPP_LLM_CHECK(suite, cache.physical_blocks(target) == match.physical_blocks);
        CPP_LLM_CHECK(suite, cache.block_ref_count(source_blocks[0]) == 3);

        CPP_LLM_REQUIRE(suite, cache.release(source));
        CPP_LLM_CHECK(suite, cache.block_ref_count(source_blocks[0]) == 2);
        CPP_LLM_CHECK(suite, cache.value_data(target, 0, 0, 0)[0] == 10.0f);

        // 命中提供只读完整块，后续生成使用请求私有尾块。
        CPP_LLM_REQUIRE(suite, cache.reserve(target, 5));
        append_token(suite, cache, target, 4, 9.0f);
        CPP_LLM_REQUIRE(suite, cache.commit_tokens(target, 5));
        CPP_LLM_CHECK(suite, cache.block_count(target) == 3);
        const std::size_t private_tail = cache.physical_blocks(target).back();
        CPP_LLM_CHECK(suite, cache.block_ref_count(private_tail) == 1);

        CPP_LLM_REQUIRE(suite, cache.release(target));
        CPP_LLM_CHECK(suite, cache.block_ref_count(private_tail) == 0);
        CPP_LLM_CHECK(suite, cache.block_ref_count(source_blocks[0]) == 1);
        CPP_LLM_CHECK(suite, cache.free_blocks() == 3);

        prefixes.clear();
        CPP_LLM_CHECK(suite, prefixes.cached_blocks() == 0);
        CPP_LLM_CHECK(suite, cache.free_blocks() == cache.total_blocks());
    });

    suite.run("match stops at the last complete cached block", [&] {
        CpuPagedKvCache cache(1, 3, 2, 1, 2);
        RadixPrefixCache prefixes(&cache);
        CPP_LLM_REQUIRE(suite, cache.reserve(1, 3));
        for (std::size_t token = 0; token < 3; ++token) {
            append_token(suite, cache, 1, token, static_cast<float>(token));
        }
        CPP_LLM_REQUIRE(suite, cache.commit_tokens(1, 3));
        CPP_LLM_REQUIRE(suite, prefixes.publish({7, 8, 9}, 1));

        CPP_LLM_CHECK(suite, prefixes.longest_prefix({7}).token_count == 0);
        CPP_LLM_CHECK(suite, prefixes.longest_prefix({7, 8, 99}).token_count == 2);
        CPP_LLM_CHECK(suite, prefixes.longest_prefix({7, 99}).token_count == 0);
        CPP_LLM_CHECK(suite, !prefixes.attach(2, {}));
    });

    suite.run("leaf LRU eviction preserves the reachable recent prefix", [&] {
        CpuPagedKvCache cache(1, 4, 2, 1, 2);
        RadixPrefixCache prefixes(&cache);
        for (std::size_t request = 1; request <= 2; ++request) {
            CPP_LLM_REQUIRE(suite, cache.reserve(request, 4));
            for (std::size_t token = 0; token < 4; ++token) {
                append_token(
                    suite, cache, request, token,
                    static_cast<float>(request * 10 + token));
            }
            CPP_LLM_REQUIRE(suite, cache.commit_tokens(request, 4));
            const std::vector<int> tokens = request == 1
                ? std::vector<int>{1, 2, 3, 4}
                : std::vector<int>{5, 6, 7, 8};
            CPP_LLM_REQUIRE(suite, prefixes.publish(tokens, request));
            CPP_LLM_REQUIRE(suite, cache.release(request));
        }
        CPP_LLM_CHECK_EQ(suite, cache.free_blocks(), 0U);
        CPP_LLM_CHECK_EQ(suite, prefixes.cached_blocks(), 4U);

        CPP_LLM_CHECK_EQ(
            suite, prefixes.longest_prefix({1, 2, 3, 4}).token_count, 4U);
        CPP_LLM_REQUIRE(suite, prefixes.evict_until_free(2));
        CPP_LLM_CHECK_EQ(suite, cache.free_blocks(), 2U);
        CPP_LLM_CHECK_EQ(
            suite, prefixes.longest_prefix({1, 2, 3, 4}).token_count, 4U);
        CPP_LLM_CHECK_EQ(
            suite, prefixes.longest_prefix({5, 6, 7, 8}).token_count, 0U);
        const auto stats = prefixes.stats();
        CPP_LLM_CHECK_EQ(suite, stats.queries, 3U);
        CPP_LLM_CHECK_EQ(suite, stats.hits, 2U);
        CPP_LLM_CHECK_EQ(suite, stats.misses, 1U);
        CPP_LLM_CHECK_EQ(suite, stats.matched_tokens, 8U);
        CPP_LLM_CHECK_EQ(suite, stats.evicted_blocks, 2U);
    });

    suite.run("active request references pin shared prefix blocks", [&] {
        CpuPagedKvCache cache(1, 2, 2, 1, 2);
        RadixPrefixCache prefixes(&cache);
        CPP_LLM_REQUIRE(suite, cache.reserve(1, 4));
        for (std::size_t token = 0; token < 4; ++token) {
            append_token(suite, cache, 1, token, static_cast<float>(token));
        }
        CPP_LLM_REQUIRE(suite, cache.commit_tokens(1, 4));
        CPP_LLM_REQUIRE(suite, prefixes.publish({1, 2, 3, 4}, 1));
        const auto match = prefixes.longest_prefix({1, 2, 3, 4});
        CPP_LLM_REQUIRE(suite, prefixes.attach(2, match));
        CPP_LLM_REQUIRE(suite, cache.release(1));

        CPP_LLM_CHECK(suite, !prefixes.evict_until_free(1));
        CPP_LLM_CHECK_EQ(suite, prefixes.cached_blocks(), 2U);
        CPP_LLM_REQUIRE(suite, cache.release(2));
        CPP_LLM_CHECK(suite, prefixes.evict_until_free(1));
        CPP_LLM_CHECK_EQ(suite, cache.free_blocks(), 1U);
        CPP_LLM_CHECK_EQ(suite, prefixes.cached_blocks(), 1U);
    });

    suite.run("mixed prefix lifecycle preserves shared and private ownership", [&] {
        CpuPagedKvCache cache(1, 6, 2, 1, 2);
        RadixPrefixCache prefixes(&cache);

        const auto publish = [&](std::size_t request_id,
                                 const std::vector<int>& tokens,
                                 float payload_base) {
            CPP_LLM_REQUIRE(suite, cache.reserve(request_id, tokens.size()));
            for (std::size_t token = 0; token < tokens.size(); ++token) {
                append_token(suite, cache, request_id, token, payload_base + token);
            }
            CPP_LLM_REQUIRE(suite, cache.commit_tokens(request_id, tokens.size()));
            CPP_LLM_REQUIRE(suite, prefixes.publish(tokens, request_id));
            CPP_LLM_REQUIRE(suite, cache.release(request_id));
        };

        publish(10, {1, 2, 3, 4}, 10.0f);
        publish(20, {5, 6, 7, 8}, 20.0f);
        CPP_LLM_CHECK_EQ(suite, prefixes.cached_blocks(), 4U);
        CPP_LLM_CHECK_EQ(suite, cache.free_blocks(), 2U);

        const auto match = prefixes.longest_prefix({1, 2, 3, 4, 9, 10});
        CPP_LLM_REQUIRE(suite, match.token_count == 4U);
        CPP_LLM_REQUIRE(suite, prefixes.attach(30, match));
        CPP_LLM_REQUIRE(suite, cache.reserve(30, 6));
        append_token(suite, cache, 30, 4, 30.0f);
        append_token(suite, cache, 30, 5, 31.0f);
        CPP_LLM_REQUIRE(suite, cache.commit_tokens(30, 6));
        CPP_LLM_CHECK_EQ(suite, cache.block_count(30), 3U);

        CPP_LLM_REQUIRE(suite, cache.trim_to_tokens(30, 4));
        CPP_LLM_CHECK_EQ(suite, cache.block_count(30), 2U);
        CPP_LLM_CHECK_EQ(suite, cache.token_count(30), 4U);
        CPP_LLM_CHECK_EQ(suite, cache.free_blocks(), 2U);

        CPP_LLM_REQUIRE(suite, prefixes.evict_until_free(3));
        CPP_LLM_CHECK_EQ(
            suite, prefixes.longest_prefix({1, 2, 3, 4}).token_count, 4U);
        CPP_LLM_CHECK_EQ(suite, cache.free_blocks(), 3U);

        CPP_LLM_REQUIRE(suite, cache.release(30));
        CPP_LLM_REQUIRE(suite, prefixes.evict_until_free(cache.total_blocks()));
        CPP_LLM_CHECK_EQ(suite, prefixes.cached_blocks(), 0U);
        CPP_LLM_CHECK_EQ(suite, cache.free_blocks(), cache.total_blocks());
    });

    suite.run("published source cannot truncate and overwrite a shared block", [&] {
        CpuPagedKvCache cache(1, 3, 2, 1, 2);
        RadixPrefixCache prefixes(&cache);
        CPP_LLM_REQUIRE(suite, cache.reserve(1, 2));
        append_token(suite, cache, 1, 0, 1);
        append_token(suite, cache, 1, 1, 2);
        CPP_LLM_REQUIRE(suite, cache.commit_tokens(1, 2));
        CPP_LLM_REQUIRE(suite, prefixes.publish({1, 2}, 1));
        CPP_LLM_REQUIRE(suite, prefixes.attach(2, prefixes.longest_prefix({1, 2})));
        CPP_LLM_CHECK(suite, !cache.trim_to_tokens(1, 1));
        const float row[] = {99, 99};
        CPP_LLM_CHECK(suite, !cache.write_token(1, 0, 1, row, row, 2));
        CPP_LLM_CHECK_EQ(suite, cache.value_data(2, 0, 1, 0)[0], 12.0f);
        CPP_LLM_REQUIRE(suite, cache.trim_to_tokens(1, 0));
        CPP_LLM_REQUIRE(suite, cache.reserve(1, 2));
        append_token(suite, cache, 1, 0, 99);
        CPP_LLM_CHECK_EQ(suite, cache.value_data(2, 0, 1, 0)[0], 12.0f);
    });

    suite.run("unwritten blocks cannot become committed through shared attachment", [&] {
        CpuPagedKvCache cache(2, 2, 2, 1, 2);
        CPP_LLM_REQUIRE(suite, cache.reserve(1, 2));
        const auto blocks = cache.physical_blocks(1);
        CPP_LLM_CHECK(suite, !cache.attach_shared_prefix(2, blocks, 2));
        CPP_LLM_CHECK(suite, !cache.contains(2));
        CPP_LLM_CHECK_EQ(suite, cache.block_ref_count(blocks[0]), 1U);
    });

    suite.run("stale foreign and modified matches are rejected before attachment", [&] {
        CpuPagedKvCache cache(1, 2, 2, 1, 2);
        RadixPrefixCache prefixes(&cache), foreign(&cache);
        CPP_LLM_REQUIRE(suite, cache.reserve(1, 2));
        append_token(suite, cache, 1, 0, 1);
        append_token(suite, cache, 1, 1, 2);
        CPP_LLM_REQUIRE(suite, cache.commit_tokens(1, 2));
        CPP_LLM_REQUIRE(suite, prefixes.publish({1, 2}, 1));
        const auto match = prefixes.longest_prefix({1, 2});
        CPP_LLM_CHECK(suite, !foreign.attach(2, match));
        auto modified = match;
        modified.physical_blocks[0] = 1;
        CPP_LLM_CHECK(suite, !prefixes.attach(2, modified));
        CPP_LLM_REQUIRE(suite, cache.release(1));
        CPP_LLM_REQUIRE(suite, prefixes.evict_until_free(2));
        CPP_LLM_REQUIRE(suite, cache.reserve(3, 2));
        append_token(suite, cache, 3, 0, 99);
        append_token(suite, cache, 3, 1, 99);
        CPP_LLM_REQUIRE(suite, cache.commit_tokens(3, 2));
        CPP_LLM_CHECK(suite, cache.physical_blocks(3) == match.physical_blocks);
        CPP_LLM_CHECK(suite, !prefixes.attach(2, match));
        CPP_LLM_CHECK(suite, !cache.contains(2));
    });

    suite.run("eviction prunes empty token paths under changing prompts", [&] {
        CpuPagedKvCache cache(1, 1, 2, 1, 2);
        RadixPrefixCache prefixes(&cache);
        for (int round = 0; round < 1000; ++round) {
            CPP_LLM_REQUIRE(suite, cache.reserve(1, 2));
            append_token(suite, cache, 1, 0, 1);
            append_token(suite, cache, 1, 1, 2);
            CPP_LLM_REQUIRE(suite, cache.commit_tokens(1, 2));
            CPP_LLM_REQUIRE(suite, prefixes.publish({round, round + 1}, 1));
            CPP_LLM_REQUIRE(suite, cache.release(1));
            CPP_LLM_REQUIRE(suite, prefixes.evict_until_free(1));
            CPP_LLM_CHECK_EQ(suite, prefixes.cached_blocks(), 0U);
            CPP_LLM_CHECK_EQ(suite, prefixes.node_count(), 0U);
        }
    });

    suite.run("partial cleanup failures retain ownership and support an explicit retry", [&] {
        for (bool throws : {false, true}) {
            FailingPrefixStore store;
            RadixPrefixCache prefixes(&store);
            CPP_LLM_REQUIRE(suite, store.cache.reserve(1, 4));
            for (std::size_t token = 0; token < 4; ++token) append_token(suite, store.cache, 1, token, 1);
            CPP_LLM_REQUIRE(suite, store.cache.commit_tokens(1, 4));
            CPP_LLM_REQUIRE(suite, prefixes.publish({1, 2, 3, 4}, 1));
            CPP_LLM_REQUIRE(suite, store.cache.release(1));
            store.throw_release = throws;
            store.faults.arm("prefix.release", 2);
            CPP_LLM_CHECK(suite, !prefixes.clear());
            CPP_LLM_CHECK(suite, !prefixes.healthy());
            CPP_LLM_CHECK_EQ(suite, prefixes.cached_blocks(), 1U);
            CPP_LLM_CHECK_EQ(suite, store.cache.used_blocks(), 1U);
            CPP_LLM_CHECK(suite, !prefixes.publish({1, 2}, 1));
            CPP_LLM_CHECK_EQ(suite, prefixes.longest_prefix({1, 2}).token_count, 0U);
            CPP_LLM_REQUIRE(suite, prefixes.clear());
            CPP_LLM_CHECK(suite, prefixes.healthy());
            CPP_LLM_CHECK_EQ(suite, prefixes.node_count(), 0U);
            CPP_LLM_CHECK_EQ(suite, store.cache.used_blocks(), 0U);
        }
    });

    suite.run("destruction contains a backing store cleanup exception", [&] {
        static_assert(std::is_nothrow_destructible_v<RadixPrefixCache>);
        FailingPrefixStore store;
        {
            RadixPrefixCache prefixes(&store);
            CPP_LLM_REQUIRE(suite, store.cache.reserve(1, 2));
            append_token(suite, store.cache, 1, 0, 1);
            append_token(suite, store.cache, 1, 1, 2);
            CPP_LLM_REQUIRE(suite, store.cache.commit_tokens(1, 2));
            CPP_LLM_REQUIRE(suite, prefixes.publish({1, 2}, 1));
            CPP_LLM_REQUIRE(suite, store.cache.release(1));
            store.throw_release = true;
            store.faults.arm("prefix.release");
        }
        CPP_LLM_CHECK_EQ(suite, store.faults.failures("prefix.release"), 1U);
        // Failed destruction leaves ownership in the store; it must be discarded.
        CPP_LLM_CHECK_EQ(suite, store.cache.used_blocks(), 1U);
    });

    suite.run("failed publication removes unowned paths and keeps the shorter valid prefix", [&] {
        FailingPrefixStore store;
        RadixPrefixCache prefixes(&store);
        CPP_LLM_REQUIRE(suite, store.cache.reserve(1, 4));
        for (std::size_t token = 0; token < 4; ++token) append_token(suite, store.cache, 1, token, 1);
        CPP_LLM_REQUIRE(suite, store.cache.commit_tokens(1, 4));
        store.faults.arm("prefix.retain", 2);
        CPP_LLM_CHECK(suite, !prefixes.publish({1, 2, 3, 4}, 1));
        CPP_LLM_CHECK_EQ(suite, prefixes.cached_blocks(), 1U);
        CPP_LLM_CHECK_EQ(suite, prefixes.node_count(), 2U);
        CPP_LLM_CHECK_EQ(suite, prefixes.longest_prefix({1, 2, 3, 4}).token_count, 2U);
        CPP_LLM_REQUIRE(suite, prefixes.clear());
    });

    suite.run("failed eviction quarantines the index until cleanup succeeds", [&] {
        FailingPrefixStore store;
        RadixPrefixCache prefixes(&store);
        CPP_LLM_REQUIRE(suite, store.cache.reserve(1, 2));
        append_token(suite, store.cache, 1, 0, 1);
        append_token(suite, store.cache, 1, 1, 2);
        CPP_LLM_REQUIRE(suite, store.cache.commit_tokens(1, 2));
        CPP_LLM_REQUIRE(suite, prefixes.publish({1, 2}, 1));
        const auto match = prefixes.longest_prefix({1, 2});
        CPP_LLM_REQUIRE(suite, store.cache.release(1));
        store.faults.arm("prefix.release");
        CPP_LLM_CHECK(suite, !prefixes.evict_until_free(store.total_blocks()));
        CPP_LLM_CHECK(suite, !prefixes.healthy());
        CPP_LLM_CHECK(suite, !prefixes.attach(2, match));
        CPP_LLM_CHECK_EQ(suite, prefixes.estimate_prefix_tokens({1, 2}), 0U);
        CPP_LLM_REQUIRE(suite, prefixes.clear());
        CPP_LLM_CHECK(suite, prefixes.healthy());
    });

    suite.run("deep token paths clear without recursive destruction", [&] {
        constexpr std::size_t tokens = 4096;
        CpuPagedKvCache cache(1, tokens / 2, 2, 1, 2);
        RadixPrefixCache prefixes(&cache);
        CPP_LLM_REQUIRE(suite, cache.reserve(1, tokens));
        const float row[] = {1, 2};
        for (std::size_t token = 0; token < tokens; ++token) {
            CPP_LLM_REQUIRE(suite, cache.write_token(1, 0, token, row, row, 2));
        }
        CPP_LLM_REQUIRE(suite, cache.commit_tokens(1, tokens));
        CPP_LLM_REQUIRE(suite, prefixes.publish(std::vector<int>(tokens, 1), 1));
        CPP_LLM_CHECK_EQ(suite, prefixes.node_count(), tokens);
        CPP_LLM_REQUIRE(suite, cache.release(1));
        CPP_LLM_REQUIRE(suite, prefixes.clear());
        CPP_LLM_CHECK_EQ(suite, prefixes.node_count(), 0U);
        CPP_LLM_CHECK_EQ(suite, cache.used_blocks(), 0U);
    });

    return suite.finish();
}
