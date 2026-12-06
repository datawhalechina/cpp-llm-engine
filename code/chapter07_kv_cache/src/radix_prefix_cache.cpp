// Chapter 07：实现块对齐的 CPU/CUDA 共用 Radix 前缀缓存。
// 契约：索引和请求分别持有块引用，最长命中只返回完整物理块。
// 验证：radix_prefix_cache_test.cpp 覆盖命中、共享、统计、活跃保护和叶端淘汰。
#include "chapter07_kv_cache/radix_prefix_cache.h"

#include <limits>
#include <cstdio>
#include <stdexcept>

namespace chapter07_kv_cache {

RadixPrefixCache::RadixPrefixCache(PrefixBlockStore* store) : store_(store) {
    if (store_ == nullptr) {
        throw std::invalid_argument("Radix prefix cache requires a KV cache");
    }
}

RadixPrefixCache::~RadixPrefixCache() noexcept {
    if (!clear()) {
        std::fputs("Radix prefix cleanup failed; discard the backing store before reuse\n", stderr);
        discard_nodes();
    }
}

bool RadixPrefixCache::publish(
    const std::vector<int>& tokens,
    std::size_t request_id) {
    if (!healthy()) return false;
    const std::size_t aligned_tokens =
        tokens.size() / store_->block_size() * store_->block_size();
    if (aligned_tokens == 0 ||
        store_->token_count(request_id) < aligned_tokens) return false;

    const std::vector<std::size_t> blocks = store_->physical_blocks(request_id);
    if (blocks.size() < aligned_tokens / store_->block_size()) return false;
    ++revision_;
    Node* node = &root_;
    try {
        for (std::size_t token = 0; token < aligned_tokens; ++token) {
            auto child = node->children.find(tokens[token]);
            if (child == node->children.end()) {
                auto created = std::make_unique<Node>();
                created->parent = node;
                created->edge = tokens[token];
                child = node->children.emplace(tokens[token], std::move(created)).first;
                ++node_count_;
            }
            node = child->second.get();
            if ((token + 1) % store_->block_size() != 0) continue;

            const std::size_t physical_block = blocks[token / store_->block_size()];
            if (node->has_physical_block) {
                node->last_access = ++access_clock_;
                continue;
            }
            if (!store_->retain_prefix_blocks({physical_block})) {
                prune_empty(node);
                return false;
            }
            node->has_physical_block = true;
            node->physical_block = physical_block;
            node->last_access = ++access_clock_;
            ++cached_blocks_;
        }
    } catch (...) {
        prune_empty(node);
        return false;
    }
    return true;
}

std::size_t RadixPrefixCache::estimate_prefix_tokens(
    const std::vector<int>& tokens) const {
    if (!healthy()) return 0;
    std::size_t matched_tokens = 0;
    const Node* node = &root_;
    for (std::size_t token = 0; token < tokens.size(); ++token) {
        const auto child = node->children.find(tokens[token]);
        if (child == node->children.end()) break;
        node = child->second.get();
        if ((token + 1) % store_->block_size() == 0) {
            if (!node->has_physical_block) break;
            matched_tokens = token + 1;
        }
    }
    return matched_tokens;
}

PrefixMatch RadixPrefixCache::longest_prefix(
    const std::vector<int>& tokens) const {
    ++stats_.queries;
    PrefixMatch match;
    if (!healthy()) return match;
    match.owner_ = identity_;
    match.revision_ = revision_;
    const Node* node = &root_;
    for (std::size_t token = 0; token < tokens.size(); ++token) {
        const auto child = node->children.find(tokens[token]);
        if (child == node->children.end()) break;
        node = child->second.get();
        if ((token + 1) % store_->block_size() == 0) {
            if (!node->has_physical_block) break;
            match.token_count = token + 1;
            match.physical_blocks.push_back(node->physical_block);
            node->last_access = ++access_clock_;
        }
    }
    if (match.token_count == 0) {
        ++stats_.misses;
    } else {
        ++stats_.hits;
        stats_.matched_tokens += match.token_count;
    }
    match.tokens_.assign(tokens.begin(), tokens.begin() + match.token_count);
    return match;
}

bool RadixPrefixCache::attach(
    std::size_t request_id,
    const PrefixMatch& match) {
    if (!healthy() || match.owner_ != identity_ || match.revision_ != revision_ ||
        match.token_count == 0 || match.token_count != match.tokens_.size() ||
        match.token_count % store_->block_size() != 0 ||
        match.physical_blocks.size() != match.token_count / store_->block_size()) return false;
    const Node* node = &root_;
    for (std::size_t token = 0; token < match.token_count; ++token) {
        const auto child = node->children.find(match.tokens_[token]);
        if (child == node->children.end()) return false;
        node = child->second.get();
        if ((token + 1) % store_->block_size() == 0 &&
            (!node->has_physical_block || node->physical_block !=
                match.physical_blocks[token / store_->block_size()])) return false;
    }
    return store_->attach_shared_prefix(
        request_id, match.physical_blocks, match.token_count);
}

bool RadixPrefixCache::evict_until_free(std::size_t required_free_blocks) {
    if (!healthy() || required_free_blocks > store_->total_blocks()) return false;
    try {
        while (store_->free_blocks() < required_free_blocks) {
            if (!evict_one()) return false;
        }
    } catch (...) { cleanup_failed_ = true; return false; }
    return true;
}

bool RadixPrefixCache::clear() noexcept {
    ++revision_;
    Node* node = &root_;
    try {
        while (node != &root_ || !root_.children.empty()) {
            if (!node->children.empty()) {
                node = node->children.begin()->second.get();
                continue;
            }
            if (node->has_physical_block) {
                if (!store_->release_prefix_blocks({node->physical_block})) {
                    cleanup_failed_ = true;
                    return false;
                }
                node->has_physical_block = false;
                --cached_blocks_;
            }
            Node* parent = node->parent;
            parent->children.erase(node->edge);
            --node_count_;
            node = parent;
        }
    } catch (...) {
        cleanup_failed_ = true;
        return false;
    }
    cleanup_failed_ = false;
    return true;
}

bool RadixPrefixCache::healthy() const { return !cleanup_failed_; }
std::size_t RadixPrefixCache::cached_blocks() const { return cached_blocks_; }
std::size_t RadixPrefixCache::node_count() const { return node_count_; }

RadixPrefixCacheStats RadixPrefixCache::stats() const { return stats_; }

bool RadixPrefixCache::find_eviction_candidate(
    Node* node,
    Node** candidate,
    std::size_t* oldest_access) const {
    std::vector<Node*> pending{node};
    while (!pending.empty()) {
        Node* current = pending.back();
        pending.pop_back();
        for (auto& entry : current->children) pending.push_back(entry.second.get());
        if (current->has_physical_block && current->children.empty() &&
            store_->block_ref_count(current->physical_block) == 1 &&
            current->last_access < *oldest_access) {
            *candidate = current;
            *oldest_access = current->last_access;
        }
    }
    return *candidate != nullptr;
}

bool RadixPrefixCache::evict_one() {
    Node* candidate = nullptr;
    std::size_t oldest_access = std::numeric_limits<std::size_t>::max();
    find_eviction_candidate(&root_, &candidate, &oldest_access);
    if (candidate == nullptr) return false;
    if (!store_->release_prefix_blocks({candidate->physical_block})) {
        cleanup_failed_ = true;
        return false;
    }
    candidate->has_physical_block = false;
    candidate->physical_block = 0;
    candidate->last_access = 0;
    --cached_blocks_;
    ++stats_.evicted_blocks;
    ++revision_;
    prune_empty(candidate);
    return true;
}

void RadixPrefixCache::prune_empty(Node* node) noexcept {
    while (node != &root_ && !node->has_physical_block && node->children.empty()) {
        Node* parent = node->parent;
        parent->children.erase(node->edge);
        --node_count_;
        node = parent;
    }
}

void RadixPrefixCache::discard_nodes() noexcept {
    Node* node = &root_;
    while (node != &root_ || !root_.children.empty()) {
        if (!node->children.empty()) {
            node = node->children.begin()->second.get();
        } else {
            Node* parent = node->parent;
            parent->children.erase(node->edge);
            node = parent;
        }
    }
    node_count_ = 0;
}

}  // namespace chapter07_kv_cache
