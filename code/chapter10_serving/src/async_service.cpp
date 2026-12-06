// Chapter 10: implement asynchronous admission, scheduling and completion delivery.
#include "chapter10_serving/async_service.h"

#include "chapter06_generation/request.h"
#include "chapter06_generation/runtime.h"
#include "chapter06_generation/sampler.h"

#include <algorithm>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace chapter10_serving {

struct AsyncRequestHandle::State final {
    mutable std::mutex mutex;
    std::condition_variable changed;
    std::vector<AsyncTokenEvent> events;
    AsyncRequestResult result;
    AdmissionResult admission;
    bool admission_resolved = false;
    bool done = false;
    std::size_t request_id = 0;
    bool cancel_queued = false;
    bool timeout_queued = false;
};

namespace {

void finish_state(
    const std::shared_ptr<AsyncRequestHandle::State>& state,
    AsyncRequestResult result) {
    if (state == nullptr) return;
    {
        const std::lock_guard<std::mutex> lock(state->mutex);
        if (state->done) return;
        if (!state->admission_resolved) {
            state->admission = {result.admission};
            state->admission_resolved = true;
        }
        state->result = std::move(result);
        state->done = true;
    }
    state->changed.notify_all();
}

AsyncCompletionStatus completion_status(
    const chapter06_generation::Request& request) {
    if (request.finished()) return AsyncCompletionStatus::completed;
    if (request.cancelled()) return AsyncCompletionStatus::cancelled;
    if (request.timed_out()) return AsyncCompletionStatus::timed_out;
    if (request.phase() == chapter06_generation::RequestPhase::Rejected) {
        return AsyncCompletionStatus::rejected;
    }
    return AsyncCompletionStatus::failed;
}

}  // namespace

AsyncRequestHandle::AsyncRequestHandle(std::shared_ptr<State> state)
    : state_(std::move(state)) {}

bool AsyncRequestHandle::valid() const { return state_ != nullptr; }

AdmissionResult AsyncRequestHandle::wait_admission() const {
    if (state_ == nullptr) return {AdmissionStatus::invalid_request};
    std::unique_lock<std::mutex> lock(state_->mutex);
    state_->changed.wait(lock, [&] { return state_->admission_resolved; });
    return state_->admission;
}

bool AsyncRequestHandle::wait_next(
    std::size_t* cursor,
    AsyncTokenEvent* event) const {
    if (state_ == nullptr || cursor == nullptr || event == nullptr) return false;
    std::unique_lock<std::mutex> lock(state_->mutex);
    state_->changed.wait(lock, [&] {
        return *cursor < state_->events.size() || state_->done;
    });
    if (*cursor >= state_->events.size()) return false;
    *event = state_->events[*cursor];
    ++*cursor;
    return true;
}

AsyncRequestResult AsyncRequestHandle::wait() const {
    if (state_ == nullptr) {
        return {AsyncCompletionStatus::stopped, AdmissionStatus::invalid_request, {},
                "asynchronous request handle is empty"};
    }
    std::unique_lock<std::mutex> lock(state_->mutex);
    state_->changed.wait(lock, [&] { return state_->done; });
    return state_->result;
}

struct AsyncServiceLoop::Impl final {
    struct Submission {
        std::size_t request_id = 0;
        std::unique_ptr<chapter06_generation::Request> request;
        std::shared_ptr<chapter06_generation::RequestModelExecutor> executor;
        int priority = 0;
        std::shared_ptr<AsyncRequestHandle::State> state;
    };

    struct ActiveRequest {
        std::unique_ptr<chapter06_generation::Request> request;
        std::shared_ptr<AsyncRequestHandle::State> state;
    };

    enum class ControlKind { cancel, timeout };
    struct Control {
        ControlKind kind = ControlKind::cancel;
        std::size_t request_id = 0;
        std::weak_ptr<AsyncRequestHandle::State> state;
    };

    Impl(
        ServiceCore& service_value,
        chapter06_generation::Runtime& runtime_value,
        const chapter06_generation::Sampler& sampler_value,
        std::size_t batch_tokens,
        std::size_t prefill_chunk_tokens,
        std::chrono::microseconds collect_window,
        SubmissionLimits submission_limits)
        : service(service_value),
          runtime(runtime_value),
          sampler(sampler_value),
          max_batch_tokens(batch_tokens),
          max_prefill_chunk_tokens(prefill_chunk_tokens),
          submission_collect_window(collect_window), limits(submission_limits) {
        if (!runtime.ready() || batch_tokens == 0 || limits.max_requests == 0 || limits.max_prompt_tokens == 0) {
            throw std::invalid_argument("asynchronous service budgets must be positive");
        }
        worker = std::thread([this] { run(); });
    }

    ~Impl() {
        {
            const std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
        }
        changed.notify_all();
        if (worker.joinable()) worker.join();
    }

    void publish_event(
        std::size_t request_id,
        chapter06_generation::TokenId token,
        std::size_t step) {
        const auto found = active.find(request_id);
        if (found == active.end() || found->second.state == nullptr) return;
        {
            const std::lock_guard<std::mutex> lock(found->second.state->mutex);
            found->second.state->events.push_back({token, step});
        }
        found->second.state->changed.notify_all();
    }

    void update_snapshot() {
        const std::lock_guard<std::mutex> lock(mutex);
        latest.metrics = service.metrics();
        latest.healthy = service.healthy();
        latest.dispatch = dispatch_totals;
        latest.submission_batches = submission_batches;
        latest.max_submission_batch_size = max_submission_batch_size;
        latest.waiting = service.waiting_size();
        latest.running = service.running_size();
        latest.last_failure = last_failure;
    }

    void finish_terminal_requests() {
        std::vector<std::size_t> terminal_ids;
        for (const auto& [request_id, item] : active) {
            if (item.request != nullptr && item.request->terminal()) {
                if (item.request->failed()) {
                    last_failure = AsyncFailureDiagnostic{
                        request_id, item.request->failure_reason()};
                }
                terminal_ids.push_back(request_id);
            }
        }
        if (terminal_ids.empty()) return;
        service.release_terminal();
        if (!service.healthy()) {
            last_failure = AsyncFailureDiagnostic{terminal_ids.front(), "service resource release failed"};
        }
        update_snapshot();
        for (const std::size_t request_id : terminal_ids) {
            auto found = active.find(request_id);
            if (found == active.end()) continue;
            chapter06_generation::Request& request = *found->second.request;
            finish_state(found->second.state, {
                service.healthy() ? completion_status(request) : AsyncCompletionStatus::failed,
                request.phase() == chapter06_generation::RequestPhase::Rejected
                    ? AdmissionStatus::invalid_request : AdmissionStatus::accepted,
                request.generated(),
                service.healthy() ? request.failure_reason() : "service resource release failed",
            });
            forget_state(request_id, found->second.state);
            active.erase(found);
        }
    }

    void forget_state(std::size_t id, const std::shared_ptr<AsyncRequestHandle::State>& state) {
        const std::lock_guard<std::mutex> lock(mutex);
        const auto found = identities.find(id);
        if (found != identities.end() && found->second.lock() == state) identities.erase(found);
    }

    void enqueue_control(ControlKind kind, std::size_t id,
                         const std::shared_ptr<AsyncRequestHandle::State>& state) {
        if (!state) return;
        const std::lock_guard<std::mutex> state_lock(state->mutex);
        if (state->done) return;
        bool& queued = kind == ControlKind::cancel ? state->cancel_queued : state->timeout_queued;
        if (queued) return;
        queued = true;
        control.push_back({kind, id, state});
    }

    void release_submission_budget(const Submission& item) {
        const std::lock_guard<std::mutex> lock(mutex);
        --pending_requests;
        pending_tokens -= item.request->prompt_size();
    }

    void run() {
        for (;;) {
            std::deque<Submission> incoming;
            std::deque<Control> controls;
            bool should_stop = false;
            {
                std::unique_lock<std::mutex> lock(mutex);
                if (active.empty() && submissions.empty() && control.empty() && !stopping) {
                    changed.wait(lock, [&] {
                        return stopping || !submissions.empty() || !control.empty();
                    });
                }
                if (!stopping && active.empty() && !submissions.empty() &&
                    submission_collect_window.count() > 0) {
                    changed.wait_for(lock, submission_collect_window, [&] {
                        return stopping || !control.empty();
                    });
                }
                incoming.swap(submissions);
                controls.swap(control);
                should_stop = stopping;
            }

            if (!incoming.empty()) {
                ++submission_batches;
                max_submission_batch_size = std::max(
                    max_submission_batch_size, incoming.size());
            }

            for (Submission& item : incoming) {
                if (should_stop) {
                    release_submission_budget(item);
                    finish_state(item.state, {
                        AsyncCompletionStatus::stopped,
                        AdmissionStatus::invalid_request,
                        {},
                        "asynchronous service is stopping",
                    });
                    forget_state(item.request_id, item.state);
                    continue;
                }
                const AdmissionResult admission = service.admit(
                    item.request_id, *item.request, sampler,
                    std::move(item.executor), item.priority);
                release_submission_budget(item);
                if (admission.accepted()) {
                    const std::lock_guard<std::mutex> lock(mutex);
                    identities[item.request_id] = item.state;
                } else {
                    if (item.request->failed()) {
                        last_failure = AsyncFailureDiagnostic{
                            item.request_id, item.request->failure_reason()};
                    }
                    update_snapshot();
                }
                {
                    const std::lock_guard<std::mutex> lock(item.state->mutex);
                    item.state->admission = admission;
                    item.state->admission_resolved = true;
                }
                item.state->changed.notify_all();
                if (!admission.accepted()) {
                    finish_state(item.state, {
                        AsyncCompletionStatus::rejected, admission.status, {},
                        "request admission rejected",
                    });
                    forget_state(item.request_id, item.state);
                    continue;
                }
                active.emplace(item.request_id, ActiveRequest{
                    std::move(item.request), std::move(item.state)});
            }

            for (const Control& command : controls) {
                const auto found = active.find(command.request_id);
                if (found == active.end() || found->second.state != command.state.lock()) continue;
                if (command.kind == ControlKind::cancel) service.cancel(command.request_id);
                else service.timeout(command.request_id);
            }
            if (should_stop) {
                for (const auto& [request_id, item] : active) {
                    (void)item;
                    service.cancel(request_id);
                }
            }

            if (!active.empty()) {
                try {
                    const DispatchStats step = service.dispatch_step(
                        runtime, max_batch_tokens,
                        [this](std::size_t request_id,
                               chapter06_generation::TokenId token,
                               std::size_t step) {
                            publish_event(request_id, token, step);
                        },
                        max_prefill_chunk_tokens);
                    dispatch_totals.promoted_requests += step.promoted_requests;
                    dispatch_totals.scheduled_requests += step.scheduled_requests;
                    dispatch_totals.scheduled_tokens += step.scheduled_tokens;
                    dispatch_totals.generated_tokens += step.generated_tokens;
                    dispatch_totals.deferred_requests += step.deferred_requests;
                    dispatch_totals.completed += step.completed;
                    dispatch_totals.model_batch_calls += step.model_batch_calls;
                    dispatch_totals.tensor_batch_requests +=
                        step.tensor_batch_requests;
                    dispatch_totals.prefill_group_calls += step.prefill_group_calls;
                    dispatch_totals.prefill_group_requests +=
                        step.prefill_group_requests;
                    const bool can_recover_after_release = std::any_of(
                        active.begin(), active.end(), [](const auto& item) {
                            return item.second.request->terminal();
                        });
                    if (step.scheduled_requests == 0 && !can_recover_after_release) {
                        for (auto& [id, item] : active) {
                            (void)id;
                            if (!item.request->terminal()) {
                                item.request->mark_failed("service dispatch made no progress within configured budgets");
                            }
                        }
                    }
                } catch (...) {
                    for (auto& [request_id, item] : active) {
                        (void)request_id;
                        if (item.request != nullptr && !item.request->terminal()) {
                            item.request->mark_failed(
                                "asynchronous service dispatch threw an exception");
                        }
                    }
                }
            }
            finish_terminal_requests();
            update_snapshot();
            if (should_stop && active.empty()) return;
        }
    }

    ServiceCore& service;
    chapter06_generation::Runtime& runtime;
    const chapter06_generation::Sampler& sampler;
    std::size_t max_batch_tokens = 0;
    std::size_t max_prefill_chunk_tokens = 0;
    std::chrono::microseconds submission_collect_window{0};
    SubmissionLimits limits;
    std::size_t pending_requests = 0;
    std::size_t pending_tokens = 0;
    std::size_t submission_rejections = 0;
    mutable std::mutex mutex;
    std::condition_variable changed;
    std::deque<Submission> submissions;
    std::deque<Control> control;
    std::unordered_map<std::size_t, ActiveRequest> active;
    std::unordered_map<std::size_t, std::weak_ptr<AsyncRequestHandle::State>> identities;
    AsyncServiceSnapshot latest;
    DispatchStats dispatch_totals;
    std::size_t submission_batches = 0;
    std::size_t max_submission_batch_size = 0;
    bool stopping = false;
    std::optional<AsyncFailureDiagnostic> last_failure;
    std::thread worker;
};

AsyncServiceLoop::AsyncServiceLoop(
    ServiceCore& service,
    chapter06_generation::Runtime& runtime,
    const chapter06_generation::Sampler& sampler,
    std::size_t max_batch_tokens,
    std::size_t max_prefill_chunk_tokens,
    std::chrono::microseconds submission_collect_window,
    SubmissionLimits limits)
    : impl_(std::make_unique<Impl>(
          service, runtime, sampler, max_batch_tokens, max_prefill_chunk_tokens,
          submission_collect_window, limits)) {}

AsyncServiceLoop::~AsyncServiceLoop() = default;

AsyncRequestHandle AsyncServiceLoop::submit(
    std::size_t request_id,
    chapter06_generation::TokenSequence prompt,
    std::shared_ptr<chapter06_generation::RequestModelExecutor> executor,
    int priority) {
    auto state = std::make_shared<AsyncRequestHandle::State>();
    state->request_id = request_id;
    {
        const std::lock_guard<std::mutex> lock(impl_->mutex);
        if (impl_->stopping) {
            finish_state(state, {
                AsyncCompletionStatus::stopped,
                AdmissionStatus::invalid_request,
                {},
                "asynchronous service is stopping",
            });
            return AsyncRequestHandle(std::move(state));
        }
        if (impl_->pending_requests >= impl_->limits.max_requests ||
            prompt.size() > impl_->limits.max_prompt_tokens - impl_->pending_tokens) {
            ++impl_->submission_rejections;
            finish_state(state, {AsyncCompletionStatus::rejected,
                AdmissionStatus::queue_full, {}, "submission capacity exceeded"});
            return AsyncRequestHandle(std::move(state));
        }
        const auto& config = impl_->runtime.config();
        if (prompt.empty() || (config.max_context_tokens > 0 &&
            (prompt.size() > config.max_context_tokens ||
             config.max_new_tokens > config.max_context_tokens - prompt.size()))) {
            finish_state(state, {AsyncCompletionStatus::rejected,
                AdmissionStatus::invalid_request, {}, "request exceeds runtime context budget"});
            return AsyncRequestHandle(std::move(state));
        }
        ++impl_->pending_requests;
        impl_->pending_tokens += prompt.size();
        impl_->identities.emplace(request_id, state);
        impl_->submissions.push_back({
            request_id,
            std::make_unique<chapter06_generation::Request>(std::move(prompt)),
            std::move(executor),
            priority,
            state,
        });
    }
    impl_->changed.notify_one();
    return AsyncRequestHandle(std::move(state));
}

void AsyncServiceLoop::cancel(std::size_t request_id) {
    {
        const std::lock_guard<std::mutex> lock(impl_->mutex);
        const auto found = impl_->identities.find(request_id);
        if (found != impl_->identities.end()) {
            impl_->enqueue_control(Impl::ControlKind::cancel, request_id, found->second.lock());
        }
    }
    impl_->changed.notify_one();
}

void AsyncServiceLoop::timeout(std::size_t request_id) {
    {
        const std::lock_guard<std::mutex> lock(impl_->mutex);
        const auto found = impl_->identities.find(request_id);
        if (found != impl_->identities.end()) {
            impl_->enqueue_control(Impl::ControlKind::timeout, request_id, found->second.lock());
        }
    }
    impl_->changed.notify_one();
}

void AsyncServiceLoop::cancel(const AsyncRequestHandle& handle) {
    if (!handle.state_) return;
    {
        const std::lock_guard<std::mutex> lock(impl_->mutex);
        impl_->enqueue_control(Impl::ControlKind::cancel, handle.state_->request_id, handle.state_);
    }
    impl_->changed.notify_one();
}

void AsyncServiceLoop::timeout(const AsyncRequestHandle& handle) {
    if (!handle.state_) return;
    {
        const std::lock_guard<std::mutex> lock(impl_->mutex);
        impl_->enqueue_control(Impl::ControlKind::timeout, handle.state_->request_id, handle.state_);
    }
    impl_->changed.notify_one();
}

AsyncServiceSnapshot AsyncServiceLoop::snapshot() const {
    const std::lock_guard<std::mutex> lock(impl_->mutex);
    auto snapshot = impl_->latest;
    snapshot.queued_submissions = impl_->submissions.size();
    snapshot.submission_rejections = impl_->submission_rejections;
    return snapshot;
}

}  // namespace chapter10_serving
