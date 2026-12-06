// Chapter 10：实现 cpp-httplib 的 HTTP 与 chunked SSE 写回。
// 契约：网络库类型停留在本文件；同步 Adapter 串行，异步 Adapter 并发投递。
// 验证：可选 loopback 脚本检查 health、metrics、Completion 和 SSE。
#include "chapter10_serving/cpp_httplib_transport.h"

#include <httplib.h>

#include <mutex>
#include <condition_variable>
#include <cctype>
#include <deque>
#include <memory>
#include <thread>
#include <utility>

namespace chapter10_serving {

namespace {

bool is_stream_request(const httplib::Request& request) {
    const auto key = request.body.find("\"stream\"");
    if (key == std::string::npos) return false;
    std::size_t pos = key + 8;
    const auto skip_space = [&] {
        while (pos < request.body.size() &&
               std::isspace(static_cast<unsigned char>(request.body[pos]))) ++pos;
    };
    skip_space();
    if (pos == request.body.size() || request.body[pos++] != ':') return false;
    skip_space();
    if (request.body.compare(pos, 4, "true") != 0) return false;
    pos += 4;
    skip_space();
    return pos < request.body.size() && (request.body[pos] == ',' || request.body[pos] == '}');
}

HttpRequest to_http_request(const httplib::Request& request) {
    return {request.method, request.path, request.body};
}

void write_response(const HttpResponse& response, httplib::Response& target) {
    target.status = response.status_code;
    target.set_content(response.body, response.content_type);
}

// The header handshake precedes httplib's header commit. Only event delivery
// runs inside its content provider; a bounded queue connects the two threads.
class HttplibResponseWriter final : public ResponseWriter {
public:
    ~HttplibResponseWriter() override {
        close();
        if (worker_.joinable()) worker_.join();
    }

    void start(HttpAdapter& adapter, std::mutex& adapter_mutex, HttpRequest request) {
        worker_ = std::thread([this, &adapter, &adapter_mutex, request = std::move(request)] {
            HttpResponse result;
            try {
                std::unique_lock<std::mutex> lock(adapter_mutex, std::defer_lock);
                if (!adapter.asynchronous()) lock.lock();
                result = adapter.handle_stream(request, *this);
            } catch (...) {
                result = {500, "application/json", "{\"error\":\"stream_failed\"}"};
            }
            {
                const std::lock_guard<std::mutex> lock(mutex_);
                response_ = std::move(result);
                done_ = true;
            }
            changed_.notify_all();
        });
    }

    bool wait_headers(HttpResponse* response) {
        std::unique_lock<std::mutex> lock(mutex_);
        changed_.wait(lock, [&] { return headers_ || done_; });
        if (!headers_) { *response = response_; return false; }
        *response = {head_.status_code, head_.content_type, {}};
        return true;
    }

    bool write_headers(const ResponseHead& head) override {
        const std::lock_guard<std::mutex> lock(mutex_);
        head_ = head;
        headers_ = true;
        changed_.notify_all();
        return connected_;
    }

    WriteResult write_event(std::string_view event) override {
        std::unique_lock<std::mutex> lock(mutex_);
        changed_.wait(lock, [&] { return !connected_ || events_.size() < 16; });
        if (!connected_) return WriteResult::client_closed;
        events_.emplace_back(event);
        changed_.notify_all();
        return WriteResult::ok;
    }

    void finish() override {
        const std::lock_guard<std::mutex> lock(mutex_);
        finished_ = true;
        changed_.notify_all();
    }

    bool client_connected() const override {
        const std::lock_guard<std::mutex> lock(mutex_);
        return connected_;
    }

    bool deliver(httplib::DataSink& sink) {
        for (;;) {
            std::string event;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                changed_.wait(lock, [&] { return !connected_ || !events_.empty() || finished_ || done_; });
                if (!connected_) return false;
                if (events_.empty()) { lock.unlock(); sink.done(); return true; }
                event = std::move(events_.front());
                events_.pop_front();
            }
            changed_.notify_all();
            if (!sink.write(event.data(), event.size())) { close(); return false; }
        }
    }

    void close() {
        { const std::lock_guard<std::mutex> lock(mutex_); connected_ = false; }
        changed_.notify_all();
    }

private:
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<std::string> events_;
    ResponseHead head_;
    HttpResponse response_;
    bool headers_ = false;
    bool done_ = false;
    bool connected_ = true;
    bool finished_ = false;
    std::thread worker_;
};

}  // namespace

CppHttplibServer::CppHttplibServer(
    HttpAdapter& adapter,
    std::string bind_address,
    int port)
    : adapter_(adapter), bind_address_(std::move(bind_address)), port_(port) {}

int CppHttplibServer::listen() {
    std::mutex adapter_mutex;
    httplib::Server server;
    server.set_payload_max_length(16 * 1024 * 1024);
    server.Get("/health", [&](const httplib::Request& request, httplib::Response& response) {
        std::unique_lock<std::mutex> lock(adapter_mutex, std::defer_lock);
        if (!adapter_.asynchronous()) lock.lock();
        write_response(adapter_.handle(to_http_request(request)), response);
    });
    server.Get("/metrics", [&](const httplib::Request& request, httplib::Response& response) {
        std::unique_lock<std::mutex> lock(adapter_mutex, std::defer_lock);
        if (!adapter_.asynchronous()) lock.lock();
        write_response(adapter_.handle(to_http_request(request)), response);
    });
    server.Post(
        "/v1/completions",
        [&](const httplib::Request& request, httplib::Response& response) {
            const HttpRequest http_request = to_http_request(request);
            if (!is_stream_request(request)) {
                std::unique_lock<std::mutex> lock(adapter_mutex, std::defer_lock);
                if (!adapter_.asynchronous()) lock.lock();
                write_response(adapter_.handle(http_request), response);
                return;
            }
            auto writer = std::make_shared<HttplibResponseWriter>();
            writer->start(adapter_, adapter_mutex, http_request);
            HttpResponse initial;
            if (!writer->wait_headers(&initial)) {
                write_response(initial, response);
                return;
            }
            response.status = initial.status_code;
            response.set_chunked_content_provider(initial.content_type,
                [writer](std::size_t, httplib::DataSink& sink) { return writer->deliver(sink); },
                [writer](bool) { writer->close(); });
        });
    return server.listen(bind_address_, port_) ? 0 : 1;
}

}  // namespace chapter10_serving
