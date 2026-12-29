#pragma once

#include "telemetry_hub.hpp"

#include <atomic>
#include <memory>
#include <string>

namespace dswebui {

struct WebUiConfig {
    std::string host = "127.0.0.1";
    int port = 8000;
    std::string web_dir = "web";
    std::string api_key;                 // optional bearer / x-api-key protecting UI & API endpoints
    std::string key_file;                // optional path to UI API key file (0600 hot-reloaded on rotation)
    std::string upstream_url;            // e.g. "http://127.0.0.1:8888" (admin-configured only; never from client)
    std::string upstream_api_key;        // optional bearer token for upstream dsfront /v1/chat/completions
    std::string upstream_key_file;       // optional path to upstream API key file (0600 atomic live edit/rotate)
    std::string pd_policy_file;          // optional path to live P/D scheduler policy file (0600 atomic hot-reload)
    std::string cors_allow_origin;       // empty = same-origin only (no wildcard CORS)
    bool no_ui_auth = false;             // opt-out: do not fall back UI /api/* auth to upstream_api_key
    bool scrape_upstream_metrics = false;  // sidecar mode: poll upstream GET /metrics
    int max_sse_clients = 12;            // hard cap preventing thread-pool starvation
    int thread_pool_size = 24;
};

// Safely load a secret key from a file (trims trailing whitespace/newlines).
// Returns false on error (e.g. unreadable or oversized > 4 KiB).
// If `check_mode_0600` is true, refuses files readable by group/others.
bool load_key_file(const std::string& path, std::string& out, std::string& err, bool check_mode_0600 = false);

// Parse and validate an admin-configured HTTP upstream URL ("http://host[:port]").
// Rejects non-http schemes, embedded credentials, paths/queries, and invalid ports.
bool parse_http_upstream(const std::string& url, std::string& host_out, int& port_out);

class WebUiServer {
public:
    WebUiServer(TelemetryHub& hub, WebUiConfig cfg);
    ~WebUiServer();

    WebUiServer(const WebUiServer&) = delete;
    WebUiServer& operator=(const WebUiServer&) = delete;

    // Blocking listen (returns 0 on clean stop, non-zero on bind error).
    int run();

    // Non-blocking start (supports port=0 for ephemeral port in tests).
    // Returns bound port (>0) on success, or -1 on bind error.
    int start_async();
    void request_stop();
    void stop();

    int bound_port() const { return bound_port_.load(std::memory_order_acquire); }
    int active_sse_clients() const { return active_sse_.load(std::memory_order_acquire); }

private:
    struct Impl;

    TelemetryHub& hub_;
    WebUiConfig cfg_;
    std::atomic<bool> stopping_{false};
    std::atomic<int> bound_port_{0};
    std::atomic<int> active_sse_{0};
    std::unique_ptr<Impl> impl_;
};

}  // namespace dswebui
