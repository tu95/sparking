// CROSS-REPO PROTOCOL & WEB CONSOLE PARITY RULE (MANDATORY):
// Keep unified port :8000 HTTP/SSE gateway routes, Agent protocol coverage, API key management,
// benchmark runner, and Web UI parity strictly synchronized 1:1 with sibling repository
// `https://github.com/tu95/pico-thor-qwen4` (`src/http/http_server.cpp`, `web/`, `tests/test_sglang_api.py`).
#include "webui_server.hpp"
#include "embedded_assets.hpp"

#include "third_party/httplib.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <set>
#include <sstream>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace dswebui {

namespace {

constexpr const char* kPromContentType = "text/plain; version=0.0.4; charset=utf-8";
constexpr size_t kMaxStaticFileBytes = 4ULL * 1024 * 1024;    // 4 MiB max per static asset
constexpr size_t kMaxControlBodyBytes = 2ULL * 1024 * 1024;   // 2 MiB max WebUI control POST body
constexpr size_t kMaxGatewayBodyBytes = 64ULL * 1024 * 1024;  // 64 MiB max /v1/* multimodal API body
constexpr size_t kMaxBenchPromptBytes = 8ULL * 1024 * 1024;   // 8 MiB hard cap per bench prompt (covers 1M ctx)
constexpr size_t kMaxSseLineBytes = 256ULL * 1024;            // 256 KiB cap on upstream SSE line buffer
constexpr size_t kMaxUpstreamMetricsBytes = 64ULL * 1024;     // 64 KiB cap on scraped /metrics

constexpr const char* kAgentAllowHeaders =
    "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta, "
    "anthropic-workspace-id, anthropic-dangerous-direct-browser-access, "
    "x-claude-code-session-id, x-claude-code-agent-id, x-claude-code-parent-agent-id, "
    "x-claude-code-request-class, x-claude-code-agent-type, x-claude-code-compaction, "
    "x-claude-code-context-compacted, x-claude-code-prev-tool-durations, "
    "x-claude-code-prompt-id, Accept";

std::string trim_ws(std::string_view s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return std::string(s.substr(a, b - a));
}

bool is_safe_asset_name(std::string_view name) {
    if (name.empty() || name.size() > 128) return false;
    if (name.front() == '.' || name.find("..") != std::string_view::npos) return false;
    for (char c : name) {
        const bool ok = std::isalnum(static_cast<unsigned char>(c)) || c == '.' || c == '_' || c == '-';
        if (!ok) return false;
    }
    return true;
}

bool is_path_within_root(const std::filesystem::path& root, const std::filesystem::path& candidate) {
    auto rit = root.begin();
    auto cit = candidate.begin();
    for (; rit != root.end(); ++rit, ++cit) {
        if (cit == candidate.end() || *rit != *cit) return false;
    }
    return true;
}

bool is_allowed_static_ext(const std::string& ext_lower) {
    return ext_lower == ".html" || ext_lower == ".js" || ext_lower == ".css" ||
           ext_lower == ".svg" || ext_lower == ".png" || ext_lower == ".ico" ||
           ext_lower == ".woff2" || ext_lower == ".txt" || ext_lower == ".json";
}

std::string lower_ext(const std::filesystem::path& p) {
    std::string ext = p.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext;
}

std::string mime_type_for(const std::string& ext_lower) {
    if (ext_lower == ".html") return "text/html; charset=utf-8";
    if (ext_lower == ".js") return "application/javascript; charset=utf-8";
    if (ext_lower == ".css") return "text/css; charset=utf-8";
    if (ext_lower == ".svg") return "image/svg+xml";
    if (ext_lower == ".png") return "image/png";
    if (ext_lower == ".ico") return "image/x-icon";
    if (ext_lower == ".woff2") return "font/woff2";
    if (ext_lower == ".txt") return "text/plain; charset=utf-8";
    if (ext_lower == ".json") return "application/json; charset=utf-8";
    return "application/octet-stream";
}

bool read_regular_file_bounded(const std::filesystem::path& p, size_t max_bytes, std::string& out) {
    out.clear();
    int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
        static_cast<uint64_t>(st.st_size) > max_bytes) {
        ::close(fd);
        return false;
    }
    const size_t expected = static_cast<size_t>(st.st_size);
    out.reserve(expected);
    char buf[16384];
    while (true) {
        ssize_t n = ::read(fd, buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR) continue;
            out.clear();
            ::close(fd);
            return false;
        }
        if (n == 0) break;
        if (out.size() + static_cast<size_t>(n) > max_bytes) {
            out.clear();
            ::close(fd);
            return false;
        }
        out.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
    return true;
}

bool is_valid_api_key_value(std::string_view k) {
    if (k.size() < 8 || k.size() > 128) return false;
    for (unsigned char c : k) {
        if (c < 0x21 || c > 0x7E) return false;
    }
    return true;
}

bool atomic_write_key_file(const std::string& path, const std::string& new_key, std::string& err) {
    err.clear();
    if (path.empty()) {
        err = "Server was not started with --upstream-key FILE";
        return false;
    }
    if (!is_valid_api_key_value(new_key)) {
        err = "API key must be 8-128 printable non-whitespace ASCII characters";
        return false;
    }
    struct stat lst{};
    if (::lstat(path.c_str(), &lst) == 0 && S_ISLNK(lst.st_mode)) {
        err = "Refusing to write through symlink key path";
        return false;
    }
    const std::string tmp_path = path + ".tmp." + random_hex(8);
    int fd = ::open(tmp_path.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) {
        err = "Cannot create temporary key file in key directory";
        return false;
    }
    if (::fchmod(fd, 0600) != 0) {
        ::close(fd);
        ::unlink(tmp_path.c_str());
        err = "fchmod(0600) failed on temporary key file";
        return false;
    }
    const std::string payload = new_key + "\n";
    size_t off = 0;
    while (off < payload.size()) {
        ssize_t n = ::write(fd, payload.data() + off, payload.size() - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            ::unlink(tmp_path.c_str());
            err = "Write error saving temporary key file";
            return false;
        }
        off += static_cast<size_t>(n);
    }
    (void)::fsync(fd);
    ::close(fd);
    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        err = "Atomic rename onto key file failed";
        return false;
    }
    return true;
}

std::string json_dump_safe(const ojson& j) {
    return j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

void add_security_headers(httplib::Response& res, const std::string& cors_origin) {
    res.set_header("X-Content-Type-Options", "nosniff");
    res.set_header("X-Frame-Options", "SAMEORIGIN");
    res.set_header("Referrer-Policy", "no-referrer");
    res.set_header("Content-Security-Policy",
                   "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                   "img-src 'self' data:; font-src 'self'; connect-src 'self'; "
                   "base-uri 'none'; frame-ancestors 'self'");
    if (!cors_origin.empty()) {
        res.set_header("Access-Control-Allow-Origin", cors_origin);
        res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
        res.set_header("Access-Control-Allow-Headers", "Authorization, Content-Type, x-api-key, Accept");
    }
}

void add_agent_cors_headers(httplib::Response& res) {
    res.set_header("Access-Control-Allow-Origin", "*");
    res.set_header("Access-Control-Allow-Methods", "GET, POST, HEAD, OPTIONS");
    res.set_header("Access-Control-Allow-Headers", kAgentAllowHeaders);
}

void send_json(httplib::Response& res, int status, const ojson& obj, const std::string& cors_origin) {
    add_security_headers(res, cors_origin);
    res.set_header("Cache-Control", "no-store");
    res.status = status;
    res.set_content(json_dump_safe(obj), "application/json; charset=utf-8");
}

void send_error(httplib::Response& res, int status, const std::string& msg,
                const std::string& cors_origin,
                const std::string& type = "invalid_request_error",
                const std::string& code = "") {
    ojson err = ojson{{"message", msg}, {"type", type}};
    if (!code.empty()) err["code"] = code;
    send_json(res, status, ojson{{"error", std::move(err)}}, cors_origin);
}

std::string extract_origin_host_port(std::string_view origin) {
    auto p = origin.find("://");
    if (p == std::string_view::npos) return "";
    std::string_view rest = origin.substr(p + 3);
    auto sl = rest.find('/');
    if (sl != std::string_view::npos) rest = rest.substr(0, sl);
    return trim_ws(rest);
}

bool sse_write(httplib::DataSink& sink, const std::string& payload) {
    if (!sink.is_writable()) return false;
    return sink.write(payload.data(), payload.size());
}

bool bench_sse_event(httplib::DataSink& sink, const char* event_name, const ojson& payload) {
    std::string wire = "event: ";
    wire.append(event_name);
    wire.append("\ndata: ");
    wire.append(json_dump_safe(payload));
    wire.append("\n\n");
    return sse_write(sink, wire);
}

std::string fmt_size_label(int32_t n) {
    if (n <= 0) return "0";
    if (n >= 950000) {
        char b[32];
        std::snprintf(b, sizeof(b), "%.1fM", static_cast<double>(n) / 1048576.0);
        return (n >= 980000 && n <= 1048576) ? "1M" : b;
    }
    if (n >= 1024) return std::to_string((n + 512) / 1024) + "K";
    return std::to_string(n);
}

// MiaAI-Lab sparkDash compatible benchmark prompt builder (16 distinct code tasks +
// structured / prose / JSON + deterministic 64-word LCG cold prefill filler up to 1M tokens).
std::string build_bench_prompt(int32_t target_tokens, const std::string& prompt_type,
                               const std::string& salt, int slot_idx) {
    static constexpr std::array<const char*, 16> kCodeTasks = {
        "Write a Python class for an LRU cache with O(1) get and put using a doubly-linked list and dict. Include docstrings and type hints.",
        "Write a Python implementation of a min-heap priority queue with push, pop, peek, and decrease-key. Include docstrings and type hints.",
        "Write a Python module implementing a trie (prefix tree) with insert, search, starts_with, and delete. Include docstrings and type hints.",
        "Write a Python class for a thread-safe token-bucket rate limiter supporting burst capacity and blocking acquire. Include docstrings and type hints.",
        "Write a Python implementation of Tarjan's strongly connected components algorithm on a directed adjacency-list graph. Include docstrings and type hints.",
        "Write a Python recursive-descent parser and evaluator for arithmetic expressions with +, -, *, /, parentheses, and unary minus. Include type hints.",
        "Write a Python class implementing a bloom filter using double hashing over SHA-256 digests with configurable false-positive rate. Include type hints.",
        "Write a Python implementation of Dijkstra's shortest-path algorithm returning both distances and reconstructed paths. Include docstrings and type hints.",
        "Write a Python class for a ring buffer (circular queue) backed by a fixed-size list with iterator support and overwrite-oldest mode. Include type hints.",
        "Write a Python implementation of Myers' diff algorithm producing minimal edit scripts between two lists of lines. Include docstrings and type hints.",
        "Write a Python class implementing an interval tree supporting insert, delete, and all-overlapping-intervals query. Include docstrings and type hints.",
        "Write a Python module implementing consistent hashing with virtual nodes for distributed cache shard routing. Include docstrings and type hints.",
        "Write a Python class for a union-find (disjoint set) structure with path compression, union by rank, and component listing. Include type hints.",
        "Write a Python implementation of the A* pathfinding algorithm on a 2D weighted grid with pluggable heuristics. Include docstrings and type hints.",
        "Write a Python state-machine CSV parser handling quoted fields, escaped quotes, embedded newlines, and custom delimiters. Include type hints.",
        "Write a Python class implementing a skip list with expected O(log n) search, insert, and delete operations. Include docstrings and type hints.",
    };

    std::string tail;
    if (prompt_type == "code") {
        tail = kCodeTasks[static_cast<size_t>(std::max(0, slot_idx)) % kCodeTasks.size()];
    } else if (prompt_type == "json") {
        tail = "Generate a JSON array of 12 fictional server metrics objects with fields: host, region, "
               "cpu_pct, mem_gb, req_per_sec, p99_ms, status. Output raw JSON only, no markdown fences.";
    } else if (prompt_type == "structured") {
        tail = "Count from 1 to 200, one number per line, format: 'N. item_N'. Start immediately.";
    } else {
        tail = "Explain how hash tables handle collisions, comparing chaining and open addressing "
               "with concrete trade-offs in cache locality, load factor, and deletion.";
    }

    if (target_tokens <= 64) {
        if (prompt_type == "code") return tail;
        return "[run=" + salt + " stream=" + std::to_string(slot_idx) + "] " + tail;
    }

    static constexpr std::array<const char*, 64> kVocab = {
        "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
        "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa",
        "quebec", "romeo", "sierra", "tango", "uniform", "victor", "whiskey", "xray",
        "yankee", "zulu", "amber", "basalt", "cobalt", "granite", "marble", "obsidian",
        "quartz", "slate", "topaz", "zircon", "aurora", "beacon", "canyon", "deltaic",
        "estuary", "fjord", "glacier", "harbor", "island", "jungle", "lagoon", "meadow",
        "nebula", "oasis", "prairie", "ravine", "summit", "tundra", "valley", "wetland",
        "zenith", "compass", "lantern", "anchor", "bridge", "column", "portal", "vessel",
    };

    uint32_t h = 2166136261u ^ static_cast<uint32_t>(slot_idx * 16777619u);
    for (unsigned char c : salt) {
        h ^= c;
        h *= 16777619u;
    }
    if (h == 0) h = 1;

    const size_t n_words = static_cast<size_t>(std::max<int32_t>(64, target_tokens));
    std::string out;
    out.reserve(std::min<size_t>(n_words * 7ULL + 256ULL, kMaxBenchPromptBytes + 256ULL));
    out.append("Context [").append(salt).append("#").append(std::to_string(slot_idx)).append("]: ");
    for (size_t i = 0; i < n_words && out.size() + 256 < kMaxBenchPromptBytes; ++i) {
        h = (h * 1664525u + 1013904223u);
        out.append(kVocab[(h >> 26) & 63u]);
        out.push_back((i % 16 == 15) ? '\n' : ' ');
    }
    out.append("\nTask: ").append(tail);
    return out;
}

// RAII concurrency guard for SSE connections.
struct SseLease {
    std::atomic<int>& counter;
    bool acquired = false;
    SseLease(std::atomic<int>& c, int limit) : counter(c) {
        int cur = counter.load(std::memory_order_acquire);
        while (cur < limit) {
            if (counter.compare_exchange_weak(cur, cur + 1, std::memory_order_acq_rel)) {
                acquired = true;
                break;
            }
        }
    }
    ~SseLease() {
        if (acquired) counter.fetch_sub(1, std::memory_order_release);
    }
    SseLease(const SseLease&) = delete;
    SseLease& operator=(const SseLease&) = delete;
};

struct BenchLease {
    std::atomic<bool>& flag;
    bool held = false;
    explicit BenchLease(std::atomic<bool>& f) : flag(f) {
        bool expected = false;
        held = flag.compare_exchange_strong(expected, true, std::memory_order_acq_rel);
    }
    void release() {
        if (held) {
            flag.store(false, std::memory_order_release);
            held = false;
        }
    }
    ~BenchLease() { release(); }
    BenchLease(const BenchLease&) = delete;
    BenchLease& operator=(const BenchLease&) = delete;
};

struct UpstreamStreamResult {
    bool ok = false;
    int http_status = 0;
    int32_t prompt_tokens = 0;
    int32_t cached_tokens = 0;
    int32_t completion_tokens = 0;
    int32_t streamed_chunks = 0;
    double ttft_ms = 0.0;
    double decode_ms = 0.0;
    double wall_ms = 0.0;
    std::string error;
};

// Execute one streaming OpenAI chat/completions request against the admin-configured upstream.
UpstreamStreamResult run_upstream_stream_req(const std::string& host, int port,
                                             const std::string& api_key,
                                             const ojson& req_body,
                                             const std::atomic<bool>& cancel_flag,
                                             std::atomic<int64_t>* live_tok_counter) {
    UpstreamStreamResult r;
    httplib::Client cli(host, port);
    cli.set_connection_timeout(10, 0);
    cli.set_read_timeout(300, 0);
    cli.set_write_timeout(60, 0);

    httplib::Headers hdrs = {{"Accept", "text/event-stream"}};
    if (!api_key.empty()) {
        hdrs.emplace("Authorization", "Bearer " + api_key);
    }

    const std::string body_str = json_dump_safe(req_body);
    const auto t_submit = std::chrono::steady_clock::now();
    auto t_first = t_submit;
    bool got_first = false;
    std::string line_buf;
    line_buf.reserve(4096);

    auto process_line = [&](std::string_view line) {
        if (line.rfind("data:", 0) != 0) return;
        std::string_view payload = line.substr(5);
        while (!payload.empty() && payload.front() == ' ') payload.remove_prefix(1);
        if (payload.empty() || payload == "[DONE]") return;
        try {
            ojson obj = ojson::parse(payload);
            if (obj.contains("choices") && obj["choices"].is_array() && !obj["choices"].empty()) {
                const auto& ch = obj["choices"][0];
                if (ch.is_object() && ch.contains("delta") && ch["delta"].is_object()) {
                    const auto& d = ch["delta"];
                    bool has_tok = (d.contains("content") && d["content"].is_string() && !d["content"].get_ref<const std::string&>().empty()) ||
                                   (d.contains("reasoning_content") && d["reasoning_content"].is_string() && !d["reasoning_content"].get_ref<const std::string&>().empty());
                    if (has_tok) {
                        if (!got_first) {
                            got_first = true;
                            t_first = std::chrono::steady_clock::now();
                        }
                        ++r.streamed_chunks;
                        if (live_tok_counter) live_tok_counter->fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
            if (obj.contains("usage") && obj["usage"].is_object()) {
                const auto& u = obj["usage"];
                if (u.contains("prompt_tokens") && u["prompt_tokens"].is_number_integer()) {
                    r.prompt_tokens = static_cast<int32_t>(std::max<int64_t>(0, u["prompt_tokens"].get<int64_t>()));
                }
                if (u.contains("completion_tokens") && u["completion_tokens"].is_number_integer()) {
                    r.completion_tokens = static_cast<int32_t>(std::max<int64_t>(0, u["completion_tokens"].get<int64_t>()));
                }
                if (u.contains("prompt_tokens_details") && u["prompt_tokens_details"].is_object() &&
                    u["prompt_tokens_details"].contains("cached_tokens") &&
                    u["prompt_tokens_details"]["cached_tokens"].is_number_integer()) {
                    r.cached_tokens = static_cast<int32_t>(std::max<int64_t>(0, u["prompt_tokens_details"]["cached_tokens"].get<int64_t>()));
                }
            }
        } catch (...) {
            // Ignore malformed SSE frame gracefully
        }
    };

    int resp_status = 0;
    httplib::Request hreq;
    hreq.method = "POST";
    hreq.path = "/v1/chat/completions";
    hreq.headers = hdrs;
    hreq.headers.emplace("Content-Type", "application/json");
    hreq.body = body_str;
    hreq.response_handler = [&](const httplib::Response& resp) -> bool {
        resp_status = resp.status;
        return !cancel_flag.load(std::memory_order_acquire);
    };
    hreq.content_receiver = [&](const char* data, size_t len, uint64_t, uint64_t) -> bool {
        if (cancel_flag.load(std::memory_order_acquire)) return false;
        if (resp_status != 200) return true;
        for (size_t i = 0; i < len; ++i) {
            char c = data[i];
            if (c == '\n') {
                if (!line_buf.empty() && line_buf.back() == '\r') line_buf.pop_back();
                process_line(line_buf);
                line_buf.clear();
            } else if (line_buf.size() < kMaxSseLineBytes) {
                line_buf.push_back(c);
            }
        }
        return !cancel_flag.load(std::memory_order_acquire);
    };
    auto res = cli.send(hreq);

    const auto t_end = std::chrono::steady_clock::now();
    r.wall_ms = std::chrono::duration<double, std::milli>(t_end - t_submit).count();
    r.http_status = resp_status;

    if (cancel_flag.load(std::memory_order_acquire)) {
        r.error = "cancelled";
        return r;
    }
    if (!res) {
        r.error = "upstream connection failed";
        return r;
    }
    if (resp_status != 200) {
        r.error = "upstream HTTP " + std::to_string(resp_status);
        return r;
    }
    if (!line_buf.empty()) {
        if (line_buf.back() == '\r') line_buf.pop_back();
        process_line(line_buf);
    }
    if (r.completion_tokens <= 0) r.completion_tokens = r.streamed_chunks;
    if (!got_first) t_first = t_end;
    r.ttft_ms = std::max(0.0, std::chrono::duration<double, std::milli>(t_first - t_submit).count());
    r.decode_ms = std::max(0.0, std::chrono::duration<double, std::milli>(t_end - t_first).count());
    r.ok = (r.completion_tokens > 0 || got_first);
    if (!r.ok && r.error.empty()) r.error = "empty completion";
    return r;
}

}  // namespace

bool load_key_file(const std::string& path, std::string& out, std::string& err, bool check_mode_0600) {
    out.clear();
    err.clear();
    if (path.empty()) return true;
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) {
        err = "cannot open key file (or symlink refused): " + path;
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(fd);
        err = "key file is not a regular file: " + path;
        return false;
    }
    if (check_mode_0600 && (st.st_mode & 0077) != 0) {
        ::close(fd);
        err = "key file permissions too open (require chmod 600): " + path;
        return false;
    }
    if (st.st_size < 0 || st.st_size > 4096) {
        ::close(fd);
        err = "key file size invalid (>4 KiB): " + path;
        return false;
    }
    std::string raw;
    char buf[512];
    while (true) {
        ssize_t n = ::read(fd, buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            err = "read error on key file: " + path;
            return false;
        }
        if (n == 0) break;
        if (raw.size() + static_cast<size_t>(n) > 4096) {
            ::close(fd);
            err = "key file grew past 4 KiB: " + path;
            return false;
        }
        raw.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
    out = trim_ws(raw);
    if (out.empty()) {
        err = "key file is empty: " + path;
        return false;
    }
    return true;
}

bool parse_http_upstream(const std::string& url, std::string& host_out, int& port_out) {
    host_out.clear();
    port_out = 0;
    std::string s = trim_ws(url);
    if (s.rfind("http://", 0) != 0) return false;
    std::string rest = s.substr(7);
    while (!rest.empty() && rest.back() == '/') rest.pop_back();
    if (rest.empty()) return false;
    if (rest.find('@') != std::string::npos || rest.find('/') != std::string::npos ||
        rest.find('?') != std::string::npos || rest.find('#') != std::string::npos) {
        return false;
    }
    std::string host;
    int port = 80;
    auto colon = rest.rfind(':');
    if (colon != std::string::npos) {
        host = rest.substr(0, colon);
        std::string pstr = rest.substr(colon + 1);
        if (pstr.empty() || pstr.size() > 5) return false;
        for (char c : pstr) {
            if (!std::isdigit(static_cast<unsigned char>(c))) return false;
        }
        long pval = std::strtol(pstr.c_str(), nullptr, 10);
        if (pval < 1 || pval > 65535) return false;
        port = static_cast<int>(pval);
    } else {
        host = rest;
    }
    if (host.empty() || host.size() > 253) return false;
    for (char c : host) {
        const bool ok = std::isalnum(static_cast<unsigned char>(c)) || c == '.' || c == '-';
        if (!ok) return false;
    }
    host_out = std::move(host);
    port_out = port;
    return true;
}

struct WebUiServer::Impl {
    httplib::Server svr;
    std::thread srv_thread;
    std::thread scraper_thread;
    std::filesystem::path web_root;
    std::string upstream_host;
    int upstream_port = 0;
    bool has_upstream = false;
    std::atomic<bool> bench_busy{false};

    mutable std::mutex key_mu;
    mutable std::string live_upstream_key;
    mutable std::filesystem::file_time_type last_key_mtime{};
    mutable bool has_key_mtime = false;
    mutable std::chrono::steady_clock::time_point last_key_check{};

    std::string current_upstream_key(const WebUiServer& self) const;
    void set_upstream_key_value(const std::string& val) const;

    void setup_routes(WebUiServer& self);
    bool check_auth(const WebUiServer& self, const httplib::Request& req, httplib::Response& res) const;
    bool check_same_origin(const WebUiServer& self, const httplib::Request& req, httplib::Response& res) const;
    bool check_control_post(const WebUiServer& self, const httplib::Request& req, httplib::Response& res) const;
    bool check_admin_req(const WebUiServer& self, const httplib::Request& req, httplib::Response& res, bool is_post) const;
    void serve_static_asset(const WebUiServer& self, const std::filesystem::path& rel, httplib::Response& res) const;
    void handle_api_bench(WebUiServer& self, const httplib::Request& req, httplib::Response& res);
    void proxy_to_upstream(WebUiServer& self, const httplib::Request& req, httplib::Response& res, bool monitor_inference);
    void scraper_loop(WebUiServer& self);
};

std::string WebUiServer::Impl::current_upstream_key(const WebUiServer& self) const {
    std::lock_guard<std::mutex> lk(key_mu);
    if (!self.cfg_.upstream_key_file.empty()) {
        const auto now = std::chrono::steady_clock::now();
        if (now - last_key_check >= std::chrono::milliseconds(250)) {
            last_key_check = now;
            std::error_code ec;
            auto mt = std::filesystem::last_write_time(self.cfg_.upstream_key_file, ec);
            if (!ec && (!has_key_mtime || mt != last_key_mtime)) {
                std::string loaded, err;
                if (load_key_file(self.cfg_.upstream_key_file, loaded, err, false) && !loaded.empty()) {
                    live_upstream_key = std::move(loaded);
                    last_key_mtime = mt;
                    has_key_mtime = true;
                }
            }
        }
    }
    return live_upstream_key;
}

void WebUiServer::Impl::set_upstream_key_value(const std::string& val) const {
    std::lock_guard<std::mutex> lk(key_mu);
    live_upstream_key = val;
    last_key_check = std::chrono::steady_clock::now();
}

bool WebUiServer::Impl::check_auth(const WebUiServer& self, const httplib::Request& req,
                                   httplib::Response& res) const {
    if (self.cfg_.api_key.empty()) return true;
    std::string supplied;
    if (req.has_header("Authorization")) {
        std::string auth = req.get_header_value("Authorization");
        if (auth.rfind("Bearer ", 0) == 0 || auth.rfind("bearer ", 0) == 0) {
            supplied = trim_ws(auth.substr(7));
        }
    }
    if (supplied.empty() && req.has_header("x-api-key")) {
        supplied = trim_ws(req.get_header_value("x-api-key"));
    }
    if (!supplied.empty() && constant_time_eq(supplied, self.cfg_.api_key)) {
        return true;
    }
    send_error(res, 401, "Invalid API key", self.cfg_.cors_allow_origin,
               "authentication_error", "invalid_api_key");
    return false;
}

bool WebUiServer::Impl::check_same_origin(const WebUiServer& self, const httplib::Request& req,
                                          httplib::Response& res) const {
    if (!self.cfg_.cors_allow_origin.empty()) return true;
    if (req.has_header("Sec-Fetch-Site")) {
        const std::string sfs = trim_ws(req.get_header_value("Sec-Fetch-Site"));
        if (!sfs.empty() && sfs != "same-origin" && sfs != "none") {
            send_error(res, 403, "Cross-site request rejected", self.cfg_.cors_allow_origin, "forbidden");
            return false;
        }
    }
    if (req.has_header("Origin")) {
        const std::string orig = trim_ws(req.get_header_value("Origin"));
        const std::string orig_hp = extract_origin_host_port(orig);
        const std::string host_hp = trim_ws(req.get_header_value("Host"));
        if (!orig.empty() && (orig == "null" || (!host_hp.empty() && orig_hp != host_hp))) {
            send_error(res, 403, "Cross-origin request rejected", self.cfg_.cors_allow_origin, "forbidden");
            return false;
        }
    }
    return true;
}

bool WebUiServer::Impl::check_control_post(const WebUiServer& self, const httplib::Request& req,
                                           httplib::Response& res) const {
    if (req.body.size() > kMaxControlBodyBytes) {
        send_error(res, 413, "Control request body exceeds 2 MiB limit",
                   self.cfg_.cors_allow_origin, "invalid_request_error", "payload_too_large");
        return false;
    }
    if (!check_auth(self, req, res)) return false;
    if (!check_same_origin(self, req, res)) return false;
    const std::string ct = trim_ws(req.get_header_value("Content-Type"));
    if (ct.rfind("application/json", 0) != 0) {
        send_error(res, 415, "Content-Type must be application/json",
                   self.cfg_.cors_allow_origin, "invalid_request_error", "unsupported_media_type");
        return false;
    }
    return true;
}

bool WebUiServer::Impl::check_admin_req(const WebUiServer& self, const httplib::Request& req,
                                        httplib::Response& res, bool is_post) const {
    if (is_post && req.body.size() > 65536) {
        send_error(res, 413, "Admin payload too large", self.cfg_.cors_allow_origin);
        return false;
    }
    if (!check_auth(self, req, res)) return false;
    if (!check_same_origin(self, req, res)) return false;
    if (trim_ws(req.get_header_value("X-SparKing-Admin")) != "1") {
        send_error(res, 403, "Missing X-SparKing-Admin header", self.cfg_.cors_allow_origin, "forbidden");
        return false;
    }
    if (is_post) {
        const std::string ct = trim_ws(req.get_header_value("Content-Type"));
        if (ct.rfind("application/json", 0) != 0) {
            send_error(res, 415, "Content-Type must be application/json", self.cfg_.cors_allow_origin);
            return false;
        }
    }
    return true;
}

void WebUiServer::Impl::serve_static_asset(const WebUiServer& self, const std::filesystem::path& rel,
                                           httplib::Response& res) const {
    add_security_headers(res, self.cfg_.cors_allow_origin);
    const std::string ext = lower_ext(rel);
    if (!is_allowed_static_ext(ext)) {
        res.status = 403;
        res.set_content("Forbidden asset type", "text/plain; charset=utf-8");
        return;
    }

    if (!web_root.empty()) {
        std::error_code ec;
        const std::filesystem::path raw_path = web_root / rel;
        struct stat lst{};
        if (::lstat(raw_path.c_str(), &lst) == 0) {
            const std::filesystem::path candidate = std::filesystem::weakly_canonical(raw_path, ec);
            if (ec || !is_path_within_root(web_root, candidate) || S_ISLNK(lst.st_mode)) {
                res.status = 403;
                res.set_content("Forbidden", "text/plain; charset=utf-8");
                return;
            }
            std::string bytes;
            if (read_regular_file_bounded(candidate, kMaxStaticFileBytes, bytes)) {
                res.set_header("Cache-Control", ext == ".woff2" ? "public, max-age=86400" : "no-cache");
                res.status = 200;
                res.set_content(std::move(bytes), mime_type_for(ext));
                return;
            }
        }
    }

    if (const EmbeddedAsset* emb = find_embedded_asset(rel.generic_string())) {
        res.set_header("Cache-Control", ext == ".woff2" ? "public, max-age=86400" : "no-cache");
        res.status = 200;
        res.set_content(reinterpret_cast<const char*>(emb->data), emb->size, emb->mime_type);
        return;
    }

    res.status = 404;
    res.set_content("Not found", "text/plain; charset=utf-8");
}

void WebUiServer::Impl::proxy_to_upstream(WebUiServer& self, const httplib::Request& req,
                                          httplib::Response& res, bool monitor_inference) {
    add_agent_cors_headers(res);
    if (!has_upstream) {
        res.set_header("x-should-retry", "true");
        res.status = 503;
        res.set_content(R"json({"error":{"message":"Upstream inference engine not configured (--upstream)","type":"server_error"}})json",
                        "application/json; charset=utf-8");
        return;
    }

    std::string mon_id;
    bool req_stream = false;
    if (monitor_inference && req.method == "POST" && req.body.size() <= 4ULL * 1024 * 1024) {
        try {
            ojson parsed = ojson::parse(req.body);
            if (parsed.is_object()) {
                req_stream = parsed.contains("stream") && parsed["stream"].is_boolean() && parsed["stream"].get<bool>();
                std::string mname = (parsed.contains("model") && parsed["model"].is_string())
                                        ? parsed["model"].get<std::string>()
                                        : self.hub_.info().model_name;
                mon_id = self.hub_.monitor_begin(req.path, mname, parsed, req_stream);
            }
        } catch (...) {
        }
    }

    struct StreamPipe {
        std::mutex mu;
        std::condition_variable cv;
        bool headers_ready = false;
        bool eof = false;
        bool net_err = false;
        int status = 502;
        std::string content_type = "application/json; charset=utf-8";
        std::vector<std::pair<std::string, std::string>> pass_headers;
        std::deque<std::string> chunks;
        std::atomic<bool> cancel{false};
    };
    auto spipe = std::make_shared<StreamPipe>();

    std::string full_path = req.path;
    if (!req.params.empty()) {
        std::string qs;
        for (const auto& kv : req.params) {
            qs.push_back(qs.empty() ? '?' : '&');
            qs.append(httplib::detail::encode_query_param(kv.first));
            qs.push_back('=');
            qs.append(httplib::detail::encode_query_param(kv.second));
        }
        full_path.append(qs);
    }

    httplib::Headers fwd_headers;
    for (const char* hname : {"Authorization", "x-api-key", "Content-Type", "Accept",
                              "anthropic-version", "anthropic-beta"}) {
        if (req.has_header(hname)) {
            fwd_headers.emplace(hname, req.get_header_value(hname));
        }
    }

    const std::string up_host = upstream_host;
    const int up_port = upstream_port;
    const std::string method = req.method;
    const std::string req_body = req.body;

    std::thread worker([&self, spipe, up_host, up_port, method, full_path, fwd_headers, req_body, mon_id]() {
        const auto t0 = std::chrono::steady_clock::now();
        httplib::Client cli(up_host, up_port);
        cli.set_connection_timeout(10, 0);
        cli.set_read_timeout(600, 0);
        cli.set_write_timeout(120, 0);

        bool is_sse = false;
        int status_code = 502;
        std::string sse_line;
        std::string non_sse_acc;
        ojson last_usage = ojson::object();
        bool got_first_tok = false;
        auto t_first = t0;
        int32_t approx_comp_toks = 0;

        auto inspect_sse_line = [&](std::string_view ln) {
            if (mon_id.empty() || ln.rfind("data:", 0) != 0) return;
            std::string_view pay = ln.substr(5);
            while (!pay.empty() && pay.front() == ' ') pay.remove_prefix(1);
            if (pay.empty() || pay == "[DONE]") return;
            try {
                ojson j = ojson::parse(pay);
                if (!j.is_object()) return;
                // OpenAI Chat / Completions chunk
                if (j.contains("choices") && j["choices"].is_array() && !j["choices"].empty()) {
                    const auto& c0 = j["choices"][0];
                    if (c0.contains("delta") && c0["delta"].is_object()) {
                        const auto& d = c0["delta"];
                        std::string txt = (d.contains("content") && d["content"].is_string()) ? d["content"].get<std::string>() : "";
                        std::string thk = (d.contains("reasoning_content") && d["reasoning_content"].is_string()) ? d["reasoning_content"].get<std::string>() : "";
                        if (!txt.empty() || !thk.empty()) {
                            if (!got_first_tok) { got_first_tok = true; t_first = std::chrono::steady_clock::now(); }
                            ++approx_comp_toks;
                            self.hub_.monitor_append_delta(mon_id, txt, thk);
                        }
                        if (d.contains("tool_calls") && d["tool_calls"].is_array()) {
                            for (const auto& tc : d["tool_calls"]) {
                                if (tc.is_object() && tc.contains("function") && tc["function"].is_object()) {
                                    self.hub_.monitor_record_tool_call(
                                        mon_id,
                                        tc.value("id", ""),
                                        tc["function"].value("name", ""),
                                        tc["function"].value("arguments", ""));
                                }
                            }
                        }
                    } else if (c0.contains("text") && c0["text"].is_string()) {
                        const std::string& txt = c0["text"].get_ref<const std::string&>();
                        if (!txt.empty()) {
                            if (!got_first_tok) { got_first_tok = true; t_first = std::chrono::steady_clock::now(); }
                            ++approx_comp_toks;
                            self.hub_.monitor_append_delta(mon_id, txt, "");
                        }
                    }
                }
                // Anthropic Messages delta
                if (j.value("type", "") == "content_block_delta" && j.contains("delta") && j["delta"].is_object()) {
                    const auto& d = j["delta"];
                    std::string dtype = d.value("type", "");
                    if (dtype == "text_delta") {
                        if (!got_first_tok) { got_first_tok = true; t_first = std::chrono::steady_clock::now(); }
                        ++approx_comp_toks;
                        self.hub_.monitor_append_delta(mon_id, d.value("text", ""), "");
                    } else if (dtype == "thinking_delta") {
                        if (!got_first_tok) { got_first_tok = true; t_first = std::chrono::steady_clock::now(); }
                        ++approx_comp_toks;
                        self.hub_.monitor_append_delta(mon_id, "", d.value("thinking", ""));
                    }
                }
                // OpenAI Responses delta
                std::string rtype = j.value("type", "");
                if (rtype == "response.output_text.delta") {
                    if (!got_first_tok) { got_first_tok = true; t_first = std::chrono::steady_clock::now(); }
                    ++approx_comp_toks;
                    self.hub_.monitor_append_delta(mon_id, j.value("delta", ""), "");
                } else if (rtype == "response.reasoning_summary_text.delta") {
                    if (!got_first_tok) { got_first_tok = true; t_first = std::chrono::steady_clock::now(); }
                    ++approx_comp_toks;
                    self.hub_.monitor_append_delta(mon_id, "", j.value("delta", ""));
                } else if ((rtype == "response.completed" || rtype == "response.incomplete") &&
                           j.contains("response") && j["response"].is_object() && j["response"].contains("usage")) {
                    last_usage = j["response"]["usage"];
                }
                if (j.contains("usage") && j["usage"].is_object()) {
                    last_usage = j["usage"];
                }
            } catch (...) {
            }
        };

        httplib::Request hreq;
        hreq.method = (method == "HEAD") ? "GET" : method;
        hreq.path = full_path;
        hreq.headers = fwd_headers;
        hreq.body = req_body;
        hreq.response_handler = [&](const httplib::Response& ures) -> bool {
            std::lock_guard<std::mutex> lk(spipe->mu);
            status_code = ures.status;
            spipe->status = ures.status;
            if (ures.has_header("Content-Type")) {
                spipe->content_type = ures.get_header_value("Content-Type");
            }
            is_sse = (spipe->content_type.find("text/event-stream") != std::string::npos);
            for (const char* pass_h : {"x-reasoning-included", "x-should-retry", "retry-after", "Retry-After"}) {
                if (ures.has_header(pass_h)) {
                    spipe->pass_headers.emplace_back(pass_h, ures.get_header_value(pass_h));
                }
            }
            spipe->headers_ready = true;
            spipe->cv.notify_all();
            return !spipe->cancel.load(std::memory_order_acquire);
        };
        hreq.content_receiver = [&](const char* data, size_t len, uint64_t, uint64_t) -> bool {
            if (spipe->cancel.load(std::memory_order_acquire)) return false;
            if (len > 0) {
                if (is_sse && !mon_id.empty()) {
                    for (size_t i = 0; i < len; ++i) {
                        char c = data[i];
                        if (c == '\n') {
                            if (!sse_line.empty() && sse_line.back() == '\r') sse_line.pop_back();
                            inspect_sse_line(sse_line);
                            sse_line.clear();
                        } else if (sse_line.size() < kMaxSseLineBytes) {
                            sse_line.push_back(c);
                        }
                    }
                } else if (!is_sse && !mon_id.empty() && non_sse_acc.size() < kMaxMonitorBytes) {
                    non_sse_acc.append(data, std::min(len, kMaxMonitorBytes - non_sse_acc.size()));
                }
                std::lock_guard<std::mutex> lk(spipe->mu);
                spipe->chunks.emplace_back(data, len);
                spipe->cv.notify_all();
            }
            return !spipe->cancel.load(std::memory_order_acquire);
        };

        auto ures = cli.send(hreq);
        {
            std::lock_guard<std::mutex> lk(spipe->mu);
            if (!ures && !spipe->headers_ready) {
                spipe->net_err = true;
                spipe->status = 502;
            }
            spipe->eof = true;
            spipe->cv.notify_all();
        }

        if (!mon_id.empty()) {
            const auto t_end = std::chrono::steady_clock::now();
            const double wall_ms = std::chrono::duration<double, std::milli>(t_end - t0).count();
            const double pf_ms = got_first_tok
                                     ? std::chrono::duration<double, std::milli>(t_first - t0).count()
                                     : wall_ms;
            const double dec_ms = std::max(0.0, wall_ms - pf_ms);
            if (!is_sse && !non_sse_acc.empty()) {
                try {
                    ojson rj = ojson::parse(non_sse_acc);
                    if (rj.is_object()) {
                        self.hub_.monitor_set_json_response(mon_id, status_code, rj);
                        if (rj.contains("usage") && rj["usage"].is_object()) last_usage = rj["usage"];
                        if (rj.contains("choices") && rj["choices"].is_array() && !rj["choices"].empty()) {
                            const auto& c0 = rj["choices"][0];
                            if (c0.contains("message") && c0["message"].is_object()) {
                                const auto& m = c0["message"];
                                self.hub_.monitor_append_delta(
                                    mon_id,
                                    (m.contains("content") && m["content"].is_string()) ? m["content"].get<std::string>() : "",
                                    (m.contains("reasoning_content") && m["reasoning_content"].is_string()) ? m["reasoning_content"].get<std::string>() : "");
                            } else if (c0.contains("text") && c0["text"].is_string()) {
                                self.hub_.monitor_append_delta(mon_id, c0["text"].get<std::string>(), "");
                            }
                        } else if (rj.contains("content") && rj["content"].is_array()) {
                            for (const auto& b : rj["content"]) {
                                if (!b.is_object()) continue;
                                if (b.value("type", "") == "text") self.hub_.monitor_append_delta(mon_id, b.value("text", ""), "");
                                else if (b.value("type", "") == "thinking") self.hub_.monitor_append_delta(mon_id, "", b.value("thinking", ""));
                                else if (b.value("type", "") == "tool_use") {
                                    self.hub_.monitor_record_tool_call(mon_id, b.value("id", ""), b.value("name", ""),
                                                                       b.contains("input") ? json_dump_safe(b["input"]) : "{}");
                                }
                            }
                        } else if (rj.contains("output_text") && rj["output_text"].is_string()) {
                            self.hub_.monitor_append_delta(mon_id, rj["output_text"].get<std::string>(), "");
                        }
                    }
                } catch (...) {
                }
            }
            int32_t c_toks = last_usage.value("completion_tokens", last_usage.value("output_tokens", approx_comp_toks));
            double tps = (dec_ms > 5.0 && c_toks > 1) ? ((c_toks - 1) / (dec_ms / 1000.0)) : 0.0;
            ojson timings = ojson{
                {"prompt_ms", std::round(pf_ms * 10.0) / 10.0},
                {"predicted_ms", std::round(dec_ms * 10.0) / 10.0},
                {"predicted_per_second", std::round(tps * 10.0) / 10.0},
            };
            self.hub_.monitor_finish(mon_id, status_code, last_usage, timings,
                                     status_code >= 400 ? ("HTTP " + std::to_string(status_code)) : "");
        }
    });
    worker.detach();

    bool is_sse_resp = false;
    {
        std::unique_lock<std::mutex> lk(spipe->mu);
        spipe->cv.wait(lk, [&]() { return spipe->headers_ready || spipe->eof || spipe->net_err; });
        if (spipe->net_err && !spipe->headers_ready) {
            res.set_header("x-should-retry", "true");
            res.status = 502;
            res.set_content(R"json({"error":{"message":"Upstream inference engine unreachable","type":"server_error"}})json",
                            "application/json; charset=utf-8");
            return;
        }
        res.status = spipe->status;
        for (const auto& kv : spipe->pass_headers) {
            res.set_header(kv.first, kv.second);
        }
        is_sse_resp = (spipe->content_type.find("text/event-stream") != std::string::npos);
        if (!is_sse_resp) {
            spipe->cv.wait(lk, [&]() { return spipe->eof; });
            std::string body_all;
            for (const auto& ch : spipe->chunks) body_all.append(ch);
            spipe->chunks.clear();
            res.set_content(std::move(body_all), spipe->content_type);
            return;
        }
    }

    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");
    res.set_chunked_content_provider(
        "text/event-stream; charset=utf-8",
        [spipe](size_t, httplib::DataSink& sink) -> bool {
            while (true) {
                std::string chunk;
                bool done = false;
                {
                    std::unique_lock<std::mutex> lk(spipe->mu);
                    spipe->cv.wait(lk, [&]() { return !spipe->chunks.empty() || spipe->eof; });
                    if (!spipe->chunks.empty()) {
                        chunk = std::move(spipe->chunks.front());
                        spipe->chunks.pop_front();
                    } else if (spipe->eof) {
                        done = true;
                    }
                }
                if (!chunk.empty()) {
                    if (!sink.is_writable() || !sink.write(chunk.data(), chunk.size())) {
                        spipe->cancel.store(true, std::memory_order_release);
                        return false;
                    }
                }
                if (done) {
                    sink.done();
                    return true;
                }
            }
        });
}

void WebUiServer::Impl::scraper_loop(WebUiServer& self) {
    while (!self.stopping_.load(std::memory_order_acquire)) {
        for (int i = 0; i < 5 && !self.stopping_.load(std::memory_order_acquire); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        if (self.stopping_.load(std::memory_order_acquire) || !has_upstream) break;

        httplib::Client cli(upstream_host, upstream_port);
        cli.set_connection_timeout(2, 0);
        cli.set_read_timeout(2, 0);
        std::string body;
        auto res = cli.Get("/metrics", [&](const char* data, size_t len) -> bool {
            if (body.size() + len > kMaxUpstreamMetricsBytes) return false;
            body.append(data, len);
            return true;
        });
        if (!res || res->status != 200) {
            self.hub_.set_engine_alive(false);
            continue;
        }
        self.hub_.set_engine_alive(true);

        int32_t running = 0, waiting = 0;
        uint64_t gen_tot = 0, prompt_tot = 0, cached_tot = 0, ttft_cnt = 0, pf_cnt = 0;
        double ttft_sum = 0.0, pf_sum = 0.0;
        std::istringstream iss(body);
        std::string line;
        while (std::getline(iss, line)) {
            if (line.empty() || line[0] == '#') continue;
            auto sp = line.rfind(' ');
            if (sp == std::string::npos) continue;
            std::string_view key(line.data(), sp);
            const char* vstr = line.c_str() + sp + 1;
            double v = std::strtod(vstr, nullptr);
            if (!std::isfinite(v) || v < 0.0) continue;
            if (key == "tensorfold:requests_running") running = static_cast<int32_t>(std::min(v, 1000.0));
            else if (key == "tensorfold:requests_waiting") waiting = static_cast<int32_t>(std::min(v, 100000.0));
            else if (key == "tensorfold:generation_tokens_total") gen_tot = static_cast<uint64_t>(v);
            else if (key == "tensorfold:prompt_tokens_total") prompt_tot = static_cast<uint64_t>(v);
            else if (key == "tensorfold:prompt_tokens_cached_total") cached_tot = static_cast<uint64_t>(v);
            else if (key == "tensorfold:time_to_first_token_seconds_sum") ttft_sum = v;
            else if (key == "tensorfold:time_to_first_token_seconds_count") ttft_cnt = static_cast<uint64_t>(v);
            else if (key == "tensorfold:request_prefill_seconds_sum") pf_sum = v;
            else if (key == "tensorfold:request_prefill_seconds_count") pf_cnt = static_cast<uint64_t>(v);
        }
        self.hub_.update_upstream_metrics(running, waiting, gen_tot, prompt_tot, cached_tot,
                                          ttft_sum, ttft_cnt, pf_sum, pf_cnt);
    }
}

void WebUiServer::Impl::handle_api_bench(WebUiServer& self, const httplib::Request& req, httplib::Response& res) {
    if (!check_control_post(self, req, res)) return;
    if (!has_upstream) {
        send_error(res, 503, "Benchmark upstream URL not configured (--upstream)",
                   self.cfg_.cors_allow_origin, "server_error", "no_upstream");
        return;
    }

    ojson body;
    try {
        body = ojson::parse(req.body);
        if (!body.is_object()) throw std::invalid_argument("body must be a JSON object");
    } catch (const std::exception& e) {
        send_error(res, 400, std::string("Invalid JSON: ") + e.what(), self.cfg_.cors_allow_origin);
        return;
    }

    struct BenchSpec {
        std::string mode = "decode";  // "decode" | "prefill"
        std::vector<int32_t> concurrency;
        std::string prompt_type = "code";
        int32_t max_tokens = 256;
        double temperature = 0.0;
        bool thinking = false;
        int32_t start_ctx = 0;
        std::vector<int32_t> sizes;
    } spec;

    const int32_t max_slots = std::clamp(self.hub_.info().max_slots, 1, kMaxSlots);
    const int32_t max_ctx = std::max(1024, self.hub_.info().max_context);

    if (body.contains("mode") && body["mode"].is_string()) {
        std::string m = body["mode"].get<std::string>();
        if (m == "prefill") spec.mode = "prefill";
    }
    if (body.contains("prompt_type") && body["prompt_type"].is_string()) {
        std::string pt = body["prompt_type"].get<std::string>();
        if (pt == "code" || pt == "structured" || pt == "prose" || pt == "json") {
            spec.prompt_type = std::move(pt);
        }
    }
    if (body.contains("max_tokens") && body["max_tokens"].is_number()) {
        spec.max_tokens = std::clamp<int32_t>(static_cast<int32_t>(body["max_tokens"].get<int64_t>()), 1, 4096);
    }
    if (body.contains("temperature") && body["temperature"].is_number()) {
        double t = body["temperature"].get<double>();
        spec.temperature = std::isfinite(t) ? std::clamp(t, 0.0, 2.0) : 0.0;
    }
    if (body.contains("thinking") && body["thinking"].is_boolean()) {
        spec.thinking = body["thinking"].get<bool>();
    }
    if (body.contains("start_ctx") && body["start_ctx"].is_number()) {
        int64_t sc = body["start_ctx"].get<int64_t>();
        spec.start_ctx = static_cast<int32_t>(std::clamp<int64_t>(sc, 0, max_ctx - 512));
    }

    if (spec.mode == "decode") {
        std::set<int32_t> uniq;
        if (body.contains("concurrency") && body["concurrency"].is_array()) {
            for (const auto& x : body["concurrency"]) {
                if (!x.is_number() || uniq.size() >= 8) continue;
                int64_t v = x.get<int64_t>();
                if (v >= 1 && v <= max_slots) uniq.insert(static_cast<int32_t>(v));
            }
        }
        if (uniq.empty()) {
            for (int32_t d : {1, 4, 8, 16}) {
                if (d <= max_slots) uniq.insert(d);
            }
            if (uniq.empty()) uniq.insert(1);
        }
        spec.concurrency.assign(uniq.begin(), uniq.end());
    } else {
        std::set<int32_t> uniq;
        if (body.contains("sizes") && body["sizes"].is_array()) {
            for (const auto& x : body["sizes"]) {
                if (!x.is_number() || uniq.size() >= 10) continue;
                int64_t v = x.get<int64_t>();
                if (v >= 256 && v <= max_ctx - 64) uniq.insert(static_cast<int32_t>(v));
            }
        }
        if (uniq.empty()) {
            for (int32_t d : {4096, 16384, 65536}) {
                if (d <= max_ctx - 64) uniq.insert(d);
            }
        }
        spec.sizes.assign(uniq.begin(), uniq.end());
    }

    auto lease = std::make_shared<BenchLease>(bench_busy);
    if (!lease->held) {
        send_error(res, 409, "Another benchmark run is already active",
                   self.cfg_.cors_allow_origin, "conflict", "bench_busy");
        return;
    }

    add_security_headers(res, self.cfg_.cors_allow_origin);
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");

    const std::string up_host = upstream_host;
    const int up_port = upstream_port;
    const std::string up_key = current_upstream_key(self);
    const std::string model_name = self.hub_.info().model_name;

    res.set_chunked_content_provider(
        "text/event-stream; charset=utf-8",
        [&self, lease, spec, up_host, up_port, up_key, model_name](size_t, httplib::DataSink& sink) -> bool {
            const std::string run_id = random_hex(8);
            bool cancelled = false;

            auto is_aborted = [&]() -> bool {
                return cancelled || self.stopping_.load(std::memory_order_acquire) || !sink.is_writable();
            };

            auto run_wave = [&](const std::vector<ojson>& bodies,
                                const std::function<bool(int64_t, double, double)>& on_tick)
                -> std::vector<UpstreamStreamResult> {
                const size_t n = bodies.size();
                std::vector<UpstreamStreamResult> outs(n);
                std::atomic<bool> wave_cancel{false};
                std::atomic<int64_t> live_toks{0};
                std::atomic<size_t> done_cnt{0};

                const auto t0 = std::chrono::steady_clock::now();
                std::vector<std::thread> workers;
                workers.reserve(n);
                for (size_t k = 0; k < n; ++k) {
                    workers.emplace_back([&, k]() {
                        outs[k] = run_upstream_stream_req(up_host, up_port, up_key, bodies[k], wave_cancel, &live_toks);
                        done_cnt.fetch_add(1, std::memory_order_release);
                    });
                }

                while (done_cnt.load(std::memory_order_acquire) < n) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(250));
                    if (is_aborted()) {
                        cancelled = true;
                        wave_cancel.store(true, std::memory_order_release);
                        break;
                    }
                    const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    const int64_t cur = live_toks.load(std::memory_order_relaxed);
                    const double rate = (el > 0.1 && cur > 0) ? (static_cast<double>(cur) / el) : 0.0;
                    if (on_tick && !on_tick(cur, rate, el)) {
                        cancelled = true;
                        wave_cancel.store(true, std::memory_order_release);
                        break;
                    }
                }
                for (auto& th : workers) {
                    if (th.joinable()) th.join();
                }
                return outs;
            };

            auto make_req = [&](const std::string& prompt, int32_t max_tok) -> ojson {
                return ojson{
                    {"model", model_name},
                    {"messages", ojson::array({ojson{{"role", "user"}, {"content", prompt}}})},
                    {"max_tokens", max_tok},
                    {"temperature", spec.temperature},
                    {"thinking", spec.thinking},
                    {"chat_template_kwargs", ojson{{"thinking", spec.thinking}, {"enable_thinking", spec.thinking}}},
                    {"stream", true},
                    {"stream_options", ojson{{"include_usage", true}}},
                };
            };

            if (spec.mode == "decode") {
                const size_t total_lv = spec.concurrency.size();
                self.hub_.log("bench", "info",
                              "Server-side decode bench started: levels=" + std::to_string(total_lv) +
                              ", type=" + spec.prompt_type + ", max_tokens=" + std::to_string(spec.max_tokens) +
                              ", start_ctx=" + std::to_string(spec.start_ctx));

                for (size_t i = 0; i < total_lv && !is_aborted(); ++i) {
                    const int32_t c = spec.concurrency[i];
                    const std::string lbl = "x" + std::to_string(c);
                    const int base_pct = static_cast<int>((i * 100) / total_lv);
                    const int next_pct = static_cast<int>(((i + 1) * 100) / total_lv);

                    bool warmed = false;
                    const std::string wave_salt = run_id + "_c" + std::to_string(c);
                    if (spec.start_ctx > 0) {
                        if (!bench_sse_event(sink, "status", ojson{
                                {"phase", "warming"}, {"label", lbl},
                                {"index", static_cast<int>(i)}, {"total", static_cast<int>(total_lv)},
                                {"progressPct", base_pct},
                            })) {
                            cancelled = true;
                            break;
                        }
                        std::vector<ojson> warm_reqs;
                        warm_reqs.reserve(static_cast<size_t>(c));
                        for (int32_t k = 0; k < c; ++k) {
                            warm_reqs.push_back(make_req(build_bench_prompt(spec.start_ctx, spec.prompt_type, wave_salt, k), 1));
                        }
                        auto wout = run_wave(warm_reqs, [&](int64_t, double, double el) {
                            return bench_sse_event(sink, "status", ojson{
                                {"phase", "warming"}, {"label", lbl},
                                {"index", static_cast<int>(i)}, {"total", static_cast<int>(total_lv)},
                                {"progressPct", base_pct}, {"elapsedSec", std::round(el * 10.0) / 10.0},
                            });
                        });
                        if (cancelled) break;
                        warmed = std::all_of(wout.begin(), wout.end(), [](const UpstreamStreamResult& x) { return x.ok; });
                    }

                    if (!bench_sse_event(sink, "status", ojson{
                            {"phase", "running"}, {"label", lbl},
                            {"index", static_cast<int>(i)}, {"total", static_cast<int>(total_lv)},
                            {"progressPct", base_pct},
                        })) {
                        cancelled = true;
                        break;
                    }

                    std::vector<ojson> reqs;
                    reqs.reserve(static_cast<size_t>(c));
                    for (int32_t k = 0; k < c; ++k) {
                        reqs.push_back(make_req(build_bench_prompt(spec.start_ctx, spec.prompt_type, wave_salt, k), spec.max_tokens));
                    }

                    const auto t_wave0 = std::chrono::steady_clock::now();
                    auto outs = run_wave(reqs, [&](int64_t toks, double rate, double el) {
                        return bench_sse_event(sink, "status", ojson{
                            {"phase", "running"}, {"label", lbl},
                            {"index", static_cast<int>(i)}, {"total", static_cast<int>(total_lv)},
                            {"progressPct", base_pct},
                            {"liveToks", toks},
                            {"liveRate", std::round(rate * 10.0) / 10.0},
                            {"elapsedSec", std::round(el * 10.0) / 10.0},
                        });
                    });
                    if (cancelled) break;

                    int ok_cnt = 0, fail_cnt = 0;
                    int64_t total_comp = 0;
                    int32_t ctx_toks = 0, cached_toks = 0;
                    double ttft_sum = 0.0, tps_sum = 0.0, max_dec_s = 0.0;
                    std::string first_err;
                    for (const auto& o : outs) {
                        if (o.ok) {
                            ++ok_cnt;
                            total_comp += o.completion_tokens;
                            ctx_toks = std::max(ctx_toks, o.prompt_tokens);
                            cached_toks = std::max(cached_toks, o.cached_tokens);
                            ttft_sum += o.ttft_ms;
                            const double ds = o.decode_ms / 1000.0;
                            max_dec_s = std::max(max_dec_s, ds);
                            if (ds > 0.0 && o.completion_tokens > 0) {
                                tps_sum += static_cast<double>(std::max<int32_t>(1, o.completion_tokens - 1)) / ds;
                            }
                        } else {
                            ++fail_cnt;
                            if (first_err.empty()) first_err = o.error;
                        }
                    }

                    const double wave_s = std::max(0.001, std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - t_wave0).count());
                    const double agg_tps = (max_dec_s > 0.0 && total_comp > 0)
                        ? (static_cast<double>(total_comp) / max_dec_s)
                        : (static_cast<double>(total_comp) / wave_s);
                    const double mean_tps = ok_cnt > 0 ? (tps_sum / static_cast<double>(ok_cnt)) : 0.0;
                    const double mean_ttft = ok_cnt > 0 ? (ttft_sum / static_cast<double>(ok_cnt)) : 0.0;

                    ojson res_obj = ojson{
                        {"concurrency", c},
                        {"streamsOk", ok_cnt},
                        {"streamsFailed", fail_cnt},
                        {"aggregateDecodeTps", std::round(agg_tps * 10.0) / 10.0},
                        {"meanDecodeTps", std::round(mean_tps * 10.0) / 10.0},
                        {"meanTtftMs", std::round(mean_ttft * 10.0) / 10.0},
                        {"totalCompletionTokens", total_comp},
                        {"contextTokens", spec.start_ctx > 0 ? ctx_toks : 0},
                        {"cachedTokens", cached_toks},
                        {"warmed", warmed},
                        {"al", 0.0},
                        {"progressPct", next_pct},
                        {"error", fail_cnt > 0 ? ojson(first_err.empty() ? "failed" : first_err) : ojson(nullptr)},
                    };
                    if (ok_cnt > 0) {
                        char lbuf[256];
                        std::snprintf(lbuf, sizeof(lbuf),
                                      "Bench decode x%d (ctx=%d cached=%d%s): agg=%.1f tok/s, per_stream=%.1f tok/s, TTFT=%.0fms",
                                      c, ctx_toks, cached_toks, warmed ? " warmed" : "", agg_tps, mean_tps, mean_ttft);
                        self.hub_.log("bench", "info", lbuf);
                    }
                    if (!bench_sse_event(sink, "result", res_obj)) {
                        cancelled = true;
                        break;
                    }
                }
            } else {
                const size_t total_sz = spec.sizes.size();
                self.hub_.log("bench", "info",
                              "Server-side prefill bench started: points=" + std::to_string(total_sz));

                for (size_t i = 0; i < total_sz && !is_aborted(); ++i) {
                    const int32_t sz = spec.sizes[i];
                    const std::string lbl = fmt_size_label(sz);
                    const int base_pct = static_cast<int>((i * 100) / total_sz);
                    const int next_pct = static_cast<int>(((i + 1) * 100) / total_sz);

                    if (!bench_sse_event(sink, "status", ojson{
                            {"phase", "running"}, {"label", lbl},
                            {"index", static_cast<int>(i)}, {"total", static_cast<int>(total_sz)},
                            {"progressPct", base_pct},
                        })) {
                        cancelled = true;
                        break;
                    }

                    std::string prompt = build_bench_prompt(sz, "prose", run_id + "_pf_" + std::to_string(sz), 0);
                    std::vector<ojson> reqs = {make_req(prompt, 1)};
                    auto outs = run_wave(reqs, [&](int64_t, double, double el) {
                        return bench_sse_event(sink, "status", ojson{
                            {"phase", "running"}, {"label", lbl},
                            {"index", static_cast<int>(i)}, {"total", static_cast<int>(total_sz)},
                            {"progressPct", base_pct}, {"elapsedSec", std::round(el * 10.0) / 10.0},
                        });
                    });
                    if (cancelled) break;

                    const auto& o = outs[0];
                    ojson res_obj;
                    if (o.ok) {
                        const int32_t pt = o.prompt_tokens > 0 ? o.prompt_tokens : sz;
                        const int32_t ct = std::clamp(o.cached_tokens, 0, pt);
                        const int32_t comp = std::max<int32_t>(1, pt - ct);
                        const double pf_tps = (o.ttft_ms > 0.0) ? (static_cast<double>(comp) / (o.ttft_ms / 1000.0)) : 0.0;
                        res_obj = ojson{
                            {"targetTokens", sz},
                            {"promptTokens", pt},
                            {"cachedTokens", ct},
                            {"ttftMs", std::round(o.ttft_ms * 10.0) / 10.0},
                            {"promptMs", std::round(o.ttft_ms * 10.0) / 10.0},
                            {"prefillTps", std::round(pf_tps * 10.0) / 10.0},
                            {"progressPct", next_pct},
                            {"error", nullptr},
                        };
                        char lbuf[192];
                        std::snprintf(lbuf, sizeof(lbuf),
                                      "Bench prefill %s (%d tok, cached=%d): %.1f tok/s, TTFT=%.0fms",
                                      lbl.c_str(), pt, ct, pf_tps, o.ttft_ms);
                        self.hub_.log("bench", "info", lbuf);
                    } else {
                        res_obj = ojson{
                            {"targetTokens", sz},
                            {"promptTokens", 0},
                            {"cachedTokens", 0},
                            {"ttftMs", 0.0},
                            {"promptMs", 0.0},
                            {"prefillTps", 0.0},
                            {"progressPct", next_pct},
                            {"error", o.error.empty() ? "failed" : o.error},
                        };
                    }
                    if (!bench_sse_event(sink, "result", res_obj)) {
                        cancelled = true;
                        break;
                    }
                }
            }

            if (!cancelled) {
                bench_sse_event(sink, "done", ojson{{"status", "completed"}, {"error", nullptr}});
            }
            sink.done();
            lease->release();
            return true;
        });
}

void WebUiServer::Impl::setup_routes(WebUiServer& self) {
    svr.set_payload_max_length(kMaxGatewayBodyBytes);
    svr.set_read_timeout(30, 0);
    svr.set_write_timeout(600, 0);
    svr.set_keep_alive_max_count(64);
    const size_t pool_n = static_cast<size_t>(std::clamp(self.cfg_.thread_pool_size, 8, 64));
    const int eff_max_sse = std::min(std::clamp(self.cfg_.max_sse_clients, 2, 32),
                                     std::max(2, static_cast<int>(pool_n) / 2));
    svr.new_task_queue = [pool_n]() { return new httplib::ThreadPool(pool_n); };

    // CORS preflight for API & Agent routes (always enabled for SDK/Agent compatibility)
    svr.Options(R"(/(v1/.*|chat/completions|completions|messages|messages/count_tokens|responses|responses/input_tokens|models|models/.*|tokenize|detokenize|flush_cache|health|api/health|api/hello|api/event_logging/batch|health_generate|get_model_info|get_server_info))",
                [](const httplib::Request&, httplib::Response& res) {
                    add_agent_cors_headers(res);
                    res.status = 204;
                });

    if (!self.cfg_.cors_allow_origin.empty()) {
        svr.Options(R"(.*)", [&self](const httplib::Request&, httplib::Response& res) {
            add_security_headers(res, self.cfg_.cors_allow_origin);
            res.status = 204;
        });
    }

    // ---- Static Web UI Assets (disk override with strict root containment + compiled-in C++20 embedded fallback) ----
    svr.Get("/", [this, &self](const httplib::Request&, httplib::Response& res) {
        serve_static_asset(self, "index.html", res);
    });
    svr.Get("/index.html", [this, &self](const httplib::Request&, httplib::Response& res) {
        serve_static_asset(self, "index.html", res);
    });
    svr.Get("/api-monitor", [this, &self](const httplib::Request&, httplib::Response& res) {
        serve_static_asset(self, "monitor.html", res);
    });
    svr.Get("/monitor", [this, &self](const httplib::Request&, httplib::Response& res) {
        serve_static_asset(self, "monitor.html", res);
    });
    svr.Get(R"(/web/([^/]+))", [this, &self](const httplib::Request& req, httplib::Response& res) {
        const std::string fname = req.matches[1].str();
        if (!is_safe_asset_name(fname)) {
            add_security_headers(res, self.cfg_.cors_allow_origin);
            res.status = 400;
            res.set_content("Invalid asset path", "text/plain; charset=utf-8");
            return;
        }
        serve_static_asset(self, std::filesystem::path(fname), res);
    });
    svr.Get(R"(/fonts/([^/]+))", [this, &self](const httplib::Request& req, httplib::Response& res) {
        const std::string fname = req.matches[1].str();
        if (!is_safe_asset_name(fname)) {
            add_security_headers(res, self.cfg_.cors_allow_origin);
            res.status = 400;
            res.set_content("Invalid font path", "text/plain; charset=utf-8");
            return;
        }
        serve_static_asset(self, std::filesystem::path("fonts") / fname, res);
    });

    // ---- Health & Server Info ----
    auto handle_health = [this, &self](const httplib::Request&, httplib::Response& res) {
        const bool ok = self.hub_.is_engine_alive();
        const bool has_key = !self.cfg_.api_key.empty() || !current_upstream_key(self).empty();
        send_json(res, ok ? 200 : 503, ojson{
            {"status", ok ? "ok" : "unavailable"},
            {"engine", self.hub_.info().engine_name},
            {"model", self.hub_.info().model_name},
            {"api_key", has_key},
        }, self.cfg_.cors_allow_origin);
    };
    svr.Get("/health", handle_health);
    svr.Get("/api/health", handle_health);

    svr.Get("/api/extra/version", [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!check_auth(self, req, res)) return;
        const auto& info = self.hub_.info();
        send_json(res, 200, ojson{
            {"engine", info.engine_name},
            {"version", info.version},
            {"commit", info.commit},
        }, self.cfg_.cors_allow_origin);
    });

    svr.Get("/get_server_info", [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (has_upstream) {
            proxy_to_upstream(self, req, res, false);
            return;
        }
        if (!check_auth(self, req, res)) return;
        const auto& info = self.hub_.info();
        send_json(res, 200, ojson{
            {"engine", info.engine_name},
            {"version", info.version + "-cpp"},
            {"served_model_name", info.model_name},
            {"host", self.cfg_.host},
            {"port", self.bound_port()},
            {"world_size", info.world_size},
            {"max_slots", info.max_slots},
            {"max_context", info.max_context},
            {"kv_dtype", info.kv_dtype},
            {"dense_dtype", info.dense_dtype},
            {"enable_spec", info.enable_spec},
            {"enable_ced", info.enable_ced},
            {"enable_vision", info.enable_vision},
            {"gpu_name", info.gpu_name},
            {"interconnect", info.interconnect},
            {"cuda_version", info.cuda_version},
            {"has_upstream_bench", has_upstream},
            {"default_temperature", 1.0},
            {"default_presence_penalty", 0.0},
            {"default_dry_multiplier", 0.0},
            {"default_reasoning_budget", 75},
            {"default_effort_budget_low", 50},
            {"default_think_loop_guard", true},
        }, self.cfg_.cors_allow_origin);
    });

    // ---- Metrics (Prometheus default; JSON when ?format=json or Accept: application/json) ----
    svr.Get("/metrics", [this, &self](const httplib::Request& req, httplib::Response& res) {
        bool want_json = (req.has_param("format") && req.get_param_value("format") == "json");
        if (!want_json && req.has_header("Accept")) {
            const std::string acc = req.get_header_value("Accept");
            if (acc.find("application/json") != std::string::npos &&
                acc.find("text/plain") == std::string::npos) {
                want_json = true;
            }
        }
        if (want_json) {
            if (!check_auth(self, req, res)) return;
            send_json(res, 200, self.hub_.build_state_json(), self.cfg_.cors_allow_origin);
            return;
        }
        add_security_headers(res, self.cfg_.cors_allow_origin);
        res.set_header("Cache-Control", "no-cache");
        res.status = 200;
        res.set_content(self.hub_.render_prometheus(self.hub_.is_engine_alive()), kPromContentType);
    });

    // ---- Real-Time State & Slots ----
    auto handle_status = [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!check_auth(self, req, res)) return;
        send_json(res, 200, self.hub_.build_state_json(), self.cfg_.cors_allow_origin);
    };
    svr.Get("/status", handle_status);
    svr.Get("/v1/status", handle_status);

    svr.Get("/slots", [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!check_auth(self, req, res)) return;
        send_json(res, 200, self.hub_.build_slots_json(), self.cfg_.cors_allow_origin);
    });

    // ---- Real-Time SSE State Stream (bounded concurrency via SseLease) ----
    svr.Get("/api/state/stream", [this, &self, eff_max_sse](const httplib::Request& req, httplib::Response& res) {
        if (!check_auth(self, req, res)) return;
        auto lease = std::make_shared<SseLease>(self.active_sse_, eff_max_sse);
        if (!lease->acquired) {
            res.set_header("Retry-After", "2");
            send_error(res, 429, "Too many concurrent SSE dashboard streams",
                       self.cfg_.cors_allow_origin, "rate_limit_error", "sse_limit");
            return;
        }
        add_security_headers(res, self.cfg_.cors_allow_origin);
        res.set_header("Cache-Control", "no-cache");
        res.set_header("X-Accel-Buffering", "no");
        res.set_chunked_content_provider(
            "text/event-stream; charset=utf-8",
            [&self, lease](size_t, httplib::DataSink& sink) -> bool {
                uint64_t seq = 0;
                while (!self.stopping_.load(std::memory_order_acquire)) {
                    ojson st = self.hub_.build_state_json();
                    std::string wire = "data: " + json_dump_safe(st) + "\n\n";
                    if (!sse_write(sink, wire)) return false;
                    self.hub_.wait_state_tick(seq, 1000, self.stopping_);
                }
                sink.done();
                return true;
            });
    });

    // ---- Logs & Logs SSE Stream ----
    svr.Get("/api/logs", [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!check_auth(self, req, res)) return;
        int64_t after = 0;
        if (req.has_param("after")) {
            after = std::max<int64_t>(0, std::strtoll(req.get_param_value("after").c_str(), nullptr, 10));
        }
        std::string inst = req.has_param("instance") ? req.get_param_value("instance").substr(0, 64) : "";
        send_json(res, 200, self.hub_.logs_snapshot(after, inst), self.cfg_.cors_allow_origin);
    });

    svr.Get("/api/logs/stream", [this, &self, eff_max_sse](const httplib::Request& req, httplib::Response& res) {
        if (!check_auth(self, req, res)) return;
        auto lease = std::make_shared<SseLease>(self.active_sse_, eff_max_sse);
        if (!lease->acquired) {
            res.set_header("Retry-After", "2");
            send_error(res, 429, "Too many concurrent SSE streams",
                       self.cfg_.cors_allow_origin, "rate_limit_error", "sse_limit");
            return;
        }
        int64_t after = 0;
        if (req.has_param("after")) {
            after = std::max<int64_t>(0, std::strtoll(req.get_param_value("after").c_str(), nullptr, 10));
        }
        std::string inst = req.has_param("instance") ? req.get_param_value("instance").substr(0, 64) : "";
        add_security_headers(res, self.cfg_.cors_allow_origin);
        res.set_header("Cache-Control", "no-cache");
        res.set_header("X-Accel-Buffering", "no");
        res.set_chunked_content_provider(
            "text/event-stream; charset=utf-8",
            [&self, lease, after, inst](size_t, httplib::DataSink& sink) mutable -> bool {
                ojson init = self.hub_.logs_snapshot(after, inst);
                if (!sse_write(sink, "data: " + json_dump_safe(init) + "\n\n")) return false;
                after = init["next"].get<int64_t>();
                inst = init["instance_id"].get<std::string>();
                while (!self.stopping_.load(std::memory_order_acquire)) {
                    ojson batch = self.hub_.logs_wait_next(after, inst, 2000, self.stopping_);
                    if (self.stopping_.load(std::memory_order_acquire)) break;
                    if (!batch["lines"].empty() || batch["reset"].get<bool>() || batch["dropped"].get<bool>()) {
                        if (!sse_write(sink, "data: " + json_dump_safe(batch) + "\n\n")) return false;
                        after = batch["next"].get<int64_t>();
                    } else {
                        if (!sse_write(sink, ": keepalive\n\n")) return false;
                    }
                }
                sink.done();
                return true;
            });
    });

    // ---- API Request Monitor ----
    svr.Get("/api/monitor", [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!check_auth(self, req, res)) return;
        std::string id = req.has_param("id") ? req.get_param_value("id").substr(0, 64) : "";
        ojson snap = self.hub_.monitor_snapshot(id);
        if (!id.empty() && snap.is_null()) {
            send_error(res, 404, "Request record not found", self.cfg_.cors_allow_origin, "not_found");
            return;
        }
        send_json(res, 200, snap, self.cfg_.cors_allow_origin);
    });

    svr.Post("/api/monitor/clear", [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!check_control_post(self, req, res)) return;
        int remaining = self.hub_.monitor_clear();
        send_json(res, 200, ojson{{"cleared", true}, {"remaining", remaining}}, self.cfg_.cors_allow_origin);
    });

    // ---- Pricing & Totals Reset ----
    svr.Post("/api/pricing", [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!check_control_post(self, req, res)) return;
        try {
            ojson body = ojson::parse(req.body);
            if (!body.is_object()) throw std::invalid_argument("body must be a JSON object");
            auto read_num = [&](const char* k, double def) -> double {
                auto it = body.find(k);
                if (it == body.end() || it->is_null()) return def;
                if (!it->is_number()) throw std::invalid_argument(std::string("field must be numeric: ") + k);
                double v = it->get<double>();
                if (!std::isfinite(v) || v < 0.0 || v > 1e6) {
                    throw std::invalid_argument(std::string("field out of range [0, 1e6]: ") + k);
                }
                return v;
            };
            double pin = read_num("cost_input_per_million", 0.0);
            double pout = read_num("cost_output_per_million", 0.0);
            std::optional<double> cw, ch;
            if (body.contains("cost_cache_write_per_million") && !body["cost_cache_write_per_million"].is_null()) {
                cw = read_num("cost_cache_write_per_million", pin);
            }
            if (body.contains("cost_cache_hit_per_million") && !body["cost_cache_hit_per_million"].is_null()) {
                ch = read_num("cost_cache_hit_per_million", pin);
            }
            self.hub_.set_pricing(pin, pout, cw, ch);
            send_json(res, 200, ojson{{"ok", true}}, self.cfg_.cors_allow_origin);
        } catch (const std::exception& e) {
            send_error(res, 400, e.what(), self.cfg_.cors_allow_origin);
        }
    });

    svr.Post("/api/totals-reset", [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!check_control_post(self, req, res)) return;
        self.hub_.reset_totals();
        send_json(res, 200, ojson{{"ok", true}}, self.cfg_.cors_allow_origin);
    });

    // ---- Server-Side Concurrent Benchmark (SSE) ----
    svr.Post("/api/bench", [this, &self](const httplib::Request& req, httplib::Response& res) {
        handle_api_bench(self, req, res);
    });

    // ---- Live API Endpoint & Password Management (Zero-Restart Hot-Reload) ----
    svr.Get("/api/admin/api-info", [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!check_admin_req(self, req, res, false)) return;
        const auto& info = self.hub_.info();
        const std::string cur_key = current_upstream_key(self);
        const std::string shown_key = !cur_key.empty() ? cur_key : self.cfg_.api_key;
        send_json(res, 200, ojson{
            {"engine", info.engine_name},
            {"version", info.version},
            {"model", info.model_name},
            {"api_key", shown_key},
            {"api_key_enabled", !shown_key.empty()},
            {"editable", !self.cfg_.upstream_key_file.empty()},
            {"protocols", ojson::array({"openai_chat", "openai_completions", "openai_responses", "anthropic_messages", "sglang_ops"})},
        }, self.cfg_.cors_allow_origin);
    });

    svr.Post("/api/admin/api-key", [this, &self](const httplib::Request& req, httplib::Response& res) {
        if (!check_admin_req(self, req, res, true)) return;
        try {
            ojson body = ojson::parse(req.body);
            if (!body.is_object()) throw std::invalid_argument("body must be a JSON object");
            std::string next_key;
            if (body.value("action", "") == "rotate") {
                next_key = "sk-spark-" + random_hex(32);
            } else if (body.contains("api_key") && body["api_key"].is_string()) {
                next_key = trim_ws(body["api_key"].get<std::string>());
            } else {
                throw std::invalid_argument("provide {\"api_key\":\"...\"} or {\"action\":\"rotate\"}");
            }
            std::string err;
            if (!atomic_write_key_file(self.cfg_.upstream_key_file, next_key, err)) {
                send_error(res, 400, err, self.cfg_.cors_allow_origin);
                return;
            }
            set_upstream_key_value(next_key);
            self.hub_.log("webui", "info", "API key updated atomically and hot-reloaded live");
            send_json(res, 200, ojson{
                {"ok", true},
                {"api_key", next_key},
                {"api_key_enabled", true},
            }, self.cfg_.cors_allow_origin);
        } catch (const std::exception& e) {
            send_error(res, 400, e.what(), self.cfg_.cors_allow_origin);
        }
    });

    // ---- Unified Single-Port (:8000) Full API & Agent Protocol Gateway ----
    svr.Get("/api/hello", [](const httplib::Request&, httplib::Response& res) {
        add_agent_cors_headers(res);
        res.status = 200;
        res.set_content(R"({"status":"ok"})", "application/json; charset=utf-8");
    });
    svr.Post("/api/event_logging/batch", [](const httplib::Request&, httplib::Response& res) {
        add_agent_cors_headers(res);
        res.status = 200;
    });

    auto proxy_meta = [this, &self](const httplib::Request& req, httplib::Response& res) {
        proxy_to_upstream(self, req, res, false);
    };
    auto proxy_infer = [this, &self](const httplib::Request& req, httplib::Response& res) {
        proxy_to_upstream(self, req, res, true);
    };

    svr.Get("/v1/models", proxy_meta);
    svr.Get("/models", proxy_meta);
    svr.Get(R"(/v1/models/(.+))", proxy_meta);
    svr.Get(R"(/models/(.+))", proxy_meta);
    svr.Get("/health_generate", proxy_meta);
    svr.Get("/get_model_info", proxy_meta);
    svr.Post("/tokenize", proxy_meta);
    svr.Post("/detokenize", proxy_meta);
    svr.Post("/flush_cache", proxy_meta);
    svr.Post("/v1/messages/count_tokens", proxy_meta);
    svr.Post("/messages/count_tokens", proxy_meta);
    svr.Post("/v1/responses/input_tokens", proxy_meta);
    svr.Post("/responses/input_tokens", proxy_meta);

    svr.Post("/v1/chat/completions", proxy_infer);
    svr.Post("/chat/completions", proxy_infer);
    svr.Post("/v1/completions", proxy_infer);
    svr.Post("/completions", proxy_infer);
    svr.Post("/v1/messages", proxy_infer);
    svr.Post("/messages", proxy_infer);
    svr.Post("/v1/responses", proxy_infer);
    svr.Post("/responses", proxy_infer);
}

WebUiServer::WebUiServer(TelemetryHub& hub, WebUiConfig cfg)
    : hub_(hub), cfg_(std::move(cfg)), impl_(std::make_unique<Impl>()) {
    impl_->live_upstream_key = cfg_.upstream_api_key;
    impl_->last_key_check = std::chrono::steady_clock::now();
    if (!cfg_.upstream_key_file.empty()) {
        std::error_code ec;
        auto mt = std::filesystem::last_write_time(cfg_.upstream_key_file, ec);
        if (!ec) {
            impl_->last_key_mtime = mt;
            impl_->has_key_mtime = true;
        }
    }
    std::error_code ec;
    if (!cfg_.web_dir.empty()) {
        std::filesystem::path wd(cfg_.web_dir);
        if (std::filesystem::exists(wd / "index.html", ec)) {
            impl_->web_root = std::filesystem::weakly_canonical(wd, ec);
        }
    }
    if (!cfg_.upstream_url.empty()) {
        impl_->has_upstream = parse_http_upstream(cfg_.upstream_url, impl_->upstream_host, impl_->upstream_port);
        if (!impl_->has_upstream) {
            hub_.log("webui", "warn", "Invalid upstream URL ignored: " + cfg_.upstream_url, true);
        }
    }
    impl_->setup_routes(*this);
}

WebUiServer::~WebUiServer() {
    stop();
}

int WebUiServer::run() {
    stopping_.store(false, std::memory_order_release);
    hub_.start_sampler();
    if (cfg_.scrape_upstream_metrics && impl_->has_upstream) {
        impl_->scraper_thread = std::thread(&Impl::scraper_loop, impl_.get(), std::ref(*this));
    }
    bound_port_.store(cfg_.port, std::memory_order_release);
    hub_.log("webui", "info",
             "Pure C++20 SparKing Web UI & Unified API Gateway serving on http://" + cfg_.host + ":" +
             std::to_string(cfg_.port) + " (slots=" + std::to_string(hub_.info().max_slots) +
             ", max_ctx=" + std::to_string(hub_.info().max_context) +
             ", web_dir=" + (impl_->web_root.empty() ? "<embedded>" : impl_->web_root.string()) + ")",
             true);
    const bool ok = impl_->svr.listen(cfg_.host, cfg_.port);
    stop();
    return ok ? 0 : 1;
}

int WebUiServer::start_async() {
    stopping_.store(false, std::memory_order_release);
    hub_.start_sampler();
    int port = cfg_.port;
    if (port == 0) {
        port = impl_->svr.bind_to_any_port(cfg_.host);
        if (port <= 0) {
            hub_.stop_sampler();
            return -1;
        }
    } else {
        if (!impl_->svr.bind_to_port(cfg_.host, port)) {
            hub_.stop_sampler();
            return -1;
        }
    }
    bound_port_.store(port, std::memory_order_release);
    if (cfg_.scrape_upstream_metrics && impl_->has_upstream) {
        impl_->scraper_thread = std::thread(&Impl::scraper_loop, impl_.get(), std::ref(*this));
    }
    impl_->srv_thread = std::thread([this]() { impl_->svr.listen_after_bind(); });
    for (int i = 0; i < 400 && !impl_->svr.is_running(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    hub_.log("webui", "info",
             "Pure C++20 SparKing Web UI & Unified API Gateway listening on http://" + cfg_.host + ":" +
             std::to_string(port) + " (slots=" + std::to_string(hub_.info().max_slots) +
             ", max_ctx=" + std::to_string(hub_.info().max_context) + ")",
             true);
    return port;
}

void WebUiServer::stop() {
    stopping_.store(true, std::memory_order_release);
    hub_.notify_state_changed();
    if (impl_) {
        impl_->svr.stop();
        if (impl_->srv_thread.joinable()) impl_->srv_thread.join();
        if (impl_->scraper_thread.joinable()) impl_->scraper_thread.join();
    }
    hub_.stop_sampler();
}

}  // namespace dswebui
