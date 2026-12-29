#include "telemetry_hub.hpp"
#include "ui_contract.hpp"
#include "webui_server.hpp"

#include "third_party/httplib.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include <sys/stat.h>

using namespace dswebui;

namespace {

std::atomic<int> g_pass{0};
std::atomic<int> g_fail{0};

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (cond) {                                                                       \
            g_pass.fetch_add(1, std::memory_order_relaxed);                               \
        } else {                                                                          \
            g_fail.fetch_add(1, std::memory_order_relaxed);                               \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));        \
        }                                                                                 \
    } while (0)

void test_security_helpers() {
    // 1. Constant-time comparison
    CHECK(constant_time_eq("secret-key-123", "secret-key-123"), "ct_eq equal");
    CHECK(!constant_time_eq("secret-key-123", "secret-key-124"), "ct_eq last byte diff");
    CHECK(!constant_time_eq("secret-key-123", "secret-key-12"), "ct_eq len diff");
    CHECK(!constant_time_eq("", "a"), "ct_eq empty vs non-empty");
    CHECK(constant_time_eq("", ""), "ct_eq both empty");

    // 2. Upstream URL SSRF / validation
    std::string h;
    int p = 0;
    CHECK(parse_http_upstream("http://127.0.0.1:8888", h, p) && h == "127.0.0.1" && p == 8888, "valid loopback");
    CHECK(parse_http_upstream("http://spark-node-0:8888/", h, p) && h == "spark-node-0" && p == 8888, "valid hostname");
    CHECK(!parse_http_upstream("https://127.0.0.1:8888", h, p), "reject https");
    CHECK(!parse_http_upstream("http://user:pass@127.0.0.1:8888", h, p), "reject embedded creds");
    CHECK(!parse_http_upstream("http://127.0.0.1:8888/admin", h, p), "reject path");
    CHECK(!parse_http_upstream("http://127.0.0.1:8888?x=1", h, p), "reject query");
    CHECK(!parse_http_upstream("http://127.0.0.1:99999", h, p), "reject invalid port >65535");
    CHECK(!parse_http_upstream("http://127.0.0.1:0", h, p), "reject port 0");
    CHECK(!parse_http_upstream("file:///etc/passwd", h, p), "reject file scheme");

    // 3. Key file permission enforcement
    namespace fs = std::filesystem;
    fs::path tmp = fs::temp_directory_path() / ("dswebui_key_" + random_hex(8));
    {
        std::ofstream f(tmp);
        f << "  super-secret-token-xyz \n";
    }
    ::chmod(tmp.c_str(), 0644);
    std::string key, err;
    CHECK(!load_key_file(tmp.string(), key, err, true), "reject world-readable key file in strict 0600 mode");
    ::chmod(tmp.c_str(), 0600);
    CHECK(load_key_file(tmp.string(), key, err, true) && key == "super-secret-token-xyz", "accept 0600 key file");
    fs::remove(tmp);
}

void test_bounded_memory_and_oom_guards() {
    // 1. Giant 10 MiB JSON payload must truncate BEFORE serialization and stay <= 64 KiB
    std::string giant_b64(10ULL * 1024 * 1024, 'A');
    ojson huge = {
        {"model", "deepseek-v4.1-flash"},
        {"messages", ojson::array({{{"role", "user"}, {"content", giant_b64}}})},
    };
    auto [dumped, cut] = bounded_json_dump(huge, kMaxMonitorBytes);
    CHECK(cut, "giant 10MiB payload marked truncated");
    CHECK(dumped.size() <= kMaxMonitorBytes, "dumped JSON strictly <= kMaxMonitorBytes");

    // 2. Deeply nested JSON (depth 64) must not stack-overflow
    ojson deep = "leaf";
    for (int i = 0; i < 64; ++i) {
        ojson wrap = ojson::object();
        wrap["n"] = std::move(deep);
        deep = std::move(wrap);
    }
    auto [deep_dump, deep_cut] = bounded_json_dump(deep, kMaxMonitorBytes);
    CHECK(deep_cut && deep_dump.size() <= kMaxMonitorBytes, "deep nesting bounded safely");

    // 3. Ring buffers never exceed compile-time ceilings under heavy load
    ClusterInfo info;
    info.max_slots = 16;
    TelemetryHub hub(info);
    for (int i = 0; i < 5000; ++i) {
        hub.log("stress", "info", std::string(4096, 'X'), false);
    }
    ojson lsnap = hub.logs_snapshot(0, "");
    CHECK(lsnap["lines"].size() == kMaxLogs, "logs ring bounded to kMaxLogs");
    CHECK(lsnap["lines"][0]["msg"].get<std::string>().size() <= kMaxLogMsgBytes, "log line clamped");

    for (int i = 0; i < 500; ++i) {
        CompletedRequestInfo c;
        c.req_id = static_cast<uint64_t>(i + 1);
        c.slot = i % 16;
        c.prompt_tokens = 16384;
        c.reused_tokens = 4096;
        c.output_tokens = 256;
        c.prompt_ms = 800.0;
        c.decode_ms = 2000.0;
        c.duration_s = 2.8;
        c.ttft_s = 0.8;
        c.verify_steps = 80;
        c.drafts_verified = 320;
        c.drafts_accepted = 176;
        hub.on_request_complete(c);
    }
    ojson state = hub.build_state_json();
    CHECK(state["requests"].size() == kMaxRecentReqs, "recent_reqs ring bounded to kMaxRecentReqs");
    CHECK(state["totals"]["requests"].get<uint64_t>() == 500, "totals accurate across 500 reqs");

    for (int i = 0; i < 200; ++i) {
        std::string id = hub.monitor_begin("/v1/chat/completions", "deepseek", ojson{{"k", i}}, true);
        hub.monitor_append_delta(id, std::string(100000, 'Y'), std::string(100000, 'Z'));
        hub.monitor_finish(id, 200, {}, {});
    }
    ojson msnap = hub.monitor_snapshot();
    CHECK(msnap["records"].size() == kMaxMonitorRecords, "monitor ring bounded to kMaxMonitorRecords");
    std::string latest_id = msnap["records"][0]["id"].get<std::string>();
    ojson mdet = hub.monitor_snapshot(latest_id);
    CHECK(mdet["output"].get<std::string>().size() <= kMaxMonitorBytes, "monitor output clamped");
    CHECK(mdet["reasoning"].get<std::string>().size() <= kMaxMonitorBytes, "monitor reasoning clamped");
    CHECK(mdet["output_truncated"].get<bool>(), "monitor output_truncated set");

    // 4. Out-of-bounds slot calls must never crash or corrupt memory
    hub.on_slot_prefill_start(-1, 1, 1, 100, 0, 10, 1024);
    hub.on_slot_prefill_start(999, 1, 1, 100, 0, 10, 1024);
    hub.on_slot_prefill_progress(-5, 50, 100, 0, 0.1);
    hub.on_slot_decode_token(-1);
    hub.on_slot_decode_token(999);
    hub.on_slot_idle(999, 0);
    CHECK(true, "out-of-bounds slot indices safely ignored");
}

void test_http_security_sse_and_bench() {
    namespace fs = std::filesystem;
    fs::path tmp_root = fs::temp_directory_path() / ("dswebui_root_" + random_hex(8));
    fs::path web_dir = tmp_root / "web";
    fs::create_directories(web_dir / "fonts");
    {
        std::ofstream(web_dir / "index.html") << "<!doctype html><title>ok</title>";
        std::ofstream(web_dir / "monitor.html") << "<!doctype html><title>mon</title>";
        std::ofstream(web_dir / "app.js") << "console.log('ok');";
        std::ofstream(web_dir / "secret.env") << "SECRET=1";
        std::ofstream(tmp_root / "outside.txt") << "TOP_SECRET_OUTSIDE";
    }
    std::error_code ec;
    fs::create_symlink(tmp_root / "outside.txt", web_dir / "escape.txt", ec);

    // Start a lightweight mock OpenAI upstream for /api/bench testing
    httplib::Server mock_up;
    mock_up.Post("/v1/chat/completions", [](const httplib::Request&, httplib::Response& res) {
        res.set_chunked_content_provider(
            "text/event-stream",
            [](size_t, httplib::DataSink& sink) {
                for (int i = 0; i < 8; ++i) {
                    std::string chunk =
                        "data: {\"choices\":[{\"delta\":{\"content\":\"tok \"}}]}\n\n";
                    if (!sink.write(chunk.data(), chunk.size())) return false;
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
                std::string usage =
                    "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":128,\"completion_tokens\":8,"
                    "\"prompt_tokens_details\":{\"cached_tokens\":32}}}\n\n"
                    "data: [DONE]\n\n";
                sink.write(usage.data(), usage.size());
                sink.done();
                return true;
            });
    });
    int mock_port = mock_up.bind_to_any_port("127.0.0.1");
    CHECK(mock_port > 0, "mock upstream bound");
    std::thread mock_th([&]() { mock_up.listen_after_bind(); });

    ClusterInfo info;
    info.max_slots = 16;
    info.max_context = 1048576;
    info.api_key_enabled = true;
    TelemetryHub hub(info);

    WebUiConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.web_dir = web_dir.string();
    cfg.api_key = "test-secret-42";
    cfg.upstream_url = "http://127.0.0.1:" + std::to_string(mock_port);
    cfg.max_sse_clients = 2;  // Low cap to verify HTTP 429 enforcement
    cfg.thread_pool_size = 12;

    WebUiServer server(hub, cfg);
    int port = server.start_async();
    CHECK(port > 0, "WebUiServer bound");

    httplib::Client cli("127.0.0.1", port);
    cli.set_connection_timeout(5, 0);
    cli.set_read_timeout(15, 0);

    httplib::Headers auth = {{"Authorization", "Bearer test-secret-42"}};
    httplib::Headers bad_auth = {{"Authorization", "Bearer wrong-key"}};

    // 1. Static files, security headers, path traversal, symlink escape, disallowed ext
    auto r_idx = cli.Get("/");
    CHECK(r_idx && r_idx->status == 200, "GET / returns 200");
    CHECK(r_idx && r_idx->get_header_value("X-Content-Type-Options") == "nosniff", "nosniff header set");
    CHECK(r_idx && r_idx->get_header_value("X-Frame-Options") == "SAMEORIGIN", "X-Frame-Options set");
    CHECK(r_idx && !r_idx->get_header_value("Content-Security-Policy").empty(), "CSP header set");
    CHECK(r_idx && r_idx->get_header_value("Access-Control-Allow-Origin").empty(), "no wildcard CORS by default");

    auto r_trav = cli.Get("/web/..%2foutside.txt");
    CHECK(r_trav && (r_trav->status == 400 || r_trav->status == 403 || r_trav->status == 404), "path traversal blocked");
    auto r_sym = cli.Get("/web/escape.txt");
    CHECK(r_sym && r_sym->status == 403, "symlink escape outside web_root blocked with 403");
    auto r_env = cli.Get("/web/secret.env");
    CHECK(r_env && r_env->status == 403, "disallowed extension .env blocked with 403");

    // 2. Auth checks
    auto r_unauth = cli.Get("/status");
    CHECK(r_unauth && r_unauth->status == 401, "GET /status without key returns 401");
    auto r_bad = cli.Get("/status", bad_auth);
    CHECK(r_bad && r_bad->status == 401, "GET /status with bad key returns 401");
    auto r_ok = cli.Get("/status", auth);
    CHECK(r_ok && r_ok->status == 200, "GET /status with Bearer returns 200");
    auto r_xkey = cli.Get("/slots", httplib::Headers{{"x-api-key", "test-secret-42"}});
    CHECK(r_xkey && r_xkey->status == 200, "GET /slots with x-api-key returns 200");

    // 3. Real-time prefill progress reflected in /status
    hub.on_slot_prefill_start(0, 77, 0x99, 262144, 16384, 512, 1048576);
    hub.on_slot_prefill_progress(0, 131072, 262144, 16384, 7.6);
    auto r_pf = cli.Get("/status", auth);
    CHECK(r_pf && r_pf->status == 200, "GET /status during prefill");
    ojson st = ojson::parse(r_pf->body);
    CHECK(st["live"]["state"] == "reading", "live state is reading during prefill");
    CHECK(st["live"]["prefill_progress"]["percent"].get<int>() == 50, "live prefill progress 50%");
    CHECK(st["slots"].size() == 16, "16 slots exposed");
    CHECK(st["slots"][0]["prefill_done"].get<int>() == 131072, "slot 0 prefill_done accurate");

    // 4. Input validation on /api/pricing
    auto r_p_neg = cli.Post("/api/pricing", auth, R"({"cost_input_per_million":-5})", "application/json");
    CHECK(r_p_neg && r_p_neg->status == 400, "reject negative pricing");
    auto r_p_big = cli.Post("/api/pricing", auth, R"({"cost_input_per_million":99999999})", "application/json");
    CHECK(r_p_big && r_p_big->status == 400, "reject huge pricing");
    auto r_p_ok = cli.Post("/api/pricing", auth, R"({"cost_input_per_million":0.5,"cost_output_per_million":2.0})", "application/json");
    CHECK(r_p_ok && r_p_ok->status == 200, "valid pricing accepted");

    // 5. SSE client cap (max_sse_clients=2): 3rd concurrent SSE stream gets 429
    std::atomic<bool> hold_sse{true};
    std::atomic<int> sse_connected{0};
    auto open_sse = [&]() {
        httplib::Client sc("127.0.0.1", port);
        sc.set_read_timeout(5, 0);
        sc.Get("/api/state/stream", auth, [&](const char*, size_t) -> bool {
            sse_connected.fetch_add(1, std::memory_order_release);
            while (hold_sse.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            return false;
        });
    };
    std::thread s1(open_sse), s2(open_sse);
    for (int i = 0; i < 100 && server.active_sse_clients() < 2; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    CHECK(server.active_sse_clients() == 2, "2 SSE clients active");
    auto r_429 = cli.Get("/api/state/stream", auth);
    CHECK(r_429 && r_429->status == 429, "3rd SSE stream rejected with 429");
    hold_sse.store(false, std::memory_order_release);
    s1.join();
    s2.join();
    for (int i = 0; i < 100 && server.active_sse_clients() > 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    CHECK(server.active_sse_clients() == 0, "SSE leases cleanly released after disconnect");

    // 6. Server-side concurrent /api/bench SSE + single-flight 409 check + oversized body 413 check
    std::string huge_body(3ULL * 1024 * 1024, 'A');
    auto r_413 = cli.Post("/api/pricing", auth, huge_body, "application/json");
    CHECK(r_413 && r_413->status == 413, "oversized >2MiB POST rejected with 413");

    std::atomic<int> bench_status1{0}, bench_status2{0};
    std::string bench_body1;
    std::thread b1([&]() {
        httplib::Client bc("127.0.0.1", port);
        bc.set_read_timeout(15, 0);
        auto r = bc.Post(
            "/api/bench", auth,
            R"({"mode":"decode","concurrency":[1,2],"prompt_type":"code","max_tokens":8,"temperature":0,"thinking":false,"start_ctx":0})",
            "application/json");
        if (r) {
            bench_status1.store(r->status);
            bench_body1 = r->body;
        }
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    auto r_409 = cli.Post(
        "/api/bench", auth,
        R"({"mode":"decode","concurrency":[1],"max_tokens":4})",
        "application/json");
    if (r_409) bench_status2.store(r_409->status);
    b1.join();
    CHECK(bench_status1.load() == 200, "POST /api/bench returns 200 SSE");
    CHECK(bench_status2.load() == 409, "concurrent POST /api/bench rejected with 409 bench_busy");
    CHECK(bench_body1.find("event: result") != std::string::npos, "bench emitted result events");
    CHECK(bench_body1.find("event: done") != std::string::npos, "bench emitted done event");

    // 7. Concurrent stress: engine writers + HTTP readers simultaneously (ASan/UBSan check)
    std::atomic<bool> stop_stress{false};
    std::vector<std::thread> writers;
    for (int t = 0; t < 4; ++t) {
        writers.emplace_back([&, t]() {
            for (int iter = 0; iter < 200 && !stop_stress.load(); ++iter) {
                int sl = (t * 4 + iter) % 16;
                hub.on_slot_decode_start(sl, static_cast<uint64_t>(iter), 1024 + iter, iter, 256, 0.12);
                for (int k = 0; k < 16; ++k) hub.on_slot_decode_token(sl);
                hub.on_slot_idle(sl, 1024 + iter + 16);
            }
        });
    }
    std::vector<std::thread> readers;
    for (int r = 0; r < 4; ++r) {
        readers.emplace_back([&]() {
            httplib::Client rc("127.0.0.1", port);
            rc.set_read_timeout(5, 0);
            for (int iter = 0; iter < 40; ++iter) {
                auto res1 = rc.Get("/status", auth);
                auto res2 = rc.Get("/metrics");
                CHECK(res1 && res1->status == 200, "concurrent /status 200");
                CHECK(res2 && res2->status == 200, "concurrent /metrics 200");
            }
        });
    }
    for (auto& w : writers) w.join();
    for (auto& r : readers) r.join();

    server.stop();
    mock_up.stop();
    mock_th.join();
    fs::remove_all(tmp_root, ec);
}

void test_sidecar_slot_mirroring() {
    ClusterInfo info;
    info.max_slots = 16;
    TelemetryHub hub(info);
    // Initial scrape: 1 active stream, prefilling
    hub.update_upstream_metrics(1, 0, 100, 500, 0, 0.1, 1, 0.1, 1);
    auto st1 = hub.build_state_json();
    CHECK(st1["slots"].size() == 16, "sidecar slots array has 16 entries");
    CHECK(st1["slots"][0]["is_processing"] == true, "sidecar slot 0 is active when running=1");
    CHECK(st1["slots"][1]["is_processing"] == false, "sidecar slot 1 is idle when running=1");
    // Second scrape after 200ms with 2 streams generating 60 tokens -> both slots active & decoding with tok_s > 0
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    hub.update_upstream_metrics(2, 1, 160, 1000, 400, 0.2, 2, 0.2, 2);
    auto st2 = hub.build_state_json();
    CHECK(st2["slots"][0]["is_processing"] == true && st2["slots"][0]["state"] == "decode",
          "sidecar slot 0 transitions to decode");
    CHECK(st2["slots"][1]["is_processing"] == true && st2["slots"][1]["state"] == "decode",
          "sidecar slot 1 transitions to decode");
    CHECK(st2["slots"][0]["tok_s"].get<double>() > 0.0, "sidecar slot 0 reports positive tok_s");
    CHECK(st2["live"]["slots"]["active"] == 2, "live.slots.active matches running=2");
    // Idle transition: running=0 clears all slots
    hub.update_upstream_metrics(0, 0, 160, 1000, 400, 0.2, 2, 0.2, 2);
    auto st3 = hub.build_state_json();
    CHECK(st3["slots"][0]["is_processing"] == false && st3["slots"][0]["state"] == "idle",
          "sidecar slot 0 returns to idle when running=0");
    CHECK(st3["slots"][1]["is_processing"] == false && st3["slots"][1]["state"] == "idle",
          "sidecar slot 1 returns to idle when running=0");
}

void test_multi_node_cluster_gpu() {
    namespace fs = std::filesystem;
    fs::path tmp = fs::temp_directory_path() / ("dswebui_fleet_" + random_hex(8) + ".conf");
    {
        std::ofstream f(tmp);
        f << "# test fleet\n"
          << "RANK0_NAME=spark-node0\n"
          << "RANK0_SSH=ubuntu@192.0.2.101\n"
          << "RANK1_NAME=\"spark-node1\"\n"
          << "RANK1_SSH=ubuntu@192.0.2.104\n"
          << "RANK2_NAME=spark-node2\n"
          << "RANK2_SSH=ubuntu@192.0.2.103\n"
          << "RANK3_NAME=spark-node3\n"
          << "RANK3_SSH=ubuntu@192.0.2.102\n";
    }
    auto nodes = TelemetryHub::parse_fleet_conf(tmp.string());
    fs::remove(tmp);
    CHECK(nodes.size() == 4, "parse_fleet_conf parsed 4 nodes");
    CHECK(nodes[0].name == "spark-node0" && nodes[0].is_local, "rank 0 is local spark-node0");
    CHECK(nodes[1].name == "spark-node1" && !nodes[1].is_local && nodes[1].ssh_target == "ubuntu@192.0.2.104",
          "rank 1 parsed quotes & ssh");
    CHECK(nodes[3].index == 3 && nodes[3].name == "spark-node3", "rank 3 parsed");

    ClusterInfo info;
    info.max_slots = 16;
    TelemetryHub hub(info);
    hub.set_fleet_nodes(nodes);
    for (int i = 0; i < 4; ++i) {
        NodeGpuSample s;
        s.util_pct = 20.0 + i * 10.0;
        s.temp_c = 35.0 + i * 2.0;
        s.power_w = 12.5 + i * 3.0;
        s.power_limit_w = 120.0;
        s.sm_mhz = 2400 + i * 5;
        s.mem_total = 128ULL << 30;
        s.mem_used = (uint64_t{96} + static_cast<uint64_t>(i)) << 30;
        s.has_nvidia_smi = true;
        s.online = true;
        hub.update_node_gpu_sample(i, s);
    }
    ojson st = hub.build_state_json();
    CHECK(st["hardware"]["gpus"].size() == 4, "hardware.gpus exposes all 4 nodes");
    CHECK(st["hardware_static"]["gpus"].size() == 4, "hardware_static.gpus exposes all 4 nodes");
    CHECK(st["history"]["gpus"].size() == 4, "history.gpus exposes all 4 nodes");
    CHECK(st["hardware"]["gpus"][0]["node"] == "spark-node0", "rank 0 node name exposed");
    CHECK(st["hardware"]["gpus"][2]["node"] == "spark-node2", "rank 2 node name exposed");
    CHECK(st["hardware"]["gpus"][3]["temp"].get<double>() == 41.0, "rank 3 temp accurate");
    CHECK(st["hardware"]["gpus"][1]["power"].get<double>() == 15.5, "rank 1 power accurate");
    std::string prom = hub.render_prometheus(true);
    CHECK(prom.find("ds41f_node_gpu_temp_celsius{rank=\"3\",node=\"spark-node3\"} 41.0") != std::string::npos,
          "prometheus exposes per-node gpu temp");
}

void test_embedded_gateway_csrf_and_key_rotation() {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path tmp_dir = fs::temp_directory_path() / ("sparking_gw_test_" + random_hex(8));
    fs::create_directories(tmp_dir, ec);
    fs::path key_path = tmp_dir / "api-key";
    {
        std::ofstream kf(key_path);
        kf << "sk-initial-key-123456\n";
    }
    ::chmod(key_path.c_str(), 0600);

    // Mock upstream server verifying caller auth header and returning Anthropic/OpenAI payloads
    std::string expected_up_key = "sk-initial-key-123456";
    std::mutex up_mu;
    httplib::Server mock_up;
    mock_up.Get("/v1/models", [&](const httplib::Request& req, httplib::Response& res) {
        std::string got;
        if (req.has_header("Authorization")) got = req.get_header_value("Authorization");
        else if (req.has_header("x-api-key")) got = "Bearer " + req.get_header_value("x-api-key");
        std::lock_guard<std::mutex> lk(up_mu);
        if (got != "Bearer " + expected_up_key) {
            res.status = 401;
            res.set_content(R"({"error":{"message":"invalid API key"}})", "application/json");
            return;
        }
        res.status = 200;
        res.set_content(R"({"object":"list","data":[{"id":"deepseek-v4.1-flash"}]})", "application/json");
    });
    mock_up.Post("/v1/messages", [&](const httplib::Request& req, httplib::Response& res) {
        std::string xk = req.get_header_value("x-api-key");
        std::lock_guard<std::mutex> lk(up_mu);
        if (xk != expected_up_key) {
            res.status = 401;
            res.set_content(R"({"type":"error","error":{"type":"authentication_error","message":"bad key"}})", "application/json");
            return;
        }
        res.status = 200;
        res.set_content(R"({"id":"msg_1","type":"message","role":"assistant","content":[{"type":"text","text":"⚡ sparking"}],"usage":{"input_tokens":10,"output_tokens":3}})",
                        "application/json");
    });
    int up_port = mock_up.bind_to_any_port("127.0.0.1");
    std::thread up_th([&]() { mock_up.listen_after_bind(); });

    ClusterInfo info;
    TelemetryHub hub(info);
    WebUiConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.web_dir = "";  // Force 100% compiled-in embedded C++20 assets!
    cfg.upstream_url = "http://127.0.0.1:" + std::to_string(up_port);
    cfg.upstream_api_key = "sk-initial-key-123456";
    cfg.upstream_key_file = key_path.string();
    fs::path pd_path = tmp_dir / "pd-policy.conf";
    cfg.pd_policy_file = pd_path.string();

    WebUiServer server(hub, cfg);
    int port = server.start_async();
    CHECK(port > 0, "Embedded gateway WebUiServer bound");

    httplib::Client cli("127.0.0.1", port);
    cli.set_read_timeout(10, 0);

    // 1. Embedded static assets work with zero external web/ directory (English fallback + lowercase sparking + zero external repo leaks)
    auto has_mixed_case_brand = [](const std::string& s) {
        const std::string needle = "sparking";
        for (size_t i = 0; i + needle.size() <= s.size(); ++i) {
            bool match = true;
            for (size_t k = 0; k < needle.size(); ++k) {
                char c = s[i + k];
                if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
                if (c != needle[k]) { match = false; break; }
            }
            if (match) {
                std::string sub = s.substr(i, needle.size());
                if (sub != "sparking" && sub != "SPARKING") return true;
            }
        }
        return false;
    };
    auto r_home = cli.Get("/");
    CHECK(r_home && r_home->status == 200 &&
              r_home->body.find("<title>sparking</title>") != std::string::npos &&
              r_home->body.find("<html lang=\"en\"") != std::string::npos &&
              !has_mixed_case_brand(r_home->body) &&
              r_home->body.find("about_sparking") != std::string::npos,
          "GET / serves lowercase sparking with an English HTML fallback without web_dir");
    auto r_i18n = cli.Get("/web/i18n.js");
    CHECK(r_i18n && r_i18n->status == 200 &&
              r_i18n->body.find("navigator.languages") != std::string::npos &&
              r_i18n->body.find("sparking-lang") != std::string::npos,
          "GET /web/i18n.js embeds browser language detection and saved preferences");
    auto r_svg = cli.Get("/web/mark.svg");
    CHECK(r_svg && r_svg->status == 200 && r_svg->body.find("<svg") != std::string::npos,
          "GET /web/mark.svg serves embedded lightning icon");
    auto r_hub_js = cli.Get("/web/api-hub.js");
    CHECK(r_hub_js && r_hub_js->status == 200 &&
              r_hub_js->body.find("SPARKING_API") != std::string::npos &&
              !has_mixed_case_brand(r_hub_js->body),
          "GET /web/api-hub.js serves lowercase sparking API hub script");
    auto r_bench_js = cli.Get("/web/bench.js");
    CHECK(r_bench_js && r_bench_js->status == 200 &&
              r_bench_js->body.find("SPARK_BENCH") != std::string::npos &&
              r_bench_js->body.find("localStorage.setItem") == std::string::npos &&
              r_bench_js->body.find("localStorage.getItem") == std::string::npos &&
              r_bench_js->body.find("localStorage.removeItem(LEGACY_STORAGE_KEY)") != std::string::npos &&
              r_bench_js->body.find("history: []") != std::string::npos &&
              !has_mixed_case_brand(r_bench_js->body),
          "GET /web/bench.js keeps results in page memory only and purges legacy localStorage history");
    auto r_contract_js = cli.Get("/web/ui-contract.js");
    CHECK(r_contract_js && r_contract_js->status == 200 &&
              r_contract_js->body.find("SPARK_CONTRACT") != std::string::npos &&
              r_contract_js->body.find("1048576") != std::string::npos &&
              !has_mixed_case_brand(r_contract_js->body),
          "GET /web/ui-contract.js serves generated frontend/backend single-source-of-truth contract");
    {
        bool all_vec_ok = true;
        for (const auto& v : dswebui::contract::kSizeFormatVectors) {
            if (dswebui::contract::fmt_size_label(v.input) != v.expected) {
                all_vec_ok = false;
                std::fprintf(stderr, "Size vector mismatch: input=%d got=%s want=%s\n",
                             v.input, dswebui::contract::fmt_size_label(v.input).c_str(), v.expected);
            }
        }
        CHECK(all_vec_ok && dswebui::contract::fmt_size_label(983040) == "960K" &&
                  dswebui::contract::fmt_size_label(1048576) == "1M" &&
                  dswebui::contract::fmt_size_label(-42) == "0",
              "C++ fmt_size_label matches all shared/ui_contract.json vectors (983040 -> 960K, 1048576 -> 1M)");
    }
    CHECK(r_home && r_home->body.find("web/ui-contract.js?v=0236") != std::string::npos &&
              r_home->body.find("web/bench.js?v=0236") != std::string::npos &&
              r_home->body.find("web/app.css?v=0235") != std::string::npos &&
              r_home->body.find("web/api-hub.js?v=0237") != std::string::npos &&
              r_home->body.find("web/app.js?v=0237") != std::string::npos &&
              r_home->get_header_value("Cache-Control").find("no-store") != std::string::npos,
          "GET / cache-busts web/ui-contract.js, bench.js, app.css, api-hub.js & app.js with no-store HTML cache control");
    auto r_app_css = cli.Get("/web/app.css");
    CHECK(r_app_css && r_app_css->status == 200 &&
              r_app_css->body.find("#n-slots { min-width: 6ch; }") != std::string::npos &&
              r_app_css->body.find("#n-gpu { min-width: 6.5ch; }") != std::string::npos &&
              r_app_css->body.find("#n-log { min-width: 5.5ch; }") != std::string::npos,
          "GET /web/app.css prevents clipping on tab badges (#n-slots/#n-gpu/#n-log)");
    auto r_app_js = cli.Get("/web/app.js");
    CHECK(r_app_js && r_app_js->status == 200 &&
              r_app_js->body.find("sparking.key") != std::string::npos &&
              r_app_js->body.find("tu95/sparking") != std::string::npos &&
              !has_mixed_case_brand(r_app_js->body),
          "GET /web/app.js uses sparking storage keys and self-contained repo link");

    // 2. Unified UI/upstream auth: when --upstream-key is configured without --key-file, /api/* and /api/admin/*
    //    MUST require that key (preventing unauthenticated LAN key theft / tampering).
    auto r_unauth_adm = cli.Get("/api/admin/api-info", httplib::Headers{{"x-sparking-admin", "1"}});
    CHECK(r_unauth_adm && r_unauth_adm->status == 401,
          "GET /api/admin/api-info without Bearer key rejected with 401 when upstream_key_file is set");
    auto r_unauth_mon = cli.Get("/api/monitor");
    CHECK(r_unauth_mon && r_unauth_mon->status == 401,
          "GET /api/monitor without Bearer key rejected with 401 when upstream_key_file is set");

    httplib::Headers ui_auth = {{"Authorization", "Bearer sk-initial-key-123456"}};

    // 2b. CSRF protections (with valid Bearer auth): Simple-POST text/plain -> 415; Sec-Fetch-Site: cross-site -> 403; Origin mismatch/null -> 403; missing x-sparking-admin -> 403
    auto r_csrf_ct = cli.Post("/api/pricing", ui_auth, R"({"cost_input_per_million":1})", "text/plain");
    CHECK(r_csrf_ct && r_csrf_ct->status == 415, "Simple-POST text/plain rejected with 415");
    auto r_csrf_sfs = cli.Post("/api/pricing",
                               httplib::Headers{{"Authorization", "Bearer sk-initial-key-123456"},
                                                {"Sec-Fetch-Site", "cross-site"}},
                               R"({"cost_input_per_million":1})", "application/json");
    CHECK(r_csrf_sfs && r_csrf_sfs->status == 403, "Cross-site Sec-Fetch-Site rejected with 403");
    auto r_csrf_orig = cli.Post("/api/pricing",
                                httplib::Headers{{"Authorization", "Bearer sk-initial-key-123456"},
                                                 {"Origin", "https://evil.example"}},
                                R"({"cost_input_per_million":1})", "application/json");
    CHECK(r_csrf_orig && r_csrf_orig->status == 403, "Cross-origin Origin header rejected with 403");
    auto r_csrf_null = cli.Post("/api/pricing",
                                httplib::Headers{{"Authorization", "Bearer sk-initial-key-123456"},
                                                 {"Origin", "null"}},
                                R"({"cost_input_per_million":1})", "application/json");
    CHECK(r_csrf_null && r_csrf_null->status == 403, "Sandboxed Origin: null rejected with 403");
    auto r_no_adm = cli.Get("/api/admin/api-info", ui_auth);
    CHECK(r_no_adm && r_no_adm->status == 403, "GET /api/admin/api-info without x-sparking-admin rejected with 403");

    // 2c. /flush_cache must NOT emit wildcard CORS and rejects cross-origin calls
    auto r_flush_xorig = cli.Post("/flush_cache",
                                  httplib::Headers{{"Authorization", "Bearer sk-initial-key-123456"},
                                                   {"Origin", "https://evil.example"}},
                                  "{}", "application/json");
    CHECK(r_flush_xorig && r_flush_xorig->status == 403 &&
              r_flush_xorig->get_header_value("Access-Control-Allow-Origin") != "*",
          "POST /flush_cache rejects cross-origin and emits no wildcard CORS");

    // 3. Admin API info & atomic key rotation
    httplib::Headers adm = {{"x-sparking-admin", "1"}, {"Authorization", "Bearer sk-initial-key-123456"}};
    auto r_info = cli.Get("/api/admin/api-info", adm);
    CHECK(r_info && r_info->status == 200, "GET /api/admin/api-info succeeds with auth + admin header");
    CHECK(ojson::parse(r_info->body)["api_key"] == "sk-initial-key-123456", "api-info returns initial key");

    // 4. Unified :8000 /v1/* proxy enforces caller's own credentials pre-upstream (never auto-injects upstream_api_key
    //    and never allows unauthenticated 401 spam to evict legitimate Request Inspector transcripts!)
    auto r_v1_unauth = cli.Get("/v1/models");
    CHECK(r_v1_unauth && r_v1_unauth->status == 401, "Unauthenticated /v1/models on :8000 rejected with 401");
    auto r_v1_ok = cli.Get("/v1/models", httplib::Headers{{"Authorization", "Bearer sk-initial-key-123456"}});
    CHECK(r_v1_ok && r_v1_ok->status == 200, "Authenticated /v1/models on :8000 succeeds");
    auto r_anth = cli.Post("/v1/messages", httplib::Headers{{"x-api-key", "sk-initial-key-123456"}},
                           R"({"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"hi"}]})", "application/json");
    CHECK(r_anth && r_anth->status == 200 && r_anth->body.find("sparking") != std::string::npos,
          "Anthropic POST /v1/messages proxied on :8000 and recorded in monitor");
    // Flood 60 unauthenticated POST /v1/messages & /v1/chat/completions (> kMaxMonitorRecords=48) and verify monitor record survives!
    for (int k = 0; k < 60; ++k) {
        auto r_spam = cli.Post((k % 2 == 0) ? "/v1/messages" : "/v1/chat/completions",
                               R"({"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"spam"}]})",
                               "application/json");
        if (k == 0) CHECK(r_spam && r_spam->status == 401, "Unauthenticated inference rejected pre-upstream with 401");
    }
    auto mon_after_spam = hub.monitor_snapshot();
    CHECK(mon_after_spam["records"].is_array() && mon_after_spam["records"].size() == 1,
          "60 unauthenticated 401 inference requests do NOT evict or pollute Request Inspector (/api/monitor)");

    // 5. Atomic live key rotation writes 0600 file and updates live key
    auto r_rot = cli.Post("/api/admin/api-key", adm, R"({"action":"rotate"})", "application/json");
    CHECK(r_rot && r_rot->status == 200, "POST /api/admin/api-key rotate returns 200");
    std::string rotated = ojson::parse(r_rot->body)["api_key"].get<std::string>();
    CHECK(rotated.rfind("sk-spark-", 0) == 0 && rotated.size() == 41, "rotated key has sk-spark-<32hex> format");
    std::string disk_key, kerr;
    CHECK(load_key_file(key_path.string(), disk_key, kerr, true) && disk_key == rotated,
          "rotated key written atomically with strict 0600 permissions");
    // Pre-upstream gate AND admin gate immediately reject old key and accept rotated key
    auto r_old_v1 = cli.Get("/v1/models", httplib::Headers{{"Authorization", "Bearer sk-initial-key-123456"}});
    CHECK(r_old_v1 && r_old_v1->status == 401, "Pre-upstream gate immediately rejects rotated-out key with 401");
    auto r_old_adm = cli.Get("/api/admin/api-info", adm);
    CHECK(r_old_adm && r_old_adm->status == 401, "Admin gate immediately rejects rotated-out key with 401");
    httplib::Headers adm_rot = {{"x-sparking-admin", "1"}, {"Authorization", "Bearer " + rotated}};
    httplib::Headers rot_auth = {{"Authorization", "Bearer " + rotated}};

    // 6. Live P/D scheduler policy GET/POST + CSRF + validation + 0600 atomic write
    auto r_pd_no_adm = cli.Post("/api/admin/pd-policy", rot_auth, R"({"mode":"auto"})", "application/json");
    CHECK(r_pd_no_adm && r_pd_no_adm->status == 403, "POST /api/admin/pd-policy without x-sparking-admin rejected 403");
    auto r_pd_get0 = cli.Get("/api/admin/pd-policy", adm_rot);
    CHECK(r_pd_get0 && r_pd_get0->status == 200, "GET /api/admin/pd-policy returns 200");
    auto pd_j0 = ojson::parse(r_pd_get0->body);
    CHECK(pd_j0["supported"] == true && pd_j0["mode"] == "decode",
          "default P/D policy is normal max-speed decode/prefill mode");
    auto r_pd_norm = cli.Post("/api/admin/pd-policy", adm_rot, R"({"mode":"normal"})", "application/json");
    CHECK(r_pd_norm && r_pd_norm->status == 200 && ojson::parse(r_pd_norm->body)["mode"] == "decode",
          "POST /api/admin/pd-policy normal alias maps cleanly to decode");
    auto r_pd_pf = cli.Post("/api/admin/pd-policy", adm_rot, R"({"mode":"prefill"})", "application/json");
    CHECK(r_pd_pf && r_pd_pf->status == 200 && ojson::parse(r_pd_pf->body)["mode"] == "prefill",
          "POST /api/admin/pd-policy switches to prefill");
    auto r_pd_cust = cli.Post("/api/admin/pd-policy", adm_rot,
                              R"({"mode":"custom","piggy_max":72,"min_steps":1,"max_pause_ms":800,"burst_steps":2})",
                              "application/json");
    CHECK(r_pd_cust && r_pd_cust->status == 200, "POST /api/admin/pd-policy custom succeeds");
    auto r_pd_get1 = cli.Get("/api/admin/pd-policy", adm_rot);
    auto pd_j1 = ojson::parse(r_pd_get1->body);
    CHECK(pd_j1["mode"] == "custom" && pd_j1["piggy_max"] == 72 && pd_j1["max_pause_ms"] == 800,
          "GET /api/admin/pd-policy reads persisted custom policy");
    auto r_pd_bad = cli.Post("/api/admin/pd-policy", adm_rot, R"({"mode":"bogus"})", "application/json");
    CHECK(r_pd_bad && r_pd_bad->status == 400, "POST /api/admin/pd-policy rejects invalid mode with 400");

    server.stop();
    mock_up.stop();
    up_th.join();
    fs::remove_all(tmp_dir, ec);
}

void test_honest_decode_and_prefill_statistics() {
    // 1. TelemetryHub: 1-token prefill probe (output_tokens == 1) must report null decode_tok_s
    //    and 0 decoded tokens / 0 decode_ms, while multi-token requests report (output_tokens - 1) / dec_s.
    {
        ClusterInfo info;
        info.max_slots = 16;
        TelemetryHub hub(info);
        hub.ingest_engine_log_line(
            "serve: req 10 session 000000000000000a: prompt 4109, reused 0 (cold), prefill 340.0 ms (12085 tok/s), "
            "1 tokens in 1.8 ms (0.0 tok/s), length; store 128.0 MiB; session 4110 positions, 32.0 MiB, 4 window snapshots");
        auto st1 = hub.build_state_json();
        CHECK(st1["requests"].size() == 1, "1-token prefill req recorded");
        CHECK(st1["requests"][0]["decode_tok_s"].is_null(),
              "1-token prefill probe reports null decode_tok_s instead of fake 555 tok/s");
        CHECK(st1["totals"]["decoded"].get<uint64_t>() == 0 && st1["totals"]["decode_ms"].get<double>() == 0.0,
              "1-token prefill probe adds 0 decoded tokens and 0 decode_ms");

        hub.ingest_engine_log_line(
            "serve: req 11 session 000000000000000b: prompt 64, reused 0 (cold), prefill 25.0 ms (2560 tok/s), "
            "201 tokens in 1000.0 ms (200.0 tok/s), stop; store 130.0 MiB; session 265 positions, 2.0 MiB, 0 window snapshots");
        auto st2 = hub.build_state_json();
        const double got_tps = st2["requests"][0]["decode_tok_s"].get<double>();
        CHECK(std::abs(got_tps - 200.0) < 0.05,
              "201-token output in 1000ms reports exact (201-1)/1.0s = 200.0 tok/s");
        CHECK(st2["totals"]["decoded"].get<uint64_t>() == 200,
              "totals.decoded equals exact post-TTFT decoded tokens (200)");
    }

    // 2. /api/bench Prefill & Decode honest statistics:
    //    - Prefill: zero overhead subtraction -> prefillTps matches promptTokens / (ttftMs / 1000)
    //    - Decode: unequal stream durations (e.g. early EOS/loop_guard vs full max_tokens) obey
    //      aggregateDecodeTps == meanDecodeTps at x1 and aggregateDecodeTps <= concurrency * meanDecodeTps at x4.
    std::atomic<int> stream_seq{0};
    std::atomic<uint64_t> metrics_ttft_cnt{100};
    std::atomic<uint64_t> metrics_prompt_tot{10000};
    std::atomic<bool> inject_external_traffic{false};
    std::mutex seen_mu;
    std::vector<ojson> seen_reqs;
    httplib::Server mock_up;
    mock_up.Get("/metrics", [&](const httplib::Request&, httplib::Response& res) {
        std::ostringstream oss;
        oss << "tensorfold:requests_running 0\n"
            << "tensorfold:requests_waiting 0\n"
            << "tensorfold:generation_tokens_total 5000\n"
            << "tensorfold:prompt_tokens_total " << metrics_prompt_tot.load() << "\n"
            << "tensorfold:prompt_tokens_cached_total 0\n"
            << "tensorfold:time_to_first_token_seconds_sum 1.0\n"
            << "tensorfold:time_to_first_token_seconds_count " << metrics_ttft_cnt.load() << "\n"
            << "tensorfold:request_prefill_seconds_sum 1.0\n"
            << "tensorfold:request_prefill_seconds_count " << metrics_ttft_cnt.load() << "\n";
        res.status = 200;
        res.set_content(oss.str(), "text/plain; version=0.0.4");
    });
    mock_up.Post("/flush_cache", [](const httplib::Request&, httplib::Response& res) {
        res.status = 200;
        res.set_content("{}", "application/json");
    });
    mock_up.Post("/v1/responses", [](const httplib::Request&, httplib::Response& res) {
        res.set_chunked_content_provider(
            "text/event-stream",
            [](size_t, httplib::DataSink& sink) {
                std::string e1 = "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"sparking-codex-ok\"}\n\n";
                std::string e2 = "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"usage\":{\"input_tokens\":12,\"output_tokens\":4}}}\n\n";
                sink.write(e1.data(), e1.size());
                sink.write(e2.data(), e2.size());
                sink.done();
                return true;
            });
    });
    mock_up.Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
        ojson j = ojson::parse(req.body);
        {
            std::lock_guard<std::mutex> lk(seen_mu);
            seen_reqs.push_back(j);
        }
        const int max_tok = j.value("max_tokens", 16);
        const std::string prompt = j["messages"][0]["content"].get<std::string>();
        const int seq = stream_seq.fetch_add(1);
        metrics_ttft_cnt.fetch_add(1);
        if (inject_external_traffic.load()) {
            // Simulate 2 external client requests completing on :8888 mid-wave!
            metrics_ttft_cnt.fetch_add(2);
            metrics_prompt_tot.fetch_add(32768);
        }
        res.set_chunked_content_provider(
            "text/event-stream",
            [max_tok, prompt, seq](size_t, httplib::DataSink& sink) {
                if (max_tok == 1) {
                    // Simulate cold prefill with 80ms real TTFT and 4096 prompt tokens (0 cached)
                    const int ptoks = prompt.size() > 2000 ? 4096 : 512;
                    std::this_thread::sleep_for(std::chrono::milliseconds(80));
                    std::string c1 = "data: {\"choices\":[{\"delta\":{\"content\":\"OK\"},\"finish_reason\":null}]}\n\n";
                    std::string c2 = "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}]}\n\n";
                    std::string c3 = "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":" + std::to_string(ptoks) +
                                     ",\"completion_tokens\":1,\"prompt_tokens_details\":{\"cached_tokens\":0}}}\n\n";
                    std::string c4 = "data: [DONE]\n\n";
                    sink.write(c1.data(), c1.size());
                    sink.write(c2.data(), c2.size());
                     sink.write(c3.data(), c3.size());
                     sink.write(c4.data(), c4.size());
                     sink.done();
                     return true;
                 }
                 // Simulate unequal stream lengths: half finish early (11 toks in 50ms), half run long (31 toks in 150ms)
                 const bool short_stream = (seq % 2 == 0);
                 const int n_toks = (max_tok <= 32) ? max_tok : (short_stream ? 11 : 31);
                 const int step_ms = 5;
                 std::this_thread::sleep_for(std::chrono::milliseconds(10));
                 for (int i = 0; i < n_toks; ++i) {
                     if (i > 0) std::this_thread::sleep_for(std::chrono::milliseconds(step_ms));
                     std::string chunk = "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\n";
                     if (!sink.write(chunk.data(), chunk.size())) return false;
                 }
                 std::string fin = "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}]}\n\n";
                 std::string usg = "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":64,\"completion_tokens\":" +
                                   std::to_string(n_toks) + ",\"prompt_tokens_details\":{\"cached_tokens\":0}}}\n\n";
                 std::string dn = "data: [DONE]\n\n";
                 sink.write(fin.data(), fin.size());
                 sink.write(usg.data(), usg.size());
                 sink.write(dn.data(), dn.size());
                 sink.done();
                 return true;
             });
     });
     int up_port = mock_up.bind_to_any_port("127.0.0.1");
     std::thread up_th([&]() { mock_up.listen_after_bind(); });

     ClusterInfo info;
     info.max_slots = 16;
     info.max_context = 1048576;
     TelemetryHub hub(info);
     WebUiConfig cfg;
     cfg.host = "127.0.0.1";
     cfg.port = 0;
     cfg.upstream_url = "http://127.0.0.1:" + std::to_string(up_port);
     WebUiServer server(hub, cfg);
     int port = server.start_async();
     httplib::Client cli("127.0.0.1", port);
     cli.set_read_timeout(15, 0);

     auto parse_sse_results = [](const std::string& sse) {
         std::vector<ojson> out;
         std::istringstream iss(sse);
         std::string line, ev;
         while (std::getline(iss, line)) {
             if (!line.empty() && line.back() == '\r') line.pop_back();
             if (line.rfind("event:", 0) == 0) {
                 ev = line.substr(6);
                 while (!ev.empty() && ev.front() == ' ') ev.erase(ev.begin());
             } else if (line.rfind("data:", 0) == 0 && ev == "result") {
                 std::string d = line.substr(5);
                 out.push_back(ojson::parse(d));
             }
         }
         return out;
     };

     // Test A: Prefill 4K -> prefillTps must equal promptTokens / (ttftMs / 1000.0) without hidden subtraction
     metrics_prompt_tot.store(10000);
     auto r_pf = cli.Post("/api/bench", R"({"mode":"prefill","sizes":[4096]})", "application/json");
     CHECK(r_pf && r_pf->status == 200, "Prefill /api/bench returns 200");
     auto pf_res = parse_sse_results(r_pf ? r_pf->body : "");
     CHECK(pf_res.size() == 1, "Prefill /api/bench emitted 1 result");
     if (!pf_res.empty()) {
         const double pt = pf_res[0]["promptTokens"].get<double>();
         const double ttft_ms = pf_res[0]["ttftMs"].get<double>();
         const double got_pf_tps = pf_res[0]["prefillTps"].get<double>();
         const double raw_pf_tps = pt / (ttft_ms / 1000.0);
         CHECK(std::abs(got_pf_tps - raw_pf_tps) / std::max(1.0, raw_pf_tps) < 0.015,
               "Prefill tok/s strictly matches un-doctored promptTokens / (ttftMs / 1000.0)");
         CHECK(pf_res[0]["externalTraffic"] == false,
               "Clean prefill wave reports externalTraffic == false");
     }

     // Test B: Decode x1 & x4 with unequal stream lengths -> physical conservation + avgActiveStreams + thinking_level
     {
         std::lock_guard<std::mutex> lk(seen_mu);
         seen_reqs.clear();
     }
     auto r_dec = cli.Post("/api/bench",
                           R"({"mode":"decode","concurrency":[1,4],"max_tokens":64,"thinking_level":"low","start_ctx":4096})",
                           "application/json");
     CHECK(r_dec && r_dec->status == 200, "Decode /api/bench returns 200");
     auto dec_res = parse_sse_results(r_dec ? r_dec->body : "");
     CHECK(dec_res.size() == 2, "Decode /api/bench emitted x1 and x4 results");
     if (dec_res.size() == 2) {
         const double agg1 = dec_res[0]["aggregateDecodeTps"].get<double>();
         const double mean1 = dec_res[0]["meanDecodeTps"].get<double>();
         const double act1 = dec_res[0]["avgActiveStreams"].get<double>();
         const double agg4 = dec_res[1]["aggregateDecodeTps"].get<double>();
         const double mean4 = dec_res[1]["meanDecodeTps"].get<double>();
         const double act4 = dec_res[1]["avgActiveStreams"].get<double>();
         CHECK(agg1 > 0.0 && std::abs(agg1 - mean1) <= 0.1 && std::abs(act1 - 1.0) <= 0.1,
               "Decode x1 aggregateDecodeTps == meanDecodeTps and avgActiveStreams == 1.0");
         CHECK(agg4 > 0.0 && mean4 > 0.0 && agg4 <= 4.0 * mean4 + 0.5,
               "Decode x4 obeys physical conservation aggregateDecodeTps <= 4 * meanDecodeTps");
         CHECK(act4 > 1.5 && act4 < 3.6,
               "Decode x4 unequal streams accurately reports reduced avgActiveStreams (< 4.0)");
         CHECK(std::abs(agg4 - act4 * mean4) / std::max(1.0, agg4) < 0.06,
               "Decode x4 satisfies agg_tps ~= avgActiveStreams * meanDecodeTps");
         CHECK(dec_res[0]["externalTraffic"] == false && dec_res[1]["externalTraffic"] == false,
               "Clean decode wave reports externalTraffic == false");
     }
     {
         std::lock_guard<std::mutex> lk(seen_mu);
         bool all_low = !seen_reqs.empty();
         bool timed_ignore_eos = false;
         for (const auto& rj : seen_reqs) {
             if (rj.value("thinking", false) != true || rj.value("reasoning_effort", "") != "low") {
                 all_low = false;
             }
             if (rj.value("max_tokens", 0) == 64 && rj.value("ignore_eos", false) == true) {
                 timed_ignore_eos = true;
             }
         }
         CHECK(all_low, "Warmup and timed decode requests both carry identical thinking_level=low prefix");
         CHECK(timed_ignore_eos, "Timed decode requests set ignore_eos=true to sustain full concurrency");
     }

     // Test C: External traffic interference during benchmark wave sets externalTraffic == true!
     inject_external_traffic.store(true);
     auto r_ext = cli.Post("/api/bench",
                           R"({"mode":"decode","concurrency":[2],"max_tokens":40,"thinking_level":"xhigh","start_ctx":0})",
                           "application/json");
     inject_external_traffic.store(false);
     auto ext_res = parse_sse_results(r_ext ? r_ext->body : "");
     CHECK(ext_res.size() == 1 && ext_res[0]["externalTraffic"] == true,
           "Concurrent external :8888 traffic during benchmark sets externalTraffic == true");

     // Test D: Codex /v1/responses SSE monitor recording
     auto r_codex = cli.Post("/v1/responses", R"({"model":"deepseek-v4.1-flash","input":"ping","stream":true})", "application/json");
     CHECK(r_codex && r_codex->status == 200 && r_codex->body.find("sparking-codex-ok") != std::string::npos,
           "Codex CLI /v1/responses SSE streams through :8000 cleanly");
     std::this_thread::sleep_for(std::chrono::milliseconds(25));
     auto mon = hub.monitor_snapshot();
     std::string mon_out;
     if (mon.contains("records") && mon["records"].is_array() && !mon["records"].empty()) {
         std::string rid = mon["records"][0].value("id", "");
         auto det = hub.monitor_snapshot(rid);
         if (det.is_object()) mon_out = det.value("output", "");
     }
     CHECK(mon_out.find("sparking-codex-ok") != std::string::npos,
           "Request Inspector records Codex /v1/responses streamed output");

     server.stop();
     mock_up.stop();
     up_th.join();
 }

void test_hardening_memory_concurrency_and_security() {
    // 1. CSPRNG random_hex uniqueness & format
    {
        std::vector<std::string> seen;
        bool all_hex = true;
        bool all_uniq = true;
        for (int i = 0; i < 32; ++i) {
            std::string h = random_hex(32);
            if (h.size() != 32) all_hex = false;
            for (char c : h) {
                if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) all_hex = false;
            }
            for (const auto& prev : seen) {
                if (prev == h) all_uniq = false;
            }
            seen.push_back(std::move(h));
        }
        CHECK(all_hex && all_uniq, "random_hex(32) generates 32 unique lowercase hex strings");
    }

    // 2. Bounded monitor tools extraction & usage sanitization
    {
        ClusterInfo info;
        TelemetryHub hub(info);
        ojson nested_type = {{"type", "string"}};
        for (int d = 0; d < 3; ++d) {
            ojson arr = ojson::array();
            for (int k = 0; k < 4; ++k) arr.push_back(nested_type);
            nested_type = {{"anyOf", std::move(arr)}};
        }
        ojson tools = ojson::array();
        for (int t = 0; t < 64; ++t) {
            ojson props = ojson::object();
            for (int p = 0; p < 64; ++p) {
                props["param_" + std::to_string(p)] = {
                    {"type", "string"},
                    {"description", std::string(300, 'D')},
                };
            }
            props["nested_union"] = nested_type;
            tools.push_back({
                {"type", "function"},
                {"function", {
                    {"name", "tool_" + std::to_string(t)},
                    {"description", std::string(300, 'T')},
                    {"parameters", {{"type", "object"}, {"properties", std::move(props)}}},
                }},
            });
        }
        std::string mid = hub.monitor_begin("/v1/chat/completions", "deepseek",
                                            ojson{{"model", "deepseek"}, {"tools", std::move(tools)}}, false);
        ojson dirty_usage = {
            {"prompt_tokens", 42},
            {"completion_tokens", nullptr},
            {"evil_blob", std::string(100000, 'E')},
            {"prompt_tokens_details", {{"cached_tokens", 12}, {"bad_str", "nope"}}},
        };
        hub.monitor_finish(mid, 200, dirty_usage, ojson{{"prompt_ms", 10.5}, {"bad", "ignored"}});
        ojson det = hub.monitor_snapshot(mid);
        CHECK(det["tools"].dump().size() <= kMaxMonitorBytes * 2, "monitor tools extraction strictly bounded");
        CHECK(det["usage"].contains("prompt_tokens") && det["usage"]["prompt_tokens"] == 42,
              "monitor usage keeps valid numeric fields");
        CHECK(!det["usage"].contains("evil_blob") && !det["usage"].contains("completion_tokens"),
              "monitor usage strips non-numeric / string / null bloat");
        CHECK(det["usage"]["prompt_tokens_details"]["cached_tokens"] == 12 &&
                  !det["usage"]["prompt_tokens_details"].contains("bad_str"),
              "monitor usage preserves nested cached_tokens while stripping strings");
    }

    // 3. Proxy hardening: >8MiB non-SSE drain, malformed usage (no std::terminate), path traversal,
    //    event_logging/batch 2MiB cap, SSE early abort, and fast server.stop() with blocked upstream.
    std::atomic<bool> release_slow{false};
    httplib::Server mock_up;
    mock_up.Get("/v1/models/large-non-sse", [](const httplib::Request&, httplib::Response& res) {
        std::string payload(10ULL * 1024 * 1024, 'M');
        res.status = 200;
        res.set_content(std::move(payload), "application/json");
    });
    mock_up.Post("/v1/chat/completions", [](const httplib::Request& req, httplib::Response& res) {
        if (req.body.find("malformed-usage") != std::string::npos) {
            res.status = 200;
            res.set_content(
                R"({"choices":[{"message":{"content":"ok"}}],"usage":{"completion_tokens":null,"output_tokens":"bad"}})",
                "application/json");
            return;
        }
        res.set_chunked_content_provider(
            "text/event-stream",
            [](size_t, httplib::DataSink& sink) {
                std::string chunk = "data: {\"choices\":[{\"delta\":{\"content\":\"" +
                                    std::string(32768, 'S') + "\"}}]}\n\n";
                for (int i = 0; i < 600; ++i) {
                    if (!sink.is_writable() || !sink.write(chunk.data(), chunk.size())) return false;
                }
                sink.done();
                return true;
            });
    });
    mock_up.Get("/v1/models/slow-hang", [&](const httplib::Request&, httplib::Response& res) {
        for (int i = 0; i < 100 && !release_slow.load(std::memory_order_acquire); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        res.status = 200;
        res.set_content(R"({"id":"slow"})", "application/json");
    });
    int up_port = mock_up.bind_to_any_port("127.0.0.1");
    CHECK(up_port > 0, "hardening mock upstream bound");
    std::thread up_th([&]() { mock_up.listen_after_bind(); });

    ClusterInfo info;
    TelemetryHub hub(info);
    WebUiConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.upstream_url = "http://127.0.0.1:" + std::to_string(up_port);
    WebUiServer server(hub, cfg);
    int port = server.start_async();
    CHECK(port > 0, "hardening WebUiServer bound");

    httplib::Client cli("127.0.0.1", port);
    cli.set_connection_timeout(5, 0);
    cli.set_read_timeout(15, 0);

    // 3a. Non-SSE > 8 MiB must NOT deadlock
    auto r_big = cli.Get("/v1/models/large-non-sse");
    CHECK(r_big && r_big->status == 200 && r_big->body.size() == 10ULL * 1024 * 1024,
          "non-SSE 10 MiB (>8MiB pipe cap) proxies cleanly without deadlocking");

    // 3b. Malformed upstream usage (null/string completion_tokens) must NOT crash server
    auto r_badu = cli.Post("/v1/chat/completions",
                           R"({"model":"deepseek","messages":[{"role":"user","content":"malformed-usage"}]})",
                           "application/json");
    CHECK(r_badu && r_badu->status == 200, "malformed upstream completion_tokens handled without std::terminate");

    // 3c. Upstream path traversal / control-char / whitespace / CRLF injection rejected
    auto r_trav = cli.Get("/v1/models/..%2fmetrics");
    CHECK(r_trav && r_trav->status == 400, "upstream path traversal /v1/models/..%2fmetrics rejected with 400");
    auto r_ctrl = cli.Get("/v1/models/foo%01bar");
    CHECK(r_ctrl && r_ctrl->status == 400, "upstream path control-char injection rejected with 400");
    auto r_sp = cli.Get("/v1/models/foo%20HTTP%2f1.1");
    CHECK(r_sp && r_sp->status == 400, "upstream path space injection rejected with 400");
    auto r_crlf = cli.Get("/v1/models/foo%0d%0aX-Injected:1");
    CHECK(r_crlf && (r_crlf->status == 400 || r_crlf->status == 404),
          "upstream path CRLF injection rejected with 400/404");

    // 3d. /api/event_logging/batch accepts small payload and rejects > 2 MiB with 413
    auto r_ev_ok = cli.Post("/api/event_logging/batch", R"({"events":[]})", "application/json");
    CHECK(r_ev_ok && r_ev_ok->status == 200, "small /api/event_logging/batch returns 200");
    std::string ev_big(3ULL * 1024 * 1024, 'X');
    auto r_ev_413 = cli.Post("/api/event_logging/batch", ev_big, "application/json");
    CHECK(r_ev_413 && r_ev_413->status == 413, "oversized >2MiB /api/event_logging/batch rejected with 413");

    // 3e. SSE client disconnect under heavy backpressure completes without hanging
    {
        httplib::Client scli("127.0.0.1", port);
        scli.set_read_timeout(5, 0);
        int got_chunks = 0;
        httplib::Request hreq;
        hreq.method = "POST";
        hreq.path = "/v1/chat/completions";
        hreq.headers.emplace("Content-Type", "application/json");
        hreq.body = R"({"model":"deepseek","stream":true,"messages":[{"role":"user","content":"stream"}]})";
        hreq.content_receiver = [&](const char*, size_t, uint64_t, uint64_t) -> bool {
            ++got_chunks;
            return false;
        };
        (void)scli.send(hreq);
        CHECK(got_chunks >= 1, "SSE client received chunk and disconnected cleanly");
    }

    // 3f. Active blocked upstream request during concurrent server.stop() cancels quickly with zero UAF / double-join hang
    std::thread slow_client([port]() {
        httplib::Client sc("127.0.0.1", port);
        sc.set_read_timeout(10, 0);
        (void)sc.Get("/v1/models/slow-hang");
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    auto t_stop0 = std::chrono::steady_clock::now();
    std::thread stop_racer([&]() { server.stop(); });
    server.stop();
    stop_racer.join();
    auto stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::steady_clock::now() - t_stop0)
                       .count();
    CHECK(stop_ms < 2500, "concurrent server.stop() cancels active proxy worker and finishes cleanly in <2.5s");

    release_slow.store(true, std::memory_order_release);
    slow_client.join();
    mock_up.stop();
    up_th.join();

    // 4. Persistent cumulative totals JSON: legacy schema load, 0600 atomic save, reset, symlink & oversize guards
    {
        namespace fs = std::filesystem;
        std::error_code ec;
        fs::path tmp_dir = fs::temp_directory_path() / ("dswebui_tot_" + random_hex(8));
        fs::create_directories(tmp_dir, ec);
        fs::path tot_file = tmp_dir / "telemetry-totals.json";

        // 4a. Load legacy v1 totals file and accumulate new request on top
        {
            std::ofstream f(tot_file);
            f << R"({"version":1,"since":1798032831.5,"requests":5613,"written":4381420,"decoded":4375807,"prompt":1268200756,"reused":1258001692,"prompt_ms":1641521.5,"decode_ms":42176053.1})";
        }
        ::chmod(tot_file.c_str(), 0600);
        {
            ClusterInfo ci;
            TelemetryHub h1(ci);
            h1.set_totals_path(tot_file.string());
            ojson s1 = h1.build_state_json();
            CHECK(s1["totals"]["requests"].get<uint64_t>() == 5613, "loaded legacy persisted requests count");
            CHECK(s1["totals"]["prompt"].get<uint64_t>() == 1268200756ULL, "loaded legacy persisted prompt tokens");
            CHECK(s1["totals"]["written"].get<uint64_t>() == 4381420ULL, "loaded legacy persisted written tokens");
            CHECK(s1["totals"]["reused"].get<uint64_t>() == 1258001692ULL, "loaded legacy persisted reused tokens");

            CompletedRequestInfo c;
            c.req_id = 9999;
            c.prompt_tokens = 1000;
            c.reused_tokens = 400;
            c.output_tokens = 51;
            c.decoded_tokens = 50;
            c.prompt_ms = 50.0;
            c.decode_ms = 250.0;
            h1.on_request_complete(c);
            h1.set_pricing(0.25, 1.5, 0.25, 0.05);
        }

        // 4b. Reload into a brand-new TelemetryHub instance -> totals & pricing survive restart with 0600 perms
        struct stat tst{};
        CHECK(::lstat(tot_file.c_str(), &tst) == 0 && (tst.st_mode & 0777) == 0600,
              "persisted telemetry-totals.json written atomically with 0600 permissions");
        {
            ClusterInfo ci;
            TelemetryHub h2(ci);
            h2.set_totals_path(tot_file.string());
            ojson s2 = h2.build_state_json();
            CHECK(s2["totals"]["requests"].get<uint64_t>() == 5614, "persisted requests survive hub restart");
            CHECK(s2["totals"]["prompt"].get<uint64_t>() == 1268201756ULL, "persisted prompt tokens survive hub restart");
            CHECK(s2["totals"]["written"].get<uint64_t>() == 4381471ULL, "persisted written tokens survive hub restart");
            CHECK(std::abs(s2["totals"]["cost_input_per_million"].get<double>() - 0.25) < 1e-6,
                  "persisted pricing survives hub restart");
            h2.reset_totals();
        }
        {
            ClusterInfo ci;
            TelemetryHub h3(ci);
            h3.set_totals_path(tot_file.string());
            ojson s3 = h3.build_state_json();
            CHECK(s3["totals"]["requests"].get<uint64_t>() == 0 && s3["totals"]["prompt"].get<uint64_t>() == 0,
                  "reset_totals persists cleanly across restart");
        }

        // 4c. Symlink and oversized (>64KiB) totals files are refused safely
        fs::path target_file = tmp_dir / "real_target.json";
        {
            std::ofstream f(target_file);
            f << R"({"version":1,"requests":777,"prompt":888,"written":999})";
        }
        fs::path sym_file = tmp_dir / "sym_totals.json";
        fs::create_symlink(target_file, sym_file, ec);
        {
            ClusterInfo ci;
            TelemetryHub hsym(ci);
            hsym.set_totals_path(sym_file.string());
            ojson ss = hsym.build_state_json();
            CHECK(ss["totals"]["requests"].get<uint64_t>() == 0, "symlink totals file refused on load");
        }
        fs::path huge_file = tmp_dir / "huge_totals.json";
        {
            std::ofstream f(huge_file);
            f << std::string(70000, ' ');
        }
        {
            ClusterInfo ci;
            TelemetryHub hh(ci);
            hh.set_totals_path(huge_file.string());
            CHECK(hh.build_state_json()["totals"]["requests"].get<uint64_t>() == 0,
                  "oversized >64KiB totals file refused safely");
        }
        fs::remove_all(tmp_dir, ec);
    }
}

}  // namespace

int main() {
    test_security_helpers();
    test_bounded_memory_and_oom_guards();
    test_sidecar_slot_mirroring();
    test_multi_node_cluster_gpu();
    test_http_security_sse_and_bench();
    test_embedded_gateway_csrf_and_key_rotation();
    test_honest_decode_and_prefill_statistics();
    test_hardening_memory_concurrency_and_security();
    std::printf("dswebui_test: %d passed, %d failed\n", g_pass.load(), g_fail.load());
    return g_fail.load() == 0 ? 0 : 1;
}
