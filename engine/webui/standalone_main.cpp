#include "telemetry_hub.hpp"
#include "webui_server.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>

#include <fcntl.h>
#include <unistd.h>

namespace {

std::atomic<bool> g_stop{false};
volatile sig_atomic_t g_sig_stop = 0;
int g_sig_pipe[2] = {-1, -1};

// Strictly POSIX async-signal-safe: never acquire mutexes or join threads inside a signal handler.
void on_signal(int) {
    g_sig_stop = 1;
    if (g_sig_pipe[1] >= 0) {
        const char b = 'q';
        ssize_t ignored = ::write(g_sig_pipe[1], &b, 1);
        (void)ignored;
    }
}

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s [options]\n"
        "Pure C++20 Real-Time Web Dashboard & Unified API Gateway for sparking (4x DGX Spark / DeepSeek-V4.1-Flash)\n\n"
        "Options:\n"
        "  --addr IP            Bind address (default: 127.0.0.1)\n"
        "  --port PORT          HTTP port (default: 8000)\n"
        "  --web-dir DIR        Static web assets directory (default: web)\n"
        "  --model NAME         Display model name (default: deepseek-v4.1-flash)\n"
        "  --slots N            Slot count (default: 16, max 32)\n"
        "  --max-ctx N          Context length per slot (default: 1048576)\n"
        "  --upstream URL       Upstream OpenAI/metrics URL (e.g. http://127.0.0.1:8888)\n"
        "  --upstream-key FILE  API key file for upstream /v1/chat/completions bench\n"
        "  --pd-policy FILE     Live P/D scheduler policy file (default: <upstream-key-dir>/pd-policy.conf)\n"
        "  --totals-file FILE   Persistent cumulative totals JSON (default: <upstream-key-dir>/telemetry-totals.json)\n"
        "  --key-file FILE      API key file protecting this Web UI (chmod 600; defaults to --upstream-key)\n"
        "  --no-ui-auth         Disable automatic UI /api/* auth fallback to --upstream-key (trusted local dev only)\n"
        "  --rank-log FILE      Optional rank.0.log path to tail in sidecar mode\n"
        "  --front-log FILE     Optional front.log path to tail in sidecar mode\n"
        "  --fleet FILE         Fleet config (default: ~/dsgb10/fleet.conf if present) for multi-node GPU temps\n"
        "  --no-fleet           Disable multi-node fleet probing\n"
        "  --scrape-metrics     Poll upstream GET /metrics every 500ms (sidecar mode)\n"
        "  --demo               Run live 16-slot prefill/decode simulation (for local preview)\n"
        "  -h, --help           Show this help\n",
        prog);
}

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGPIPE, SIG_IGN);
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    dswebui::ClusterInfo info;
    dswebui::WebUiConfig cfg;
    std::string key_file, up_key_file, pd_policy_file, totals_file, rank_log, front_log, fleet_file;
    bool no_fleet = false;
    bool demo = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* opt) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", opt);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (a == "--addr") {
            cfg.host = need("--addr");
        } else if (a == "--port") {
            cfg.port = std::atoi(need("--port").c_str());
        } else if (a == "--web-dir") {
            cfg.web_dir = need("--web-dir");
        } else if (a == "--model") {
            info.model_name = need("--model");
        } else if (a == "--slots") {
            info.max_slots = std::atoi(need("--slots").c_str());
        } else if (a == "--max-ctx") {
            info.max_context = std::atoi(need("--max-ctx").c_str());
        } else if (a == "--upstream") {
            cfg.upstream_url = need("--upstream");
        } else if (a == "--upstream-key") {
            up_key_file = need("--upstream-key");
        } else if (a == "--pd-policy" || a == "--pd-policy-file") {
            pd_policy_file = need("--pd-policy");
        } else if (a == "--totals-file") {
            totals_file = need("--totals-file");
        } else if (a == "--key-file") {
            key_file = need("--key-file");
        } else if (a == "--no-ui-auth") {
            cfg.no_ui_auth = true;
        } else if (a == "--rank-log") {
            rank_log = need("--rank-log");
        } else if (a == "--front-log") {
            front_log = need("--front-log");
        } else if (a == "--fleet") {
            fleet_file = need("--fleet");
        } else if (a == "--no-fleet") {
            no_fleet = true;
        } else if (a == "--scrape-metrics") {
            cfg.scrape_upstream_metrics = true;
        } else if (a == "--demo") {
            demo = true;
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", a.c_str());
            return 2;
        }
    }

    if (cfg.port < 1 || cfg.port > 65535) {
        std::fprintf(stderr, "Invalid port: %d\n", cfg.port);
        return 2;
    }

    std::string err;
    if (!key_file.empty()) {
        if (!dswebui::load_key_file(key_file, cfg.api_key, err, true)) {
            std::fprintf(stderr, "Error loading --key-file: %s\n", err.c_str());
            return 2;
        }
        cfg.key_file = key_file;
    }
    if (!up_key_file.empty()) {
        if (!dswebui::load_key_file(up_key_file, cfg.upstream_api_key, err, false)) {
            std::fprintf(stderr, "Error loading --upstream-key: %s\n", err.c_str());
            return 2;
        }
        cfg.upstream_key_file = up_key_file;
    }
    if (!pd_policy_file.empty()) {
        cfg.pd_policy_file = pd_policy_file;
    } else if (const char* env_p = std::getenv("DSGB10_PD_POLICY_FILE"); env_p && *env_p) {
        cfg.pd_policy_file = env_p;
    } else if (!up_key_file.empty()) {
        std::error_code ec;
        auto pdir = std::filesystem::path(up_key_file).parent_path();
        if (!pdir.empty() && std::filesystem::is_directory(pdir, ec)) {
            cfg.pd_policy_file = (pdir / "pd-policy.conf").string();
        }
    } else if (!demo) {
        if (const char* home = std::getenv("HOME"); home && *home) {
            std::error_code ec;
            std::filesystem::path ddir = std::filesystem::path(home) / "dsgb10";
            if (std::filesystem::is_directory(ddir, ec)) {
                cfg.pd_policy_file = (ddir / "pd-policy.conf").string();
            }
        }
    }

    if (totals_file.empty()) {
        if (const char* env_t = std::getenv("DSGB10_TOTALS_FILE"); env_t && *env_t) {
            totals_file = env_t;
        } else if (!up_key_file.empty()) {
            std::error_code ec;
            auto pdir = std::filesystem::path(up_key_file).parent_path();
            if (!pdir.empty() && std::filesystem::is_directory(pdir, ec)) {
                totals_file = (pdir / "telemetry-totals.json").string();
            }
        } else if (!demo) {
            if (const char* home = std::getenv("HOME"); home && *home) {
                std::error_code ec;
                std::filesystem::path ddir = std::filesystem::path(home) / "dsgb10";
                if (std::filesystem::is_directory(ddir, ec)) {
                    totals_file = (ddir / "telemetry-totals.json").string();
                }
            }
        }
    }

    info.api_key_enabled = !cfg.api_key.empty();
    info.weights_bytes_per_rank = 74ULL << 30;  // ~74 GiB per rank for DeepSeek-V4.1-Flash TP=4
    dswebui::TelemetryHub hub(info);
    if (!demo && !totals_file.empty()) {
        hub.set_totals_path(totals_file);
    }
    if (!rank_log.empty() || !front_log.empty()) {
        hub.set_log_tail_paths(rank_log, front_log);
    }
    if (!no_fleet && !demo) {
        if (fleet_file.empty()) {
            const char* home = std::getenv("HOME");
            if (home && *home) {
                std::string cand = std::string(home) + "/dsgb10/fleet.conf";
                if (FILE* f = std::fopen(cand.c_str(), "r")) {
                    std::fclose(f);
                    fleet_file = std::move(cand);
                }
            }
        }
        if (!fleet_file.empty()) {
            auto nodes = dswebui::TelemetryHub::parse_fleet_conf(fleet_file);
            if (!nodes.empty()) {
                hub.set_fleet_nodes(std::move(nodes));
            }
        }
    }

    dswebui::WebUiServer server(hub, cfg);

    // Self-pipe signal watcher: invokes server.stop() safely from a normal thread context.
    std::thread sig_watcher;
    if (::pipe(g_sig_pipe) == 0) {
        for (int idx = 0; idx < 2; ++idx) {
            int fl = ::fcntl(g_sig_pipe[idx], F_GETFD, 0);
            if (fl >= 0) ::fcntl(g_sig_pipe[idx], F_SETFD, fl | FD_CLOEXEC);
        }
        int wfl = ::fcntl(g_sig_pipe[1], F_GETFL, 0);
        if (wfl >= 0) ::fcntl(g_sig_pipe[1], F_SETFL, wfl | O_NONBLOCK);
        sig_watcher = std::thread([&server]() {
            char ch = 0;
            while (true) {
                ssize_t n = ::read(g_sig_pipe[0], &ch, 1);
                if (n > 0) {
                    if (ch == 'q' || g_sig_stop) {
                        g_stop.store(true, std::memory_order_release);
                        server.request_stop();
                    }
                    break;
                }
                if (n == 0) break;
                if (errno == EINTR) continue;
                break;
            }
        });
    }

    std::thread demo_thread;
    if (demo) {
        hub.set_gpu_probe([]() {
            dswebui::GpuMemSample gs;
            gs.mem_total = 128ULL << 30;
            gs.mem_used = 92ULL << 30;
            gs.weights_bytes = 74ULL << 30;
            gs.kv_bytes = 12ULL << 30;
            return gs;
        });
        demo_thread = std::thread([&hub]() {
            hub.log("eng", "info", "Demo mode active: simulating 4x DGX Spark (16x1M) CED prefill & DSpark decode");
            dswebui::StoreStats st{};
            st.ram_used_bytes = 9ULL << 30;
            st.ram_cap_bytes = 12ULL << 30;
            st.disk_used_bytes = 14ULL << 30;
            st.disk_cap_bytes = 32ULL << 30;
            st.sessions_cached = 11;
            hub.on_store_update(st);

            // Seed one monitor record and completed requests so all tabs look realistic
            dswebui::ojson sample_req = {
                {"model", "deepseek-v4.1-flash"},
                {"stream", true},
                {"messages", dswebui::ojson::array({{{"role", "user"}, {"content", "Analyze 200G RDMA switchless ring latency."}}})},
            };
            std::string mid = hub.monitor_begin("/v1/chat/completions", "deepseek-v4.1-flash", sample_req, true);
            hub.monitor_append_delta(mid, "The 4-node switchless 200G ring achieves 15,050 tok/s at 256K context.", "Checking RDMA ring cut-through latency and CED prefill overlap.");
            hub.monitor_finish(mid, 200,
                               dswebui::ojson{{"prompt_tokens", 274989}, {"completion_tokens", 256}, {"prompt_tokens_details", {{"cached_tokens", 0}}}},
                               dswebui::ojson{{"prompt_ms", 18760.0}, {"predicted_per_second", 139.8}, {"cache_n", 0}});

            dswebui::CompletedRequestInfo c1;
            c1.req_id = 1001;
            c1.id_str = "req-1001";
            c1.slot = 0;
            c1.prompt_tokens = 274989;
            c1.reused_tokens = 0;
            c1.output_tokens = 512;
            c1.decoded_tokens = 512;
            c1.prompt_ms = 18760.0;
            c1.decode_ms = 3662.0;
            c1.duration_s = 22.42;
            c1.ttft_s = 18.76;
            c1.verify_steps = 168;
            c1.drafts_verified = 620;
            c1.drafts_accepted = 344;
            hub.on_request_complete(c1);

            uint64_t req_seq = 1002;
            while (!g_stop.load(std::memory_order_acquire)) {
                // Phase 1: simulate 262K prefill progress on slot 0 while slots 1-3 decode
                const int32_t total_p = 262144;
                hub.on_slot_prefill_start(0, req_seq, 0xABCD0001ULL, total_p, 32768, 512, 1048576);
                hub.on_slot_decode_start(1, req_seq + 1, 48120, 40, 512, 0.35);
                hub.on_slot_decode_start(2, req_seq + 2, 116415, 88, 512, 0.42);
                for (int32_t done = 40960; done <= total_p && !g_stop.load(std::memory_order_acquire); done += 16384) {
                    double el = static_cast<double>(done - 32768) / 15050.0;
                    hub.on_slot_prefill_progress(0, done, total_p, 32768, el);
                    for (int k = 0; k < 28; ++k) {
                        hub.on_slot_decode_token(1);
                        hub.on_slot_decode_token(2);
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(300));
                }
                if (g_stop.load(std::memory_order_acquire)) break;
                // Phase 2: slot 0 enters decode
                hub.on_slot_decode_start(0, req_seq, total_p, 1, 512, 15.2);
                for (int step = 0; step < 15 && !g_stop.load(std::memory_order_acquire); ++step) {
                    for (int k = 0; k < 32; ++k) {
                        hub.on_slot_decode_token(0);
                        hub.on_slot_decode_token(1);
                        hub.on_slot_decode_token(2);
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(250));
                }
                hub.on_slot_idle(0, total_p + 256);
                hub.on_slot_idle(1, 48600);
                hub.on_slot_idle(2, 117000);
                ++req_seq;
            }
        });
    }

    int rc = server.run();
    g_stop.store(true, std::memory_order_release);
    if (g_sig_pipe[1] >= 0) {
        const char b = 'e';
        ssize_t ignored = ::write(g_sig_pipe[1], &b, 1);
        (void)ignored;
    }
    if (sig_watcher.joinable()) sig_watcher.join();
    if (g_sig_pipe[0] >= 0) { ::close(g_sig_pipe[0]); g_sig_pipe[0] = -1; }
    if (g_sig_pipe[1] >= 0) { ::close(g_sig_pipe[1]); g_sig_pipe[1] = -1; }
    if (demo_thread.joinable()) demo_thread.join();
    return rc;
}
