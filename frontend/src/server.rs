//! OpenAI-compatible HTTP server: /v1/models, /v1/chat/completions (streaming and not), /health.
//!
//! Requests are rendered with the publisher's chat encoding the way the kit's SGLang does it (tools
//! hosted on a leading system message, effort tiers from chat_template_kwargs or reasoning_effort),
//! matched to a session for prefix reuse, sent to rank 0, and the streamed ids are decoded, checked
//! for stop strings and loops, and parsed into reasoning, content and tool calls.

use crate::encoding::{api_tool_name, encode_messages_prompt, Delta, EncodeOptions, EncodedPrompt, Encoding, StreamParser, ThinkingMode};
use crate::engine::{EngineClient, Event as EngineEvent};
use crate::gate::{Gate, Pass, Refused, RETRY_AFTER_S};
use crate::guard::{LoopGuard, StopMatcher, LINE_WINDOW_TOKENS};
use crate::protocol::{DoneReason, Submit, FLAG_KEEP, FLAG_SEED};
use crate::pyjson::truthy;
use crate::session::SessionTable;
use crate::tokenizer::{StreamDecoder, Tokenizer};
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use serde_json::{json, Map, Value};
use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;

#[derive(Clone, Debug)]
pub struct ServerConfig {
    pub model_name: String,
    pub api_key: Option<String>,
    pub api_key_file: Option<std::path::PathBuf>,
    /// Default and cap for max_tokens (the kit's DSV41_MAX_NEW_TOKENS).
    pub max_tokens_cap: u32,
    /// Copy drafts (`--prediction`): pass a request's `prediction` text to the engine as token ids (drafts
    /// only: the engine verifies every token, so the reply is the same with or without it). Off: the
    /// field is ignored, as it always was.
    pub prediction: bool,
    /// The most prediction tokens sent (`--prediction-max`); a longer one is cut there.
    pub prediction_max: usize,
    /// Reasoning effort budget when the request names none.
    pub default_effort: i64,
    /// The chat encoding: the weights' own encoding.py (V4.1, or 1017's).
    pub encoding: Encoding,
    pub default_thinking: bool,
    pub default_temperature: f32,
    pub default_top_p: f32,
    pub loop_guard: Option<LoopGuard>,
    pub tokenize_threads: usize,
    /// Write each request, its prompt and its ids here, and at its end the output's ids (debugging and
    /// bench traces; holds conversation text).
    pub dump_dir: Option<std::path::PathBuf>,
    /// How long a request waits while the engine is down (the ring lent, or a restart) before it is
    /// answered 503 with Retry-After.
    pub hold: Duration,
    /// vision: the image encoder's address (host:port); None: image input is refused as before
    pub vision_addr: Option<String>,
    /// vision: the most rows (image tokens) the images of one request may take together
    /// (--max-image-rows); memory on rank 0's box follows rows, not the number of images
    pub max_image_rows: usize,
    /// The largest request body taken, in bytes (--max-body-mb); a larger one is answered 413.
    pub max_body_bytes: usize,
    /// vision: the most rows the image requests being answered may take together
    /// (--max-image-rows-in-flight); a request that does not fit is answered 429 with Retry-After
    pub max_image_rows_in_flight: usize,
}

/// The default body limit: 64 MiB, which holds a 1M-token prompt several times over. Image and video
/// requests may need more (--max-body-mb); see docs/vision.md for what a large body costs in memory.
pub const DEFAULT_MAX_BODY_BYTES: usize = 64 << 20;

/// Monotonic counters for /metrics (`tensorfold:*` Prometheus exposition).
///
/// `CACHED_TOTAL` counts the prompt tokens whose KV was reused, and those sit *inside*
/// `PROMPT_TOTAL` (see `Done::cached_tokens`): scrapers derive cold prefill as `prompt - cached`,
/// so the two are a subset relation, never a partition. The clamp at the update site keeps that
/// true even if an engine ever reports a reuse length past the prompt it was handed.
pub(crate) static GEN_TOTAL: AtomicU64 = AtomicU64::new(0);
pub(crate) static PROMPT_TOTAL: AtomicU64 = AtomicU64::new(0);
pub(crate) static CACHED_TOTAL: AtomicU64 = AtomicU64::new(0);
pub(crate) static TTFT_US_SUM: AtomicU64 = AtomicU64::new(0);
pub(crate) static TTFT_COUNT: AtomicU64 = AtomicU64::new(0);
/// Prefill time as the engine measured it (`Done::prefill_us`: prefill started -> first token),
/// over completed requests. TTFT is not that quantity (it also covers the gate and the submit round
/// trip), so the prefill rate divides the computed tokens, `prompt - cached`, by these.
pub(crate) static PREFILL_US_SUM: AtomicU64 = AtomicU64::new(0);
pub(crate) static PREFILL_COUNT: AtomicU64 = AtomicU64::new(0);

pub struct App {
    pub cfg: ServerConfig,
    pub tok: Arc<Tokenizer>,
    pub engine: EngineClient,
    pub gate: Arc<Gate>,
    /// vision: the rows held by the image requests in flight (text requests never touch it)
    pub image_rows: Arc<crate::vision::RowsInFlight>,
    pub(crate) sessions: Mutex<SessionTable>,
    pub(crate) think_end_id: Option<u32>,
    live_key: Mutex<(Option<String>, Option<SystemTime>, Instant)>,
    counter: AtomicU64,
    /// The last engine connection epoch whose stale image sessions have been cleared.
    last_engine_epoch: AtomicU64,
    /// Minimum prefilled prompt tokens for a cancelled request to keep its prefix snapshot.
    cancel_keep_min_tok: AtomicUsize,
    /// Milliseconds between empty-delta OpenAI SSE data chunks while waiting for the next engine
    /// event; 0 disables them.
    sse_data_keepalive_ms: AtomicU64,
}

/// C++ `std::max(0, std::atoi(getenv("DSGB10_CANCEL_KEEP_MIN_TOK")))` parity:
/// unset defaults to 16384; set parses a leading signed decimal integer (ASCII whitespace
/// trimmed), clamping negatives and parse failures to 0.
pub(crate) fn parse_cancel_keep_min_tok(raw: Option<&str>) -> usize {
    let Some(s) = raw else { return 16384 };
    let s = s.trim_matches(|c: char| c.is_ascii_whitespace());
    let (neg, digits) = match s.as_bytes().first() {
        Some(b'+') => (false, &s[1..]),
        Some(b'-') => (true, &s[1..]),
        _ => (false, s),
    };
    let mut v: i64 = 0;
    for b in digits.bytes() {
        if !b.is_ascii_digit() {
            break;
        }
        v = v.saturating_mul(10).saturating_add((b - b'0') as i64);
    }
    if neg {
        v = -v;
    }
    v.max(0) as usize
}

/// Seconds between empty-delta OpenAI SSE data chunks while waiting for the next engine event, so
/// proxies that strip SSE `: keep-alive` comments never time out the body. Unset defaults to
/// `DEFAULT_SSE_DATA_KEEPALIVE_S`; a leading signed decimal integer <= 0, non-numeric input, or
/// trailing non-whitespace characters (e.g. `15ms`, `1.5`) disables it; positive values are clamped
/// to 1..=3600 s.
pub(crate) const DEFAULT_SSE_DATA_KEEPALIVE_S: u64 = 15;

pub(crate) fn parse_sse_data_keepalive_ms(raw: Option<&str>) -> u64 {
    let Some(s) = raw else { return DEFAULT_SSE_DATA_KEEPALIVE_S * 1000 };
    let s = s.trim_matches(|c: char| c.is_ascii_whitespace());
    let (neg, digits) = match s.as_bytes().first() {
        Some(b'+') => (false, &s[1..]),
        Some(b'-') => (true, &s[1..]),
        _ => (false, s),
    };
    let mut v: u64 = 0;
    let mut any = false;
    for b in digits.bytes() {
        if !b.is_ascii_digit() {
            return 0;
        }
        any = true;
        v = v.saturating_mul(10).saturating_add((b - b'0') as u64);
    }
    if !any || neg || v == 0 {
        return 0;
    }
    v.min(3600) * 1000
}

/// Read an API key file safely: refuses symlinks, non-regular files, TOCTOU inode swaps, and files > 4 KiB.
pub fn read_api_key_file_safe(path: &std::path::Path) -> Result<String, String> {
    use std::io::Read;
    let lmeta = std::fs::symlink_metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if lmeta.file_type().is_symlink() || !lmeta.file_type().is_file() {
        return Err(format!("{}: must be a regular file (symlinks refused)", path.display()));
    }
    if lmeta.len() > 4096 {
        return Err(format!("{}: key file exceeds 4096 bytes", path.display()));
    }
    let f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let fmeta = f.metadata().map_err(|e| format!("{}: {e}", path.display()))?;
    if !fmeta.file_type().is_file() || fmeta.len() > 4096 {
        return Err(format!("{}: invalid opened file metadata", path.display()));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if (fmeta.dev(), fmeta.ino()) != (lmeta.dev(), lmeta.ino()) {
            return Err(format!("{}: inode changed during open (refusing symlink race)", path.display()));
        }
    }
    let mut raw = String::new();
    f.take(4097)
        .read_to_string(&mut raw)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if raw.len() > 4096 {
        return Err(format!("{}: key file grew past 4096 bytes", path.display()));
    }
    let trimmed = raw.trim().to_string();
    if trimmed.is_empty() {
        return Err(format!("{}: key file is empty", path.display()));
    }
    Ok(trimmed)
}

impl App {
    pub fn new(cfg: ServerConfig, tok: Arc<Tokenizer>, engine: EngineClient) -> Arc<App> {
        let think_end_id = tok.token_id("</think>");
        let gate = Gate::new(cfg.hold);
        let image_rows = crate::vision::RowsInFlight::new(cfg.max_image_rows_in_flight);
        let init_mtime = cfg.api_key_file.as_ref().and_then(|p| std::fs::metadata(p).ok()).and_then(|m| m.modified().ok());
        let live_key = Mutex::new((cfg.api_key.clone(), init_mtime, Instant::now()));
        Arc::new(App {
            cfg,
            tok,
            engine,
            gate,
            image_rows,
            sessions: Mutex::new(SessionTable::new(256, 16 << 20)),
            think_end_id,
            live_key,
            counter: AtomicU64::new(0),
            last_engine_epoch: AtomicU64::new(0),
            cancel_keep_min_tok: AtomicUsize::new(parse_cancel_keep_min_tok(
                std::env::var("DSGB10_CANCEL_KEEP_MIN_TOK").ok().as_deref(),
            )),
            sse_data_keepalive_ms: AtomicU64::new(parse_sse_data_keepalive_ms(
                std::env::var("DSGB10_SSE_DATA_KEEPALIVE_S").ok().as_deref(),
            )),
        })
    }

    pub(crate) fn cancel_keep_min_tok(&self) -> usize {
        self.cancel_keep_min_tok.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn set_cancel_keep_min_tok(&self, n: usize) {
        self.cancel_keep_min_tok.store(n, Ordering::Relaxed);
    }

    pub(crate) fn sse_data_keepalive(&self) -> Option<Duration> {
        let ms = self.sse_data_keepalive_ms.load(Ordering::Relaxed);
        if ms == 0 { None } else { Some(Duration::from_millis(ms)) }
    }

    #[cfg(test)]
    pub(crate) fn set_sse_data_keepalive(&self, dur: Option<Duration>) {
        let ms = match dur {
            None => 0,
            Some(d) if d.is_zero() => 0,
            Some(d) => u64::try_from(d.as_millis()).unwrap_or(3_600_000).clamp(1, 3_600_000),
        };
        self.sse_data_keepalive_ms.store(ms, Ordering::Relaxed);
    }

    /// After an engine restart (a new HELLO handshake epoch), rank 0's image sessions are gone:
    /// clear our stale table entries so no request forks from a session the engine no longer holds.
    pub(crate) fn sync_engine_epoch(&self) -> u64 {
        let epoch = self.engine.epoch();
        if self.last_engine_epoch.fetch_max(epoch, Ordering::AcqRel) < epoch {
            self.sessions.lock().unwrap().clear_images();
        }
        epoch
    }

    /// Return the active API key, hot-reloading from `--api-key-file` when its mtime changes.
    pub fn current_api_key(&self) -> Option<String> {
        let Some(ref path) = self.cfg.api_key_file else {
            return self.cfg.api_key.clone();
        };
        let mut guard = self.live_key.lock().unwrap();
        if guard.2.elapsed() >= Duration::from_millis(250) {
            guard.2 = Instant::now();
            if let Ok(meta) = std::fs::symlink_metadata(path) {
                if !meta.file_type().is_symlink() && meta.file_type().is_file() {
                    let mtime = meta.modified().ok();
                    if mtime != guard.1 {
                        if let Ok(trimmed) = read_api_key_file_safe(path) {
                            guard.0 = Some(trimmed);
                            guard.1 = mtime;
                        }
                    }
                }
            }
        }
        guard.0.clone()
    }

    /// The session table an earlier run saved (session.rs `load`), for the next turns of its
    /// conversations: what happened, for the log.
    pub fn load_sessions(&self, path: &std::path::Path, max_age_s: u64) -> String {
        match self.sessions.lock().unwrap().load(path, &self.tok, max_age_s) {
            Ok(n) => format!("session table: {n} sessions from {}", path.display()),
            Err(e) if e.is_empty() => format!("session table: none saved at {}", path.display()),
            Err(e) => format!("session table: none taken ({e})"),
        }
    }

    /// The session table for the next start (session.rs `save`): what happened, for the log.
    pub fn save_sessions(&self, path: &std::path::Path, max_age_s: u64) -> String {
        match self.sessions.lock().unwrap().save(path, max_age_s) {
            Ok(n) => format!("session table: {n} sessions saved to {}", path.display()),
            Err(e) => format!("session table: NOT saved: {e}"),
        }
    }

    pub(crate) fn random_hex(&self, n: usize) -> String {
        // splitmix64 over time and a counter: ids only need to be unique
        let mut x = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos() as u64
            ^ self.counter.fetch_add(1, Ordering::Relaxed).wrapping_mul(0x9E3779B97F4A7C15);
        let mut s = String::new();
        while s.len() < n {
            x = x.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z ^= z >> 31;
            s.push_str(&format!("{z:016x}"));
        }
        s.truncate(n);
        s
    }
}

pub(crate) fn with_cors(mut resp: Response) -> Response {
    let h = resp.headers_mut();
    h.insert("access-control-allow-origin", "*".parse().unwrap());
    h.insert("access-control-allow-methods", "GET, POST, HEAD, OPTIONS".parse().unwrap());
    h.insert(
        "access-control-allow-headers",
        "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta, \
         anthropic-workspace-id, anthropic-dangerous-direct-browser-access, \
         x-claude-code-session-id, x-claude-code-agent-id, x-claude-code-parent-agent-id, \
         x-claude-code-request-class, x-claude-code-agent-type, x-claude-code-compaction, \
         x-claude-code-context-compacted, x-claude-code-prev-tool-durations, \
         x-claude-code-prompt-id, Accept"
            .parse()
            .unwrap(),
    );
    resp
}

pub(crate) fn with_retry_headers(mut resp: Response, status: StatusCode) -> Response {
    let code = status.as_u16();
    if code == 429 || code == 500 || code == 502 || code == 503 || code == 504 {
        resp.headers_mut().insert("x-should-retry", "true".parse().unwrap());
    } else if (400..500).contains(&code) {
        resp.headers_mut().insert("x-should-retry", "false".parse().unwrap());
    }
    resp
}

async fn cors_middleware(req: axum::extract::Request, next: axum::middleware::Next) -> Response {
    let is_flush = req.uri().path() == "/flush_cache";
    if req.method() == axum::http::Method::OPTIONS {
        if is_flush {
            return StatusCode::NO_CONTENT.into_response();
        }
        return with_cors(StatusCode::NO_CONTENT.into_response());
    }
    let resp = next.run(req).await;
    if is_flush { resp } else { with_cors(resp) }
}

pub fn router(app: Arc<App>) -> Router {
    let max_body = app.cfg.max_body_bytes;
    let routes = Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/models", get(models))
        .route("/models", get(models))
        .route("/v1/models/{*id}", get(model_by_id))
        .route("/models/{*id}", get(model_by_id))
        .route("/v1/chat/completions", post(chat))
        .route("/chat/completions", post(chat));
    let routes = crate::agents::register_routes(routes);
    body_limit(routes, max_body)
        .layer(axum::middleware::from_fn(cors_middleware))
        .with_state(app)
}

/// Bodies over `max` bytes are answered 413 before a handler runs.
fn body_limit<S: Clone + Send + Sync + 'static>(routes: Router<S>, max: usize) -> Router<S> {
    routes.layer(axum::extract::DefaultBodyLimit::max(max))
}

pub(crate) fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs()
}

pub(crate) fn error(status: StatusCode, kind: &str, msg: impl Into<String>) -> Response {
    ApiError(status, kind.to_string(), msg.into()).response()
}

/// A request's failure: its status, error type and message. The answer, or once a stream has started
/// (a stream that waited at the gate), its error event.
pub(crate) struct ApiError(pub(crate) StatusCode, pub(crate) String, pub(crate) String);

impl ApiError {
    pub(crate) fn json(&self) -> Value {
        json!({"error": {"message": self.2, "type": self.1, "param": null, "code": self.0.as_u16()}})
    }
    pub(crate) fn response(&self) -> Response {
        let r = (self.0, [("content-type", "application/json")], self.json().to_string()).into_response();
        with_cors(with_retry_headers(r, self.0))
    }
}

/// Refused at the gate: 503, with Retry-After as an answer.
pub(crate) fn refused(r: Refused) -> ApiError {
    let msg = match r {
        Refused::Held(t) => format!("the engine has been down for the {} s this request waited (the ring is lent to a development job, or the engine restarts); try again later", t.as_secs()),
        Refused::Closing => "the server is shutting down".into(),
    };
    ApiError(StatusCode::SERVICE_UNAVAILABLE, "server_error".into(), msg)
}

/// What a request refused for the image rows in flight is told to wait before it tries again: image
/// requests take seconds (about half a second per full-size image to encode, then the prefill).
const IMAGE_RETRY_AFTER_S: u64 = 5;

/// The limit on image work in flight (--max-image-rows-in-flight). The cap on one request's rows
/// (--max-image-rows) bounds one request; several at once multiply it, on a box where running out of
/// memory hangs rank 0. So a request with images takes its share of a budget of rows before anything
/// is done for it (before the encoder, the read of the rows and the engine), and gives it back when
/// it ends: answered, failed or abandoned by its client. What it will take is not known until the
/// encoder has answered, so it first holds the most its images can take (1100 rows each, at most the
/// request cap), and from the encoder's answer on what they do take. A clip's frames are image parts
/// by the time a request gets here (video.rs), so they are counted like any other image; the decoding
/// before that is one clip at a time in the encoder.
///
/// A request that does not fit is refused at once: 429 with Retry-After. It is not queued, because a
/// waiting request is its body held in memory (megabytes of inline images each) for as long as the
/// ones ahead of it take, and that queue would need a bound and a time limit of its own; the clients'
/// SDKs retry a 429 after Retry-After by themselves. A text request has no images and is never
/// counted, delayed or refused here.
pub(crate) fn hold_image_rows(cfg: &ServerConfig, budget: &Arc<crate::vision::RowsInFlight>, p: &mut Prepared) -> Result<(), Response> {
    if p.images.is_empty() {
        return Ok(());
    }
    let rows = crate::vision::rows_estimate(p.images.len(), cfg.max_image_rows);
    match budget.reserve(rows) {
        Ok(held) => {
            p.rows_held = Some(held);
            Ok(())
        }
        Err(in_flight) => {
            eprintln!("image rows in flight: {in_flight} of {}; a request with {} images and video frames (up to {rows} rows) is answered 429", budget.max(), p.images.len());
            let msg = format!(
                "too much image work in flight: the image requests being answered hold {in_flight} of {} image tokens (--max-image-rows-in-flight) and this request's {} images and video frames may take up to {rows}; try again in a few seconds",
                budget.max(),
                p.images.len()
            );
            let mut resp = error(StatusCode::TOO_MANY_REQUESTS, "rate_limit_error", msg);
            resp.headers_mut().insert("retry-after", IMAGE_RETRY_AFTER_S.into());
            Err(resp)
        }
    }
}

/// A stream that waits for the engine carries an SSE comment this often, so that a client's idle
/// timeout sees bytes (and so does a long prefill's wait for its first token).
pub(crate) const KEEP_ALIVE: Duration = Duration::from_secs(5);

pub(crate) fn bad_request(msg: impl Into<String>) -> Response {
    error(StatusCode::BAD_REQUEST, "invalid_request_error", msg)
}

fn sha256_32(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let compress = |h: &mut [u32; 8], blk: &[u8; 64]| {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([blk[i * 4], blk[i * 4 + 1], blk[i * 4 + 2], blk[i * 4 + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g; g = f; f = e; e = d.wrapping_add(t1); d = c; c = b; b = a; a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a); h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c); h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e); h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g); h[7] = h[7].wrapping_add(hh);
    };

    let mut chunks = data.chunks_exact(64);
    for blk in &mut chunks {
        let arr: &[u8; 64] = blk.try_into().unwrap();
        compress(&mut h, arr);
    }
    let rem = chunks.remainder();
    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let pad_blocks = if rem.len() < 56 { 1 } else { 2 };
    let bit_len = (data.len() as u64).wrapping_mul(8);
    tail[pad_blocks * 64 - 8..pad_blocks * 64].copy_from_slice(&bit_len.to_be_bytes());
    compress(&mut h, tail[..64].try_into().unwrap());
    if pad_blocks == 2 {
        compress(&mut h, tail[64..128].try_into().unwrap());
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Length-hiding SHA-256 constant-time byte comparison (immune to key-length timing side channels).
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    let da = sha256_32(a);
    let db = sha256_32(b);
    let mut diff: u8 = 0;
    for i in 0..32 {
        diff |= std::hint::black_box(da[i] ^ db[i]);
    }
    std::hint::black_box(diff) == 0
}

pub(crate) fn anthropic_error(status: StatusCode, kind: &str, msg: impl Into<String>) -> Response {
    let body = json!({"type": "error", "error": {"type": kind, "message": msg.into()}});
    let r = (status, [("content-type", "application/json")], body.to_string()).into_response();
    with_cors(with_retry_headers(r, status))
}

pub(crate) fn check_auth_fmt(app: &App, headers: &HeaderMap, anthropic: bool) -> Result<(), Response> {
    let Some(key) = app.current_api_key() else { return Ok(()) };
    let bearer = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer ").or_else(|| v.strip_prefix("bearer ")))
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let x_key = headers
        .get("x-api-key")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let got = bearer.or(x_key).unwrap_or("");
    if !got.is_empty() && ct_eq(got.as_bytes(), key.as_bytes()) {
        Ok(())
    } else if anthropic {
        Err(anthropic_error(
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            "invalid x-api-key or Authorization header",
        ))
    } else {
        Err(error(StatusCode::UNAUTHORIZED, "authentication_error", "invalid API key"))
    }
}

pub(crate) fn check_auth(app: &App, headers: &HeaderMap) -> Result<(), Response> {
    check_auth_fmt(app, headers, false)
}

async fn health(State(app): State<Arc<App>>) -> Response {
    if app.gate.held() {
        let msg = format!("the ring is lent to a development job: requests wait up to {} s\n", app.gate.hold_limit().as_secs());
        (StatusCode::SERVICE_UNAVAILABLE, msg).into_response()
    } else if app.engine.info().is_some() {
        (StatusCode::OK, "ok\n").into_response()
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, "engine not connected\n").into_response()
    }
}

/// The `/metrics` body: the two gauges, the counters and the summaries, in the Prometheus text
/// exposition format. Built from the statics alone, so a test reads the exposition without a server.
fn metrics_body(running: u32, waiting: u32) -> String {
    format!(
        "# TYPE tensorfold:requests_running gauge\ntensorfold:requests_running {running}\n\
# TYPE tensorfold:requests_waiting gauge\ntensorfold:requests_waiting {waiting}\n\
# TYPE tensorfold:generation_tokens_total counter\ntensorfold:generation_tokens_total {}\n\
# TYPE tensorfold:prompt_tokens_total counter\ntensorfold:prompt_tokens_total {}\n\
# TYPE tensorfold:prompt_tokens_cached_total counter\ntensorfold:prompt_tokens_cached_total {}\n\
# TYPE tensorfold:time_to_first_token_seconds summary\ntensorfold:time_to_first_token_seconds_sum {}\ntensorfold:time_to_first_token_seconds_count {}\n\
# TYPE tensorfold:request_prefill_seconds summary\ntensorfold:request_prefill_seconds_sum {}\ntensorfold:request_prefill_seconds_count {}\n",
        GEN_TOTAL.load(Ordering::Relaxed),
        PROMPT_TOTAL.load(Ordering::Relaxed),
        CACHED_TOTAL.load(Ordering::Relaxed),
        TTFT_US_SUM.load(Ordering::Relaxed) as f64 / 1e6,
        TTFT_COUNT.load(Ordering::Relaxed),
        PREFILL_US_SUM.load(Ordering::Relaxed) as f64 / 1e6,
        PREFILL_COUNT.load(Ordering::Relaxed)
    )
}

/// Load gauges for the pipeline scheduler and Prometheus scrapers
/// (`tensorfold:requests_running`, `tensorfold:requests_waiting`). Unauthenticated, like /health.
async fn metrics(State(app): State<Arc<App>>) -> Response {
    let (running, waiting) = app.gate.load();
    (StatusCode::OK, [("content-type", "text/plain; version=0.0.4")], metrics_body(running, waiting)).into_response()
}

#[cfg(test)]
mod metrics_tests {
    use super::*;

    /// Every series a scraper reads is present and every sample is a number: a missing or misnamed
    /// series is how a dashboard silently shows nothing.
    #[test]
    fn the_exposition_has_every_series() {
        let body = metrics_body(2, 1);
        let series = [
            "tensorfold:requests_running 2",
            "tensorfold:requests_waiting 1",
            "tensorfold:generation_tokens_total ",
            "tensorfold:prompt_tokens_total ",
            "tensorfold:prompt_tokens_cached_total ",
            "tensorfold:time_to_first_token_seconds_sum ",
            "tensorfold:time_to_first_token_seconds_count ",
            "tensorfold:request_prefill_seconds_sum ",
            "tensorfold:request_prefill_seconds_count ",
        ];
        for want in series {
            assert!(body.contains(want), "{want} missing from /metrics:\n{body}");
        }
        let samples: Vec<&str> = body.lines().filter(|l| l.starts_with("tensorfold:")).collect();
        assert_eq!(samples.len(), series.len(), "/metrics:\n{body}");
        for line in samples {
            let (name, value) = line.rsplit_once(' ').expect("a sample line has a value");
            assert!(value.parse::<f64>().is_ok(), "not a number: {line}");
            assert!(name.starts_with("tensorfold:"), "unprefixed series: {line}");
        }
    }
}

fn make_model_json(app: &App, id: &str) -> Value {
    let max_len = app.engine.info().map(|i| i.max_context).unwrap_or(1_048_576);
    json!({
        "id": id,
        "display_name": id,
        "description": "DeepSeek-V4.1-Flash on 4x NVIDIA DGX Spark (sparking switchless 200G RDMA ring, 1M ctx, tools, vision, reasoning)",
        "object": "model",
        "created": 1740000000,
        "owned_by": "sparking",
        "root": app.cfg.model_name,
        "max_model_len": max_len,
        "capabilities": {
            "vision": app.cfg.vision_addr.is_some(),
            "tools": true,
            "reasoning": true,
        }
    })
}

async fn models(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    if let Err(r) = check_auth(&app, &headers) {
        return r;
    }
    let body = json!({"object": "list", "data": [make_model_json(&app, &app.cfg.model_name)]});
    (StatusCode::OK, [("content-type", "application/json")], body.to_string()).into_response()
}

async fn model_by_id(
    State(app): State<Arc<App>>,
    headers: HeaderMap,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Response {
    if let Err(r) = check_auth(&app, &headers) {
        return r;
    }
    let id = id.trim_matches('/');
    let name = if id.is_empty() { app.cfg.model_name.as_str() } else { id };
    let body = make_model_json(&app, name);
    (StatusCode::OK, [("content-type", "application/json")], body.to_string()).into_response()
}

// ------------------------------------------------------------------ request → prompt

/// What the request asks for, with the prompt rendered.
pub struct Prepared {
    pub prompt: String,
    pub special_spans: Option<Vec<(usize, usize)>>,
    pub mode: ThinkingMode,
    pub tools: bool,
    pub stream: bool,
    pub include_usage: bool,
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub seed: Option<u64>,
    pub stops: Vec<String>,
    /// besides EOS, unless ignore_eos
    pub stop_ids: Vec<u32>,
    pub ignore_eos: bool,
    /// vision: the image records in prompt order (encoding.py's), one per placeholder; empty for text
    pub images: Vec<Value>,
    /// vision: this request's share of the image rows in flight (`hold_image_rows`), given back when
    /// the request ends, however it ends; None for text
    pub rows_held: Option<crate::vision::RowsHeld>,
    /// copy drafts: the texts of the request's `prediction` (OpenAI's predicted outputs), in order; empty
    /// for none or for a shape this server does not know
    pub prediction: Vec<String>,
}

/// The request's `prediction` as texts: `{"type": "content", "content": "text"}` or `"content": [{"type":
/// "text", "text": "..."}, ...]` (OpenAI's predicted-outputs shape). It only ever drafts, so anything else
/// (another type, wrong value types, empty or oversized text) is no prediction rather than an error.
pub fn prediction_texts(v: Option<&Value>) -> Vec<String> {
    const MAX_BYTES: usize = 4 << 20;
    let Some(p) = v.and_then(Value::as_object) else { return Vec::new() };
    if p.get("type").and_then(Value::as_str) != Some("content") {
        return Vec::new();
    }
    let mut out = Vec::new();
    match p.get("content") {
        Some(Value::String(s)) => out.push(s.clone()),
        Some(Value::Array(a)) => {
            for part in a {
                match (part.get("type").and_then(Value::as_str), part.get("text").and_then(Value::as_str)) {
                    (Some("text"), Some(t)) => out.push(t.to_string()),
                    _ => return Vec::new(),
                }
            }
        }
        _ => {}
    }
    out.retain(|s| !s.is_empty());
    if out.iter().map(String::len).sum::<usize>() > MAX_BYTES {
        out.clear();
    }
    out
}

fn num_f64(v: &Value) -> Option<f64> {
    v.as_number().and_then(|n| n.to_string().parse::<f64>().ok())
}

fn num_i64(v: &Value) -> Option<i64> {
    let s = v.as_number()?.to_string();
    if s.contains(['.', 'e', 'E']) {
        let f: f64 = s.parse().ok()?;
        return (f.fract() == 0.0 && f.abs() < 9e15).then_some(f as i64);
    }
    s.parse().ok()
}

/// API effort names mapped to the publisher's 1-100 prompt hint. Zero selects chat mode; None is the
/// server's default effort (--effort, 75). These hints guide reasoning; they do not impose a
/// reasoning-token limit.
///
/// A name this server already took keeps the value it had, so a client that sends it gets the same
/// prompt as before: low 50, high and xhigh 75, max 100 (the publisher's tiers), and medium the
/// default effort. `none`, `minimal` and `ultra` are the new names.
const EFFORT_LEVELS: &[(&str, Option<i64>)] = &[
    ("none", Some(0)), ("minimal", Some(1)), ("low", Some(50)), ("medium", None),
    ("high", Some(75)), ("xhigh", Some(75)), ("ultra", Some(95)), ("max", Some(100)),
];

fn invalid_effort(v: &Value) -> String {
    format!("invalid reasoning_effort {v}; allowed values: none, minimal, low, medium, high, xhigh, ultra, max, or a number from 1 to 100")
}

/// A request's own `thinking` field, the on/off switch other OpenAI-compatible servers take:
/// `{"type": "enabled"}` or `{"type": "disabled"}` (other keys, such as budget_tokens, are ignored), or
/// a plain boolean. `auto` and `adaptive` leave the choice to the server default. Anything else is an
/// error rather than a switch that is silently ignored.
fn thinking_switch(v: &Value) -> Result<Option<bool>, String> {
    let kind = match v {
        Value::Bool(b) => return Ok(Some(*b)),
        Value::Object(o) => match o.get("type") {
            None | Some(Value::Null) => return Ok(None),
            Some(t) => t,
        },
        other => other,
    };
    match kind.as_str() {
        Some("enabled") => Ok(Some(true)),
        Some("disabled") => Ok(Some(false)),
        Some("auto" | "adaptive") => Ok(None),
        _ => Err(format!("invalid thinking type {kind}; allowed values: enabled, disabled, auto")),
    }
}

/// The effort a request names, wherever it names it (the top-level field or an alias): one of the
/// names above (case and surrounding spaces do not matter, as before), an integer 1-100 as it is, an
/// OpenAI fraction in [0, 1] times 100, or such a number in a string ("40"). Anything else is an error:
/// a typo no longer falls back to the default silently.
pub fn effort_budget(v: Option<&Value>, default: i64) -> Result<i64, String> {
    match v {
        None | Some(Value::Null) => Ok(default),
        Some(Value::String(s)) => {
            let t = s.trim().to_ascii_lowercase();
            if t == "off" {
                return Ok(0);
            }
            if let Some((_, budget)) = EFFORT_LEVELS.iter().find(|(name, _)| *name == t) {
                return Ok(budget.unwrap_or(default));
            }
            // a number in a string is read the way it always was, as a float: "40" is 40, "0.5" is 50
            // and "1" is the fraction 1.0, so 100
            match t.parse::<f64>() {
                Ok(f) if f.is_finite() && f != 0.0 => effort_budget(Some(&json!(f)), default).map_err(|_| invalid_effort(v.unwrap())),
                _ => Err(invalid_effort(v.unwrap())),
            }
        }
        Some(n @ Value::Number(_)) => {
            let s = n.as_number().unwrap().to_string();
            let f = num_f64(n).unwrap_or(f64::NAN);
            if !s.contains(['.', 'e', 'E']) && (1.0..=100.0).contains(&f) {
                Ok(f as i64)
            } else if s.contains(['.', 'e', 'E']) && (0.0..=1.0).contains(&f) {
                Ok(((f * 100.0).round() as i64).clamp(1, 100))
            } else if (1.0..=100.0).contains(&f) {
                Ok(f.round() as i64)
            } else {
                Err(invalid_effort(n))
            }
        }
        Some(v) => Err(invalid_effort(v)),
    }
}

/// The tool payload the kit's SGLang renders: the function's name, description, parameters and
/// strict, in that order, and only those the client sent.
fn tool_payload(t: &Value) -> Result<Value, String> {
    let f = t.get("function").and_then(Value::as_object).ok_or("each tool needs a function object")?;
    if !f.get("name").map_or(false, Value::is_string) {
        return Err("each tool function needs a name".into());
    }
    let mut out = Map::new();
    for k in ["name", "description", "parameters", "strict"] {
        if let Some(v) = f.get(k) {
            if !v.is_null() {
                out.insert(k.into(), v.clone());
            }
        }
    }
    let mut tool = json!({"type": "function", "function": Value::Object(out)});
    if let Some(ns) = t.get("namespace").filter(|v| !v.is_null()) {
        tool["namespace"] = ns.clone(); // 1017's encoding qualifies the name with it; V4.1's ignores it
    }
    Ok(tool)
}

/// A tool call for the API, as 1017's tool_calls_to_openai_format makes it: a `namespace::name` the
/// model wrote is the bare name, with the namespace beside the function (api_tool_name).
pub(crate) fn tool_call_json(enc: Encoding, index: Option<usize>, id_hex: String, name: &str, args: String) -> Value {
    let (ns, name) = api_tool_name(enc, name);
    let mut call = json!({"id": format!("call_{id_hex}"), "type": "function", "function": {"name": name, "arguments": args}});
    if let Some(i) = index {
        call["index"] = json!(i);
    }
    if let Some(ns) = ns {
        call["namespace"] = json!(ns);
    }
    call
}

/// Messages for the encoder: OpenAI fields only, developer → system, null content → "".
fn convert_messages(msgs: &[Value], vision: bool) -> Result<Vec<Value>, String> {
    let mut out = Vec::with_capacity(msgs.len());
    for (i, m) in msgs.iter().enumerate() {
        let o = m.as_object().ok_or(format!("messages[{i}] is not an object"))?;
        let role = o.get("role").and_then(Value::as_str).ok_or(format!("messages[{i}] has no role"))?;
        let role = match role {
            "developer" => "system",
            r @ ("system" | "user" | "assistant" | "tool") => r,
            r => return Err(format!("messages[{i}]: unsupported role {r:?}")),
        };
        let mut n = Map::new();
        n.insert("role".into(), json!(role));
        let content = match o.get("content") {
            None | Some(Value::Null) => json!(""),
            Some(Value::Array(parts)) => {
                for p in parts {
                    match p.get("type").and_then(Value::as_str) {
                        Some("image_url" | "image") if vision => {}
                        Some("input_image" | "video_url" | "input_audio" | "audio_url") if vision => {
                            return Err("audio and video input are not supported; images go in image_url parts".into())
                        }
                        Some("image_url" | "image" | "input_image" | "video_url" | "input_audio" | "audio_url") => {
                            return Err("image, audio and video input are not supported".into())
                        }
                        _ => {}
                    }
                }
                Value::Array(parts.clone())
            }
            Some(c) => c.clone(),
        };
        n.insert("content".into(), content);
        for k in ["name", "tool_calls", "tool_call_id", "reasoning_content"] {
            if let Some(v) = o.get(k) {
                if !v.is_null() {
                    n.insert(k.into(), v.clone());
                }
            }
        }
        if !n.contains_key("reasoning_content") {
            if let Some(Value::String(r)) = o.get("reasoning") {
                n.insert("reasoning_content".into(), json!(r));
            }
        }
        out.push(Value::Object(n));
    }
    Ok(out)
}

pub fn prepare(cfg: &ServerConfig, req: &Value) -> Result<Prepared, String> {
    let r = req.as_object().ok_or("the request body must be a JSON object")?;
    let msgs = r.get("messages").and_then(Value::as_array).ok_or("messages must be a list")?;
    if msgs.is_empty() {
        return Err("messages must not be empty".into());
    }
    if let Some(n) = r.get("n").filter(|v| !v.is_null()) {
        if num_i64(n) != Some(1) {
            return Err("only n = 1 is supported".into());
        }
    }
    let mut messages = convert_messages(msgs, cfg.vision_addr.is_some())?;
    messages.iter_mut().for_each(crate::encoding::neutralize_image_placeholder);

    if let Some(rf) = r.get("response_format").filter(|v| v.is_object()) {
        crate::agents::apply_response_format_in_place(&mut messages, rf);
    }

    // tools, hosted on a leading system message
    let (tool_choice_none, tool_choice_hint, forced_tool_name) = crate::agents::parse_tool_choice(r.get("tool_choice"));
    let mut tools: Vec<Value> = match r.get("tools") {
        Some(Value::Array(ts)) if !ts.is_empty() && !tool_choice_none => ts.iter().map(tool_payload).collect::<Result<_, _>>()?,
        _ => Vec::new(),
    };
    if let Some(ref target) = forced_tool_name {
        let filtered: Vec<Value> = tools
            .iter()
            .filter(|t| t.get("function").and_then(|f| f.get("name")).and_then(Value::as_str) == Some(target.as_str()))
            .cloned()
            .collect();
        if !filtered.is_empty() {
            tools = filtered;
        }
    }
    if let Some(hint) = tool_choice_hint {
        if !tools.is_empty() {
            crate::agents::prepend_system_hint(&mut messages, &hint);
        }
    }
    if !tools.is_empty() {
        if messages[0]["role"] != "system" {
            messages.insert(0, json!({"role": "system", "content": ""}));
        }
        messages[0].as_object_mut().unwrap().insert("tools".into(), Value::Array(tools.clone()));
    }

    // Thinking and effort. A request that sends what it sent before is answered as before:
    //   - on: `chat_template_kwargs.thinking` / `.enable_thinking`, a top-level `reasoning_effort`,
    //     `reasoning.effort` or `reasoning.enabled`; otherwise the server default (--thinking). An
    //     effort inside chat_template_kwargs only says how much: alone it does not switch thinking on.
    //   - how much: the effort in chat_template_kwargs, else the top-level one, else `reasoning`'s.
    // Two things are new. The request's own `thinking` field is a switch too. And every explicit
    // off-switch wins: any of the switches set to off, or any effort field saying `none`, gives chat
    // mode whatever else the request carries, so a request never thinks against an off-switch it sent.
    // Every effort field is validated, also one that another field shadows.
    let ctk = r.get("chat_template_kwargs").and_then(Value::as_object);
    let reasoning = r.get("reasoning").and_then(Value::as_object);
    let given = |v: Option<&'_ Value>| v.filter(|v| !v.is_null()).cloned();
    let top_effort = given(r.get("reasoning_effort"));
    let template_effort = given(ctk.and_then(|c| c.get("reasoning_effort")));
    let nested_effort = given(reasoning.and_then(|c| c.get("effort")));
    let nested_reasoning_effort = given(reasoning.and_then(|c| c.get("reasoning_effort")));
    let mut effort_off = false;
    for effort in [&top_effort, &template_effort, &nested_effort, &nested_reasoning_effort].into_iter().flatten() {
        effort_off |= effort_budget(Some(effort), cfg.default_effort)? == 0;
    }
    let switch = |v: Option<&'_ Value>| v.filter(|v| !v.is_null()).map(|v| truthy(Some(v)));
    let switches = [
        r.get("thinking").filter(|v| !v.is_null()).map(thinking_switch).transpose()?.flatten(),
        switch(r.get("enable_thinking")),
        switch(ctk.and_then(|c| c.get("thinking"))),
        switch(ctk.and_then(|c| c.get("enable_thinking"))),
        switch(reasoning.and_then(|c| c.get("enabled"))),
    ];
    let off = effort_off || switches.contains(&Some(false));
    let asked = switches.contains(&Some(true)) || top_effort.is_some() || nested_effort.is_some();
    let thinking = !off && (asked || cfg.default_thinking);
    // `reasoning.effort`, when the key is there at all, hides `reasoning.reasoning_effort` (as before)
    let nested = given(reasoning.and_then(|c| c.get("effort").or_else(|| c.get("reasoning_effort"))));
    let effort = effort_budget(template_effort.as_ref().or(top_effort.as_ref()).or(nested.as_ref()), cfg.default_effort)?;
    // The encoder accepts 1-100 even in chat mode, where it omits the effort prefix.
    let budget = json!(if effort == 0 { cfg.default_effort } else { effort });
    let mode = if thinking { ThinkingMode::Thinking } else { ThinkingMode::Chat };
    let mut o = EncodeOptions::new(mode);
    o.reasoning_effort = Some(&budget);
    o.encoding = cfg.encoding;
    let (encoded, images) = encode_messages_prompt(&messages, &o).map_err(|e| format!("cannot encode messages: {e}"))?;
    let prompt = encoded.text;
    let special_spans = encoded.special_spans;
    if images.len() > crate::vision::MAX_IMAGES {
        return Err(format!("at most {} images per request", crate::vision::MAX_IMAGES));
    }

    // sampling and limits
    let max_tokens = match r.get("max_completion_tokens").filter(|v| !v.is_null()).or(r.get("max_tokens").filter(|v| !v.is_null())) {
        None => cfg.max_tokens_cap,
        Some(v) => match num_i64(v) {
            Some(n) if n >= 1 => (n as u64).min(cfg.max_tokens_cap as u64) as u32,
            _ => return Err("max_tokens must be a positive integer".into()),
        },
    };
    let fnum = |k: &str| r.get(k).filter(|v| !v.is_null()).map(|v| num_f64(v).ok_or(format!("{k} must be a number"))).transpose();
    let mut temperature = fnum("temperature")?.map_or(cfg.default_temperature, |t| t as f32);
    let mut top_p = fnum("top_p")?.map_or(cfg.default_top_p, |t| t as f32);
    if !(0.0..=100.0).contains(&temperature) || !(0.0..=1.0).contains(&top_p) {
        return Err("temperature must be >= 0 and top_p in [0, 1]".into());
    }
    if top_p == 0.0 {
        temperature = 0.0;
        top_p = 1.0;
    }
    let top_k = fnum("top_k")?.map_or(0, |k| if k > 0.0 { k as u32 } else { 0 });
    let seed = r.get("seed").filter(|v| !v.is_null()).map(|v| num_i64(v).map(|s| s as u64).ok_or("seed must be an integer")).transpose()?;
    let stops = match r.get("stop") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a.iter().map(|s| s.as_str().map(str::to_string).ok_or("stop must be strings")).collect::<Result<_, _>>()?,
        _ => return Err("stop must be a string or a list of strings".into()),
    };
    let stop_ids: Vec<u32> = match r.get("stop_token_ids") {
        Some(Value::Array(a)) => a.iter().filter_map(|v| num_i64(v).map(|x| x as u32)).collect(),
        _ => Vec::new(),
    };
    let ignore_eos = truthy(r.get("ignore_eos"));
    let stream = truthy(r.get("stream"));
    let include_usage = truthy(r.get("stream_options").and_then(|s| s.get("include_usage")));
    Ok(Prepared {
        prompt,
        special_spans,
        mode,
        tools: !tools.is_empty(),
        stream,
        include_usage,
        max_tokens,
        temperature,
        top_p,
        top_k,
        seed,
        stops,
        stop_ids,
        ignore_eos,
        prediction: if cfg.prediction { prediction_texts(r.get("prediction")) } else { Vec::new() },
        images,
        rows_held: None,
    })
}

// ------------------------------------------------------------------ generation

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Finish {
    Stop,
    Length,
    ToolCalls,
}

impl Finish {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Finish::Stop => "stop",
            Finish::Length => "length",
            Finish::ToolCalls => "tool_calls",
        }
    }
}

pub(crate) struct Usage {
    pub(crate) prompt: usize,
    pub(crate) cached: u32,
    pub(crate) completion: usize,
    pub(crate) reasoning: usize,
}

impl Usage {
    pub(crate) fn json(&self) -> Value {
        json!({"prompt_tokens": self.prompt, "completion_tokens": self.completion,
               "total_tokens": self.prompt + self.completion,
               "prompt_tokens_details": {"cached_tokens": self.cached},
               "completion_tokens_details": {"reasoning_tokens": self.reasoning}})
    }
}

/// One request in flight on the engine: decodes, stops, guards and parses its token stream.
pub(crate) struct Gen {
    app: Arc<App>,
    /// counts the request in flight at the gate until it ends (or its client goes away)
    _pass: Pass,
    pub(crate) req_id: u64,
    pub(crate) session_id: u64,
    prompt_text: String,
    pub(crate) prompt_ids: Vec<u32>,
    img_spans: Option<Vec<crate::session::ImageSpanKey>>,
    rx: mpsc::UnboundedReceiver<EngineEvent>,
    stop_ids: Vec<u32>,
    stopper: StopMatcher,
    parser: StreamParser,
    dec: StreamDecoder,
    /// every id the engine sent (the session holds these)
    ids: Vec<u32>,
    /// ids that count as output (up to a stop string, a loop or a stop id)
    kept: usize,
    gen_bytes: Vec<u8>,
    gen_ends: Vec<usize>,
    stopped: Option<Finish>,
    done: bool,
    /// Engine connection epoch at submit time: a reaper must not commit into a restarted engine.
    submit_epoch: u64,
    t0: Instant,
    first_token: Option<Instant>,
}

impl Gen {
    pub(crate) fn matched_stop(&self) -> Option<&str> {
        self.stopper.matched()
    }

    /// Feed engine events until something can be sent. Returns the deltas and, at the end, the
    /// finish reason and usage.
    pub(crate) async fn next(&mut self, out: &mut Vec<Delta>) -> Option<Result<(Finish, Usage), String>> {
        loop {
            let ev = match self.rx.recv().await {
                Some(ev) => ev,
                None => return Some(Err("engine stream ended".into())),
            };
            match ev {
                EngineEvent::Tokens(t) => {
                    self.first_token.get_or_insert_with(Instant::now);
                    GEN_TOTAL.fetch_add(t.ids.len() as u64, Ordering::Relaxed);
                    for &id in &t.ids {
                        self.ids.push(id);
                        if self.stopped.is_some() {
                            continue;
                        }
                        self.kept = self.ids.len();
                        if self.app.cfg.loop_guard.is_some() {
                            let tb = self.app.tok.token_bytes(id);
                            self.gen_bytes.extend_from_slice(tb);
                            self.gen_ends.push(self.gen_bytes.len());
                        }
                        if self.stop_ids.contains(&id) {
                            // a stop id ends the output; its text is not part of the answer
                            self.flush(out);
                            self.stopped = Some(Finish::Stop);
                            continue;
                        }
                        let mut text = String::new();
                        self.dec.push(&self.app.tok, id, &mut text);
                        let (pass, hit) = self.stopper.push(&text);
                        self.parser.push(&pass, out);
                        if hit {
                            self.stopped = Some(Finish::Stop);
                            self.app.engine.cancel(self.req_id);
                        }
                    }
                    if self.stopped.is_none() {
                        if let Some(g) = &self.app.cfg.loop_guard {
                            let out_ids = &self.ids[..self.kept];
                            let from = out_ids.len().saturating_sub(LINE_WINDOW_TOKENS);
                            let start = if from == 0 { 0 } else { self.gen_ends[from - 1] };
                            let tail = String::from_utf8_lossy(&self.gen_bytes[start..]);
                            if let Some(keep) = g.check(out_ids, &tail) {
                                eprintln!("req {}: repetition loop after {} tokens; keeping {keep}", self.req_id, out_ids.len());
                                self.stopped = Some(Finish::Stop);
                                self.app.engine.cancel(self.req_id);
                            }
                        }
                    }
                    if !out.is_empty() {
                        return None;
                    }
                }
                EngineEvent::Done(d) => {
                    self.done = true;
                    if d.reason == DoneReason::Error {
                        self.app.sessions.lock().unwrap().abandon(self.session_id);
                        self.app.engine.release(self.session_id);
                        return Some(Err(if d.error.is_empty() { "engine error".into() } else { d.error }));
                    }
                    if self.stopped.is_none() {
                        self.flush(out);
                    }
                    self.parser.finish(out);
                    let finish = if self.parser.tool_calls_seen() > 0 {
                        Finish::ToolCalls
                    } else if let Some(f) = self.stopped {
                        f
                    } else {
                        match d.reason {
                            DoneReason::Stop | DoneReason::Cancelled => Finish::Stop,
                            _ => Finish::Length,
                        }
                    };
                    let kept = &self.ids[..self.kept];
                    let reasoning = match self.app.think_end_id {
                        Some(te) if self.parser_was_thinking() => kept.iter().position(|&x| x == te).unwrap_or(kept.len()),
                        _ => 0,
                    };
                    if d.reason == DoneReason::Cancelled && self.ids.is_empty() {
                        // Cancelled during prefill: keep the prefix the engine actually prefilled,
                        // so a retry reuses it instead of starting cold. `self.done` is already true,
                        // so Gen::drop will not run if this future is cancelled across the
                        // spawn_blocking awaits below; ReaperGuard owns the session cleanup.
                        let mut rguard = ReaperGuard {
                            app: self.app.clone(),
                            sid: self.session_id,
                            submit_epoch: self.submit_epoch,
                            is_images: self.img_spans.is_some(),
                            active: true,
                        };
                        let prefilled = d.prefilled_tokens as usize;
                        let min_keep = self.app.cancel_keep_min_tok();
                        let is_existing = self.app.sessions.lock().unwrap()
                            .is_existing(self.session_id, self.img_spans.is_some());
                        let eff_min = if is_existing { 1 } else { min_keep };
                        if is_existing && prefilled == 0 {
                            // Engine may have discarded the in-place session (probe_q == 0):
                            // abandon + release so frontend and engine state cannot diverge.
                            self.app.sessions.lock().unwrap().abandon(self.session_id);
                            if self.app.engine.epoch() == self.submit_epoch {
                                self.app.engine.release(self.session_id);
                            }
                            rguard.disarm();
                        } else if prefilled == 0
                            || prefilled > self.prompt_ids.len()
                            || (!is_existing && min_keep == 0)
                            || prefilled < eff_min
                        {
                            // Cancelled in queue, bogus prefilled count, or below the keep threshold.
                        } else if prefilled == self.prompt_ids.len() {
                            if let Some(spans) = self.img_spans.clone() {
                                self.app.sessions.lock().unwrap()
                                    .finish_images(self.session_id, &self.prompt_ids, &spans, &[]);
                                rguard.disarm();
                            } else {
                                let prompt_text = self.prompt_text.clone();
                                let prompt_ids = self.prompt_ids.clone();
                                let tok = self.app.tok.clone();
                                let pf = tokio::task::spawn_blocking(move || {
                                    SessionTable::prepare_finish(&prompt_text, &prompt_ids, &[], &tok)
                                }).await;
                                if self.app.engine.epoch() == self.submit_epoch {
                                    if let Ok(pf) = pf {
                                        let evicted = self.app.sessions.lock().unwrap().commit_finish(self.session_id, pf);
                                        release_evicted(&self.app, self.submit_epoch, evicted);
                                        rguard.disarm();
                                    }
                                }
                            }
                        } else {
                            if let Some(spans) = self.img_spans.clone() {
                                let k = self.app.sessions.lock().unwrap()
                                    .finish_images_partial(self.session_id, &self.prompt_ids, &spans, prefilled);
                                if k > 0 {
                                    rguard.disarm();
                                }
                            } else {
                                let prompt_text = self.prompt_text.clone();
                                let prompt_ids = self.prompt_ids.clone();
                                let tok = self.app.tok.clone();
                                let pf = tokio::task::spawn_blocking(move || {
                                    SessionTable::prepare_partial_finish(&prompt_text, &prompt_ids, prefilled, &tok)
                                }).await;
                                if self.app.engine.epoch() == self.submit_epoch {
                                    if let Ok(Some(pf)) = pf {
                                        let evicted = self.app.sessions.lock().unwrap().commit_finish(self.session_id, pf);
                                        release_evicted(&self.app, self.submit_epoch, evicted);
                                        rguard.disarm();
                                    }
                                }
                            }
                        }
                        // `rguard` drops here: if nothing was committed, it cancels the plan and
                        // releases a fresh placeholder (only in the submit epoch).
                    } else if let Some(spans) = self.img_spans.clone() {
                        self.app.sessions.lock().unwrap().finish_images(self.session_id, &self.prompt_ids, &spans, &self.ids);
                    } else {
                        let pf = SessionTable::prepare_finish(&self.prompt_text, &self.prompt_ids, &self.ids, &self.app.tok);
                        let evicted = self.app.sessions.lock().unwrap().commit_finish(self.session_id, pf);
                        release_evicted(&self.app, self.submit_epoch, evicted);
                    }
                    // cached is the reused prefix of the prompt, not an extra counter: scrapers
                    // derive cold prefill as prompt - cached, so clamp instead of letting it exceed.
                    let prompt = self.prompt_ids.len();
                    let usage = Usage { prompt, cached: d.cached_tokens.min(prompt as u32), completion: self.kept, reasoning };
                    let total = self.t0.elapsed().as_secs_f64();
                    let ttft = self.first_token.map_or(total, |t| (t - self.t0).as_secs_f64());
                    if !(d.reason == DoneReason::Cancelled && self.ids.is_empty()) {
                        PROMPT_TOTAL.fetch_add(usage.prompt as u64, Ordering::Relaxed);
                        CACHED_TOTAL.fetch_add(usage.cached as u64, Ordering::Relaxed);
                        TTFT_US_SUM.fetch_add((ttft * 1e6) as u64, Ordering::Relaxed);
                        TTFT_COUNT.fetch_add(1, Ordering::Relaxed);
                        PREFILL_US_SUM.fetch_add(d.prefill_us, Ordering::Relaxed);
                        PREFILL_COUNT.fetch_add(1, Ordering::Relaxed);
                    }
                    if let Some(dir) = &self.app.cfg.dump_dir {
                        // the output's ids: the first `kept` count as output, the rest came after a stop
                        let rec = json!({"req_id": self.req_id, "ids": self.ids, "kept": self.kept, "finish": finish.as_str(),
                            "usage": usage.json(), "ttft_s": ttft, "total_s": total});
                        if let Err(e) = std::fs::write(dir.join(format!("{:06}.out.json", self.req_id)), rec.to_string()) {
                            eprintln!("dump: {e}");
                        }
                    }
                    eprintln!(
                        "req {} session {}: prompt {} (cached {}), completion {}, {}; ttft {:.3} s, {:.1} tok/s",
                        self.req_id,
                        self.session_id,
                        usage.prompt,
                        usage.cached,
                        usage.completion,
                        finish.as_str(),
                        ttft,
                        if total > ttft && usage.completion > 1 { (usage.completion - 1) as f64 / (total - ttft) } else { 0.0 }
                    );
                    return Some(Ok((finish, usage)));
                }
            }
        }
    }

    /// Pass on the text still held by the decoder and the stop matcher.
    fn flush(&mut self, out: &mut Vec<Delta>) {
        let mut rest = String::new();
        self.dec.finish(&mut rest);
        let (pass, hit) = self.stopper.push(&rest);
        self.parser.push(&pass, out);
        if !hit {
            let tail = self.stopper.finish();
            self.parser.push(&tail, out);
        }
    }

    fn parser_was_thinking(&self) -> bool {
        self.prompt_text.ends_with(crate::encoding::THINK_START)
    }
}

fn release_evicted(app: &App, submit_epoch: u64, evicted: Vec<u64>) {
    if evicted.is_empty() || app.engine.epoch() != submit_epoch {
        return;
    }
    for sid in evicted {
        app.engine.release(sid);
    }
}

/// RAII cleanup for the async reaper spawned by `Gen::drop`: any early return, `JoinError`,
/// or panic un-busies (and, for a fresh placeholder, removes + releases) the session, without
/// leaking a `Release` into a newer engine epoch.
struct ReaperGuard {
    app: Arc<App>,
    sid: u64,
    submit_epoch: u64,
    is_images: bool,
    active: bool,
}

impl ReaperGuard {
    fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for ReaperGuard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let removed = {
            let mut t = self.app.sessions.lock().unwrap();
            if self.is_images { t.cancel_plan_images(self.sid) } else { t.cancel_plan(self.sid) }
        };
        if removed && self.app.engine.epoch() == self.submit_epoch {
            self.app.engine.release(self.sid);
        }
    }
}

/// Async tail of `Gen::drop` for a cancelled request with a large prompt: wait briefly for the
/// engine's Done(prefilled_tokens) after Cancel, then keep the prefix snapshot instead of dropping
/// the session. `ReaperGuard` guarantees the session is un-busied on every exit path.
#[allow(clippy::too_many_arguments)]
async fn reap_abandoned(
    app: Arc<App>,
    mut rx: mpsc::UnboundedReceiver<EngineEvent>,
    sid: u64,
    req_id: u64,
    submit_epoch: u64,
    min_keep: usize,
    prompt_ids: Vec<u32>,
    prompt_text: String,
    img_spans: Option<Vec<crate::session::ImageSpanKey>>,
) {
    let mut rguard = ReaperGuard {
        app: app.clone(),
        sid,
        submit_epoch,
        is_images: img_spans.is_some(),
        active: true,
    };
    let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
    let mut late_ids: Vec<u32> = Vec::new();
    let mut done: Option<crate::protocol::Done> = None;
    loop {
        match tokio::time::timeout_at(deadline, rx.recv()).await {
            Ok(Some(EngineEvent::Tokens(t))) => late_ids.extend(t.ids),
            Ok(Some(EngineEvent::Done(d))) => {
                done = Some(d);
                break;
            }
            Ok(None) | Err(_) => break,
        }
    }
    if app.engine.epoch() != submit_epoch {
        return;
    }
    match done {
        Some(d) if d.reason == DoneReason::Error => {
            app.sessions.lock().unwrap().abandon(sid);
            if app.engine.epoch() == submit_epoch {
                app.engine.release(sid);
            }
            rguard.disarm();
        }
        Some(_) | None if !late_ids.is_empty() && app.engine.info().is_some() => {
            if let Some(spans) = img_spans {
                app.sessions.lock().unwrap().finish_images(sid, &prompt_ids, &spans, &late_ids);
                rguard.disarm();
            } else {
                let tok = app.tok.clone();
                let pf = tokio::task::spawn_blocking(move || {
                    SessionTable::prepare_finish(&prompt_text, &prompt_ids, &late_ids, &tok)
                })
                .await;
                if app.engine.epoch() == submit_epoch {
                    if let Ok(pf) = pf {
                        let evicted = app.sessions.lock().unwrap().commit_finish(sid, pf);
                        release_evicted(&app, submit_epoch, evicted);
                        rguard.disarm();
                    }
                }
            }
        }
        Some(d) if d.reason == DoneReason::Cancelled && d.prefilled_tokens == 0 => {
            let is_existing = app.sessions.lock().unwrap().is_existing(sid, img_spans.is_some());
            if is_existing {
                // Engine may have discarded the in-place session (probe_q == 0): abandon + release
                // so dsfront never retains a stale entry after engine-side eviction.
                app.sessions.lock().unwrap().abandon(sid);
                if app.engine.epoch() == submit_epoch {
                    app.engine.release(sid);
                }
                rguard.disarm();
            }
        }
        Some(d) if d.reason == DoneReason::Cancelled
            && (d.prefilled_tokens as usize) > 0
            && (d.prefilled_tokens as usize) <= prompt_ids.len() =>
        {
            let prefilled = d.prefilled_tokens as usize;
            let is_existing = app.sessions.lock().unwrap().is_existing(sid, img_spans.is_some());
            let eff_min = if is_existing { 1 } else { min_keep };
            if prefilled >= eff_min {
                if let Some(spans) = img_spans {
                    let kept = app.sessions.lock().unwrap()
                        .finish_images_partial(sid, &prompt_ids, &spans, prefilled);
                    if kept > 0 {
                        eprintln!(
                            "req {req_id} session {sid}: cancelled mid-prefill, kept {kept}/{} prefix tokens",
                            prompt_ids.len()
                        );
                        rguard.disarm();
                    }
                } else {
                    let prompt_len = prompt_ids.len();
                    let tok = app.tok.clone();
                    let pf = tokio::task::spawn_blocking(move || {
                        SessionTable::prepare_partial_finish(&prompt_text, &prompt_ids, prefilled, &tok)
                    })
                    .await;
                    if app.engine.epoch() != submit_epoch {
                        return;
                    }
                    if let Ok(Some(pf)) = pf {
                        let kept_k = pf.ids.len();
                        let evicted = app.sessions.lock().unwrap().commit_finish(sid, pf);
                        release_evicted(&app, submit_epoch, evicted);
                        eprintln!(
                            "req {req_id} session {sid}: cancelled mid-prefill, kept {kept_k}/{prompt_len} prefix tokens"
                        );
                        rguard.disarm();
                    }
                }
            }
        }
        _ => {}
    }
}

impl Drop for Gen {
    fn drop(&mut self) {
        if self.done {
            return;
        }
        self.app.engine.cancel(self.req_id);
        if self.ids.is_empty() {
            let min_keep = self.app.cancel_keep_min_tok();
            let is_existing = self.app.sessions.lock().unwrap().is_existing(self.session_id, self.img_spans.is_some());
            if min_keep > 0 && (self.prompt_ids.len() >= min_keep || is_existing) {
                if let Ok(handle) = tokio::runtime::Handle::try_current() {
                    // Wait briefly for the engine's Done(prefilled_tokens) after Cancel, then keep
                    // the prefix snapshot instead of dropping the session. `_pass` stays on `self`
                    // and is released as soon as drop returns.
                    let (_tx, dummy_rx) = mpsc::unbounded_channel();
                    let rx = std::mem::replace(&mut self.rx, dummy_rx);
                    let prompt_ids = std::mem::take(&mut self.prompt_ids);
                    let prompt_text = std::mem::take(&mut self.prompt_text);
                    let img_spans = self.img_spans.take();
                    handle.spawn(reap_abandoned(
                        self.app.clone(),
                        rx,
                        self.session_id,
                        self.req_id,
                        self.submit_epoch,
                        min_keep,
                        prompt_ids,
                        prompt_text,
                        img_spans,
                    ));
                    return;
                }
            }
            // Cancelled during prefill before the first token: cancel the plan instead of
            // finishing it. A brand-new placeholder is removed and freed on the engine; an
            // existing in-place session stays intact.
            let removed = {
                let mut t = self.app.sessions.lock().unwrap();
                if self.img_spans.is_some() { t.cancel_plan_images(self.session_id) } else { t.cancel_plan(self.session_id) }
            };
            if removed && self.app.engine.epoch() == self.submit_epoch {
                self.app.engine.release(self.session_id);
            }
            return;
        }
        // The client went away mid-request. A cancelled session keeps what it processed, of
        // which what we received is a prefix: still good for the conversation's next turn.
        if let Some(spans) = &self.img_spans {
            self.app.sessions.lock().unwrap().finish_images(self.session_id, &self.prompt_ids, spans, &self.ids);
        } else {
            let pf = SessionTable::prepare_finish(&self.prompt_text, &self.prompt_ids, &self.ids, &self.app.tok);
            let evicted = self.app.sessions.lock().unwrap().commit_finish(self.session_id, pf);
            release_evicted(&self.app, self.submit_epoch, evicted);
        }
    }
}

/// Cancellation-safe handoff for `start()`'s `spawn_blocking` planning step: if the HTTP client
/// disconnects while `spawn_blocking` is running (or before the future is re-polled), the planned
/// `busy` session is guaranteed to be un-busied / removed and any evicted sessions released.
struct PlanDropState {
    aborted: bool,
    planned: Option<(u64, Vec<u64>)>,
}

struct PlanDropGuard {
    app: Arc<App>,
    submit_epoch: u64,
    state: Arc<Mutex<PlanDropState>>,
    disarmed: bool,
}

impl PlanDropGuard {
    fn new(app: Arc<App>, submit_epoch: u64) -> (Self, Arc<Mutex<PlanDropState>>) {
        let state = Arc::new(Mutex::new(PlanDropState { aborted: false, planned: None }));
        (Self { app, submit_epoch, state: state.clone(), disarmed: false }, state)
    }

    fn disarm(&mut self) {
        self.disarmed = true;
        self.state.lock().unwrap().planned = None;
    }

    fn cleanup(app: &App, submit_epoch: u64, sid: u64, released: Vec<u64>) {
        let removed = app.sessions.lock().unwrap().cancel_plan(sid);
        if app.engine.epoch() == submit_epoch {
            for r in released {
                app.engine.release(r);
            }
            if removed {
                app.engine.release(sid);
            }
        }
    }
}

impl Drop for PlanDropGuard {
    fn drop(&mut self) {
        if self.disarmed {
            return;
        }
        let planned = {
            let mut st = self.state.lock().unwrap();
            st.aborted = true;
            st.planned.take()
        };
        if let Some((sid, released)) = planned {
            Self::cleanup(&self.app, self.submit_epoch, sid, released);
        }
    }
}

pub(crate) async fn start(app: &Arc<App>, p: &Prepared, pass: Pass) -> Result<Gen, ApiError> {
    let unavailable = |msg: String| ApiError(StatusCode::SERVICE_UNAVAILABLE, "server_error".into(), msg);
    let Some(info) = app.engine.info() else {
        return Err(unavailable("engine not connected".into()));
    };
    let submit_epoch = app.sync_engine_epoch();
    if !p.images.is_empty() {
        return start_images(app, p, pass, info, submit_epoch).await;
    }
    let (mut plan_guard, plan_state) = PlanDropGuard::new(app.clone(), submit_epoch);
    let (plan, released, prediction) = {
        let app2 = app.clone();
        let text = p.prompt.clone();
        let special_spans = p.special_spans.clone();
        let parts = p.prediction.clone();
        let st_ref = plan_state.clone();
        if special_spans.is_some() {
            // Tokenize in blocking pool without mutating SessionTable so disconnect never leaks busy slots.
            let (ids, pred) = tokio::task::spawn_blocking(move || {
                let mut pred: Vec<u32> = Vec::new();
                for part in &parts {
                    if pred.len() >= app2.cfg.prediction_max {
                        break;
                    }
                    if !pred.is_empty() {
                        pred.push(u32::MAX);
                    }
                    pred.extend(app2.tok.encode_parallel(part, app2.cfg.tokenize_threads));
                }
                pred.truncate(app2.cfg.prediction_max);
                let ids = app2.tok.encode_prompt(&EncodedPrompt { text, special_spans }, app2.cfg.tokenize_threads);
                (ids, pred)
            })
            .await
            .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, "server_error".into(), e.to_string()))?;
            let (plan, released) = app.sessions.lock().unwrap().plan_ids(ids);
            (plan, released, pred)
        } else {
            let res = tokio::task::spawn_blocking(move || {
                let mut pred: Vec<u32> = Vec::new();
                for part in &parts {
                    if pred.len() >= app2.cfg.prediction_max {
                        break;
                    }
                    if !pred.is_empty() {
                        pred.push(u32::MAX);
                    }
                    pred.extend(app2.tok.encode_parallel(part, app2.cfg.tokenize_threads));
                }
                pred.truncate(app2.cfg.prediction_max);
                if st_ref.lock().unwrap().aborted {
                    return None;
                }
                let (plan, released) = {
                    let mut t = app2.sessions.lock().unwrap();
                    t.plan(&text, &app2.tok, app2.cfg.tokenize_threads)
                };
                let mut st = st_ref.lock().unwrap();
                if st.aborted {
                    drop(st);
                    PlanDropGuard::cleanup(&app2, submit_epoch, plan.session_id, released);
                    return None;
                }
                st.planned = Some((plan.session_id, released.clone()));
                Some((plan, released, pred))
            })
            .await
            .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, "server_error".into(), e.to_string()))?;
            match res {
                Some(v) => v,
                None => return Err(unavailable("request cancelled before planning".into())),
            }
        }
    };
    plan_guard.disarm();
    for s in released {
        app.engine.release(s);
    }
    let ctx = info.max_context as usize;
    if plan.ids.len() >= ctx {
        app.sessions.lock().unwrap().cancel_plan(plan.session_id);
        return Err(ApiError(
            StatusCode::BAD_REQUEST,
            "invalid_request_error".into(),
            format!("the prompt is {} tokens; the context window is {ctx}", plan.ids.len()),
        ));
    }
    let max_new = (p.max_tokens as usize).min(ctx - plan.ids.len()) as u32;
    let mut stop_ids = p.stop_ids.clone();
    if !p.ignore_eos {
        stop_ids.push(info.eos_id);
    }
    let submit = Submit {
        req_id: 0,
        session_id: plan.session_id,
        base_session_id: plan.base_session_id,
        seed: p.seed.unwrap_or(0),
        temperature: p.temperature,
        top_p: p.top_p,
        top_k: p.top_k,
        max_new_tokens: max_new,
        flags: FLAG_KEEP
            | if p.seed.is_some() { FLAG_SEED } else { 0 }
            | if prediction.is_empty() { 0 } else { crate::protocol::FLAG_PREDICTION },
        n_top_logprobs: 0,
        prefix_hint: plan.reused as u32,
        stop_ids: stop_ids.clone(),
        prompt: plan.ids.clone(),
        images: None,
        prediction,
    };
    let (req_id, rx) = match app.engine.submit_for_epoch(submit, Some(submit_epoch)) {
        Ok(x) => x,
        Err(e) => {
            app.sessions.lock().unwrap().cancel_plan(plan.session_id);
            return Err(unavailable(e));
        }
    };
    // where it starts (counts only); rank 0's "serve: req N restart:" line says what the engine found
    eprintln!("req {req_id} plan: {}", plan.describe(p.prompt.len()));
    Ok(Gen {
        app: app.clone(),
        _pass: pass,
        req_id,
        session_id: plan.session_id,
        prompt_text: p.prompt.clone(),
        prompt_ids: plan.ids,
        img_spans: None,
        rx,
        stop_ids,
        stopper: StopMatcher::new(p.stops.clone()),
        parser: StreamParser::with_options(p.mode, p.tools, p.ignore_eos),
        dec: StreamDecoder::default(),
        ids: Vec::new(),
        kept: 0,
        gen_bytes: Vec::new(),
        gen_ends: Vec::new(),
        stopped: None,
        done: false,
        submit_epoch,
        t0: Instant::now(),
        first_token: None,
    })
}

/// A request with images (docs/vision.md): its images through the encoder, the placeholders expanded into
/// their spans, and a session of its own that the engine frees at the end (no KEEP) and the text table
/// never sees, so text requests' prefix reuse is untouched.
async fn start_images(app: &Arc<App>, p: &Prepared, pass: Pass, info: crate::protocol::HelloEngine, submit_epoch: u64) -> Result<Gen, ApiError> {
    let bad = |msg: String| ApiError(StatusCode::BAD_REQUEST, "invalid_request_error".into(), msg);
    let Some(addr) = app.cfg.vision_addr.clone() else {
        return Err(bad("image, audio and video input are not supported".into()));
    };
    // Each URL fetch can take 20 s; allow a full 100-image request to finish encoding.
    let image_timeout = Duration::from_secs(90 + 20 * p.images.len().saturating_sub(1) as u64);
    let enc = crate::vision::encode(&addr, &p.images, image_timeout, app.cfg.max_image_rows).await.map_err(|e| {
        if crate::vision::is_request_error(&e) { bad(e) } else { ApiError(StatusCode::SERVICE_UNAVAILABLE, "server_error".into(), e) }
    })?;
    let ids = {
        let (app2, ep) = (app.clone(), EncodedPrompt { text: p.prompt.clone(), special_spans: p.special_spans.clone() });
        tokio::task::spawn_blocking(move || app2.tok.encode_prompt(&ep, app2.cfg.tokenize_threads))
            .await
            .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, "server_error".into(), e.to_string()))?
    };
    let (ids, starts) = crate::vision::expand(&ids, &enc.rows).map_err(bad)?;
    let (n_images, n_rows, encoder_ms) = (enc.rows.len(), enc.rows.iter().sum::<u32>(), enc.ms);
    // the encoder has said what the images really take: hold that, not the estimate
    if let Some(held) = &p.rows_held {
        held.shrink_to(n_rows as usize);
    }
    let ctx = info.max_context as usize;
    if ids.len() >= ctx {
        return Err(bad(format!("the prompt is {} tokens with its images; the context window is {ctx}", ids.len())));
    }
    let max_new = (p.max_tokens as usize).min(ctx - ids.len()) as u32;
    let mut stop_ids = p.stop_ids.clone();
    if !p.ignore_eos {
        stop_ids.push(info.eos_id);
    }
    let img_spans: Vec<crate::session::ImageSpanKey> = starts
        .iter()
        .zip(&enc.rows)
        .zip(&enc.hashes)
        .map(|((&start, &rows), &hash)| crate::session::ImageSpanKey { start, rows, hash })
        .collect();
    let (plan, released) = app.sessions.lock().unwrap().plan_images(ids, &img_spans);
    for id in released {
        app.engine.release(id);
    }
    let session_id = plan.session_id;
    let submit = Submit {
        req_id: 0,
        session_id,
        base_session_id: plan.base_session_id,
        seed: p.seed.unwrap_or(0),
        temperature: p.temperature,
        top_p: p.top_p,
        top_k: p.top_k,
        max_new_tokens: max_new,
        flags: FLAG_KEEP | crate::protocol::FLAG_IMAGES | if p.seed.is_some() { FLAG_SEED } else { 0 },
        n_top_logprobs: 0,
        prefix_hint: plan.reused as u32,
        stop_ids: stop_ids.clone(),
        prompt: plan.ids.clone(),
        images: Some(crate::vision::payload(&starts, enc)), // the encoder's buffer itself, not a copy
        prediction: Vec::new(),
    };
    let (req_id, rx) = match app.engine.submit_for_epoch(submit, Some(submit_epoch)) {
        Ok(v) => v,
        Err(e) => {
            app.sessions.lock().unwrap().cancel_plan_images(session_id);
            return Err(ApiError(StatusCode::SERVICE_UNAVAILABLE, "server_error".into(), e));
        }
    };
    let how = if plan.base_session_id != 0 {
        format!("session {session_id} fork of {} (reused {} ids)", plan.base_session_id, plan.reused)
    } else if plan.reused > 0 {
        format!("session {session_id} in place (reused {} ids)", plan.reused)
    } else {
        format!("session {session_id} new (kept)")
    };
    eprintln!(
        "req {req_id} images: {n_images} ({n_rows} rows), encoder {encoder_ms:.0} ms; prompt {} ids; {how}",
        plan.ids.len()
    );
    Ok(Gen {
        app: app.clone(),
        _pass: pass,
        req_id,
        session_id,
        prompt_text: p.prompt.clone(),
        prompt_ids: plan.ids,
        img_spans: Some(img_spans),
        rx,
        stop_ids,
        stopper: StopMatcher::new(p.stops.clone()),
        parser: StreamParser::with_options(p.mode, p.tools, p.ignore_eos),
        dec: StreamDecoder::default(),
        ids: Vec::new(),
        kept: 0,
        gen_bytes: Vec::new(),
        gen_ends: Vec::new(),
        stopped: None,
        done: false,
        submit_epoch,
        t0: Instant::now(),
        first_token: None,
    })
}

async fn chat(State(app): State<Arc<App>>, headers: HeaderMap, body: Bytes) -> Response {
    if let Err(r) = check_auth(&app, &headers) {
        return r;
    }
    let mut req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return bad_request(format!("invalid JSON: {e}")),
    };
    // A request with inline images is megabytes: each copy is freed when its last reader is done,
    // rather than held until the answer ends. The body's bytes are not needed once parsed.
    drop(body);
    if let Err(e) = crate::video::expand(&mut req, app.cfg.vision_addr.as_deref()).await {
        return if e.starts_with("cannot read") { bad_request(e) } else { error(StatusCode::SERVICE_UNAVAILABLE, "server_error", e) };
    }
    let mut p = match prepare(&app.cfg, &req) {
        Ok(p) => p,
        Err(e) => return bad_request(e),
    };
    if let Err(refusal) = hold_image_rows(&app.cfg, &app.image_rows, &mut p) {
        return refusal;
    }
    // The parsed request is only read again by --dump-dir's record.
    let req = if app.cfg.dump_dir.is_some() { req } else { Value::Null };
    // While the engine is down (the ring lent to a job, or a restart) a request waits at the gate. A
    // stream that has to wait starts at once and carries comments meanwhile, so that its client's
    // timeout sees bytes; refused, it ends with an error event. Anything else waits here, refused with
    // 503 and Retry-After.
    if p.stream && !app.gate.open(app.engine.info().is_some()) {
        return stream(app, p, req, None);
    }
    let pass = match app.gate.enter(&app.engine).await {
        Ok(pass) => pass,
        Err(r) => {
            let mut resp = refused(r).response();
            resp.headers_mut().insert("retry-after", RETRY_AFTER_S.into());
            return resp;
        }
    };
    if p.stream {
        return stream(app, p, req, Some(pass));
    }
    let mut gen = match start(&app, &p, pass).await {
        Ok(g) => g,
        Err(e) => return e.response(),
    };
    dump(&app, &req, &p, &gen);
    let id = format!("chatcmpl-{}", app.random_hex(24));
    let created = now_secs();
    let model = app.cfg.model_name.clone();
    // non-streaming
    let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
    let mut out = Vec::new();
    let (finish, usage) = loop {
        let end = gen.next(&mut out).await;
        for d in out.drain(..) {
            match d {
                Delta::Reasoning(s) => reasoning.push_str(&s),
                Delta::Content(s) => content.push_str(&s),
                Delta::ToolCall(_, name, args) => calls.push(tool_call_json(app.cfg.encoding, None, app.random_hex(24), &name, args)),
            }
        }
        match end {
            None => continue,
            Some(Ok(x)) => break x,
            Some(Err(e)) => return error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e),
        }
    };
    let mut message = json!({"role": "assistant",
        "content": if content.is_empty() && !calls.is_empty() { Value::Null } else { json!(content) }});
    if p.mode == ThinkingMode::Thinking {
        message["reasoning_content"] = json!(reasoning);
    }
    if !calls.is_empty() {
        message["tool_calls"] = Value::Array(calls);
    }
    let body = json!({"id": id, "object": "chat.completion", "created": created, "model": model,
        "choices": [{"index": 0, "message": message, "logprobs": null, "finish_reason": finish.as_str()}],
        "usage": usage.json()});
    (StatusCode::OK, [("content-type", "application/json"), ("x-reasoning-included", "1")], body.to_string()).into_response()
}

/// The request's record, with --dump-dir.
pub(crate) fn dump(app: &App, req: &Value, p: &Prepared, gen: &Gen) {
    if let Some(dir) = &app.cfg.dump_dir {
        let rec = json!({"request": req, "prompt": p.prompt, "ids": gen.prompt_ids, "session": gen.session_id, "req_id": gen.req_id});
        if let Err(e) = std::fs::write(dir.join(format!("{:06}.json", gen.req_id)), rec.to_string()) {
            eprintln!("dump: {e}");
        }
    }
}

/// A streamed answer. Without a pass it waits at the gate first: the stream starts at once with a
/// comment saying why, and a refusal (the hold limit, a shutdown) is its error event. Any stream gets
/// a comment after KEEP_ALIVE without an event (waiting at the gate, or for a long prefill), and
/// empty-delta OpenAI SSE data chunks every `DSGB10_SSE_DATA_KEEPALIVE_S` while waiting for the
/// next engine event so proxies that strip comments never time out the body.
fn stream(app: Arc<App>, p: Prepared, req: Value, pass: Option<Pass>) -> Response {
    let (tx, rx) = mpsc::channel::<Event>(256);
    tokio::spawn(async move {
        let last = |e: ApiError| {
            let tx = tx.clone();
            async move {
                let _ = tx.send(Event::default().data(e.json().to_string())).await;
                let _ = tx.send(Event::default().data("[DONE]")).await;
            }
        };
        let pass = match pass {
            Some(pass) => pass,
            None => {
                let why = if app.gate.held() { "the ring is lent to a development job" } else { "the engine is not connected" };
                let note = format!("waiting for the engine ({why}), up to {} s", app.gate.hold_limit().as_secs());
                if tx.send(Event::default().comment(note)).await.is_err() {
                    return;
                }
                tokio::select! {
                    r = app.gate.enter(&app.engine) => match r {
                        Ok(pass) => pass,
                        Err(r) => return last(refused(r)).await,
                    },
                    _ = tx.closed() => return, // the client went away: counted out at the gate
                }
            }
        };
        let mut gen = match start(&app, &p, pass).await {
            Ok(g) => g,
            Err(e) => return last(e).await,
        };
        dump(&app, &req, &p, &gen);
        let id = format!("chatcmpl-{}", app.random_hex(24));
        let created = now_secs();
        let model = app.cfg.model_name.clone();
        let chunk = |delta: Value, finish: Option<&str>| {
            json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                   "choices": [{"index": 0, "delta": delta, "logprobs": null, "finish_reason": finish}]})
        };
        let send = |v: Value| tx.send(Event::default().data(v.to_string()));
        if send(chunk(json!({"role": "assistant", "content": ""}), None)).await.is_err() {
            return;
        }
        let mut out = Vec::new();
        let keepalive = app.sse_data_keepalive();
        let sleep = tokio::time::sleep(keepalive.unwrap_or(Duration::from_secs(3600)));
        tokio::pin!(sleep);
        loop {
            let end = if let Some(iv) = keepalive {
                // Pin next so a keepalive tick never drops/cancels the in-flight engine read.
                let next_fut = gen.next(&mut out);
                tokio::pin!(next_fut);
                loop {
                    tokio::select! {
                        biased;
                        _ = tx.closed() => return, // client gone; dropping gen cancels the request
                        res = &mut next_fut => break res,
                        _ = &mut sleep => {
                            if send(chunk(json!({}), None)).await.is_err() {
                                return;
                            }
                            sleep.as_mut().reset(tokio::time::Instant::now() + iv);
                        }
                    }
                }
            } else {
                tokio::select! {
                    biased;
                    _ = tx.closed() => return, // client gone; dropping gen cancels the request
                    res = gen.next(&mut out) => res,
                }
            };
            for d in out.drain(..) {
                let delta = match d {
                    Delta::Reasoning(s) => json!({"reasoning_content": s}),
                    Delta::Content(s) => json!({"content": s}),
                    Delta::ToolCall(i, name, args) => {
                        json!({"tool_calls": [tool_call_json(app.cfg.encoding, Some(i), app.random_hex(24), &name, args)]})
                    }
                };
                if send(chunk(delta, None)).await.is_err() {
                    return; // client gone; dropping gen cancels the request
                }
                if let Some(iv) = keepalive {
                    sleep.as_mut().reset(tokio::time::Instant::now() + iv);
                }
            }
            match end {
                None => continue,
                Some(Ok((finish, usage))) => {
                    let _ = send(chunk(json!({}), Some(finish.as_str()))).await;
                    if p.include_usage {
                        let _ = send(json!({"id": id, "object": "chat.completion.chunk", "created": created,
                                            "model": model, "choices": [], "usage": usage.json()}))
                        .await;
                    }
                    break;
                }
                Some(Err(e)) => {
                    let _ = send(json!({"error": {"message": e, "type": "server_error", "param": null, "code": 500}})).await;
                    break;
                }
            }
        }
        let _ = tx.send(Event::default().data("[DONE]")).await;
    });
    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
    let stream = futures_util::StreamExt::map(stream, Ok::<_, Infallible>);
    let mut resp = Sse::new(stream).keep_alive(KeepAlive::new().interval(KEEP_ALIVE)).into_response();
    resp.headers_mut().insert("x-reasoning-included", "1".parse().unwrap());
    resp
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn cfg() -> ServerConfig {
        ServerConfig {
            model_name: "m".into(),
            api_key: None,
            api_key_file: None,
            max_tokens_cap: 32768,
            prediction: true,
            prediction_max: 65536,
            default_effort: 75,
            encoding: Encoding::V41,
            default_thinking: false,
            default_temperature: 1.0,
            default_top_p: 0.95,
            loop_guard: None,
            tokenize_threads: 1,
            dump_dir: None,
            hold: Duration::from_secs(600),
            vision_addr: None,
            max_image_rows: crate::vision::DEFAULT_MAX_IMAGE_ROWS,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            max_image_rows_in_flight: crate::vision::DEFAULT_MAX_IMAGE_ROWS_IN_FLIGHT,
        }
    }

    #[test]
    fn predictions() {
        let m = json!([{"role": "user", "content": "hi"}]);
        let p = |pred: Value| prepare(&cfg(), &json!({"messages": m, "prediction": pred})).unwrap().prediction;
        assert_eq!(p(json!({"type": "content", "content": "abc"})), vec!["abc".to_string()]);
        assert_eq!(
            p(json!({"type": "content", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": ""}, {"type": "text", "text": "b"}]})),
            vec!["a".to_string(), "b".to_string()]
        );
        // anything else is no prediction, never an error
        for bad in [
            json!(null),
            json!("text"),
            json!(7),
            json!([1, 2]),
            json!({}),
            json!({"type": "content"}),
            json!({"type": "content", "content": 5}),
            json!({"type": "content", "content": ""}),
            json!({"type": "other", "content": "abc"}),
            json!({"content": "abc"}),
            json!({"type": "content", "content": [{"type": "image", "text": "a"}]}),
            json!({"type": "content", "content": [{"type": "text"}]}),
            json!({"type": "content", "content": ["a"]}),
            json!({"type": "content", "content": {"text": "a"}}),
        ] {
            assert!(p(bad.clone()).is_empty(), "{bad}");
        }
        // off (the default): the field is ignored
        let mut c = cfg();
        c.prediction = false;
        let off = prepare(&c, &json!({"messages": m, "prediction": {"type": "content", "content": "abc"}})).unwrap();
        assert!(off.prediction.is_empty());
        assert!(prepare(&cfg(), &json!({"messages": m})).unwrap().prediction.is_empty());
    }

    #[test]
    fn efforts() {
        for &(name, budget) in EFFORT_LEVELS {
            assert_eq!(effort_budget(Some(&json!(name)), 75).unwrap(), budget.unwrap_or(75));
        }
        for (v, want) in [(json!(30), 30), (json!(0.5), 50), (json!(80.0), 80)] {
            assert_eq!(effort_budget(Some(&v), 75).unwrap(), want);
        }
        for v in [json!("banana"), json!("4o"), json!(""), json!("0"), json!("101"), json!(true), json!(0), json!(101), json!(-5), json!(1.5e3)] {
            let e = effort_budget(Some(&v), 75).expect_err(&v.to_string());
            assert!(e.contains(&format!("invalid reasoning_effort {v};")), "the message quotes what was sent: {e}");
        }
    }

    /// What this server answered before the validation, for every input it took: the same budget now.
    #[test]
    fn efforts_keep_their_earlier_values() {
        for (v, want) in [
            (json!("low"), 50),
            (json!("medium"), 75),
            (json!("high"), 75),
            (json!("xhigh"), 75),
            (json!("max"), 100),
            (json!("HIGH"), 75),
            (json!(" Max "), 100),
            (json!(40), 40),
            (json!("40"), 40),
            (json!(1), 1),
            (json!(100), 100),
            (json!(0.5), 50),
            (json!(80.0), 80),
            (json!("0.5"), 50),
            (json!("1"), 100),
            (json!(1.0), 100),
        ] {
            assert_eq!(effort_budget(Some(&v), 75).unwrap(), want, "{v}");
        }
        // medium is the server's default effort (--effort), as before
        assert_eq!(effort_budget(Some(&json!("medium")), 60).unwrap(), 60);
        assert_eq!(effort_budget(None, 60).unwrap(), 60);
        // the new names
        assert_eq!(effort_budget(Some(&json!("none")), 75).unwrap(), 0);
        assert_eq!(effort_budget(Some(&json!("minimal")), 75).unwrap(), 1);
        assert_eq!(effort_budget(Some(&json!("ultra")), 75).unwrap(), 95);
        // through a request, at the top level and through the aliases, in the prompt the model sees
        for encoding in [Encoding::V41, Encoding::V41_1017] {
            let cfg = ServerConfig { encoding, ..cfg() };
            for (v, want) in [(json!("low"), 50), (json!("medium"), 75), (json!("xhigh"), 75), (json!(40), 40), (json!("40"), 40), (json!(0.3), 30)] {
                for field in ["top", "template", "reasoning"] {
                    let mut r = request();
                    match field {
                        "top" => r["reasoning_effort"] = v.clone(),
                        "template" => r["chat_template_kwargs"] = json!({"thinking": true, "reasoning_effort": v}),
                        _ => r["reasoning"] = json!({"effort": v}),
                    }
                    let p = prepare(&cfg, &r).unwrap_or_else(|e| panic!("{field} {v}: {e}"));
                    assert_eq!(p.mode, ThinkingMode::Thinking, "{field} {v}");
                    assert!(p.prompt.contains(&format!("Reasoning Effort: {want} ")), "{field} {v}");
                }
            }
        }
    }

    fn request() -> Value {
        json!({"messages": [{"role": "user", "content": "hi"}]})
    }

    /// A server started with --thinking.
    fn cfg_thinking() -> ServerConfig {
        ServerConfig { default_thinking: true, ..cfg() }
    }

    #[test]
    fn thinking_is_off_unless_asked() {
        for encoding in [Encoding::V41, Encoding::V41_1017] {
            // the server default: a request with no thinking field is answered in chat mode
            let cfg = ServerConfig { encoding, ..cfg() };
            let p = prepare(&cfg, &request()).unwrap();
            assert_eq!(p.mode, ThinkingMode::Chat);
            assert!(!p.prompt.contains("Reasoning Effort:") && !p.prompt.ends_with("<think>"));
            // a request can still ask for it
            let mut r = request();
            r["reasoning_effort"] = json!("high");
            assert_eq!(prepare(&cfg, &r).unwrap().mode, ThinkingMode::Thinking);
            let mut r = request();
            r["chat_template_kwargs"] = json!({"thinking": true});
            assert_eq!(prepare(&cfg, &r).unwrap().mode, ThinkingMode::Thinking);
            // --thinking makes it the server-wide default, and a request can still switch it off
            let cfg = ServerConfig { encoding, ..cfg_thinking() };
            assert_eq!(prepare(&cfg, &request()).unwrap().mode, ThinkingMode::Thinking);
            let mut r = request();
            r["reasoning_effort"] = json!("none");
            assert_eq!(prepare(&cfg, &r).unwrap().mode, ThinkingMode::Chat);
        }
    }

    #[test]
    fn default_thinking_and_named_efforts() {
        for encoding in [Encoding::V41, Encoding::V41_1017] {
            let mut cfg = cfg_thinking();
            cfg.encoding = encoding;
            let p = prepare(&cfg, &request()).unwrap();
            assert_eq!(p.mode, ThinkingMode::Thinking);
            assert!(p.prompt.contains("Reasoning Effort: 75 "));
            assert!(p.prompt.ends_with("<think>"));
            for &(name, budget) in EFFORT_LEVELS {
                let mut r = request();
                r["reasoning_effort"] = json!(name);
                let p = prepare(&cfg, &r).unwrap();
                if name == "none" {
                    assert_eq!(p.mode, ThinkingMode::Chat);
                    assert!(!p.prompt.contains("Reasoning Effort:"));
                    assert!(!p.prompt.ends_with("<think>"));
                } else {
                    let budget = budget.unwrap_or(cfg.default_effort);
                    assert_eq!(p.mode, ThinkingMode::Thinking);
                    assert!(p.prompt.contains(&format!("Reasoning Effort: {budget} ")), "{name}");
                }
            }
        }
    }

    #[test]
    fn effort_validation_and_precedence() {
        for bad in [json!("banana"), json!("hihg"), json!(""), json!(true), json!(0), json!(101), json!([]), json!({})] {
            let mut r = request();
            r["reasoning_effort"] = bad;
            r["chat_template_kwargs"] = json!({"thinking": false});
            let error = prepare(&cfg(), &r).err().expect("invalid API effort must fail even with thinking off");
            assert!(error.contains("allowed values: none, minimal, low, medium, high, xhigh, ultra, max"));
        }
        let mut r = request();
        r["reasoning_effort"] = json!("none");
        r["chat_template_kwargs"] = json!({"thinking": true, "reasoning_effort": "max"});
        assert_eq!(prepare(&cfg(), &r).unwrap().mode, ThinkingMode::Chat);
        // an explicit off-switch wins over an effort, as it always did
        r["reasoning_effort"] = json!("minimal");
        r["chat_template_kwargs"] = json!({"thinking": false});
        assert_eq!(prepare(&cfg(), &r).unwrap().mode, ThinkingMode::Chat);
        assert_eq!(prepare(&cfg_thinking(), &r).unwrap().mode, ThinkingMode::Chat);
        r["chat_template_kwargs"] = json!({"reasoning_effort": "banana"});
        assert!(prepare(&cfg(), &r).is_err());
    }

    #[test]
    fn thinking_field_is_honoured() {
        let with = |cfg: &ServerConfig, extra: Value| {
            let mut r = request();
            r.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            prepare(cfg, &r)
        };
        for cfg in [cfg(), cfg_thinking()] {
            // disabled switches thinking off whatever the server default, and whatever else asks for it
            for off in [
                json!({"thinking": {"type": "disabled"}}),
                json!({"thinking": false}),
                json!({"thinking": {"type": "disabled"}, "reasoning_effort": "high"}),
                json!({"thinking": {"type": "disabled"}, "chat_template_kwargs": {"thinking": true}}),
                json!({"thinking": {"type": "disabled"}, "reasoning": {"enabled": true, "effort": "max"}}),
                // and so does every other off-switch, against the request's own "enabled"
                json!({"thinking": {"type": "enabled"}, "reasoning_effort": "none"}),
                json!({"thinking": {"type": "enabled"}, "chat_template_kwargs": {"thinking": false}}),
                json!({"thinking": true, "chat_template_kwargs": {"enable_thinking": false}}),
                json!({"thinking": true, "reasoning": {"enabled": false}}),
            ] {
                let p = with(&cfg, off.clone()).unwrap();
                assert_eq!(p.mode, ThinkingMode::Chat, "{off}");
                assert!(!p.prompt.contains("Reasoning Effort:") && !p.prompt.ends_with("<think>"), "{off}");
            }
            // enabled switches it on, at the default effort or the one the request names
            for (on, budget) in [
                (json!({"thinking": {"type": "enabled"}}), 75),
                (json!({"thinking": true}), 75),
                (json!({"thinking": {"type": "enabled", "budget_tokens": 2048}}), 75),
                (json!({"thinking": {"type": "enabled"}, "reasoning_effort": "max"}), 100),
                (json!({"thinking": {"type": "enabled"}, "chat_template_kwargs": {"reasoning_effort": 40}}), 40),
            ] {
                let p = with(&cfg, on.clone()).unwrap();
                assert_eq!(p.mode, ThinkingMode::Thinking, "{on}");
                assert!(p.prompt.contains(&format!("Reasoning Effort: {budget} ")) && p.prompt.ends_with("<think>"), "{on}");
            }
            // no opinion: the server default
            for auto in [json!({"thinking": {"type": "auto"}}), json!({"thinking": {"type": "adaptive"}}), json!({"thinking": null}), json!({"thinking": {}})] {
                let want = if cfg.default_thinking { ThinkingMode::Thinking } else { ThinkingMode::Chat };
                assert_eq!(with(&cfg, auto.clone()).unwrap().mode, want, "{auto}");
            }
            // a typo fails loudly instead of being ignored
            for bad in [json!({"thinking": {"type": "banana"}}), json!({"thinking": "sometimes"}), json!({"thinking": 1}), json!({"thinking": {"type": true}})] {
                let e = with(&cfg, bad.clone()).err().unwrap_or_else(|| panic!("{bad} must fail"));
                assert!(e.contains("allowed values: enabled, disabled, auto"), "{e}");
            }
        }
    }

    /// main's rule before this branch (f211791), copied as it was: whether a request thinks and the
    /// effort written into its prompt. It never refused a value, and it did not read `thinking`.
    fn main_rule(cfg: &ServerConfig, req: &Value) -> (bool, i64) {
        fn effort_budget(v: Option<&Value>, default: i64) -> i64 {
            match v {
                Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
                    "low" => 50,
                    "high" | "xhigh" => 75,
                    "max" => 100,
                    t => t.parse::<f64>().ok().map_or(default, |f| effort_budget(Some(&json!(f)), default)),
                },
                Some(n @ Value::Number(_)) => {
                    let s = n.as_number().unwrap().to_string();
                    let f = num_f64(n).unwrap_or(f64::NAN);
                    if !s.contains(['.', 'e', 'E']) {
                        let i = f as i64;
                        if (1..=100).contains(&i) {
                            i
                        } else {
                            default
                        }
                    } else if (0.0..=1.0).contains(&f) {
                        ((f * 100.0).round() as i64).clamp(1, 100)
                    } else if (1.0..=100.0).contains(&f) {
                        f.round() as i64
                    } else {
                        default
                    }
                }
                _ => default,
            }
        }
        let r = req.as_object().unwrap();
        let ctk = r.get("chat_template_kwargs").and_then(Value::as_object);
        let reasoning = r.get("reasoning").and_then(Value::as_object);
        let top_effort = r.get("reasoning_effort").filter(|v| !v.is_null());
        let thinking = if let Some(v) = ctk.and_then(|c| c.get("thinking")).filter(|v| !v.is_null()) {
            truthy(Some(v))
        } else if let Some(v) = ctk.and_then(|c| c.get("enable_thinking")).filter(|v| !v.is_null()) {
            truthy(Some(v))
        } else if let Some(e) = top_effort.or_else(|| reasoning.and_then(|x| x.get("effort")).filter(|v| !v.is_null())) {
            e.as_str() != Some("none")
        } else if let Some(v) = reasoning.and_then(|x| x.get("enabled")).filter(|v| !v.is_null()) {
            truthy(Some(v))
        } else {
            cfg.default_thinking
        };
        let effort_src = ctk
            .and_then(|c| c.get("reasoning_effort"))
            .filter(|v| !v.is_null())
            .or(top_effort)
            .or_else(|| reasoning.and_then(|x| x.get("effort").or_else(|| x.get("reasoning_effort"))).filter(|v| !v.is_null()));
        (thinking, effort_budget(effort_src, cfg.default_effort))
    }

    /// Every combination of the fields that say whether and how much to think, each with the values main
    /// took, under each server default: the answer is main's (same mode, same effort in the prompt),
    /// with the two rules that are new and nothing else:
    ///   1. an explicit off-switch always wins (main let some on-switches win over some off-switches);
    ///   2. the request's own `thinking` field, which main did not read, is a switch.
    /// In particular a request that main answered without thinking is still answered without thinking,
    /// unless it carries `thinking` enabled, and a request without an off-switch and without the
    /// `thinking` field is answered exactly as on main.
    #[test]
    fn thinking_and_effort_as_on_main_for_every_combination() {
        let field = [None, Some(json!({"type": "enabled"})), Some(json!({"type": "disabled"})), Some(json!(true)), Some(json!(false)), Some(json!({"type": "auto"}))];
        let flags = [None, Some(true), Some(false)];
        let template_efforts = [None, Some(json!(40)), Some(json!("none")), Some(json!("high"))];
        let top_efforts = [
            None, Some(Value::Null), Some(json!("none")), Some(json!("low")), Some(json!("medium")), Some(json!("high")), Some(json!("xhigh")),
            Some(json!("max")), Some(json!("HIGH")), Some(json!(" Max ")), Some(json!(40)), Some(json!("40")), Some(json!(0.5)), Some(json!(1)),
            Some(json!(100)), Some(json!(80.0)), Some(json!("1")),
        ];
        let reasonings = [
            None, Some(json!({"enabled": true})), Some(json!({"enabled": false})), Some(json!({"effort": "high"})), Some(json!({"effort": "none"})),
            Some(json!({"reasoning_effort": "low"})), Some(json!({"reasoning_effort": "none"})), Some(json!({"effort": null, "reasoning_effort": 30})),
            Some(json!({"enabled": true, "effort": "max"})), Some(json!({"enabled": false, "effort": "max"})),
        ];
        let is_none = |v: &Value| v.as_str() == Some("none");
        let (mut cases, mut same_as_main, mut off_won, mut field_on, mut main_chat) = (0, 0, 0, 0, 0);
        for (default_thinking, default_effort) in [(false, 75), (true, 75), (false, 60), (true, 60)] {
            let cfg = ServerConfig { default_thinking, default_effort, ..cfg() };
            for f in &field {
                for t in flags {
                    for e in flags {
                        for te in &template_efforts {
                            for top in &top_efforts {
                                for re in &reasonings {
                                    let mut r = request();
                                    let mut ctk = serde_json::Map::new();
                                    if let Some(t) = t {
                                        ctk.insert("thinking".into(), json!(t));
                                    }
                                    if let Some(e) = e {
                                        ctk.insert("enable_thinking".into(), json!(e));
                                    }
                                    if let Some(te) = te {
                                        ctk.insert("reasoning_effort".into(), te.clone());
                                    }
                                    if !ctk.is_empty() {
                                        r["chat_template_kwargs"] = Value::Object(ctk);
                                    }
                                    if let Some(top) = top {
                                        r["reasoning_effort"] = top.clone();
                                    }
                                    if let Some(re) = re {
                                        r["reasoning"] = re.clone();
                                    }
                                    // what main answered: it saw everything but the `thinking` field
                                    let (main_thinks, main_effort) = main_rule(&cfg, &r);
                                    if let Some(f) = f {
                                        r["thinking"] = f.clone();
                                    }
                                    // the request's explicit off-switches, read off the request itself
                                    let off = matches!(f, Some(v) if *v == json!(false) || v["type"] == "disabled")
                                        || t == Some(false)
                                        || e == Some(false)
                                        || te.as_ref().is_some_and(is_none)
                                        || top.as_ref().is_some_and(is_none)
                                        || re.as_ref().is_some_and(|re| re["enabled"] == json!(false) || is_none(&re["effort"]) || is_none(&re["reasoning_effort"]));
                                    let on_by_field = matches!(f, Some(v) if *v == json!(true) || v["type"] == "enabled");
                                    let want = !off && (main_thinks || on_by_field);
                                    let p = prepare(&cfg, &r).unwrap_or_else(|e| panic!("main took {r}; now: {e}"));
                                    assert_eq!(p.mode == ThinkingMode::Thinking, want, "{r} (server default {default_thinking}); main thinking: {main_thinks}");
                                    if want {
                                        assert!(p.prompt.contains(&format!("Reasoning Effort: {main_effort} ")) && p.prompt.ends_with("<think>"), "{r}: main's effort is {main_effort}");
                                    } else {
                                        assert!(!p.prompt.contains("Reasoning Effort:") && !p.prompt.ends_with("<think>"), "{r}");
                                    }
                                    // the guarantees, spelled out
                                    if !main_thinks && !on_by_field {
                                        assert_eq!(p.mode, ThinkingMode::Chat, "main answered {r} without thinking");
                                        main_chat += 1;
                                    }
                                    if want == main_thinks {
                                        same_as_main += 1;
                                    } else if main_thinks {
                                        assert!(off, "{r}: thinking on main, chat now, with no off-switch in the request");
                                        off_won += 1;
                                    } else {
                                        assert!(on_by_field && !off, "{r}: chat on main, thinking now, without `thinking` enabled");
                                        field_on += 1;
                                    }
                                    if f.is_none() && !off {
                                        assert_eq!(want, main_thinks, "{r}: no off-switch and no `thinking` field");
                                    }
                                    cases += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(cases, 4 * 6 * 3 * 3 * 4 * 17 * 10);
        assert_eq!(cases, same_as_main + off_won + field_on);
        assert!(same_as_main > cases / 2 && off_won > 0 && field_on > 0 && main_chat > 0, "{cases} {same_as_main} {off_won} {field_on} {main_chat}");
    }

    /// The intended differences from main for values, apart from the two rules above: a value that is
    /// not an effort returns 400 wherever it is sent (main fell back to the default silently), and the
    /// new names have their own value (main read `minimal` and `ultra` as unknown: the default, 75).
    #[test]
    fn what_differs_from_main_is_a_400_or_a_new_name() {
        let cfg = cfg();
        for bad in [json!("banana"), json!("hihg"), json!(""), json!("0"), json!("101"), json!(0), json!(101), json!(-5), json!(true), json!([]), json!({})] {
            for place in ["top", "template", "reasoning.effort", "reasoning.reasoning_effort"] {
                // also next to an off-switch, and where another field's effort is the one used
                for extra in [json!({}), json!({"thinking": false}), json!({"thinking": true, "reasoning_effort": "max"})] {
                    let mut r = request();
                    r["chat_template_kwargs"] = extra.clone();
                    match place {
                        "top" => r["reasoning_effort"] = bad.clone(),
                        "template" => r["chat_template_kwargs"]["reasoning_effort"] = bad.clone(),
                        "reasoning.effort" => r["reasoning"] = json!({"effort": bad}),
                        _ => r["reasoning"] = json!({"reasoning_effort": bad}),
                    }
                    if place == "template" && extra.get("reasoning_effort").is_some() {
                        continue;
                    }
                    let _ = main_rule(&cfg, &r); // main answered it
                    let e = prepare(&cfg, &r).err().unwrap_or_else(|| panic!("{r} must be refused"));
                    assert!(e.starts_with("invalid reasoning_effort ") && e.contains("allowed values: none, minimal, low, medium, high, xhigh, ultra, max"), "{e}");
                }
            }
        }
        for (name, now) in [("minimal", 1), ("ultra", 95)] {
            let mut r = request();
            r["reasoning_effort"] = json!(name);
            assert_eq!(main_rule(&cfg, &r), (true, 75));
            let p = prepare(&cfg, &r).unwrap();
            assert!(p.mode == ThinkingMode::Thinking && p.prompt.contains(&format!("Reasoning Effort: {now} ")), "{name}");
        }
        // `none` switches off in any case and with spaces (main: only the exact lower-case word)
        let mut r = request();
        r["reasoning_effort"] = json!(" None ");
        assert_eq!(main_rule(&cfg_thinking(), &r).0, true);
        assert_eq!(prepare(&cfg_thinking(), &r).unwrap().mode, ThinkingMode::Chat);
    }

    #[test]
    fn thinking_aliases_remain_supported() {
        for alias in [
            json!({"chat_template_kwargs": {"thinking": false}}),
            json!({"chat_template_kwargs": {"enable_thinking": false}}),
            json!({"chat_template_kwargs": {"thinking": true, "reasoning_effort": "none"}}),
            json!({"reasoning": {"enabled": false}}),
            json!({"reasoning": {"effort": "none"}}),
            json!({"reasoning": {"reasoning_effort": "none"}}),
        ] {
            let mut r = request();
            r.as_object_mut().unwrap().extend(alias.as_object().unwrap().clone());
            assert_eq!(prepare(&cfg_thinking(), &r).unwrap().mode, ThinkingMode::Chat, "{r}");
        }
        let mut r = request();
        r["reasoning_effort"] = Value::Null;
        assert_eq!(prepare(&cfg_thinking(), &r).unwrap().mode, ThinkingMode::Thinking);
        let cfg = cfg();
        assert_eq!(prepare(&cfg, &request()).unwrap().mode, ThinkingMode::Chat);
        r["reasoning"] = json!({"effort": "low"});
        assert_eq!(prepare(&cfg, &r).unwrap().mode, ThinkingMode::Thinking);
    }

    #[test]
    fn image_count_boundary() {
        let mut cfg = cfg();
        cfg.vision_addr = Some("127.0.0.1:18950".into());
        let image = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}});
        let mut r = json!({"messages": [{"role": "user", "content": "hi"}]});
        r["messages"][0]["content"] = json!(vec![image.clone(); 100]);
        assert_eq!(prepare(&cfg, &r).unwrap().images.len(), 100);
        r["messages"][0]["content"] = json!(vec![image; 101]);
        assert_eq!(prepare(&cfg, &r).err().unwrap(), "at most 100 images per request");
    }

    #[test]
    fn prepare_like_the_kit() {
        let req: Value = serde_json::from_str(
            r#"{"messages": [{"role": "developer", "content": "be brief"}, {"role": "user", "content": [{"type": "text", "text": "hi"}]}],
                "tools": [{"type": "function", "function": {"parameters": {"type": "object"}, "name": "f", "extra": 1}}],
                "chat_template_kwargs": {"thinking": true, "reasoning_effort": "max"}, "max_tokens": 100000, "stop": "x"}"#,
        )
        .unwrap();
        let p = prepare(&cfg(), &req).unwrap();
        assert!(p.prompt.starts_with("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 100 (range 1-100"));
        assert!(p.prompt.contains("be brief\n\n## Tools"));
        assert!(p.prompt.contains("{\"name\": \"f\", \"parameters\": {\"type\": \"object\"}}"));
        assert!(p.prompt.ends_with("<｜User｜>hi<｜Assistant｜><think>"));
        assert_eq!((p.max_tokens, p.tools, p.mode), (32768, true, ThinkingMode::Thinking));
        assert_eq!(p.stops, vec!["x".to_string()]);
    }

    fn image_request(n: usize) -> Value {
        let image = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}});
        json!({"messages": [{"role": "user", "content": vec![image; n]}]})
    }

    #[test]
    fn image_rows_in_flight_are_limited() {
        use crate::vision::{RowsInFlight, DEFAULT_MAX_IMAGE_ROWS_IN_FLIGHT, MAX_IMAGE_ROWS};
        let mut cfg = cfg();
        cfg.vision_addr = Some("127.0.0.1:18950".into());
        assert_eq!(cfg.max_image_rows_in_flight, 80_000, "the default: two requests at the default request cap");
        let budget = RowsInFlight::new(DEFAULT_MAX_IMAGE_ROWS_IN_FLIGHT);
        // a request with images holds the most they can take: 1100 rows each, at most the request cap
        let mut one = prepare(&cfg, &image_request(1)).unwrap();
        hold_image_rows(&cfg, &budget, &mut one).map_err(|_| ()).unwrap();
        assert_eq!(budget.in_flight(), MAX_IMAGE_ROWS);
        let mut a = prepare(&cfg, &image_request(100)).unwrap();
        hold_image_rows(&cfg, &budget, &mut a).map_err(|_| ()).unwrap();
        assert_eq!(budget.in_flight(), MAX_IMAGE_ROWS + 40_000);
        drop(one);
        // two full requests fit; the third is refused at once: 429, Retry-After, and it holds nothing
        let mut b = prepare(&cfg, &image_request(40)).unwrap();
        hold_image_rows(&cfg, &budget, &mut b).map_err(|_| ()).unwrap();
        assert_eq!(budget.in_flight(), 80_000);
        for n in [1, 40, 100] {
            let mut c = prepare(&cfg, &image_request(n)).unwrap();
            let refusal = hold_image_rows(&cfg, &budget, &mut c).unwrap_err();
            assert_eq!(refusal.status(), StatusCode::TOO_MANY_REQUESTS);
            assert_eq!(refusal.headers()["retry-after"], "5");
            assert!(c.rows_held.is_none());
        }
        assert_eq!(budget.in_flight(), 80_000);
        // a text request is never counted or refused, however full the budget is
        let mut text = prepare(&cfg, &json!({"messages": [{"role": "user", "content": "hi"}]})).unwrap();
        assert!(hold_image_rows(&cfg, &budget, &mut text).is_ok() && text.rows_held.is_none());
        assert_eq!(budget.in_flight(), 80_000);
        // once the encoder has answered, a request holds what its images take, and others fit again
        a.rows_held.as_ref().unwrap().shrink_to(38_300);
        assert_eq!(budget.in_flight(), 78_300);
        let mut d = prepare(&cfg, &image_request(1)).unwrap();
        hold_image_rows(&cfg, &budget, &mut d).map_err(|_| ()).unwrap();
        assert_eq!(budget.in_flight(), 79_400);
        // a request that ends (answered, failed, or its client gone: the request is dropped) gives its rows back
        drop(a);
        drop(b);
        drop(d);
        assert_eq!(budget.in_flight(), 0);
    }

    #[tokio::test]
    async fn the_refusal_for_rows_in_flight_reads_as_an_api_error() {
        let mut cfg = cfg();
        cfg.vision_addr = Some("127.0.0.1:18950".into());
        let budget = crate::vision::RowsInFlight::new(40_000);
        let mut a = prepare(&cfg, &image_request(40)).unwrap();
        hold_image_rows(&cfg, &budget, &mut a).map_err(|_| ()).unwrap();
        let mut b = prepare(&cfg, &image_request(3)).unwrap();
        let refusal = hold_image_rows(&cfg, &budget, &mut b).unwrap_err();
        let body = axum::body::to_bytes(refusal.into_body(), 1 << 20).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"]["code"], 429);
        assert_eq!(v["error"]["type"], "rate_limit_error");
        let msg = v["error"]["message"].as_str().unwrap();
        assert!(msg.contains("hold 40000 of 40000 image tokens (--max-image-rows-in-flight)") && msg.contains("3 images and video frames may take up to 3300"), "{msg}");
    }

    /// POST a body of `len` bytes to a route that takes its body the way the chat route does, behind
    /// the body limit `max`: the HTTP status.
    async fn post_status(max: usize, len: usize) -> u16 {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let routes: Router = body_limit(Router::new().route("/v1/chat/completions", post(|body: Bytes| async move { body.len().to_string() })), max);
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(l, routes).await.unwrap() });
        let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
        let head = format!("POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: {len}\r\nconnection: close\r\n\r\n");
        s.write_all(head.as_bytes()).await.unwrap();
        let _ = s.write_all(&vec![b' '; len]).await; // the server may answer 413 and close before it is all sent
        let mut reply = Vec::new();
        let _ = s.read_to_end(&mut reply).await;
        server.abort();
        let reply = String::from_utf8_lossy(&reply);
        reply.split_whitespace().nth(1).and_then(|c| c.parse().ok()).unwrap_or_else(|| panic!("no status in {reply:?}"))
    }

    #[tokio::test]
    async fn body_over_the_limit_is_413() {
        assert_eq!(DEFAULT_MAX_BODY_BYTES, 64 << 20, "the default stays at 64 MiB; --max-body-mb raises it");
        assert_eq!(cfg().max_body_bytes, DEFAULT_MAX_BODY_BYTES);
        // a small limit, so the test moves kilobytes: at the limit passes, one byte over is refused
        assert_eq!(post_status(4096, 4096).await, 200);
        assert_eq!(post_status(4096, 4097).await, 413);
        assert_eq!(post_status(4096, 1 << 20).await, 413);
        // the limit follows the setting
        assert_eq!(post_status(2 << 20, 1 << 20).await, 200);
    }

    /// Byte-level BPE with no merges: every byte is its own token id, so tests run on any host.
    fn toy_tokenizer() -> Tokenizer {
        let mut vocab = serde_json::Map::new();
        for (b, c) in crate::tokenizer::bytes_to_unicode().iter().enumerate() {
            vocab.insert(c.to_string(), json!(b));
        }
        let j = json!({"added_tokens": [], "model": {"type": "BPE", "vocab": vocab, "merges": []}});
        Tokenizer::from_json(&j.to_string()).unwrap()
    }

    fn test_app(epoch: u64) -> (Arc<App>, mpsc::UnboundedReceiver<Vec<u8>>) {
        let (engine, frames) = EngineClient::test_client(epoch);
        let app = App::new(cfg(), Arc::new(toy_tokenizer()), engine);
        (app, frames)
    }

    fn sent_frames(rx: &mut mpsc::UnboundedReceiver<Vec<u8>>) -> Vec<crate::protocol::Frame> {
        let mut out = Vec::new();
        while let Ok(b) = rx.try_recv() {
            let ty = u16::from_le_bytes(b[4..6].try_into().unwrap());
            if let Ok(f) = crate::protocol::Frame::decode(ty, &b[8..], |_| 0) {
                out.push(f);
            }
        }
        out
    }

    fn cancelled_done(req_id: u64, prefilled_tokens: u32) -> EngineEvent {
        EngineEvent::Done(crate::protocol::Done {
            req_id,
            reason: DoneReason::Cancelled,
            prompt_tokens: 100,
            cached_tokens: 0,
            completion_tokens: 0,
            queue_us: 0,
            prefill_us: 0,
            decode_us: 0,
            prefilled_tokens,
            error: String::new(),
        })
    }

    #[test]
    fn parse_cancel_keep_min_tok_matches_cpp_atoi() {
        assert_eq!(parse_cancel_keep_min_tok(None), 16384);
        assert_eq!(parse_cancel_keep_min_tok(Some("")), 0);
        assert_eq!(parse_cancel_keep_min_tok(Some("0")), 0);
        assert_eq!(parse_cancel_keep_min_tok(Some("-1")), 0);
        assert_eq!(parse_cancel_keep_min_tok(Some("abc")), 0);
        assert_eq!(parse_cancel_keep_min_tok(Some("4096")), 4096);
        assert_eq!(parse_cancel_keep_min_tok(Some(" 8192 ")), 8192);
        assert_eq!(parse_cancel_keep_min_tok(Some("+128")), 128);
        assert_eq!(parse_cancel_keep_min_tok(Some("64abc")), 64);
    }

    #[tokio::test]
    async fn reaper_guard_stale_epoch_unbusies_without_release() {
        let (app, mut frames) = test_app(1);
        let prompt_ids: Vec<u32> = (100..200).collect();
        let (plan, _) = app.sessions.lock().unwrap().plan_ids(prompt_ids);
        let sid = plan.session_id;
        assert_eq!(app.sessions.lock().unwrap().len(), 1, "busy placeholder created");
        let guard = ReaperGuard {
            app: app.clone(),
            sid,
            submit_epoch: app.engine.epoch() + 1,
            is_images: false,
            active: true,
        };
        drop(guard);
        assert_eq!(app.sessions.lock().unwrap().len(), 0, "placeholder removed");
        assert!(sent_frames(&mut frames).is_empty(), "no Release on a newer epoch");
    }

    #[tokio::test]
    async fn reap_abandoned_stale_epoch_unbusies_without_release() {
        let (app, mut frames) = test_app(1);
        let prompt_ids: Vec<u32> = (100..200).collect();
        let (plan, _) = app.sessions.lock().unwrap().plan_ids(prompt_ids.clone());
        let sid = plan.session_id;
        let (tx, rx) = mpsc::unbounded_channel();
        tx.send(cancelled_done(1, 40)).unwrap();
        drop(tx);
        let submit_epoch = app.engine.epoch();
        app.engine.set_epoch(submit_epoch + 1);
        reap_abandoned(app.clone(), rx, sid, 1, submit_epoch, 16, prompt_ids, String::new(), None).await;
        assert_eq!(app.sessions.lock().unwrap().len(), 0, "stale-epoch early return still un-busies");
        assert!(sent_frames(&mut frames).is_empty(), "no Release on a newer epoch");
    }

    #[tokio::test]
    async fn reaper_commits_late_tokens_when_done_is_none_and_engine_alive() {
        let (app, mut frames) = test_app(1);
        app.set_cancel_keep_min_tok(16);
        let prompt_ids: Vec<u32> = b"x".repeat(100).iter().map(|&b| b as u32).collect();
        let prompt_len = prompt_ids.len();
        let prompt_text = String::from_utf8(prompt_ids.iter().map(|&b| b as u8).collect()).unwrap();
        let (plan, _) = app.sessions.lock().unwrap().plan_ids(prompt_ids.clone());
        let sid = plan.session_id;
        let submit_epoch = app.engine.epoch();
        let late = b'a' as u32;
        let (tx, rx) = mpsc::unbounded_channel();
        tx.send(EngineEvent::Tokens(crate::protocol::Tokens { req_id: 1, ids: vec![late], logprobs: None, top: None })).unwrap();
        drop(tx); // no Done: late_ids must still be committed
        reap_abandoned(app.clone(), rx, sid, 1, submit_epoch, 16, prompt_ids, prompt_text, None).await;

        assert!(app.engine.info().is_some(), "engine stayed connected");
        {
            let guard = app.sessions.lock().unwrap();
            let (text, ids, _, busy) = guard.test_session(sid).unwrap();
            assert!(!busy);
            assert_eq!(ids.len(), prompt_len + 1, "late token committed without Done");
            assert_eq!(ids[prompt_len], late);
            assert!(text.ends_with('a'));
        }
        assert!(sent_frames(&mut frames).is_empty(), "no Release for a committed session");
    }

    #[tokio::test]
    async fn reap_abandoned_partial_prefix_and_bounds() {
        let (app, mut frames) = test_app(1);
        app.set_cancel_keep_min_tok(16);
        let prompt_ids: Vec<u32> = b"x".repeat(100).iter().map(|&b| b as u32).collect();
        let prompt_text = String::from_utf8(prompt_ids.iter().map(|&b| b as u8).collect()).unwrap();
        let submit_epoch = app.engine.epoch();

        // Valid partial prefilled >= min_keep commits the prefix in place.
        let (plan, _) = app.sessions.lock().unwrap().plan_ids(prompt_ids.clone());
        let sid = plan.session_id;
        let (tx, rx) = mpsc::unbounded_channel();
        tx.send(cancelled_done(1, 40)).unwrap();
        drop(tx);
        reap_abandoned(app.clone(), rx, sid, 1, submit_epoch, 16, prompt_ids.clone(), prompt_text.clone(), None).await;
        {
            let guard = app.sessions.lock().unwrap();
            let (text, ids, _, busy) = guard.test_session(sid).unwrap();
            assert!(!busy);
            assert_eq!(ids.len(), 40, "kept the prefilled prefix");
            assert_eq!(text.len(), 40);
        }
        assert!(sent_frames(&mut frames).is_empty(), "no Release for a committed session");

        // Out-of-range prefilled_tokens must not commit the full prompt; placeholder is removed.
        let (plan2, _) = app.sessions.lock().unwrap().plan_ids(prompt_ids.clone());
        let sid2 = plan2.session_id;
        let (tx2, rx2) = mpsc::unbounded_channel();
        tx2.send(cancelled_done(2, u32::MAX)).unwrap();
        drop(tx2);
        reap_abandoned(app.clone(), rx2, sid2, 2, submit_epoch, 16, prompt_ids, prompt_text, None).await;
        assert!(app.sessions.lock().unwrap().test_session(sid2).is_none(), "bogus prefilled rejected");
        assert!(sent_frames(&mut frames).contains(&crate::protocol::Frame::Release { session_id: sid2 }), "placeholder released");
    }

    #[tokio::test]
    async fn commit_finish_releases_evicted_sessions() {
        let (app, mut frames) = test_app(1);
        *app.sessions.lock().unwrap() = SessionTable::new(4, 150);
        let submit_epoch = app.engine.epoch();

        // Fill session 1 with 100 tokens.
        let p1: Vec<u32> = b"a".repeat(100).iter().map(|&b| b as u32).collect();
        let t1 = String::from_utf8(p1.iter().map(|&b| b as u8).collect()).unwrap();
        let (plan1, _) = app.sessions.lock().unwrap().plan_ids(p1.clone());
        let pf1 = SessionTable::prepare_finish(&t1, &p1, &[], &app.tok);
        let ev1 = app.sessions.lock().unwrap().commit_finish(plan1.session_id, pf1);
        assert!(ev1.is_empty());

        // Session 2 commits 100 tokens -> total 200 > max_tokens(150) -> session 1 evicted & released.
        let p2: Vec<u32> = b"b".repeat(100).iter().map(|&b| b as u32).collect();
        let t2 = String::from_utf8(p2.iter().map(|&b| b as u8).collect()).unwrap();
        let (plan2, _) = app.sessions.lock().unwrap().plan_ids(p2.clone());
        let pf2 = SessionTable::prepare_finish(&t2, &p2, &[], &app.tok);
        let ev2 = app.sessions.lock().unwrap().commit_finish(plan2.session_id, pf2);
        assert_eq!(ev2, vec![plan1.session_id], "oldest idle session evicted on commit_finish");
        release_evicted(&app, submit_epoch, ev2);
        assert!(
            sent_frames(&mut frames).contains(&crate::protocol::Frame::Release { session_id: plan1.session_id }),
            "evicted session must receive Frame::Release"
        );
    }

    #[tokio::test]
    async fn existing_session_cancelled_with_zero_prefilled_is_abandoned_and_released() {
        let (app, mut frames) = test_app(1);
        app.set_cancel_keep_min_tok(16);
        let submit_epoch = app.engine.epoch();

        let p1: Vec<u32> = b"x".repeat(100).iter().map(|&b| b as u32).collect();
        let t1 = String::from_utf8(p1.iter().map(|&b| b as u8).collect()).unwrap();
        let (plan1, _) = app.sessions.lock().unwrap().plan_ids(p1.clone());
        let sid = plan1.session_id;
        let pf1 = SessionTable::prepare_finish(&t1, &p1, &[], &app.tok);
        let _ = app.sessions.lock().unwrap().commit_finish(sid, pf1);

        // Reuse existing session in place, then engine replies Cancelled with prefilled_tokens=0.
        let mut p2 = p1.clone();
        p2.extend(b"y".repeat(20).iter().map(|&b| b as u32));
        let t2 = String::from_utf8(p2.iter().map(|&b| b as u8).collect()).unwrap();
        let (plan2, _) = app.sessions.lock().unwrap().plan_ids(p2.clone());
        assert_eq!(plan2.session_id, sid, "reused existing session in place");

        let (tx, rx) = mpsc::unbounded_channel();
        tx.send(cancelled_done(9, 0)).unwrap();
        drop(tx);
        reap_abandoned(app.clone(), rx, sid, 9, submit_epoch, 16, p2, t2, None).await;
        assert!(app.sessions.lock().unwrap().test_session(sid).is_none(), "existing session abandoned on prefilled=0 cancel");
        assert!(
            sent_frames(&mut frames).contains(&crate::protocol::Frame::Release { session_id: sid }),
            "Release sent to keep engine in sync"
        );
    }

    #[tokio::test]
    async fn plan_drop_guard_cleans_up_abandoned_plan() {
        let (app, mut frames) = test_app(1);
        let submit_epoch = app.engine.epoch();
        let (guard, st) = PlanDropGuard::new(app.clone(), submit_epoch);
        let p: Vec<u32> = b"z".repeat(80).iter().map(|&b| b as u32).collect();
        let (plan, released) = app.sessions.lock().unwrap().plan_ids(p);
        let sid = plan.session_id;
        st.lock().unwrap().planned = Some((sid, released));
        drop(guard);
        assert!(app.sessions.lock().unwrap().test_session(sid).is_none(), "planned busy placeholder removed on drop");
        assert!(
            sent_frames(&mut frames).contains(&crate::protocol::Frame::Release { session_id: sid }),
            "planned placeholder released on engine"
        );
    }

    #[test]
    fn parse_sse_data_keepalive_ms_cases() {
        assert_eq!(parse_sse_data_keepalive_ms(None), 15_000);
        assert_eq!(parse_sse_data_keepalive_ms(Some("0")), 0);
        assert_eq!(parse_sse_data_keepalive_ms(Some("-5")), 0);
        assert_eq!(parse_sse_data_keepalive_ms(Some("-0")), 0);
        assert_eq!(parse_sse_data_keepalive_ms(Some("abc")), 0);
        assert_eq!(parse_sse_data_keepalive_ms(Some("")), 0);
        assert_eq!(parse_sse_data_keepalive_ms(Some(" 10 ")), 10_000);
        assert_eq!(parse_sse_data_keepalive_ms(Some("+7")), 7_000);
        assert_eq!(parse_sse_data_keepalive_ms(Some("99999")), 3_600_000);
        assert_eq!(parse_sse_data_keepalive_ms(Some("999999999999999999999999")), 3_600_000);
        assert_eq!(parse_sse_data_keepalive_ms(Some("-999999999999999999999999")), 0);
        assert_eq!(parse_sse_data_keepalive_ms(Some("15abc")), 0);
        assert_eq!(parse_sse_data_keepalive_ms(Some("15ms")), 0);
        assert_eq!(parse_sse_data_keepalive_ms(Some("15s")), 0);
        assert_eq!(parse_sse_data_keepalive_ms(Some("1.5")), 0);
        assert_eq!(parse_sse_data_keepalive_ms(Some("0.5")), 0);
        assert_eq!(parse_sse_data_keepalive_ms(Some("   ")), 0);
        assert_eq!(parse_sse_data_keepalive_ms(Some("+")), 0);
        assert_eq!(parse_sse_data_keepalive_ms(Some("-")), 0);
        assert_eq!(parse_sse_data_keepalive_ms(Some("1")), 1000);
        assert_eq!(parse_sse_data_keepalive_ms(Some("3600")), 3_600_000);
        assert_eq!(parse_sse_data_keepalive_ms(Some("3601")), 3_600_000);
    }

    fn test_sock_path() -> std::path::PathBuf {
        static N: AtomicU64 = AtomicU64::new(0);
        std::env::temp_dir().join(format!(
            "dsfront-test-{}-{}.sock",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ))
    }

    #[derive(Clone)]
    enum ScriptReply {
        DelayedTokens { ids: Vec<u32>, delay: Duration },
        DelayedBatches { batches: Vec<Vec<u32>>, delay: Duration },
        Wait,
    }

    #[derive(Default)]
    struct ScriptLog {
        submits: Vec<crate::protocol::Submit>,
        cancels: Vec<u64>,
        releases: Vec<u64>,
    }

    async fn send_engine_frame(
        wr: &Arc<tokio::sync::Mutex<tokio::net::unix::OwnedWriteHalf>>,
        f: crate::protocol::Frame,
    ) {
        use tokio::io::AsyncWriteExt;
        wr.lock().await.write_all(&f.encode()).await.unwrap();
    }

    async fn spawn_script_engine(
        replies: Vec<ScriptReply>,
    ) -> (std::path::PathBuf, Arc<Mutex<ScriptLog>>, tokio::task::JoinHandle<()>) {
        use crate::protocol::{Done, DoneReason, Frame, HelloEngine, Tokens, VERSION};
        let sock = test_sock_path();
        let _ = std::fs::remove_file(&sock);
        let listener = tokio::net::UnixListener::bind(&sock).unwrap();
        let log = Arc::new(Mutex::new(ScriptLog::default()));
        let log2 = log.clone();
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from(replies)));
        let handle = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let (mut rd, wr) = stream.into_split();
            let wr = Arc::new(tokio::sync::Mutex::new(wr));
            let (ty, p) = crate::protocol::read_frame(&mut rd).await.unwrap().expect("HELLO frame");
            assert!(matches!(Frame::decode(ty, &p, |_| 0).unwrap(), Frame::Hello { .. }));
            send_engine_frame(
                &wr,
                Frame::HelloEngine(HelloEngine {
                    version: VERSION,
                    max_context: 8192,
                    vocab_size: 300,
                    eos_id: 1,
                    max_sessions: 64,
                    name: "test".into(),
                }),
            )
            .await;
            loop {
                let (ty, p) = match crate::protocol::read_frame(&mut rd).await {
                    Ok(Some(f)) => f,
                    _ => break,
                };
                match Frame::decode(ty, &p, |_| 0) {
                    Ok(Frame::Submit(s)) => {
                        log2.lock().unwrap().submits.push(s.clone());
                        let reply = replies.lock().unwrap().pop_front().unwrap_or(ScriptReply::Wait);
                        let wr = wr.clone();
                        tokio::spawn(async move {
                            let done = |ids: usize| {
                                Frame::Done(Done {
                                    req_id: s.req_id,
                                    reason: DoneReason::Stop,
                                    prompt_tokens: s.prompt.len() as u32,
                                    cached_tokens: 0,
                                    completion_tokens: ids as u32,
                                    queue_us: 0,
                                    prefill_us: 0,
                                    decode_us: 0,
                                    prefilled_tokens: 0,
                                    error: String::new(),
                                })
                            };
                            match reply {
                                ScriptReply::Wait => {}
                                ScriptReply::DelayedTokens { ids, delay } => {
                                    tokio::time::sleep(delay).await;
                                    let n = ids.len();
                                    send_engine_frame(
                                        &wr,
                                        Frame::Tokens(Tokens { req_id: s.req_id, ids, logprobs: None, top: None }),
                                    )
                                    .await;
                                    send_engine_frame(&wr, done(n)).await;
                                }
                                ScriptReply::DelayedBatches { batches, delay } => {
                                    let mut first = true;
                                    let mut total = 0usize;
                                    for b in batches {
                                        if !first {
                                            tokio::time::sleep(delay).await;
                                        }
                                        first = false;
                                        total += b.len();
                                        send_engine_frame(
                                            &wr,
                                            Frame::Tokens(Tokens { req_id: s.req_id, ids: b, logprobs: None, top: None }),
                                        )
                                        .await;
                                    }
                                    send_engine_frame(&wr, done(total)).await;
                                }
                            }
                        });
                    }
                    Ok(Frame::Cancel { req_id }) => log2.lock().unwrap().cancels.push(req_id),
                    Ok(Frame::Release { session_id }) => log2.lock().unwrap().releases.push(session_id),
                    Ok(_) => {}
                    Err(e) => panic!("bad frame from frontend: {e}"),
                }
            }
        });
        (sock, log, handle)
    }

    async fn serve_app(app: Arc<App>) -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        let handle = tokio::spawn(async move { axum::serve(l, router(app)).await.unwrap() });
        (addr, handle)
    }

    fn decode_chunked(mut b: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        loop {
            let Some(pos) = b.windows(2).position(|w| w == b"\r\n") else { break };
            let line = std::str::from_utf8(&b[..pos]).unwrap();
            let size = usize::from_str_radix(line.split(';').next().unwrap_or("").trim(), 16).unwrap_or(0);
            b = &b[pos + 2..];
            if size == 0 || b.len() < size {
                break;
            }
            out.extend_from_slice(&b[..size]);
            b = &b[size..];
            if b.starts_with(b"\r\n") {
                b = &b[2..];
            }
        }
        out
    }

    async fn post_sse(addr: std::net::SocketAddr, body: &str) -> (u16, String, String) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let raw = tokio::time::timeout(Duration::from_secs(5), async {
            let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
            let head = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                body.len()
            );
            s.write_all(head.as_bytes()).await.unwrap();
            s.write_all(body.as_bytes()).await.unwrap();
            let mut raw = Vec::new();
            s.read_to_end(&mut raw).await.unwrap();
            raw
        })
        .await
        .expect("post_sse timed out");
        let sep = raw.windows(4).position(|w| w == b"\r\n\r\n").expect("http response headers");
        let headers = String::from_utf8_lossy(&raw[..sep]).to_ascii_lowercase();
        let status: u16 = headers.lines().next().unwrap().split_whitespace().nth(1).unwrap().parse().unwrap();
        let chunked = headers.contains("transfer-encoding:") && headers.contains("chunked");
        let body = &raw[sep + 4..];
        let decoded = if chunked { decode_chunked(body) } else { body.to_vec() };
        (status, headers, String::from_utf8_lossy(&decoded).into_owned())
    }

    fn sse_data_lines(body: &str) -> Vec<String> {
        body.lines().filter_map(|l| l.strip_prefix("data: ")).map(str::to_string).collect()
    }

    struct SseReader {
        rd: tokio::io::BufReader<tokio::net::TcpStream>,
        buf: String,
        chunk_left: usize,
        chunked: bool,
        done: bool,
    }

    impl SseReader {
        async fn open(addr: std::net::SocketAddr, body: &str) -> SseReader {
            use tokio::io::{AsyncBufReadExt, AsyncWriteExt};
            let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
            let head = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                body.len()
            );
            s.write_all(head.as_bytes()).await.unwrap();
            s.write_all(body.as_bytes()).await.unwrap();
            let mut rd = tokio::io::BufReader::new(s);
            let mut line = String::new();
            rd.read_line(&mut line).await.unwrap();
            assert!(line.starts_with("HTTP/1.1 200"), "{line}");
            let mut chunked = false;
            loop {
                line.clear();
                rd.read_line(&mut line).await.unwrap();
                if line == "\r\n" || line == "\n" {
                    break;
                }
                let lower = line.to_ascii_lowercase();
                if lower.starts_with("transfer-encoding:") && lower.contains("chunked") {
                    chunked = true;
                }
            }
            SseReader { rd, buf: String::new(), chunk_left: 0, chunked, done: false }
        }

        async fn fill(&mut self) {
            use tokio::io::{AsyncBufReadExt, AsyncReadExt};
            if self.done {
                return;
            }
            if self.chunked {
                if self.chunk_left == 0 {
                    let mut line = String::new();
                    if self.rd.read_line(&mut line).await.unwrap_or(0) == 0 {
                        self.done = true;
                        return;
                    }
                    let size = usize::from_str_radix(line.trim().split(';').next().unwrap_or("0"), 16).unwrap_or(0);
                    if size == 0 {
                        self.done = true;
                        return;
                    }
                    self.chunk_left = size;
                }
                let mut chunk = vec![0u8; self.chunk_left];
                self.rd.read_exact(&mut chunk).await.unwrap();
                self.buf.push_str(&String::from_utf8_lossy(&chunk));
                let mut crlf = [0u8; 2];
                self.rd.read_exact(&mut crlf).await.unwrap();
                self.chunk_left = 0;
            } else {
                let mut chunk = [0u8; 4096];
                let n = self.rd.read(&mut chunk).await.unwrap();
                if n == 0 {
                    self.done = true;
                    return;
                }
                self.buf.push_str(&String::from_utf8_lossy(&chunk[..n]));
            }
        }

        async fn next_data(&mut self) -> Option<String> {
            loop {
                if let Some(pos) = self.buf.find("data: ") {
                    if let Some(rel_end) = self.buf[pos..].find('\n') {
                        let end = pos + rel_end;
                        let d = self.buf[pos + 6..end].trim_end_matches('\r').to_string();
                        self.buf.drain(..end + 1);
                        return Some(d);
                    }
                }
                if self.done {
                    return None;
                }
                self.fill().await;
            }
        }
    }

    #[tokio::test]
    async fn stream_emits_empty_delta_keepalive_during_delayed_prefill() {
        let tok = Arc::new(toy_tokenizer());
        let ids = tok.encode("hello");
        let (sock, log, eng_handle) = spawn_script_engine(vec![ScriptReply::DelayedTokens {
            ids: ids.clone(),
            delay: Duration::from_millis(150),
        }])
        .await;
        let engine = EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok.clone(), engine);
        app.set_sse_data_keepalive(Some(Duration::from_millis(30)));
        let (addr, srv) = serve_app(app).await;
        let req = json!({"messages": [{"role": "user", "content": "hi"}], "stream": true, "max_tokens": 16}).to_string();
        let (st, headers, body) = post_sse(addr, &req).await;
        assert_eq!(st, 200, "{body}");
        assert!(headers.contains("x-reasoning-included: 1"), "missing x-reasoning-included: 1 header: {headers}");
        let data = sse_data_lines(&body);
        assert_eq!(data.last().map(String::as_str), Some("[DONE]"), "{body}");
        let chunks: Vec<Value> = data[..data.len() - 1]
            .iter()
            .map(|d| serde_json::from_str(d).unwrap_or_else(|e| panic!("bad SSE json {d}: {e}")))
            .collect();
        assert!(!chunks.is_empty(), "{body}");
        assert_eq!(chunks[0]["object"], "chat.completion.chunk", "{body}");
        assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant", "{body}");
        let first_id = chunks[0]["id"].clone();
        let mut keepalives_before_token = 0;
        let mut content = String::new();
        let mut finish = None;
        let mut saw_token = false;
        let mut finished = false;
        for c in &chunks {
            let ch = &c["choices"][0];
            assert_eq!(ch["index"], 0, "{c}");
            assert!(ch["logprobs"].is_null(), "{c}");
            if ch["delta"] == json!({}) && ch["finish_reason"].is_null() {
                assert_eq!(c["object"], "chat.completion.chunk", "{c}");
                assert_eq!(c["id"], first_id, "{c}");
                assert_eq!(c["model"], "m", "{c}");
                assert!(!finished, "no keepalive after finish_reason: {body}");
                if !saw_token {
                    keepalives_before_token += 1;
                }
                continue;
            }
            if let Some(s) = ch["delta"]["content"].as_str() {
                if !s.is_empty() {
                    saw_token = true;
                    content.push_str(s);
                }
            }
            if let Some(f) = ch["finish_reason"].as_str() {
                finish = Some(f.to_string());
                finished = true;
            }
        }
        assert!(keepalives_before_token >= 2, "expected >= 2 empty-delta keepalive chunks before first token: {body}");
        assert_eq!(content, tok.decode(&ids), "{body}");
        assert_eq!(finish.as_deref(), Some("stop"), "{body}");
        assert_eq!(chunks.last().unwrap()["choices"][0]["finish_reason"], "stop", "{body}");
        assert_eq!(log.lock().unwrap().submits.len(), 1, "one engine submit");
        assert!(log.lock().unwrap().cancels.is_empty(), "no spurious cancel");
        srv.abort();
        eng_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn stream_data_keepalive_disabled_emits_no_empty_delta_chunks() {
        let tok = Arc::new(toy_tokenizer());
        let ids = tok.encode("hello");
        let (sock, log, eng_handle) = spawn_script_engine(vec![ScriptReply::DelayedTokens {
            ids: ids.clone(),
            delay: Duration::from_millis(120),
        }])
        .await;
        let engine = EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok.clone(), engine);
        app.set_sse_data_keepalive(None);
        let (addr, srv) = serve_app(app).await;
        let req = json!({"messages": [{"role": "user", "content": "hi"}], "stream": true, "max_tokens": 16}).to_string();
        let (st, _headers, body) = post_sse(addr, &req).await;
        assert_eq!(st, 200, "{body}");
        let data = sse_data_lines(&body);
        assert_eq!(data.last().map(String::as_str), Some("[DONE]"), "{body}");
        let mut content = String::new();
        let mut finish = None;
        for d in &data[..data.len() - 1] {
            let v: Value = serde_json::from_str(d).unwrap_or_else(|e| panic!("bad SSE json {d}: {e}"));
            let ch = &v["choices"][0];
            assert!(
                !(ch["delta"] == json!({}) && ch["finish_reason"].is_null()),
                "keepalive must be disabled when 0: {body}"
            );
            if let Some(s) = ch["delta"]["content"].as_str() {
                content.push_str(s);
            }
            if let Some(f) = ch["finish_reason"].as_str() {
                finish = Some(f.to_string());
            }
        }
        assert_eq!(content, tok.decode(&ids), "{body}");
        assert_eq!(finish.as_deref(), Some("stop"), "{body}");
        assert_eq!(log.lock().unwrap().submits.len(), 1, "one engine submit");
        srv.abort();
        eng_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn stream_emits_keepalive_during_mid_stream_holdback() {
        let tok = Arc::new(toy_tokenizer());
        let batches = vec![tok.encode("ST"), tok.encode("AY")];
        let (sock, log, eng_handle) = spawn_script_engine(vec![ScriptReply::DelayedBatches {
            batches,
            delay: Duration::from_millis(100),
        }])
        .await;
        let engine = EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok.clone(), engine);
        app.set_sse_data_keepalive(Some(Duration::from_millis(30)));
        let (addr, srv) = serve_app(app).await;
        let req = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true, "max_tokens": 16, "stop": ["STOP"]
        })
        .to_string();
        let (st, _headers, body) = post_sse(addr, &req).await;
        assert_eq!(st, 200, "{body}");
        let data = sse_data_lines(&body);
        assert_eq!(data.last().map(String::as_str), Some("[DONE]"), "{body}");
        let chunks: Vec<Value> = data[..data.len() - 1]
            .iter()
            .map(|d| serde_json::from_str(d).unwrap_or_else(|e| panic!("bad SSE json {d}: {e}")))
            .collect();
        let mut keepalives = 0;
        let mut content = String::new();
        let mut finished = false;
        for c in &chunks {
            let ch = &c["choices"][0];
            if ch["delta"] == json!({}) && ch["finish_reason"].is_null() {
                assert!(!finished, "no keepalive after finish_reason: {body}");
                keepalives += 1;
                continue;
            }
            if let Some(s) = ch["delta"]["content"].as_str() {
                content.push_str(s);
            }
            if !ch["finish_reason"].is_null() {
                finished = true;
            }
        }
        assert!(keepalives >= 1, "expected empty-delta keepalive during holdback: {body}");
        assert_eq!(content, "STAY", "{body}");
        assert_eq!(chunks.last().unwrap()["choices"][0]["finish_reason"], "stop", "{body}");
        assert_eq!(log.lock().unwrap().submits.len(), 1, "one engine submit");
        assert!(log.lock().unwrap().cancels.is_empty(), "no spurious cancel");
        srv.abort();
        eng_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn stream_client_disconnect_during_data_keepalive_cancels_cleanly() {
        let tok = Arc::new(toy_tokenizer());
        let (sock, log, eng_handle) = spawn_script_engine(vec![ScriptReply::Wait]).await;
        let engine = EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok.clone(), engine);
        app.set_cancel_keep_min_tok(0);
        app.set_sse_data_keepalive(Some(Duration::from_millis(25)));
        let (addr, srv) = serve_app(app.clone()).await;
        let req = json!({"messages": [{"role": "user", "content": "hi"}], "stream": true, "max_tokens": 16}).to_string();
        let mut reader = tokio::time::timeout(Duration::from_secs(5), SseReader::open(addr, &req))
            .await
            .expect("timed out opening SSE stream");
        let first = tokio::time::timeout(Duration::from_secs(5), reader.next_data())
            .await
            .expect("timed out waiting for SSE chunk")
            .expect("initial role chunk");
        let v: Value = serde_json::from_str(&first).unwrap();
        assert_eq!(v["choices"][0]["delta"]["role"], "assistant", "{first}");
        let mut saw_keepalive = false;
        for _ in 0..8 {
            let d = tokio::time::timeout(Duration::from_secs(5), reader.next_data())
                .await
                .expect("timed out waiting for SSE chunk")
                .expect("empty-delta keepalive chunk");
            let v: Value = serde_json::from_str(&d).unwrap();
            if v["choices"][0]["delta"] == json!({}) && v["choices"][0]["finish_reason"].is_null() {
                saw_keepalive = true;
                break;
            }
        }
        assert!(saw_keepalive, "expected an empty-delta keepalive before disconnect");
        drop(reader);
        let mut ok = false;
        for _ in 0..200 {
            if !log.lock().unwrap().cancels.is_empty()
                && !log.lock().unwrap().releases.is_empty()
                && app.sessions.lock().unwrap().len() == 0
            {
                ok = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let l = log.lock().unwrap();
        assert!(ok, "cancel={:?} releases={:?} sessions={}", l.cancels, l.releases, app.sessions.lock().unwrap().len());
        assert_eq!(l.submits.len(), 1);
        drop(l);
        srv.abort();
        eng_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }
}
