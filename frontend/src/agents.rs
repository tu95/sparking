//! Full Agent & Gateway Protocol Suite for sparking (`dsfront`).
//!
//! Provides native single-port multi-protocol Coding Agent compatibility alongside OpenAI Chat Completions:
//! - Anthropic Messages API (`/v1/messages`, `/messages`, `/v1/messages/count_tokens`, `/messages/count_tokens`)
//! - Claude Code probes (`GET/HEAD /api/hello`, `POST /api/event_logging/batch`, `dangerous-tool-use-*` fallback)
//! - OpenAI Responses API (`/v1/responses`, `/responses`, `/v1/responses/input_tokens`, `/responses/input_tokens`)
//! - OpenAI Legacy Completions (`/v1/completions`, `/completions`)
//! - SGLang / Ops endpoints (`/api/health`, `/health_generate`, `/get_model_info`, `/get_server_info`,
//!   `/tokenize`, `/detokenize`, `/flush_cache`)

use crate::encoding::{api_tool_name, Delta, EncodedPrompt};
use crate::engine::Event as EngineEvent;
use crate::gate::{Pass, RETRY_AFTER_S};
use crate::guard::{StopMatcher, LINE_WINDOW_TOKENS};
use crate::protocol::{DoneReason, Submit, FLAG_KEEP, FLAG_SEED};
use crate::pyjson::{dumps as py_json_dumps, truthy};
use crate::server::{
    anthropic_error, bad_request, check_auth, check_auth_fmt, dump, error, hold_image_rows, now_secs,
    prepare, refused, start, ApiError, App, Finish, Prepared, Usage, CACHED_TOTAL, GEN_TOTAL,
    KEEP_ALIVE, PREFILL_COUNT, PREFILL_US_SUM, PROMPT_TOTAL, TTFT_COUNT, TTFT_US_SUM,
};
use crate::tokenizer::StreamDecoder;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use serde_json::{json, Map, Value};
use std::convert::Infallible;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

pub fn register_routes(routes: Router<Arc<App>>) -> Router<Arc<App>> {
    routes
        .route("/api/health", get(api_health_json))
        .route("/api/hello", get(api_hello))
        .route("/api/event_logging/batch", post(api_event_logging_batch))
        .route("/health_generate", get(health_generate))
        .route("/get_model_info", get(get_model_info))
        .route("/get_server_info", get(get_server_info))
        .route("/tokenize", post(sglang_tokenize))
        .route("/detokenize", post(sglang_detokenize))
        .route("/flush_cache", post(sglang_flush_cache))
        .route("/v1/messages", post(anthropic_messages))
        .route("/messages", post(anthropic_messages))
        .route("/v1/messages/count_tokens", post(anthropic_count_tokens))
        .route("/messages/count_tokens", post(anthropic_count_tokens))
        .route("/v1/responses", post(openai_responses))
        .route("/responses", post(openai_responses))
        .route("/v1/responses/input_tokens", post(openai_responses_input_tokens))
        .route("/responses/input_tokens", post(openai_responses_input_tokens))
        .route("/v1/completions", post(openai_completions))
        .route("/completions", post(openai_completions))
}

// ------------------------------------------------------------------ shared helpers

static HEX_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn gen_hex(n: usize) -> String {
    let mut x = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
        ^ HEX_SEQ.fetch_add(1, Ordering::Relaxed).wrapping_mul(0x9E3779B97F4A7C15);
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

fn str_or_empty<'a>(v: &'a Value, key: &str) -> &'a str {
    v.get(key).and_then(Value::as_str).unwrap_or("")
}

fn scalar_to_string(v: &Value) -> String {
    match v {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        other => other.to_string(),
    }
}

fn is_image_part(v: &Value) -> bool {
    let Some(t) = v.get("type").and_then(Value::as_str) else { return false };
    matches!(t, "image" | "image_url" | "input_image")
}

fn to_openai_image_part(v: &Value) -> Value {
    match v.get("type").and_then(Value::as_str) {
        Some("image_url") => v.clone(),
        Some("input_image") => {
            if let Some(u) = v.get("image_url") {
                if u.is_string() {
                    return json!({"type": "image_url", "image_url": {"url": u}});
                } else if u.is_object() {
                    return json!({"type": "image_url", "image_url": u});
                }
            }
            if let Some(u) = v.get("url").and_then(Value::as_str) {
                return json!({"type": "image_url", "image_url": {"url": u}});
            }
            v.clone()
        }
        Some("image") => {
            if let Some(src) = v.get("source").and_then(Value::as_object) {
                match src.get("type").and_then(Value::as_str) {
                    Some("base64") => {
                        let mt = src.get("media_type").and_then(Value::as_str).unwrap_or("image/png");
                        let data = src.get("data").and_then(Value::as_str).unwrap_or("");
                        return json!({"type": "image_url", "image_url": {"url": format!("data:{mt};base64,{data}")}});
                    }
                    Some("url") => {
                        let url = src.get("url").and_then(Value::as_str).unwrap_or("");
                        return json!({"type": "image_url", "image_url": {"url": url}});
                    }
                    _ => {}
                }
            }
            v.clone()
        }
        _ => v.clone(),
    }
}

pub(crate) fn prepend_system_hint(messages: &mut Vec<Value>, hint: &str) {
    if let Some(first) = messages.first_mut() {
        if first.get("role").and_then(Value::as_str) == Some("system") {
            if let Some(cur) = first.get("content").and_then(Value::as_str).map(str::to_string) {
                let merged = if cur.is_empty() { hint.to_string() } else { format!("{cur}\n\n{hint}") };
                first["content"] = json!(merged);
                return;
            }
        }
    }
    messages.insert(0, json!({"role": "system", "content": hint}));
}

pub(crate) fn apply_response_format_in_place(messages: &mut Vec<Value>, fmt: &Value) {
    let Some(ftype) = fmt.get("type").and_then(Value::as_str) else { return };
    let hint = match ftype.trim().to_ascii_lowercase().as_str() {
        "json_object" => {
            "Respond strictly with a single valid JSON object and no surrounding markdown fences or extra commentary."
                .to_string()
        }
        "json_schema" => {
            let js = fmt.get("json_schema").filter(|v| v.is_object()).unwrap_or(fmt);
            let schema_txt = js
                .get("schema")
                .filter(|v| v.is_object())
                .map(|s| py_json_dumps(s))
                .unwrap_or_else(|| "{}".to_string());
            format!(
                "Respond strictly with a single valid JSON value matching this JSON Schema (no markdown fences or extra text): {schema_txt}"
            )
        }
        _ => return,
    };
    prepend_system_hint(messages, &hint);
}

/// Returns `(is_none, optional_system_hint, optional_forced_tool_name)`.
pub(crate) fn parse_tool_choice(tc: Option<&Value>) -> (bool, Option<String>, Option<String>) {
    let Some(tc) = tc.filter(|v| !v.is_null()) else {
        return (false, None, None);
    };
    if let Some(s) = tc.as_str() {
        return match s.trim() {
            "none" => (true, None, None),
            "required" | "any" => (
                false,
                Some("You MUST call at least one of the provided functions to answer the user.".into()),
                None,
            ),
            _ => (false, None, None),
        };
    }
    if let Some(obj) = tc.as_object() {
        let ttype = obj.get("type").and_then(Value::as_str).unwrap_or("");
        match ttype {
            "none" => return (true, None, None),
            "any" | "required" => {
                return (
                    false,
                    Some("You MUST call at least one of the provided functions to answer the user.".into()),
                    None,
                )
            }
            "tool" => {
                if let Some(name) = obj.get("name").and_then(Value::as_str).filter(|n| !n.is_empty()) {
                    return (
                        false,
                        Some(format!("You MUST call the `{name}` function to answer this request.")),
                        Some(name.to_string()),
                    );
                }
            }
            "function" => {
                let name = obj
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                    .or_else(|| obj.get("name").and_then(Value::as_str))
                    .filter(|n| !n.is_empty());
                if let Some(name) = name {
                    return (
                        false,
                        Some(format!("You MUST call the `{name}` function to answer this request.")),
                        Some(name.to_string()),
                    );
                }
            }
            _ => {}
        }
    }
    (false, None, None)
}

// ------------------------------------------------------------------ Anthropic converter

pub fn anthropic_to_openai_request(body: &Value) -> Result<Value, String> {
    let obj = body.as_object().ok_or("request body must be a JSON object")?;
    let mut msgs: Vec<Value> = Vec::new();

    if let Some(sys) = obj.get("system").filter(|v| !v.is_null()) {
        if let Some(s) = sys.as_str() {
            if !s.is_empty() {
                msgs.push(json!({"role": "system", "content": s}));
            }
        } else if let Some(arr) = sys.as_array() {
            let mut parts = Vec::new();
            for b in arr {
                if b.is_object() && str_or_empty(b, "type") == "text" {
                    parts.push(str_or_empty(b, "text").to_string());
                }
            }
            let sys_txt = parts.join("\n");
            if !sys_txt.is_empty() {
                msgs.push(json!({"role": "system", "content": sys_txt}));
            }
        }
    }

    let mut per_turn_effort: Option<Value> = None;

    if let Some(arr) = obj.get("messages").and_then(Value::as_array) {
        for m in arr {
            let Some(mo) = m.as_object() else { continue };
            let mut role = mo.get("role").and_then(Value::as_str).unwrap_or("user");
            if role.is_empty() {
                role = "user";
            }
            if role == "developer" {
                role = "system";
            }
            if let Some(eff) = mo
                .get("output_config")
                .and_then(Value::as_object)
                .and_then(|oc| oc.get("effort"))
                .filter(|v| !v.is_null())
            {
                per_turn_effort = Some(eff.clone());
            }

            let content = mo.get("content");
            match content {
                None | Some(Value::Null) => {
                    if role == "system" && mo.contains_key("output_config") {
                        continue;
                    }
                    msgs.push(json!({"role": role, "content": ""}));
                    continue;
                }
                Some(Value::String(s)) => {
                    if role == "system" && s.is_empty() && mo.contains_key("output_config") {
                        continue;
                    }
                    msgs.push(json!({"role": role, "content": s}));
                    continue;
                }
                Some(Value::Array(blks)) => {
                    if role == "system" {
                        let mut parts = Vec::new();
                        for blk in blks {
                            if blk.is_object() && str_or_empty(blk, "type") == "text" {
                                parts.push(str_or_empty(blk, "text").to_string());
                            } else if let Some(s) = blk.as_str() {
                                parts.push(s.to_string());
                            }
                        }
                        let sys_txt = parts.join("\n");
                        if !sys_txt.is_empty() || !mo.contains_key("output_config") {
                            msgs.push(json!({"role": "system", "content": sys_txt}));
                        }
                    } else if role == "assistant" {
                        let mut texts = String::new();
                        let mut thinks = String::new();
                        let mut tcalls: Vec<Value> = Vec::new();
                        for blk in blks {
                            if !blk.is_object() {
                                continue;
                            }
                            match str_or_empty(blk, "type") {
                                "text" => texts.push_str(str_or_empty(blk, "text")),
                                "thinking" => {
                                    if !thinks.empty_check() {
                                        thinks.push('\n');
                                    }
                                    thinks.push_str(str_or_empty(blk, "thinking"));
                                }
                                "redacted_thinking" => {}
                                "tool_use" => {
                                    let tid = {
                                        let id = str_or_empty(blk, "id");
                                        if id.is_empty() {
                                            format!("call_{}", gen_hex(12))
                                        } else {
                                            id.to_string()
                                        }
                                    };
                                    let inp = blk
                                        .get("input")
                                        .filter(|v| !v.is_null())
                                        .cloned()
                                        .unwrap_or_else(|| json!({}));
                                    tcalls.push(json!({
                                        "id": tid,
                                        "type": "function",
                                        "function": {
                                            "name": str_or_empty(blk, "name"),
                                            "arguments": py_json_dumps(&inp),
                                        }
                                    }));
                                }
                                _ => {}
                            }
                        }
                        let mut entry = Map::new();
                        entry.insert("role".into(), json!("assistant"));
                        entry.insert("content".into(), json!(texts));
                        if !thinks.is_empty() {
                            entry.insert("reasoning_content".into(), json!(thinks));
                        }
                        if !tcalls.is_empty() {
                            entry.insert("tool_calls".into(), Value::Array(tcalls));
                        }
                        msgs.push(Value::Object(entry));
                    } else {
                        let mut user_parts: Vec<Value> = Vec::new();
                        let mut user_has_img = false;
                        for blk in blks {
                            if !blk.is_object() {
                                continue;
                            }
                            let bt = str_or_empty(blk, "type");
                            if bt == "tool_result" {
                                let tuid = str_or_empty(blk, "tool_use_id").to_string();
                                let is_err = blk.get("is_error").and_then(Value::as_bool).unwrap_or(false);
                                match blk.get("content") {
                                    Some(Value::Array(rc_arr)) => {
                                        let rc_has_img = rc_arr.iter().any(is_image_part);
                                        if rc_has_img {
                                            let mut rc_parts = Vec::new();
                                            if is_err {
                                                rc_parts.push(json!({"type": "text", "text": "[Tool Error]\n"}));
                                            }
                                            for x in rc_arr {
                                                if is_image_part(x) {
                                                    rc_parts.push(to_openai_image_part(x));
                                                } else if x.is_object() && str_or_empty(x, "type") == "text" {
                                                    rc_parts.push(json!({"type": "text", "text": str_or_empty(x, "text")}));
                                                } else if let Some(s) = x.as_str() {
                                                    rc_parts.push(json!({"type": "text", "text": s}));
                                                }
                                            }
                                            msgs.push(json!({"role": "tool", "tool_call_id": tuid, "content": rc_parts}));
                                        } else {
                                            let mut lines = Vec::new();
                                            for x in rc_arr {
                                                if x.is_object() && str_or_empty(x, "type") == "text" {
                                                    lines.push(str_or_empty(x, "text").to_string());
                                                } else if let Some(s) = x.as_str() {
                                                    lines.push(s.to_string());
                                                }
                                            }
                                            let mut rc_str = lines.join("\n");
                                            if is_err && !rc_str.starts_with("[Tool Error]") {
                                                rc_str = format!("[Tool Error]\n{rc_str}");
                                            }
                                            msgs.push(json!({"role": "tool", "tool_call_id": tuid, "content": rc_str}));
                                        }
                                    }
                                    other => {
                                        let mut rc_str = other.map(scalar_to_string).unwrap_or_default();
                                        if is_err && !rc_str.starts_with("[Tool Error]") {
                                            rc_str = format!("[Tool Error]\n{rc_str}");
                                        }
                                        msgs.push(json!({"role": "tool", "tool_call_id": tuid, "content": rc_str}));
                                    }
                                }
                            } else if bt == "text" {
                                user_parts.push(json!({"type": "text", "text": str_or_empty(blk, "text")}));
                            } else if is_image_part(blk) {
                                user_parts.push(to_openai_image_part(blk));
                                user_has_img = true;
                            }
                        }
                        if !user_parts.is_empty() {
                            if user_has_img {
                                msgs.push(json!({"role": "user", "content": user_parts}));
                            } else {
                                let joined: String = user_parts
                                    .iter()
                                    .map(|p| str_or_empty(p, "text"))
                                    .collect::<Vec<_>>()
                                    .join("");
                                msgs.push(json!({"role": "user", "content": joined}));
                            }
                        }
                    }
                }
                Some(other) => {
                    msgs.push(json!({"role": role, "content": scalar_to_string(other)}));
                }
            }
        }
    }

    if msgs.is_empty() {
        return Err("messages must not be empty".into());
    }

    let mut out = Map::new();
    out.insert("messages".into(), Value::Array(msgs));

    if let Some(ts) = obj.get("tools").and_then(Value::as_array) {
        if !ts.is_empty() {
            let mut tools_out = Vec::new();
            for t in ts {
                if !t.is_object() {
                    continue;
                }
                if str_or_empty(t, "type") == "function" && t.get("function").is_some() {
                    tools_out.push(t.clone());
                } else {
                    let params = t
                        .get("input_schema")
                        .filter(|v| v.is_object())
                        .or_else(|| t.get("parameters").filter(|v| v.is_object()))
                        .cloned()
                        .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
                    tools_out.push(json!({
                        "type": "function",
                        "function": {
                            "name": str_or_empty(t, "name"),
                            "description": str_or_empty(t, "description"),
                            "parameters": params,
                        }
                    }));
                }
            }
            if !tools_out.is_empty() {
                out.insert("tools".into(), Value::Array(tools_out));
            }
        }
    }

    if let Some(tc) = obj.get("tool_choice") {
        out.insert("tool_choice".into(), tc.clone());
    }
    if let Some(oc) = obj.get("output_config").and_then(Value::as_object) {
        if let Some(fmt) = oc.get("format").filter(|v| v.is_object()) {
            out.insert("response_format".into(), fmt.clone());
        }
        if let Some(eff) = oc.get("effort").filter(|v| !v.is_null()) {
            out.insert("reasoning_effort".into(), eff.clone());
        }
    }
    if let Some(eff) = per_turn_effort {
        out.insert("reasoning_effort".into(), eff);
    }

    for k in [
        "thinking",
        "enable_thinking",
        "reasoning",
        "chat_template_kwargs",
        "temperature",
        "top_p",
        "top_k",
        "seed",
        "stream",
    ] {
        if let Some(v) = obj.get(k) {
            out.insert(k.into(), v.clone());
        }
    }
    if let Some(v) = obj.get("reasoning_effort").filter(|_| !out.contains_key("reasoning_effort")) {
        out.insert("reasoning_effort".into(), v.clone());
    }
    let max_tok = obj.get("max_tokens").filter(|v| !v.is_null()).cloned().unwrap_or_else(|| json!(4096));
    out.insert("max_tokens".into(), max_tok);
    if let Some(ss) = obj.get("stop_sequences").or_else(|| obj.get("stop")) {
        out.insert("stop".into(), ss.clone());
    }

    Ok(Value::Object(out))
}

trait StrEmptyExt {
    fn empty_check(&self) -> bool;
}
impl StrEmptyExt for String {
    fn empty_check(&self) -> bool {
        self.is_empty()
    }
}

// ------------------------------------------------------------------ Responses API converter

pub fn responses_to_openai_request(body: &Value) -> Result<Value, String> {
    let obj = body.as_object().ok_or("request body must be a JSON object")?;
    let mut msgs: Vec<Value> = Vec::new();

    if let Some(inst) = obj.get("instructions").and_then(Value::as_str) {
        if !inst.is_empty() {
            msgs.push(json!({"role": "system", "content": inst}));
        }
    }

    if let Some(inp) = obj.get("input") {
        if let Some(s) = inp.as_str() {
            msgs.push(json!({"role": "user", "content": s}));
        } else if let Some(arr) = inp.as_array() {
            for item in arr {
                if let Some(s) = item.as_str() {
                    msgs.push(json!({"role": "user", "content": s}));
                    continue;
                }
                let Some(io) = item.as_object() else { continue };
                match io.get("type").and_then(Value::as_str).unwrap_or("") {
                    "function_call" => {
                        let cid = io
                            .get("call_id")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                            .or_else(|| io.get("id").and_then(Value::as_str).filter(|s| !s.is_empty()))
                            .map(str::to_string)
                            .unwrap_or_else(|| format!("call_{}", gen_hex(8)));
                        let args_s = match io.get("arguments").filter(|v| !v.is_null()) {
                            Some(Value::String(s)) => s.clone(),
                            Some(other) => py_json_dumps(other),
                            None => "{}".to_string(),
                        };
                        let tc = json!({
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": str_or_empty(item, "name"),
                                "arguments": args_s,
                            }
                        });
                        let merged = if let Some(last) = msgs.last_mut() {
                            if str_or_empty(last, "role") == "assistant" {
                                if let Some(arr) = last.get_mut("tool_calls").and_then(Value::as_array_mut) {
                                    arr.push(tc.clone());
                                    true
                                } else {
                                    false
                                }
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        if !merged {
                            msgs.push(json!({"role": "assistant", "content": "", "tool_calls": [tc]}));
                        }
                    }
                    "function_call_output" => {
                        let cid = str_or_empty(item, "call_id").to_string();
                        match io.get("output") {
                            Some(Value::Array(o_arr)) => {
                                if o_arr.iter().any(is_image_part) {
                                    let mut parts = Vec::new();
                                    for x in o_arr {
                                        if is_image_part(x) {
                                            parts.push(to_openai_image_part(x));
                                        } else if x.is_object() && x.get("text").is_some() {
                                            parts.push(json!({"type": "text", "text": scalar_to_string(&x["text"])}));
                                        } else if let Some(s) = x.as_str() {
                                            parts.push(json!({"type": "text", "text": s}));
                                        }
                                    }
                                    msgs.push(json!({"role": "tool", "tool_call_id": cid, "content": parts}));
                                } else {
                                    msgs.push(json!({"role": "tool", "tool_call_id": cid, "content": py_json_dumps(&Value::Array(o_arr.clone()))}));
                                }
                            }
                            other => {
                                let out_s = other.map(scalar_to_string).unwrap_or_default();
                                msgs.push(json!({"role": "tool", "tool_call_id": cid, "content": out_s}));
                            }
                        }
                    }
                    "reasoning" => {
                        let mut rtxt = String::new();
                        if let Some(sum) = io.get("summary").and_then(Value::as_array) {
                            for s in sum {
                                if let Some(t) = s.get("text").and_then(Value::as_str) {
                                    if !rtxt.is_empty() {
                                        rtxt.push('\n');
                                    }
                                    rtxt.push_str(t);
                                }
                            }
                        }
                        if !rtxt.is_empty() {
                            msgs.push(json!({"role": "assistant", "content": "", "reasoning_content": rtxt}));
                        }
                    }
                    _ => {
                        let mut role = io.get("role").and_then(Value::as_str).unwrap_or("user");
                        if role.is_empty() {
                            role = "user";
                        }
                        if role == "developer" {
                            role = "system";
                        }
                        match io.get("content") {
                            None | Some(Value::Null) => msgs.push(json!({"role": role, "content": ""})),
                            Some(Value::Array(blks)) => {
                                if blks.iter().any(is_image_part) {
                                    let mut mm_parts = Vec::new();
                                    for blk in blks {
                                        if is_image_part(blk) {
                                            mm_parts.push(to_openai_image_part(blk));
                                        } else if blk.is_object() {
                                            if let Some(t) = blk.get("text") {
                                                mm_parts.push(json!({"type": "text", "text": scalar_to_string(t)}));
                                            } else if let Some(c) = blk.get("content").and_then(Value::as_str) {
                                                mm_parts.push(json!({"type": "text", "text": c}));
                                            }
                                        } else if let Some(s) = blk.as_str() {
                                            mm_parts.push(json!({"type": "text", "text": s}));
                                        }
                                    }
                                    msgs.push(json!({"role": role, "content": mm_parts}));
                                } else {
                                    let mut joined = String::new();
                                    for blk in blks {
                                        if blk.is_object() {
                                            if let Some(t) = blk.get("text") {
                                                joined.push_str(&scalar_to_string(t));
                                            } else if let Some(c) = blk.get("content").and_then(Value::as_str) {
                                                joined.push_str(c);
                                            }
                                        } else if let Some(s) = blk.as_str() {
                                            joined.push_str(s);
                                        }
                                    }
                                    msgs.push(json!({"role": role, "content": joined}));
                                }
                            }
                            Some(other) => msgs.push(json!({"role": role, "content": scalar_to_string(other)})),
                        }
                    }
                }
            }
        }
    } else if let Some(m) = obj.get("messages").and_then(Value::as_array) {
        msgs.extend(m.iter().cloned());
    }

    if msgs.is_empty() {
        return Err("input or messages must not be empty".into());
    }

    let mut out = Map::new();
    out.insert("messages".into(), Value::Array(msgs));

    if let Some(ts) = obj.get("tools").and_then(Value::as_array) {
        if !ts.is_empty() {
            let mut tools_out = Vec::new();
            for t in ts {
                if !t.is_object() {
                    continue;
                }
                if str_or_empty(t, "type") == "function" && t.get("function").is_some() {
                    tools_out.push(t.clone());
                } else if t.get("name").is_some() {
                    let params = t
                        .get("parameters")
                        .filter(|v| v.is_object())
                        .or_else(|| t.get("input_schema").filter(|v| v.is_object()))
                        .cloned()
                        .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
                    tools_out.push(json!({
                        "type": "function",
                        "function": {
                            "name": str_or_empty(t, "name"),
                            "description": str_or_empty(t, "description"),
                            "parameters": params,
                        }
                    }));
                }
            }
            if !tools_out.is_empty() {
                out.insert("tools".into(), Value::Array(tools_out));
            }
        }
    }

    if let Some(tc) = obj.get("tool_choice") {
        out.insert("tool_choice".into(), tc.clone());
    }
    if let Some(fmt) = obj
        .get("text")
        .and_then(Value::as_object)
        .and_then(|t| t.get("format"))
        .filter(|v| v.is_object())
        .or_else(|| obj.get("response_format").filter(|v| v.is_object()))
    {
        out.insert("response_format".into(), fmt.clone());
    }

    for k in [
        "thinking",
        "enable_thinking",
        "reasoning",
        "reasoning_effort",
        "chat_template_kwargs",
        "temperature",
        "top_p",
        "top_k",
        "seed",
        "stream",
        "stop",
    ] {
        if let Some(v) = obj.get(k) {
            out.insert(k.into(), v.clone());
        }
    }
    let max_tok = obj
        .get("max_output_tokens")
        .filter(|v| !v.is_null())
        .or_else(|| obj.get("max_tokens").filter(|v| !v.is_null()))
        .cloned()
        .unwrap_or_else(|| json!(4096));
    out.insert("max_tokens".into(), max_tok);

    Ok(Value::Object(out))
}

// ------------------------------------------------------------------ Anthropic /v1/messages

fn find_beta_token_with_prefix(headers: &HeaderMap, prefix: &str) -> Option<String> {
    for val in headers.get_all("anthropic-beta") {
        if let Ok(s) = val.to_str() {
            for tok in s.split(',') {
                let t = tok.trim();
                if t.starts_with(prefix) {
                    return Some(t.to_string());
                }
            }
        }
    }
    None
}

async fn count_prepared_tokens(app: &Arc<App>, p: &Prepared) -> Result<usize, String> {
    let ids = {
        let app2 = app.clone();
        let ep = EncodedPrompt { text: p.prompt.clone(), special_spans: p.special_spans.clone() };
        tokio::task::spawn_blocking(move || app2.tok.encode_prompt(&ep, app2.cfg.tokenize_threads))
            .await
            .map_err(|e| e.to_string())?
    };
    if p.images.is_empty() {
        return Ok(ids.len());
    }
    let Some(addr) = app.cfg.vision_addr.clone() else {
        return Err("image, audio and video input are not supported".into());
    };
    let timeout = Duration::from_secs(60 + 10 * p.images.len().saturating_sub(1) as u64);
    let enc = crate::vision::encode(&addr, &p.images, timeout, app.cfg.max_image_rows).await?;
    let (expanded, _) = crate::vision::expand(&ids, &enc.rows)?;
    Ok(expanded.len())
}

async fn anthropic_count_tokens(State(app): State<Arc<App>>, headers: HeaderMap, body: Bytes) -> Response {
    if let Err(r) = check_auth_fmt(&app, &headers, true) {
        return r;
    }
    let raw: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", format!("Invalid JSON: {e}")),
    };
    drop(body);
    let mut oai = match anthropic_to_openai_request(&raw) {
        Ok(v) => v,
        Err(e) => return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", e),
    };
    if let Err(e) = crate::video::expand(&mut oai, app.cfg.vision_addr.as_deref()).await {
        return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", e);
    }
    let mut p = match prepare(&app.cfg, &oai) {
        Ok(p) => p,
        Err(e) => return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", e),
    };
    if let Err(refusal) = hold_image_rows(&app.cfg, &app.image_rows, &mut p) {
        return refusal;
    }
    match count_prepared_tokens(&app, &p).await {
        Ok(n) => (StatusCode::OK, [("content-type", "application/json")], json!({"input_tokens": n}).to_string()).into_response(),
        Err(e) => anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", e),
    }
}

async fn anthropic_messages(State(app): State<Arc<App>>, headers: HeaderMap, body: Bytes) -> Response {
    if let Err(r) = check_auth_fmt(&app, &headers, true) {
        return r;
    }
    let raw: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", format!("Invalid JSON: {e}")),
    };
    drop(body);

    let dtu_beta = find_beta_token_with_prefix(&headers, "dangerous-tool-use-");
    let has_safeguards = raw.get("safeguards").filter(|v| !v.is_null()).is_some();
    if dtu_beta.is_some() || has_safeguards {
        let tok = dtu_beta.unwrap_or_else(|| "dangerous-tool-use-2026-09-03".into());
        return anthropic_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!(
                "Unexpected value(s) `{tok}` for the `anthropic-beta` header; \
                 server-side `safeguards` classifier is not supported by local model \
                 (capability_rejected: beta_header:{tok})"
            ),
        );
    }

    let req_model = raw
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(&app.cfg.model_name)
        .to_string();

    let mut oai = match anthropic_to_openai_request(&raw) {
        Ok(v) => v,
        Err(e) => return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", e),
    };
    if let Err(e) = crate::video::expand(&mut oai, app.cfg.vision_addr.as_deref()).await {
        return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", e);
    }
    let mut p = match prepare(&app.cfg, &oai) {
        Ok(p) => p,
        Err(e) => return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", e),
    };
    if let Err(refusal) = hold_image_rows(&app.cfg, &app.image_rows, &mut p) {
        return refusal;
    }
    let dump_req = if app.cfg.dump_dir.is_some() { raw } else { Value::Null };

    if p.stream && !app.gate.open(app.engine.info().is_some()) {
        return stream_anthropic(app, p, dump_req, req_model, None);
    }
    let pass = match app.gate.enter(&app.engine).await {
        Ok(pass) => pass,
        Err(r) => {
            let err = refused(r);
            let mut resp = anthropic_error(err.0, "overloaded_error", err.2);
            resp.headers_mut().insert("retry-after", RETRY_AFTER_S.into());
            return resp;
        }
    };
    if p.stream {
        return stream_anthropic(app, p, dump_req, req_model, Some(pass));
    }

    let mut gen = match start(&app, &p, pass).await {
        Ok(g) => g,
        Err(e) => return anthropic_error(e.0, &e.1, e.2),
    };
    dump(&app, &dump_req, &p, &gen);

    let mid = format!("msg_{}", app.random_hex(24));
    let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
    let mut out = Vec::new();
    let (finish, usage) = loop {
        let end = gen.next(&mut out).await;
        for d in out.drain(..) {
            match d {
                Delta::Reasoning(s) => reasoning.push_str(&s),
                Delta::Content(s) => content.push_str(&s),
                Delta::ToolCall(_, name, args) => {
                    let (_, bare) = api_tool_name(app.cfg.encoding, &name);
                    let input_val: Value = serde_json::from_str(&args).unwrap_or_else(|_| json!({}));
                    calls.push(json!({
                        "type": "tool_use",
                        "id": format!("toolu_{}", app.random_hex(16)),
                        "name": bare,
                        "input": input_val,
                    }));
                }
            }
        }
        match end {
            None => continue,
            Some(Ok(x)) => break x,
            Some(Err(e)) => return anthropic_error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e),
        }
    };

    let matched_stop = gen.matched_stop().map(str::to_string);
    let mut blocks: Vec<Value> = Vec::new();
    if !reasoning.is_empty() {
        blocks.push(json!({"type": "thinking", "thinking": reasoning}));
    }
    if !content.is_empty() || (blocks.is_empty() && calls.is_empty()) {
        blocks.push(json!({"type": "text", "text": content}));
    }
    let has_tools = !calls.is_empty();
    blocks.extend(calls);

    let stop_reason = if has_tools {
        "tool_use"
    } else if matched_stop.is_some() {
        "stop_sequence"
    } else if finish == Finish::Stop {
        "end_turn"
    } else {
        "max_tokens"
    };

    let cached = usage.cached as usize;
    let body = json!({
        "id": mid,
        "type": "message",
        "role": "assistant",
        "model": req_model,
        "content": blocks,
        "stop_reason": stop_reason,
        "stop_sequence": matched_stop,
        "usage": {
            "input_tokens": usage.prompt.saturating_sub(cached),
            "cache_read_input_tokens": usage.cached,
            "cache_creation_input_tokens": 0,
            "output_tokens": usage.completion,
        }
    });
    (StatusCode::OK, [("content-type", "application/json")], body.to_string()).into_response()
}

fn stream_anthropic(
    app: Arc<App>,
    p: Prepared,
    req: Value,
    model: String,
    pass: Option<Pass>,
) -> Response {
    let (tx, rx) = mpsc::channel::<Event>(256);
    tokio::spawn(async move {
        let send_ev = |name: &'static str, data: Value| {
            let tx = tx.clone();
            async move { tx.send(Event::default().event(name).data(data.to_string())).await.is_ok() }
        };
        let send_err = |msg: String| {
            let tx = tx.clone();
            async move {
                let err = json!({"type": "error", "error": {"type": "api_error", "message": msg}});
                let _ = tx.send(Event::default().event("error").data(err.to_string())).await;
            }
        };

        let pass = match pass {
            Some(pass) => pass,
            None => {
                if tx.send(Event::default().comment("waiting for engine")).await.is_err() {
                    return;
                }
                tokio::select! {
                    r = app.gate.enter(&app.engine) => match r {
                        Ok(pass) => pass,
                        Err(r) => return send_err(refused(r).2).await,
                    },
                    _ = tx.closed() => return,
                }
            }
        };

        let mut gen = match start(&app, &p, pass).await {
            Ok(g) => g,
            Err(e) => return send_err(e.2).await,
        };
        dump(&app, &req, &p, &gen);

        let mid = format!("msg_{}", app.random_hex(24));
        let prompt_len = gen.prompt_ids.len();
        if !send_ev(
            "message_start",
            json!({
                "type": "message_start",
                "message": {
                    "id": mid,
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [],
                    "stop_reason": null,
                    "stop_sequence": null,
                    "usage": {
                        "input_tokens": prompt_len,
                        "cache_creation_input_tokens": 0,
                        "cache_read_input_tokens": 0,
                        "output_tokens": 0,
                    }
                }
            }),
        )
        .await
        {
            return;
        }

        // cur_kind: 0 = none, 1 = thinking, 2 = text
        let mut blk_idx: i64 = -1;
        let mut cur_kind: u8 = 0;
        let mut had_tool = false;
        let mut out = Vec::new();

        loop {
            let end = gen.next(&mut out).await;
            for d in out.drain(..) {
                match d {
                    Delta::Reasoning(s) => {
                        if s.is_empty() {
                            continue;
                        }
                        if cur_kind != 1 {
                            if cur_kind != 0 {
                                if !send_ev("content_block_stop", json!({"type": "content_block_stop", "index": blk_idx})).await {
                                    return;
                                }
                            }
                            blk_idx += 1;
                            cur_kind = 1;
                            if !send_ev(
                                "content_block_start",
                                json!({"type": "content_block_start", "index": blk_idx, "content_block": {"type": "thinking", "thinking": ""}}),
                            )
                            .await
                            {
                                return;
                            }
                        }
                        if !send_ev(
                            "content_block_delta",
                            json!({"type": "content_block_delta", "index": blk_idx, "delta": {"type": "thinking_delta", "thinking": s}}),
                        )
                        .await
                        {
                            return;
                        }
                    }
                    Delta::Content(s) => {
                        if s.is_empty() {
                            continue;
                        }
                        if cur_kind != 2 {
                            if cur_kind != 0 {
                                if !send_ev("content_block_stop", json!({"type": "content_block_stop", "index": blk_idx})).await {
                                    return;
                                }
                            }
                            blk_idx += 1;
                            cur_kind = 2;
                            if !send_ev(
                                "content_block_start",
                                json!({"type": "content_block_start", "index": blk_idx, "content_block": {"type": "text", "text": ""}}),
                            )
                            .await
                            {
                                return;
                            }
                        }
                        if !send_ev(
                            "content_block_delta",
                            json!({"type": "content_block_delta", "index": blk_idx, "delta": {"type": "text_delta", "text": s}}),
                        )
                        .await
                        {
                            return;
                        }
                    }
                    Delta::ToolCall(_, name, args) => {
                        if cur_kind != 0 {
                            if !send_ev("content_block_stop", json!({"type": "content_block_stop", "index": blk_idx})).await {
                                return;
                            }
                            cur_kind = 0;
                        }
                        had_tool = true;
                        blk_idx += 1;
                        let (_, bare) = api_tool_name(app.cfg.encoding, &name);
                        let tuid = format!("toolu_{}", app.random_hex(16));
                        if !send_ev(
                            "content_block_start",
                            json!({
                                "type": "content_block_start",
                                "index": blk_idx,
                                "content_block": {"type": "tool_use", "id": tuid, "name": bare, "input": {}}
                            }),
                        )
                        .await
                        {
                            return;
                        }
                        if !send_ev(
                            "content_block_delta",
                            json!({
                                "type": "content_block_delta",
                                "index": blk_idx,
                                "delta": {"type": "input_json_delta", "partial_json": args}
                            }),
                        )
                        .await
                        {
                            return;
                        }
                        if !send_ev("content_block_stop", json!({"type": "content_block_stop", "index": blk_idx})).await {
                            return;
                        }
                    }
                }
            }
            match end {
                None => continue,
                Some(Ok((finish, usage))) => {
                    if cur_kind != 0 {
                        let _ = send_ev("content_block_stop", json!({"type": "content_block_stop", "index": blk_idx})).await;
                    } else if blk_idx < 0 && !had_tool {
                        // Ensure at least one empty text block if model emitted 0 tokens
                        let _ = send_ev(
                            "content_block_start",
                            json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
                        )
                        .await;
                        let _ = send_ev("content_block_stop", json!({"type": "content_block_stop", "index": 0})).await;
                    }
                    let matched_stop = gen.matched_stop().map(str::to_string);
                    let stop_reason = if had_tool {
                        "tool_use"
                    } else if matched_stop.is_some() {
                        "stop_sequence"
                    } else if finish == Finish::Stop {
                        "end_turn"
                    } else {
                        "max_tokens"
                    };
                    let cached = usage.cached as usize;
                    let _ = send_ev(
                        "message_delta",
                        json!({
                            "type": "message_delta",
                            "delta": {
                                "stop_reason": stop_reason,
                                "stop_sequence": matched_stop,
                            },
                            "usage": {
                                "input_tokens": usage.prompt.saturating_sub(cached),
                                "cache_read_input_tokens": usage.cached,
                                "cache_creation_input_tokens": 0,
                                "output_tokens": usage.completion,
                            }
                        }),
                    )
                    .await;
                    let _ = send_ev("message_stop", json!({"type": "message_stop"})).await;
                    break;
                }
                Some(Err(e)) => {
                    send_err(e).await;
                    break;
                }
            }
        }
    });
    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
    let stream = futures_util::StreamExt::map(stream, Ok::<_, Infallible>);
    Sse::new(stream).keep_alive(KeepAlive::new().interval(KEEP_ALIVE)).into_response()
}

// ------------------------------------------------------------------ OpenAI /v1/responses

async fn openai_responses_input_tokens(State(app): State<Arc<App>>, headers: HeaderMap, body: Bytes) -> Response {
    if let Err(r) = check_auth(&app, &headers) {
        return r;
    }
    let raw: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return bad_request(format!("Invalid JSON: {e}")),
    };
    drop(body);
    let mut oai = match responses_to_openai_request(&raw) {
        Ok(v) => v,
        Err(e) => return bad_request(e),
    };
    if let Err(e) = crate::video::expand(&mut oai, app.cfg.vision_addr.as_deref()).await {
        return bad_request(e);
    }
    let mut p = match prepare(&app.cfg, &oai) {
        Ok(p) => p,
        Err(e) => return bad_request(e),
    };
    if let Err(refusal) = hold_image_rows(&app.cfg, &app.image_rows, &mut p) {
        return refusal;
    }
    match count_prepared_tokens(&app, &p).await {
        Ok(n) => (
            StatusCode::OK,
            [("content-type", "application/json")],
            json!({"object": "response.input_tokens", "input_tokens": n}).to_string(),
        )
            .into_response(),
        Err(e) => bad_request(e),
    }
}

async fn openai_responses(State(app): State<Arc<App>>, headers: HeaderMap, body: Bytes) -> Response {
    if let Err(r) = check_auth(&app, &headers) {
        return r;
    }
    let raw: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return bad_request(format!("Invalid JSON: {e}")),
    };
    drop(body);

    let req_model = raw
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(&app.cfg.model_name)
        .to_string();

    let mut oai = match responses_to_openai_request(&raw) {
        Ok(v) => v,
        Err(e) => return bad_request(e),
    };
    if let Err(e) = crate::video::expand(&mut oai, app.cfg.vision_addr.as_deref()).await {
        return bad_request(e);
    }
    let mut p = match prepare(&app.cfg, &oai) {
        Ok(p) => p,
        Err(e) => return bad_request(e),
    };
    if let Err(refusal) = hold_image_rows(&app.cfg, &app.image_rows, &mut p) {
        return refusal;
    }
    let dump_req = if app.cfg.dump_dir.is_some() { raw } else { Value::Null };

    if p.stream && !app.gate.open(app.engine.info().is_some()) {
        return stream_responses(app, p, dump_req, req_model, None);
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
        return stream_responses(app, p, dump_req, req_model, Some(pass));
    }

    let mut gen = match start(&app, &p, pass).await {
        Ok(g) => g,
        Err(e) => return e.response(),
    };
    dump(&app, &dump_req, &p, &gen);

    let resp_id = format!("resp_{}", app.random_hex(24));
    let created_at = now_secs();
    let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
    let mut out = Vec::new();
    let (finish, usage) = loop {
        let end = gen.next(&mut out).await;
        for d in out.drain(..) {
            match d {
                Delta::Reasoning(s) => reasoning.push_str(&s),
                Delta::Content(s) => content.push_str(&s),
                Delta::ToolCall(_, name, args) => {
                    let (_, bare) = api_tool_name(app.cfg.encoding, &name);
                    calls.push(json!({
                        "id": format!("fc_{}", app.random_hex(16)),
                        "type": "function_call",
                        "status": "completed",
                        "call_id": format!("call_{}", app.random_hex(12)),
                        "name": bare,
                        "arguments": args,
                    }));
                }
            }
        }
        match end {
            None => continue,
            Some(Ok(x)) => break x,
            Some(Err(e)) => return error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e),
        }
    };

    let mut output_items: Vec<Value> = Vec::new();
    if !reasoning.is_empty() {
        output_items.push(json!({
            "id": format!("rs_{}", app.random_hex(16)),
            "type": "reasoning",
            "status": "completed",
            "summary": [{"type": "summary_text", "text": reasoning}],
        }));
    }
    if !content.is_empty() || calls.is_empty() {
        output_items.push(json!({
            "id": format!("msg_{}", app.random_hex(16)),
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": content, "annotations": []}],
        }));
    }
    output_items.extend(calls);

    let status = if finish == Finish::Length { "incomplete" } else { "completed" };
    let mut resp_obj = json!({
        "id": resp_id,
        "object": "response",
        "created_at": created_at,
        "status": status,
        "model": req_model,
        "output": output_items,
        "output_text": content,
        "usage": {
            "input_tokens": usage.prompt,
            "input_tokens_details": {"cached_tokens": usage.cached},
            "output_tokens": usage.completion,
            "output_tokens_details": {"reasoning_tokens": usage.reasoning},
            "total_tokens": usage.prompt + usage.completion,
        }
    });
    if status == "incomplete" {
        resp_obj["incomplete_details"] = json!({"reason": "max_output_tokens"});
    }
    (
        StatusCode::OK,
        [("content-type", "application/json"), ("x-reasoning-included", "1")],
        resp_obj.to_string(),
    )
        .into_response()
}

fn stream_responses(
    app: Arc<App>,
    p: Prepared,
    req: Value,
    model: String,
    pass: Option<Pass>,
) -> Response {
    let (tx, rx) = mpsc::channel::<Event>(256);
    tokio::spawn(async move {
        let mut seq: u64 = 0;
        async fn emit_ev(tx: &mpsc::Sender<Event>, seq: &mut u64, ev_type: &'static str, mut data: Value) -> bool {
            if let Some(o) = data.as_object_mut() {
                o.insert("type".into(), json!(ev_type));
                o.insert("sequence_number".into(), json!(*seq));
            }
            *seq += 1;
            tx.send(Event::default().event(ev_type).data(data.to_string())).await.is_ok()
        }

        let pass = match pass {
            Some(pass) => pass,
            None => {
                if tx.send(Event::default().comment("waiting for engine")).await.is_err() {
                    return;
                }
                tokio::select! {
                    r = app.gate.enter(&app.engine) => match r {
                        Ok(pass) => pass,
                        Err(r) => {
                            let _ = emit_ev(&tx, &mut seq, "error", json!({"message": refused(r).2})).await;
                            return;
                        }
                    },
                    _ = tx.closed() => return,
                }
            }
        };

        let mut gen = match start(&app, &p, pass).await {
            Ok(g) => g,
            Err(e) => {
                let _ = emit_ev(&tx, &mut seq, "error", json!({"message": e.2})).await;
                return;
            }
        };
        dump(&app, &req, &p, &gen);

        let resp_id = format!("resp_{}", app.random_hex(24));
        let created_at = now_secs();
        let base_resp = json!({
            "id": resp_id,
            "object": "response",
            "created_at": created_at,
            "status": "in_progress",
            "model": model,
            "output": [],
        });
        if !emit_ev(&tx, &mut seq, "response.created", json!({"response": base_resp})).await
            || !emit_ev(&tx, &mut seq, "response.in_progress", json!({"response": base_resp})).await
        {
            return;
        }

        let mut output_items: Vec<Value> = Vec::new();
        let mut out_idx: i64 = -1;
        // cur_kind: 0 = none, 1 = reasoning, 2 = message
        let mut cur_kind: u8 = 0;
        let mut cur_item_id = String::new();
        let mut cur_acc = String::new();
        let mut all_text = String::new();
        let mut out = Vec::new();

        macro_rules! close_cur {
            () => {{
                let mut ok = true;
                if cur_kind == 1 {
                    ok = emit_ev(
                        &tx,
                        &mut seq,
                        "response.reasoning_summary_text.done",
                        json!({"item_id": cur_item_id, "output_index": out_idx, "summary_index": 0, "text": cur_acc}),
                    )
                    .await;
                    let done_item = json!({
                        "id": cur_item_id,
                        "type": "reasoning",
                        "status": "completed",
                        "summary": [{"type": "summary_text", "text": cur_acc}],
                    });
                    output_items.push(done_item.clone());
                    if ok {
                        ok = emit_ev(&tx, &mut seq, "response.output_item.done", json!({"output_index": out_idx, "item": done_item})).await;
                    }
                } else if cur_kind == 2 {
                    all_text.push_str(&cur_acc);
                    ok = emit_ev(
                        &tx,
                        &mut seq,
                        "response.output_text.done",
                        json!({"item_id": cur_item_id, "output_index": out_idx, "content_index": 0, "text": cur_acc}),
                    )
                    .await;
                    let done_part = json!({"type": "output_text", "text": cur_acc, "annotations": []});
                    if ok {
                        ok = emit_ev(
                            &tx,
                            &mut seq,
                            "response.content_part.done",
                            json!({"item_id": cur_item_id, "output_index": out_idx, "content_index": 0, "part": done_part}),
                        )
                        .await;
                    }
                    let done_item = json!({
                        "id": cur_item_id,
                        "type": "message",
                        "status": "completed",
                        "role": "assistant",
                        "content": [done_part],
                    });
                    output_items.push(done_item.clone());
                    if ok {
                        ok = emit_ev(&tx, &mut seq, "response.output_item.done", json!({"output_index": out_idx, "item": done_item})).await;
                    }
                }
                let _ = core::hint::black_box(cur_kind);
                cur_kind = 0;
                let _ = core::hint::black_box(cur_kind);
                cur_item_id.clear();
                cur_acc.clear();
                ok
            }};
        }

        loop {
            let end = gen.next(&mut out).await;
            for d in out.drain(..) {
                match d {
                    Delta::Reasoning(s) => {
                        if s.is_empty() {
                            continue;
                        }
                        if cur_kind != 1 {
                            if !close_cur!() {
                                return;
                            }
                            out_idx += 1;
                            cur_kind = 1;
                            cur_item_id = format!("rs_{}", app.random_hex(16));
                            if !emit_ev(
                                &tx,
                                &mut seq,
                                "response.output_item.added",
                                json!({
                                    "output_index": out_idx,
                                    "item": {"id": cur_item_id, "type": "reasoning", "status": "in_progress", "summary": []}
                                }),
                            )
                            .await
                            {
                                return;
                            }
                        }
                        cur_acc.push_str(&s);
                        if !emit_ev(
                            &tx,
                            &mut seq,
                            "response.reasoning_summary_text.delta",
                            json!({"item_id": cur_item_id, "output_index": out_idx, "summary_index": 0, "delta": s}),
                        )
                        .await
                        {
                            return;
                        }
                    }
                    Delta::Content(s) => {
                        if s.is_empty() {
                            continue;
                        }
                        if cur_kind != 2 {
                            if !close_cur!() {
                                return;
                            }
                            out_idx += 1;
                            cur_kind = 2;
                            cur_item_id = format!("msg_{}", app.random_hex(16));
                            if !emit_ev(
                                &tx,
                                &mut seq,
                                "response.output_item.added",
                                json!({
                                    "output_index": out_idx,
                                    "item": {"id": cur_item_id, "type": "message", "status": "in_progress", "role": "assistant", "content": []}
                                }),
                            )
                            .await
                            {
                                return;
                            }
                            if !emit_ev(
                                &tx,
                                &mut seq,
                                "response.content_part.added",
                                json!({
                                    "item_id": cur_item_id,
                                    "output_index": out_idx,
                                    "content_index": 0,
                                    "part": {"type": "output_text", "text": "", "annotations": []}
                                }),
                            )
                            .await
                            {
                                return;
                            }
                        }
                        cur_acc.push_str(&s);
                        if !emit_ev(
                            &tx,
                            &mut seq,
                            "response.output_text.delta",
                            json!({"item_id": cur_item_id, "output_index": out_idx, "content_index": 0, "delta": s}),
                        )
                        .await
                        {
                            return;
                        }
                    }
                    Delta::ToolCall(_, name, args) => {
                        if !close_cur!() {
                            return;
                        }
                        out_idx += 1;
                        let (_, bare) = api_tool_name(app.cfg.encoding, &name);
                        let fc_id = format!("fc_{}", app.random_hex(16));
                        let call_id = format!("call_{}", app.random_hex(12));
                        if !emit_ev(
                            &tx,
                            &mut seq,
                            "response.output_item.added",
                            json!({
                                "output_index": out_idx,
                                "item": {"id": fc_id, "type": "function_call", "status": "in_progress", "call_id": call_id, "name": bare, "arguments": ""}
                            }),
                        )
                        .await
                        {
                            return;
                        }
                        if !emit_ev(
                            &tx,
                            &mut seq,
                            "response.function_call_arguments.delta",
                            json!({"item_id": fc_id, "output_index": out_idx, "delta": args}),
                        )
                        .await
                        {
                            return;
                        }
                        if !emit_ev(
                            &tx,
                            &mut seq,
                            "response.function_call_arguments.done",
                            json!({"item_id": fc_id, "output_index": out_idx, "arguments": args}),
                        )
                        .await
                        {
                            return;
                        }
                        let done_fc = json!({
                            "id": fc_id,
                            "type": "function_call",
                            "status": "completed",
                            "call_id": call_id,
                            "name": bare,
                            "arguments": args,
                        });
                        output_items.push(done_fc.clone());
                        if !emit_ev(&tx, &mut seq, "response.output_item.done", json!({"output_index": out_idx, "item": done_fc})).await {
                            return;
                        }
                    }
                }
            }
            match end {
                None => continue,
                Some(Ok((finish, usage))) => {
                    let _ = close_cur!();
                    let status = if finish == Finish::Length { "incomplete" } else { "completed" };
                    let mut final_resp = json!({
                        "id": resp_id,
                        "object": "response",
                        "created_at": created_at,
                        "status": status,
                        "model": model,
                        "output": output_items,
                        "output_text": all_text,
                        "usage": {
                            "input_tokens": usage.prompt,
                            "input_tokens_details": {"cached_tokens": usage.cached},
                            "output_tokens": usage.completion,
                            "output_tokens_details": {"reasoning_tokens": usage.reasoning},
                            "total_tokens": usage.prompt + usage.completion,
                        }
                    });
                    if status == "incomplete" {
                        final_resp["incomplete_details"] = json!({"reason": "max_output_tokens"});
                    }
                    let ev_name = if status == "incomplete" { "response.incomplete" } else { "response.completed" };
                    let _ = emit_ev(&tx, &mut seq, ev_name, json!({"response": final_resp})).await;
                    break;
                }
                Some(Err(e)) => {
                    let _ = emit_ev(&tx, &mut seq, "error", json!({"message": e})).await;
                    break;
                }
            }
        }
    });
    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
    let stream = futures_util::StreamExt::map(stream, Ok::<_, Infallible>);
    let mut resp = Sse::new(stream).keep_alive(KeepAlive::new().interval(KEEP_ALIVE)).into_response();
    resp.headers_mut().insert("x-reasoning-included", "1".parse().unwrap());
    resp
}

// ------------------------------------------------------------------ OpenAI Legacy /v1/completions

struct RawCompletionReq {
    prompt_ids: Vec<u32>,
    prompt_text: String,
    echo: bool,
    stream: bool,
    include_usage: bool,
    max_tokens: u32,
    temperature: f32,
    top_p: f32,
    top_k: u32,
    seed: Option<u64>,
    stops: Vec<String>,
    stop_ids: Vec<u32>,
    ignore_eos: bool,
    model: String,
}

fn parse_raw_completion(app: &App, body: &Value) -> Result<RawCompletionReq, String> {
    let r = body.as_object().ok_or("request body must be a JSON object")?;
    let p = r.get("prompt").ok_or("missing prompt")?;
    let echo = truthy(r.get("echo"));
    let (prompt_ids, prompt_text) = match p {
        Value::String(s) => (app.tok.encode_parallel(s, app.cfg.tokenize_threads), s.clone()),
        Value::Array(arr) if !arr.is_empty() => {
            if let Some(s) = arr[0].as_str() {
                (app.tok.encode_parallel(s, app.cfg.tokenize_threads), s.to_string())
            } else {
                let mut ids = Vec::with_capacity(arr.len());
                for x in arr {
                    let n = x.as_u64().ok_or("prompt token array must contain non-negative integers")?;
                    ids.push(u32::try_from(n).map_err(|_| "token id out of u32 range")?);
                }
                let txt = if echo { app.tok.decode(&ids) } else { String::new() };
                (ids, txt)
            }
        }
        _ => return Err("prompt must be a non-empty string or array".into()),
    };
    if prompt_ids.is_empty() {
        return Err("prompt produced 0 tokens".into());
    }
    let max_tokens = match r.get("max_tokens").filter(|v| !v.is_null()) {
        None => 256u32.min(app.cfg.max_tokens_cap),
        Some(v) => {
            let n = v.as_i64().ok_or("max_tokens must be a positive integer")?;
            if n < 1 {
                return Err("max_tokens must be >= 1".into());
            }
            (n as u64).min(app.cfg.max_tokens_cap as u64) as u32
        }
    };
    let mut temperature = r
        .get("temperature")
        .filter(|v| !v.is_null())
        .map(|v| v.as_f64().ok_or("temperature must be a number"))
        .transpose()?
        .map_or(app.cfg.default_temperature, |t| t as f32);
    let mut top_p = r
        .get("top_p")
        .filter(|v| !v.is_null())
        .map(|v| v.as_f64().ok_or("top_p must be a number"))
        .transpose()?
        .map_or(app.cfg.default_top_p, |t| t as f32);
    if !(0.0..=100.0).contains(&temperature) || !(0.0..=1.0).contains(&top_p) {
        return Err("temperature must be >= 0 and top_p in [0, 1]".into());
    }
    if top_p == 0.0 {
        temperature = 0.0;
        top_p = 1.0;
    }
    let top_k = r
        .get("top_k")
        .and_then(Value::as_i64)
        .map_or(0, |k| if k > 0 { k as u32 } else { 0 });
    let seed = r.get("seed").filter(|v| !v.is_null()).map(|v| v.as_i64().map(|s| s as u64).ok_or("seed must be an integer")).transpose()?;
    let stops = match r.get("stop") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a
            .iter()
            .map(|s| s.as_str().map(str::to_string).ok_or("stop must be strings"))
            .collect::<Result<_, _>>()?,
        _ => return Err("stop must be a string or a list of strings".into()),
    };
    let stop_ids: Vec<u32> = match r.get("stop_token_ids") {
        Some(Value::Array(a)) => a.iter().filter_map(|v| v.as_u64().map(|x| x as u32)).collect(),
        _ => Vec::new(),
    };
    let ignore_eos = truthy(r.get("ignore_eos"));
    let stream = truthy(r.get("stream"));
    let include_usage = truthy(r.get("stream_options").and_then(|s| s.get("include_usage")));
    let model = r
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(&app.cfg.model_name)
        .to_string();

    Ok(RawCompletionReq {
        prompt_ids,
        prompt_text,
        echo,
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
        model,
    })
}

struct RawGen {
    app: Arc<App>,
    _pass: Pass,
    req_id: u64,
    session_id: u64,
    prompt_ids: Vec<u32>,
    rx: mpsc::UnboundedReceiver<EngineEvent>,
    stop_ids: Vec<u32>,
    stopper: StopMatcher,
    dec: StreamDecoder,
    ids: Vec<u32>,
    kept: usize,
    gen_bytes: Vec<u8>,
    gen_ends: Vec<usize>,
    stopped: Option<Finish>,
    done: bool,
    t0: Instant,
    first_token: Option<Instant>,
}

impl Drop for RawGen {
    fn drop(&mut self) {
        if !self.done {
            self.app.engine.cancel(self.req_id);
            self.app.sessions.lock().unwrap().abandon(self.session_id);
            self.app.engine.release(self.session_id);
        }
    }
}

impl RawGen {
    async fn start(app: &Arc<App>, c: &RawCompletionReq, pass: Pass) -> Result<Self, ApiError> {
        let Some(info) = app.engine.info() else {
            return Err(ApiError(StatusCode::SERVICE_UNAVAILABLE, "server_error".into(), "engine not connected".into()));
        };
        let ctx = info.max_context as usize;
        if c.prompt_ids.len() >= ctx {
            return Err(ApiError(
                StatusCode::BAD_REQUEST,
                "invalid_request_error".into(),
                format!("the prompt is {} tokens; the context window is {ctx}", c.prompt_ids.len()),
            ));
        }
        let (plan, released) = app.sessions.lock().unwrap().plan_ids(c.prompt_ids.clone());
        for s in released {
            app.engine.release(s);
        }
        let max_new = (c.max_tokens as usize).min(ctx - plan.ids.len()) as u32;
        let mut stop_ids = c.stop_ids.clone();
        if !c.ignore_eos {
            stop_ids.push(info.eos_id);
        }
        let submit = Submit {
            req_id: 0,
            session_id: plan.session_id,
            base_session_id: plan.base_session_id,
            seed: c.seed.unwrap_or(0),
            temperature: c.temperature,
            top_p: c.top_p,
            top_k: c.top_k,
            max_new_tokens: max_new,
            flags: FLAG_KEEP | if c.seed.is_some() { FLAG_SEED } else { 0 },
            n_top_logprobs: 0,
            prefix_hint: plan.reused as u32,
            stop_ids: stop_ids.clone(),
            prompt: plan.ids.clone(),
            images: None,
            prediction: Vec::new(),
        };
        let (req_id, rx) = match app.engine.submit(submit) {
            Ok(x) => x,
            Err(e) => {
                app.sessions.lock().unwrap().abandon(plan.session_id);
                return Err(ApiError(StatusCode::SERVICE_UNAVAILABLE, "server_error".into(), e));
            }
        };
        Ok(RawGen {
            app: app.clone(),
            _pass: pass,
            req_id,
            session_id: plan.session_id,
            prompt_ids: plan.ids,
            rx,
            stop_ids,
            stopper: StopMatcher::new(c.stops.clone()),
            dec: StreamDecoder::default(),
            ids: Vec::new(),
            kept: 0,
            gen_bytes: Vec::new(),
            gen_ends: Vec::new(),
            stopped: None,
            done: false,
            t0: Instant::now(),
            first_token: None,
        })
    }

    async fn next(&mut self, emit: &mut String) -> Option<Result<(Finish, Usage), String>> {
        loop {
            let Some(ev) = self.rx.recv().await else {
                return Some(Err("engine stream ended".into()));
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
                            let mut rest = String::new();
                            self.dec.finish(&mut rest);
                            let (pass, hit) = self.stopper.push(&rest);
                            emit.push_str(&pass);
                            if !hit {
                                emit.push_str(&self.stopper.finish());
                            }
                            self.stopped = Some(Finish::Stop);
                            continue;
                        }
                        let mut text = String::new();
                        self.dec.push(&self.app.tok, id, &mut text);
                        let (pass, hit) = self.stopper.push(&text);
                        emit.push_str(&pass);
                        if hit {
                            self.stopped = Some(Finish::Stop);
                            self.app.engine.cancel(self.req_id);
                        }
                    }
                    if self.stopped.is_none() {
                        if let Some(g) = &self.app.cfg.loop_guard {
                            let out_ids = &self.ids[..self.kept];
                            let from = out_ids.len().saturating_sub(LINE_WINDOW_TOKENS);
                            let start_b = if from == 0 { 0 } else { self.gen_ends[from - 1] };
                            let tail = String::from_utf8_lossy(&self.gen_bytes[start_b..]);
                            if g.check(out_ids, &tail).is_some() {
                                self.stopped = Some(Finish::Stop);
                                self.app.engine.cancel(self.req_id);
                            }
                        }
                    }
                    if !emit.is_empty() {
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
                        let mut rest = String::new();
                        self.dec.finish(&mut rest);
                        let (pass, hit) = self.stopper.push(&rest);
                        emit.push_str(&pass);
                        if !hit {
                            emit.push_str(&self.stopper.finish());
                        }
                    }
                    let prompt_txt = self.app.tok.decode(&self.prompt_ids);
                    self.app
                        .sessions
                        .lock()
                        .unwrap()
                        .finish(self.session_id, &prompt_txt, &self.prompt_ids, &self.ids, &self.app.tok);
                    let finish = if let Some(f) = self.stopped {
                        f
                    } else {
                        match d.reason {
                            DoneReason::Stop | DoneReason::Cancelled => Finish::Stop,
                            _ => Finish::Length,
                        }
                    };
                    let prompt = self.prompt_ids.len();
                    let usage = Usage {
                        prompt,
                        cached: d.cached_tokens.min(prompt as u32),
                        completion: self.kept,
                        reasoning: 0,
                    };
                    let total = self.t0.elapsed().as_secs_f64();
                    let ttft = self.first_token.map_or(total, |t| (t - self.t0).as_secs_f64());
                    PROMPT_TOTAL.fetch_add(usage.prompt as u64, Ordering::Relaxed);
                    CACHED_TOTAL.fetch_add(usage.cached as u64, Ordering::Relaxed);
                    TTFT_US_SUM.fetch_add((ttft * 1e6) as u64, Ordering::Relaxed);
                    TTFT_COUNT.fetch_add(1, Ordering::Relaxed);
                    PREFILL_US_SUM.fetch_add(d.prefill_us, Ordering::Relaxed);
                    PREFILL_COUNT.fetch_add(1, Ordering::Relaxed);
                    return Some(Ok((finish, usage)));
                }
            }
        }
    }
}

async fn openai_completions(State(app): State<Arc<App>>, headers: HeaderMap, body: Bytes) -> Response {
    if let Err(r) = check_auth(&app, &headers) {
        return r;
    }
    let raw: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return bad_request(format!("Invalid JSON: {e}")),
    };
    drop(body);
    let app_c = app.clone();
    let c = match tokio::task::spawn_blocking(move || parse_raw_completion(&app_c, &raw)).await {
        Ok(Ok(c)) => c,
        Ok(Err(e)) => return bad_request(e),
        Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", format!("tokenize task failed: {e}")),
    };

    let pass = match app.gate.enter(&app.engine).await {
        Ok(pass) => pass,
        Err(r) => {
            let mut resp = refused(r).response();
            resp.headers_mut().insert("retry-after", RETRY_AFTER_S.into());
            return resp;
        }
    };

    if !c.stream {
        let mut gen = match RawGen::start(&app, &c, pass).await {
            Ok(g) => g,
            Err(e) => return e.response(),
        };
        let cid = format!("cmpl-{}", app.random_hex(24));
        let created = now_secs();
        let mut text = if c.echo { c.prompt_text.clone() } else { String::new() };
        let mut buf = String::new();
        let (finish, usage) = loop {
            let end = gen.next(&mut buf).await;
            if !buf.is_empty() {
                text.push_str(&buf);
                buf.clear();
            }
            match end {
                None => continue,
                Some(Ok(x)) => break x,
                Some(Err(e)) => return error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e),
            }
        };
        let resp = json!({
            "id": cid,
            "object": "text_completion",
            "created": created,
            "model": c.model,
            "choices": [{"text": text, "index": 0, "logprobs": null, "finish_reason": finish.as_str()}],
            "usage": usage.json(),
        });
        return (StatusCode::OK, [("content-type", "application/json")], resp.to_string()).into_response();
    }

    let (tx, rx) = mpsc::channel::<Event>(256);
    tokio::spawn(async move {
        let mut gen = match RawGen::start(&app, &c, pass).await {
            Ok(g) => g,
            Err(e) => {
                let _ = tx.send(Event::default().data(e.json().to_string())).await;
                let _ = tx.send(Event::default().data("[DONE]")).await;
                return;
            }
        };
        let cid = format!("cmpl-{}", app.random_hex(24));
        let created = now_secs();
        let model = c.model.clone();
        let send_chunk = |txt: String, fin: Option<&'static str>| {
            let tx = tx.clone();
            let cid = cid.clone();
            let model = model.clone();
            async move {
                let obj = json!({
                    "id": cid,
                    "object": "text_completion",
                    "created": created,
                    "model": model,
                    "choices": [{"text": txt, "index": 0, "logprobs": null, "finish_reason": fin}],
                });
                tx.send(Event::default().data(obj.to_string())).await.is_ok()
            }
        };

        if c.echo && !c.prompt_text.is_empty() && !send_chunk(c.prompt_text.clone(), None).await {
            return;
        }

        let mut buf = String::new();
        loop {
            let end = gen.next(&mut buf).await;
            if !buf.is_empty() {
                let piece = std::mem::take(&mut buf);
                if !send_chunk(piece, None).await {
                    return;
                }
            }
            match end {
                None => continue,
                Some(Ok((finish, usage))) => {
                    let _ = send_chunk(String::new(), Some(finish.as_str())).await;
                    if c.include_usage {
                        let u = json!({
                            "id": cid,
                            "object": "text_completion",
                            "created": created,
                            "model": model,
                            "choices": [],
                            "usage": usage.json(),
                        });
                        let _ = tx.send(Event::default().data(u.to_string())).await;
                    }
                    break;
                }
                Some(Err(e)) => {
                    let err = json!({"error": {"message": e, "type": "server_error", "param": null, "code": 500}});
                    let _ = tx.send(Event::default().data(err.to_string())).await;
                    break;
                }
            }
        }
        let _ = tx.send(Event::default().data("[DONE]")).await;
    });
    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
    let stream = futures_util::StreamExt::map(stream, Ok::<_, Infallible>);
    Sse::new(stream).keep_alive(KeepAlive::new().interval(KEEP_ALIVE)).into_response()
}

// ------------------------------------------------------------------ Claude Code Probes & SGLang Ops

async fn api_hello() -> Response {
    (StatusCode::OK, [("content-type", "application/json")], json!({"status": "ok"}).to_string()).into_response()
}

async fn api_event_logging_batch() -> Response {
    StatusCode::OK.into_response()
}

async fn api_health_json(State(app): State<Arc<App>>) -> Response {
    let ok = !app.gate.held() && app.engine.info().is_some();
    let status = if ok { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE };
    let body = json!({
        "status": if ok { "ok" } else { "unavailable" },
        "engine": "sparking",
        "model": app.cfg.model_name,
        "api_key": app.current_api_key().is_some(),
    });
    (status, [("content-type", "application/json")], body.to_string()).into_response()
}

async fn health_generate(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    if let Err(r) = check_auth(&app, &headers) {
        return r;
    }
    let req = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "enable_thinking": false,
        "max_tokens": 1,
        "temperature": 0.0,
        "seed": 42,
    });
    let p = match prepare(&app.cfg, &req) {
        Ok(p) => p,
        Err(e) => return bad_request(e),
    };
    let pass = match app.gate.enter(&app.engine).await {
        Ok(pass) => pass,
        Err(r) => return refused(r).response(),
    };
    let t0 = Instant::now();
    let mut gen = match start(&app, &p, pass).await {
        Ok(g) => g,
        Err(e) => return e.response(),
    };
    let mut out = Vec::new();
    let res = loop {
        let end = gen.next(&mut out).await;
        out.clear();
        if let Some(r) = end {
            break r;
        }
    };
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    match res {
        Ok((_, usage)) => (
            StatusCode::OK,
            [("content-type", "application/json")],
            json!({
                "status": if usage.completion >= 1 { "ok" } else { "error" },
                "tokens_generated": usage.completion,
                "prefill_ms": (ms * 100.0).round() / 100.0,
            })
            .to_string(),
        )
            .into_response(),
        Err(e) => error(StatusCode::SERVICE_UNAVAILABLE, "server_error", e),
    }
}

async fn get_model_info(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    if let Err(r) = check_auth(&app, &headers) {
        return r;
    }
    let max_ctx = app.engine.info().map(|i| i.max_context).unwrap_or(1_048_576);
    let body = json!({
        "model_path": app.cfg.model_name,
        "tokenizer_path": app.cfg.model_name,
        "served_model_name": app.cfg.model_name,
        "is_generation": true,
        "is_multimodal": app.cfg.vision_addr.is_some(),
        "max_context_length": max_ctx,
        "max_slots": 16,
        "vocab_size": app.tok.vocab_size(),
        "dspark": true,
        "kv_dtype": "fp8",
        "dense_dtype": "fp8/bf16",
    });
    (StatusCode::OK, [("content-type", "application/json")], body.to_string()).into_response()
}

async fn get_server_info(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    if let Err(r) = check_auth(&app, &headers) {
        return r;
    }
    let max_ctx = app.engine.info().map(|i| i.max_context).unwrap_or(1_048_576);
    let (running, waiting) = app.gate.load();
    let body = json!({
        "engine": "sparking",
        "version": "v0.4.0-cpp",
        "served_model_name": app.cfg.model_name,
        "max_slots": 16,
        "max_context": max_ctx,
        "kv_dtype": "fp8",
        "dense_dtype": "fp8/bf16",
        "enable_vision": app.cfg.vision_addr.is_some(),
        "gpu_name": "4x NVIDIA GB10 (SM121)",
        "interconnect": "200G Switchless Ring + ASIC Hairpin",
        "cuda_version": "13.5",
        "requests_running": running,
        "requests_waiting": waiting,
        "default_temperature": app.cfg.default_temperature,
        "default_top_p": app.cfg.default_top_p,
        "default_presence_penalty": 0.0,
        "default_dry_multiplier": 0.0,
        "default_reasoning_budget": app.cfg.default_effort,
        "default_effort_budget_low": 50,
        "default_effort_budget_high": 75,
        "default_effort_budget_xhigh": 75,
        "default_think_loop_guard": app.cfg.loop_guard.is_some(),
    });
    (StatusCode::OK, [("content-type", "application/json")], body.to_string()).into_response()
}

async fn sglang_tokenize(State(app): State<Arc<App>>, headers: HeaderMap, body: Bytes) -> Response {
    if let Err(r) = check_auth(&app, &headers) {
        return r;
    }
    let raw: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return bad_request(format!("Invalid JSON: {e}")),
    };
    let max_len = app.engine.info().map(|i| i.max_context).unwrap_or(1_048_576);
    let app_c = app.clone();
    let ids = match tokio::task::spawn_blocking(move || -> Result<Vec<u32>, String> {
        if raw.get("messages").and_then(Value::as_array).is_some() {
            let p = prepare(&app_c.cfg, &raw)?;
            Ok(app_c.tok.encode_prompt(
                &EncodedPrompt { text: p.prompt, special_spans: p.special_spans },
                app_c.cfg.tokenize_threads,
            ))
        } else {
            let text = raw
                .get("prompt")
                .and_then(Value::as_str)
                .or_else(|| raw.get("text").and_then(Value::as_str))
                .unwrap_or("");
            let add_sp = raw.get("add_special_tokens").and_then(Value::as_bool).unwrap_or(true);
            Ok(if add_sp {
                app_c.tok.encode_parallel(text, app_c.cfg.tokenize_threads)
            } else {
                app_c.tok.encode_plain_parallel(text, app_c.cfg.tokenize_threads)
            })
        }
    })
    .await
    {
        Ok(Ok(ids)) => ids,
        Ok(Err(e)) => return bad_request(e),
        Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", format!("tokenize task failed: {e}")),
    };
    let resp = json!({
        "tokens": ids,
        "count": ids.len(),
        "max_model_len": max_len,
    });
    (StatusCode::OK, [("content-type", "application/json")], resp.to_string()).into_response()
}

async fn sglang_detokenize(State(app): State<Arc<App>>, headers: HeaderMap, body: Bytes) -> Response {
    if let Err(r) = check_auth(&app, &headers) {
        return r;
    }
    let raw: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return bad_request(format!("Invalid JSON: {e}")),
    };
    let Some(arr) = raw
        .get("tokens")
        .and_then(Value::as_array)
        .or_else(|| raw.get("token_ids").and_then(Value::as_array))
    else {
        return bad_request("missing tokens array");
    };
    let skip_sp = raw.get("skip_special_tokens").and_then(Value::as_bool).unwrap_or(false);
    let mut ids = Vec::with_capacity(arr.len());
    for x in arr {
        let Some(n) = x.as_u64() else {
            return bad_request("tokens must be non-negative integers");
        };
        let Ok(id) = u32::try_from(n) else {
            return bad_request("token id out of range");
        };
        if skip_sp && app.tok.is_special(id) {
            continue;
        }
        ids.push(id);
    }
    let app_c = app.clone();
    let text = match tokio::task::spawn_blocking(move || app_c.tok.decode(&ids)).await {
        Ok(t) => t,
        Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", format!("detokenize task failed: {e}")),
    };
    (StatusCode::OK, [("content-type", "application/json")], json!({"text": text}).to_string()).into_response()
}

async fn sglang_flush_cache(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    if let Err(r) = check_auth(&app, &headers) {
        return r;
    }
    let released = app.sessions.lock().unwrap().flush_idle();
    let count = released.len();
    for s in released {
        app.engine.release(s);
    }
    (
        StatusCode::OK,
        [("content-type", "application/json")],
        json!({"status": "ok", "flushed": true, "released_sessions": count}).to_string(),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::ct_eq;

    #[test]
    fn constant_time_eq_works() {
        assert!(ct_eq(b"sk-sparking-12345", b"sk-sparking-12345"));
        assert!(!ct_eq(b"sk-sparking-12345", b"sk-sparking-12346"));
        assert!(!ct_eq(b"sk-sparking", b"sk-sparking-12345"));
        assert!(ct_eq(b"", b""));
    }

    #[test]
    fn anthropic_conversion_covers_claude_code_features() {
        let cfg = crate::server::tests::cfg();
        let req = json!({
            "model": "deepseek-v4.1-flash",
            "max_tokens": 128,
            "system": [{"type": "text", "text": "System A", "cache_control": {"type": "ephemeral"}}],
            "tools": [{
                "name": "ping",
                "description": "Ping host",
                "input_schema": {"type": "object", "properties": {"host": {"type": "string"}}, "required": ["host"]}
            }],
            "output_config": {
                "effort": "high",
                "format": {"type": "json_schema", "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}}}
            },
            "stop_sequences": ["END"],
            "messages": [
                {"role": "user", "content": "Call ping"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "Checking ping"},
                    {"type": "tool_use", "id": "tu_1", "name": "ping", "input": {"host": "1.1.1.1"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "tu_1", "is_error": true, "content": "timeout"}
                ]},
                {"role": "system", "content": [{"type": "text", "text": "Be brief."}], "output_config": {"effort": "off"}},
                {"role": "user", "content": "Return JSON."}
            ]
        });
        let oai = anthropic_to_openai_request(&req).unwrap();
        assert_eq!(oai["reasoning_effort"], "off");
        assert_eq!(oai["stop"], json!(["END"]));
        let p = prepare(&cfg, &oai).unwrap();
        assert_eq!(p.mode, crate::encoding::ThinkingMode::Chat);
        assert_eq!(p.stops, vec!["END".to_string()]);
        assert!(p.prompt.contains("[Tool Error]\ntimeout"));
        assert!(p.prompt.contains("JSON Schema"));
    }

    #[test]
    fn responses_conversion_covers_codex_features() {
        let cfg = crate::server::tests::cfg();
        let req = json!({
            "model": "deepseek-v4.1-flash",
            "instructions": "Be concise.",
            "reasoning": {"effort": "off"},
            "max_output_tokens": 96,
            "tools": [{"type": "function", "name": "ls", "description": "list", "parameters": {"type": "object"}}],
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": "Run ls"}]},
                {"type": "function_call", "call_id": "call_1", "name": "ls", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "README.md"}
            ]
        });
        let oai = responses_to_openai_request(&req).unwrap();
        assert_eq!(oai["max_tokens"], 96);
        let p = prepare(&cfg, &oai).unwrap();
        assert_eq!(p.mode, crate::encoding::ThinkingMode::Chat);
        assert_eq!(p.max_tokens, 96);
        assert!(p.tools);
    }
}
