//! Full OpenAI-compatible, Anthropic-compatible & SGLang-compatible Native Rust HTTP/SSE Server:
//! `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`,
//! `/v1/messages/count_tokens`, `/generate`, `/v1/models`, `/health`, `/metrics`, `/flush_cache`.

use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Request, State},
    http::StatusCode,
    middleware::{self, Next},
    response::{
        IntoResponse, Response,
        sse::{Event, Sse},
    },
    routing::{get, post},
};
use base64::Engine as _;
use flate2::{Compression, read::ZlibDecoder, write::ZlibEncoder};
use futures::{FutureExt, stream::Stream};
use magnon_ffi::MagnonSamplingParams;
use magnon_scheduler::{
    FinishReason, GenerationRequest, SchedulerHandle, StreamEvent, VisionImageInput,
};
use magnon_tokenizer::{
    ChatMessage, ChatTemplateOptions, ModelTokenizer, ParsedToolCall,
};
use magnon_vision::{
    HY4_VIDEO_PAD_ID, build_hy4_mrope_positions, build_mrope_positions,
    build_multimodal_radix_keys, preprocess_hy4_image_urls_cached, preprocess_image_urls_cached,
    preprocess_muse_image_urls_cached,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::HashSet;
use std::convert::Infallible;
use std::io::{Read, Write};
use std::panic::AssertUnwindSafe;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio::net::TcpListener;
use tracing::{error, info};
use uuid::Uuid;

const REASONING_STATE_PREFIX: &str = "sglang-reasoning-v1.";

#[derive(Debug, Clone, Copy)]
pub struct DefaultSampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
}

impl Default for DefaultSampling {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
        }
    }
}

impl DefaultSampling {
    pub fn from_model_dir(model_dir: &Path) -> Self {
        let mut d = Self::default();
        let path = model_dir.join("generation_config.json");
        if let Ok(raw) = std::fs::read_to_string(path) {
            if let Ok(v) = serde_json::from_str::<Value>(&raw) {
                if let Some(t) = v.get("temperature").and_then(Value::as_f64) {
                    d.temperature = t as f32;
                }
                if let Some(p) = v.get("top_p").and_then(Value::as_f64) {
                    d.top_p = p as f32;
                }
                if let Some(k) = v.get("top_k").and_then(Value::as_i64) {
                    d.top_k = k as i32;
                }
                if v.get("do_sample").and_then(Value::as_bool) == Some(false) {
                    d.temperature = 0.0;
                    d.top_p = 1.0;
                    d.top_k = -1;
                }
            }
        }
        d
    }
}

pub struct ServerState {
    pub served_model_name: String,
    pub tokenizer: Arc<ModelTokenizer>,
    pub scheduler: SchedulerHandle,
    pub default_sampling: DefaultSampling,
    pub ready: AtomicBool,
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

struct IncrementalDecoder {
    pending: Vec<u32>,
}

impl IncrementalDecoder {
    fn new() -> Self {
        Self {
            pending: Vec::with_capacity(8),
        }
    }

    fn push(&mut self, tok: &ModelTokenizer, tid: u32) -> String {
        self.pending.push(tid);
        let s = tok.decode(&self.pending, false);
        if !s.contains('\u{FFFD}') || self.pending.len() >= 6 {
            self.pending.clear();
            s
        } else {
            String::new()
        }
    }

    fn flush(&mut self, tok: &ModelTokenizer) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = tok.decode(&self.pending, false);
        self.pending.clear();
        s
    }
}

fn parse_stop_strings(v: &Option<Value>) -> Vec<String> {
    match v {
        Some(Value::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|x| x.as_str().filter(|s| !s.is_empty()).map(str::to_owned))
            .collect(),
        _ => Vec::new(),
    }
}

fn truncate_at_stop(text: &str, stops: &[String]) -> Option<(String, String)> {
    let mut best: Option<(usize, &str)> = None;
    for st in stops {
        if let Some(pos) = text.find(st.as_str()) {
            if best.map_or(true, |(bp, _)| pos < bp) {
                best = Some((pos, st.as_str()));
            }
        }
    }
    best.map(|(pos, st)| (text[..pos].to_owned(), st.to_owned()))
}

fn extract_image_urls(messages: &[ChatMessage]) -> Vec<String> {
    let mut urls = Vec::new();
    for msg in messages {
        if let Some(Value::Array(parts)) = &msg.content {
            for part in parts {
                let ty = part.get("type").and_then(Value::as_str).unwrap_or("");
                if ty == "image_url" || part.get("image_url").is_some() {
                    if let Some(url) = part
                        .get("image_url")
                        .and_then(|iu| iu.get("url").and_then(Value::as_str).or_else(|| iu.as_str()))
                    {
                        urls.push(url.to_owned());
                    }
                } else if ty == "image" || part.get("image").is_some() {
                    if let Some(url) = part
                        .get("image")
                        .and_then(|im| im.get("url").and_then(Value::as_str).or_else(|| im.as_str()))
                    {
                        urls.push(url.to_owned());
                    }
                }
            }
        }
    }
    urls
}

/// Bounded SSE channel capacity so downstream backpressure automatically triggers `try_recv()`
/// token coalescing instead of growing an unbounded per-token backlog!
const SSE_CHANNEL_CAP: usize = 4;
const MAX_COALESCE_TOKENS: usize = 64;

/// Streaming stop-sequence filter with exact match detection and zero holdback when `stops` is empty.
struct StreamStopFilter {
    stops: Vec<String>,
    max_stop_len: usize,
    buf: String,
    emitted: usize,
    matched_stop: Option<String>,
}

impl StreamStopFilter {
    fn new(stops: Vec<String>) -> Self {
        let max_stop_len = stops.iter().map(String::len).max().unwrap_or(0);
        Self {
            stops,
            max_stop_len,
            buf: String::new(),
            emitted: 0,
            matched_stop: None,
        }
    }

    /// Push newly decoded text; returns `(safe_to_emit, stop_hit)`.
    fn push(&mut self, piece: &str) -> (String, bool) {
        if self.stops.is_empty() {
            return (piece.to_owned(), false);
        }
        self.buf.push_str(piece);
        // Only need to search from slightly before the newly appended bytes
        let search_start = self
            .emitted
            .saturating_sub(self.max_stop_len.saturating_sub(1));
        let mut char_start = search_start;
        while char_start > 0 && !self.buf.is_char_boundary(char_start) {
            char_start -= 1;
        }
        let haystack = &self.buf[char_start..];
        let mut best: Option<(usize, &str)> = None;
        for st in &self.stops {
            if let Some(rel) = haystack.find(st.as_str()) {
                let abs = char_start + rel;
                if best.map_or(true, |(bp, _)| abs < bp) {
                    best = Some((abs, st.as_str()));
                }
            }
        }
        if let Some((cut, st)) = best {
            let out = if cut > self.emitted {
                self.buf[self.emitted..cut].to_owned()
            } else {
                String::new()
            };
            self.emitted = self.buf.len();
            self.matched_stop = Some(st.to_owned());
            return (out, true);
        }
        let hold = self.max_stop_len.saturating_sub(1);
        let mut safe_end = self.buf.len().saturating_sub(hold);
        if safe_end <= self.emitted {
            return (String::new(), false);
        }
        while safe_end > self.emitted && !self.buf.is_char_boundary(safe_end) {
            safe_end -= 1;
        }
        let out = self.buf[self.emitted..safe_end].to_owned();
        self.emitted = safe_end;
        // Periodically compact already-emitted prefix so memory stays O(max_stop_len)
        if self.emitted >= 4096 {
            self.buf.drain(..self.emitted);
            self.emitted = 0;
        }
        (out, false)
    }

    fn flush(&mut self) -> String {
        if self.stops.is_empty() || self.matched_stop.is_some() || self.emitted >= self.buf.len() {
            return String::new();
        }
        let out = self.buf[self.emitted..].to_owned();
        self.emitted = self.buf.len();
        out
    }
}

async fn flush_sse_events(
    sse_tx: &tokio::sync::mpsc::Sender<Result<Event, Infallible>>,
    events: &mut Vec<Event>,
) -> bool {
    for ev in events.drain(..) {
        if sse_tx.send(Ok(ev)).await.is_err() {
            return false;
        }
    }
    true
}

async fn expand_vision_tokens(
    raw_ids: Vec<u32>,
    urls: Vec<String>,
    image_pad_id: u32,
    is_muse: bool,
    is_hy4: bool,
) -> anyhow::Result<(
    Vec<u32>,
    Option<Vec<u32>>,
    Option<Vec<i32>>,
    Vec<VisionImageInput>,
)> {
    if urls.is_empty() {
        return Ok((raw_ids, None, None, Vec::new()));
    }
    tokio::task::spawn_blocking(move || {
        let preps = if is_hy4 {
            preprocess_hy4_image_urls_cached(&urls)?
        } else if is_muse {
            preprocess_muse_image_urls_cached(&urls)?
        } else {
            preprocess_image_urls_cached(&urls)?
        };
        let mut images = Vec::with_capacity(preps.len());
        let mut grids = Vec::with_capacity(preps.len());
        let mut merged_counts = Vec::with_capacity(preps.len());
        let mut image_hashes = Vec::with_capacity(preps.len());
        for prep in preps {
            if is_hy4 {
                grids.push((prep.grid_t, prep.grid_h / 2, prep.grid_w / 2 + 1));
            } else {
                grids.push((prep.grid_t, prep.grid_h / 2, prep.grid_w / 2));
            }
            merged_counts.push(prep.num_merged_tokens);
            image_hashes.push(prep.image_hash);
            images.push(VisionImageInput {
                image_hash: prep.image_hash,
                patches_bf16: prep.patches_bf16,
                num_patches: prep.num_patches,
                num_merged_tokens: prep.num_merged_tokens,
                grid_t: prep.grid_t,
                grid_h: prep.grid_h,
                grid_w: prep.grid_w,
            });
        }

        let mut expanded = Vec::with_capacity(raw_ids.len() + merged_counts.iter().sum::<usize>() + images.len() * 2);
        let mut img_idx = 0usize;
        for &id in &raw_ids {
            if id == image_pad_id && img_idx < merged_counts.len() {
                let n = merged_counts[img_idx];
                img_idx += 1;
                if is_muse {
                    // Muse-Glimmer: wrap patch run with <|image_start|> (200080) ... <|image_end|> (200081)
                    expanded.push(200_080);
                    for _ in 0..n {
                        expanded.push(image_pad_id);
                    }
                    expanded.push(200_081);
                } else {
                    for _ in 0..n {
                        expanded.push(image_pad_id);
                    }
                }
            } else {
                expanded.push(id);
            }
        }
        let pos3d = if is_hy4 {
            Some(build_hy4_mrope_positions(&expanded, image_pad_id, HY4_VIDEO_PAD_ID, &grids))
        } else if is_muse {
            None // Muse-Glimmer text decoder uses 1D RoPE
        } else {
            Some(build_mrope_positions(&expanded, image_pad_id, &grids))
        };
        let rkeys =
            build_multimodal_radix_keys(&expanded, image_pad_id, &image_hashes, &merged_counts);
        Ok((expanded, Some(rkeys), pos3d, images))
    })
    .await
    .map_err(|e| anyhow::anyhow!("vision preprocess worker failed: {e}"))?
}

fn build_openai_logprobs(
    tok: &ModelTokenizer,
    tokens: &[(u32, f32, Option<Vec<(u32, f32)>>)],
) -> Value {
    let content: Vec<Value> = tokens
        .iter()
        .map(|(tid, lp, tops)| {
            let t_str = tok.decode(&[*tid], false);
            let top_arr: Vec<Value> = tops
                .as_ref()
                .map(|v| {
                    v.iter()
                        .map(|(id, l)| {
                            json!({
                                "token": tok.decode(&[*id], false),
                                "logprob": l,
                                "bytes": Value::Null
                            })
                        })
                        .collect()
                })
                .unwrap_or_default();
            json!({
                "token": t_str,
                "logprob": lp,
                "bytes": Value::Null,
                "top_logprobs": top_arr
            })
        })
        .collect();
    json!({ "content": content })
}

// ----------------------------------------------------------------------------
// Health / Models / Metrics / Flush
// ----------------------------------------------------------------------------
async fn health(State(st): State<Arc<ServerState>>) -> impl IntoResponse {
    if !st.ready.load(Ordering::Acquire) {
        (StatusCode::SERVICE_UNAVAILABLE, "LOADING")
    } else if !st.scheduler.is_alive() {
        (StatusCode::SERVICE_UNAVAILABLE, "SCHEDULER_STOPPED")
    } else {
        (StatusCode::OK, "OK")
    }
}

async fn list_models(State(st): State<Arc<ServerState>>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{
            "id": st.served_model_name,
            "object": "model",
            "created": unix_now(),
            "owned_by": "magnon",
            "max_model_len": st.scheduler.max_kv_tokens.min(1_048_576)
        }]
    }))
}

async fn metrics(State(st): State<Arc<ServerState>>) -> String {
    st.scheduler.metrics.format_prometheus()
}

async fn flush_cache(State(st): State<Arc<ServerState>>) -> Json<Value> {
    let freed_pages = st.scheduler.flush_cache().await.unwrap_or(0);
    Json(json!({
        "status": "ok",
        "freed_pages": freed_pages,
        "freed_tokens": freed_pages * st.scheduler.kv_page_size
    }))
}

async fn server_info(State(st): State<Arc<ServerState>>) -> Json<Value> {
    let status = if st.ready.load(Ordering::Acquire) {
        "ready"
    } else {
        "loading"
    };
    Json(json!({
        "status": status,
        "version": "magnon-0.1.0",
        "served_model_name": st.served_model_name,
        "max_total_tokens": st.scheduler.max_kv_tokens,
        "enable_metrics": true,
        "enable_cache_report": true,
        "enable_hierarchical_cache": true,
        "speculative_algorithm": "DFLASH",
        "speculative_num_draft_tokens": st.scheduler.max_spec_tokens
    }))
}

async fn v1_loads(State(st): State<Arc<ServerState>>) -> Json<Value> {
    Json(json!({
        "version": "magnon-0.1.0",
        "served_model_name": st.served_model_name,
        "max_total_tokens": st.scheduler.max_kv_tokens
    }))
}

// ----------------------------------------------------------------------------
// POST /v1/chat/completions
// ----------------------------------------------------------------------------
#[derive(Debug, Deserialize)]
struct ChatCompletionsReq {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<i32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stream_options: Option<Value>,
    #[serde(default)]
    stop: Option<Value>,
    #[serde(default)]
    stop_token_ids: Option<Vec<u32>>,
    #[serde(default)]
    ignore_eos: Option<bool>,
    #[serde(default)]
    logprobs: Option<bool>,
    #[serde(default)]
    top_logprobs: Option<i32>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    chat_template_kwargs: Option<Value>,
}

async fn chat_completions(
    State(st): State<Arc<ServerState>>,
    Json(req): Json<ChatCompletionsReq>,
) -> Response {
    let model_name = req
        .model
        .clone()
        .unwrap_or_else(|| st.served_model_name.clone());
    let req_id = format!("chatcmpl-{}", Uuid::new_v4().simple());
    let created = unix_now();

    let enable_thinking = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|v| v.get("enable_thinking").and_then(Value::as_bool));
    let reasoning_effort = req.reasoning_effort.clone().or_else(|| {
        req.chat_template_kwargs
            .as_ref()
            .and_then(|v| v.get("reasoning_effort").and_then(Value::as_str).map(str::to_owned))
    });
    let preserve_thinking = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|v| v.get("preserve_thinking").and_then(Value::as_bool));

    let opts = ChatTemplateOptions {
        add_generation_prompt: true,
        enable_thinking,
        reasoning_effort,
        preserve_thinking,
    };

    let (raw_ids, effective_effort) =
        match st.tokenizer.render_chat_tokens(&req.messages, req.tools.as_deref(), &opts) {
            Ok(v) => v,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({"error": {"message": e.to_string(), "type": "invalid_request_error"}})),
                )
                    .into_response();
            }
        };

    let img_urls = extract_image_urls(&req.messages);
    let (prompt_tokens, radix_keys, positions_3d, vision_images) =
        match expand_vision_tokens(raw_ids, img_urls, st.tokenizer.image_pad_id(), st.tokenizer.is_muse_glimmer(), st.tokenizer.is_hy4_flash()).await {
            Ok(v) => v,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({"error": {"message": e.to_string(), "type": "invalid_request_error"}})),
                )
                    .into_response();
            }
        };

    let max_ctx = st.scheduler.max_kv_tokens.min(1_048_576) as usize;
    let rem_ctx = max_ctx.saturating_sub(prompt_tokens.len()).max(1);
    let max_tokens = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or_else(|| 32768.min(rem_ctx))
        .min(rem_ctx);
    let temp = req.temperature.unwrap_or(st.default_sampling.temperature);
    let top_p = req.top_p.unwrap_or(if temp <= 0.0 {
        1.0
    } else {
        st.default_sampling.top_p
    });
    let top_k = req.top_k.unwrap_or(if temp <= 0.0 {
        -1
    } else {
        st.default_sampling.top_k
    });
    let ret_lp = req.logprobs.unwrap_or(false) || req.top_logprobs.unwrap_or(0) > 0;
    let top_lp_n = req.top_logprobs.unwrap_or(if ret_lp { 1 } else { 0 }).clamp(0, 16);
    let seed = req.seed.unwrap_or_else(|| {
        let u = Uuid::new_v4();
        u64::from_le_bytes(u.as_bytes()[..8].try_into().unwrap())
    });
    let stops = parse_stop_strings(&req.stop);
    let thinking_enabled = effective_effort != "off" && effective_effort != "no_think";
    let has_tools = req.tools.as_ref().map_or(false, |t| !t.is_empty());

    let gen_req = GenerationRequest {
        req_id: req_id.clone(),
        prompt_tokens,
        radix_keys,
        positions_3d,
        vision_images,
        max_tokens,
        sampling: MagnonSamplingParams {
            temperature: temp,
            top_p,
            top_k,
            seed,
            return_logprobs: if ret_lp { 1 } else { 0 },
            top_logprobs_num: top_lp_n,
            ignore_eos: if req.ignore_eos.unwrap_or(false) { 1 } else { 0 },
        },
        stop_token_ids: req.stop_token_ids.unwrap_or_default(),
    };

    let mut rx = match st.scheduler.submit(gen_req) {
        Ok(r) => r,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": {"message": e.to_string()}})),
            )
                .into_response();
        }
    };

    if req.stream.unwrap_or(false) {
        let include_usage = req
            .stream_options
            .as_ref()
            .and_then(|v| v.get("include_usage").and_then(Value::as_bool))
            .unwrap_or(false);
        let tok = Arc::clone(&st.tokenizer);
        let stream = async_stream_chat(
            rx,
            tok,
            req_id,
            model_name,
            created,
            thinking_enabled,
            has_tools,
            req.tools.clone(),
            stops,
            include_usage,
        );
        return Sse::new(stream).into_response();
    }

    // Non-streaming accumulation
    let mut gen_ids = Vec::new();
    let mut lp_records: Vec<(u32, f32, Option<Vec<(u32, f32)>>)> = Vec::new();
    let mut finish_reason = FinishReason::Length;
    let mut prompt_toks = 0usize;
    let mut cached_toks = 0usize;
    let mut comp_toks = 0usize;

    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::Token {
                token_id,
                logprob,
                top_logprobs,
            } => {
                gen_ids.push(token_id);
                if ret_lp {
                    lp_records.push((token_id, logprob, top_logprobs));
                }
            }
            StreamEvent::Done {
                finish_reason: fr,
                prompt_tokens: pt,
                cached_tokens: ct,
                completion_tokens: comp,
            } => {
                finish_reason = fr;
                prompt_toks = pt;
                cached_toks = ct;
                comp_toks = comp;
                break;
            }
            StreamEvent::Error(msg) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({"error": {"message": msg}})),
                )
                    .into_response();
            }
        }
    }

    // Decode WITH special tokens (`</think>`, `<tool_call>`, `</tool_call>`) so reasoning & tool parsers see them!
    let mut raw_text = st.tokenizer.decode(&gen_ids, false);
    if !stops.is_empty() {
        if let Some((cut, _)) = truncate_at_stop(&raw_text, &stops) {
            raw_text = cut;
            finish_reason = FinishReason::Stop;
        }
    }

    let (reasoning_opt, after_think) = if thinking_enabled || st.tokenizer.is_muse_glimmer() {
        let mut rp = st.tokenizer.new_reasoning_parser(thinking_enabled);
        let d1 = rp.push(&raw_text);
        let d2 = rp.flush();
        let r = format!("{}{}", d1.reasoning_text, d2.reasoning_text);
        let n = format!("{}{}", d1.normal_text, d2.normal_text);
        (if r.is_empty() { None } else { Some(r) }, n)
    } else {
        (None, raw_text)
    };

    let (content_str, tool_calls) = if has_tools
        || after_think.contains("<tool_call>")
        || after_think.contains("<atem:function_calls>")
    {
        st.tokenizer
            .parse_tool_calls_with_schemas(&after_think, req.tools.as_deref())
    } else {
        (after_think, Vec::new())
    };

    let mut msg_obj = json!({
        "role": "assistant",
        "content": if content_str.is_empty() && !tool_calls.is_empty() { Value::Null } else { Value::String(content_str) },
    });
    if let Some(rc) = reasoning_opt {
        msg_obj["reasoning_content"] = Value::String(rc);
    }
    if !tool_calls.is_empty() {
        let tc_json: Vec<Value> = tool_calls
            .iter()
            .map(|c| {
                json!({
                    "id": c.id,
                    "type": "function",
                    "function": {
                        "name": c.name,
                        "arguments": c.arguments
                    }
                })
            })
            .collect();
        msg_obj["tool_calls"] = Value::Array(tc_json);
    }

    let fr_str = if !tool_calls.is_empty() {
        "tool_calls"
    } else {
        finish_reason.as_str()
    };

    let lp_val = if ret_lp {
        build_openai_logprobs(&st.tokenizer, &lp_records)
    } else {
        Value::Null
    };

    Json(json!({
        "id": req_id,
        "object": "chat.completion",
        "created": created,
        "model": model_name,
        "choices": [{
            "index": 0,
            "message": msg_obj,
            "logprobs": lp_val,
            "finish_reason": fr_str
        }],
        "usage": {
            "prompt_tokens": prompt_toks,
            "completion_tokens": comp_toks,
            "total_tokens": prompt_toks + comp_toks,
            "prompt_tokens_details": {
                "cached_tokens": cached_toks
            }
        }
    }))
    .into_response()
}

#[allow(clippy::too_many_arguments)]
fn async_stream_chat(
    mut rx: tokio::sync::mpsc::UnboundedReceiver<StreamEvent>,
    tok: Arc<ModelTokenizer>,
    req_id: String,
    model_name: String,
    created: u64,
    thinking_enabled: bool,
    has_tools: bool,
    tools: Option<Vec<Value>>,
    stops: Vec<String>,
    include_usage: bool,
) -> impl Stream<Item = Result<Event, Infallible>> {
    let (sse_tx, sse_rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(SSE_CHANNEL_CAP);
    tokio::spawn(async move {
        // Initial role delta
        let init = json!({
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{
                "index": 0,
                "delta": {"role": "assistant"},
                "finish_reason": Value::Null
            }]
        });
        if sse_tx.send(Ok(Event::default().data(init.to_string()))).await.is_err() {
            return;
        }

        let mut dec = IncrementalDecoder::new();
        let mut rparser = tok.new_reasoning_parser(thinking_enabled);
        let mut tparser = tok.new_tool_parser(has_tools, tools.as_deref());
        let mut stop_filter = StreamStopFilter::new(stops);
        let mut emitted_tool_calls = 0usize;
        let mut finish_reason = FinishReason::Length;
        let mut prompt_toks = 0usize;
        let mut cached_toks = 0usize;
        let mut comp_toks = 0usize;
        let mut out_events: Vec<Event> = Vec::with_capacity(8);

        let push_delta = |out_events: &mut Vec<Event>,
                          req_id: &str,
                          created: u64,
                          model_name: &str,
                          delta: serde_json::Map<String, Value>| {
            let chunk = json!({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "delta": Value::Object(delta),
                    "finish_reason": Value::Null
                }]
            });
            out_events.push(Event::default().data(chunk.to_string()));
        };

        let mut pending_ev: Option<StreamEvent> = None;
        loop {
            let ev = match pending_ev.take() {
                Some(e) => e,
                None => match rx.recv().await {
                    Some(e) => e,
                    None => break,
                },
            };
            match ev {
                StreamEvent::Token { token_id, .. } => {
                    let mut piece = dec.push(&tok, token_id);
                    let mut batched = 1usize;
                    while batched < MAX_COALESCE_TOKENS {
                        match rx.try_recv() {
                            Ok(StreamEvent::Token { token_id: nxt, .. }) => {
                                piece.push_str(&dec.push(&tok, nxt));
                                batched += 1;
                            }
                            Ok(other) => {
                                pending_ev = Some(other);
                                break;
                            }
                            Err(_) => break,
                        }
                    }
                    if piece.is_empty() {
                        continue;
                    }
                    let (emit_piece, stop_hit) = stop_filter.push(&piece);
                    if stop_hit {
                        finish_reason = FinishReason::Stop;
                    }

                    if !emit_piece.is_empty() {
                        let d = rparser.push(&emit_piece);
                        if !d.reasoning_text.is_empty() {
                            let mut delta = serde_json::Map::new();
                            delta.insert("reasoning_content".into(), Value::String(d.reasoning_text));
                            push_delta(&mut out_events, &req_id, created, &model_name, delta);
                        }
                        if !d.normal_text.is_empty() {
                            let td = tparser.push(&d.normal_text);
                            if !td.normal_text.is_empty() {
                                let mut delta = serde_json::Map::new();
                                delta.insert("content".into(), Value::String(td.normal_text));
                                push_delta(&mut out_events, &req_id, created, &model_name, delta);
                            }
                            for call in td.tool_calls {
                                let call_id =
                                    format!("call_{}", &Uuid::new_v4().simple().to_string()[..24]);
                                let idx = emitted_tool_calls;
                                emitted_tool_calls += 1;
                                let mut delta = serde_json::Map::new();
                                delta.insert(
                                    "tool_calls".into(),
                                    json!([{
                                        "index": idx,
                                        "id": call_id,
                                        "type": "function",
                                        "function": {
                                            "name": call.name,
                                            "arguments": call.arguments
                                        }
                                    }]),
                                );
                                push_delta(&mut out_events, &req_id, created, &model_name, delta);
                            }
                        }
                    }
                    if !flush_sse_events(&sse_tx, &mut out_events).await {
                        return;
                    }
                    if stop_hit {
                        break;
                    }
                }
                StreamEvent::Done {
                    finish_reason: fr,
                    prompt_tokens: pt,
                    cached_tokens: ctok,
                    completion_tokens: ct,
                } => {
                    finish_reason = fr;
                    prompt_toks = pt;
                    cached_toks = ctok;
                    comp_toks = ct;
                    break;
                }
                StreamEvent::Error(e) => {
                    let _ = sse_tx
                        .send(Ok(Event::default().data(json!({"error": e}).to_string())))
                        .await;
                    return;
                }
            }
        }

        // Flush remaining UTF-8, stop filter, reasoning, and tool buffers
        let mut tail = dec.flush(&tok);
        if stop_filter.matched_stop.is_none() {
            let (t1, hit) = stop_filter.push(&tail);
            let t2 = if hit {
                finish_reason = FinishReason::Stop;
                String::new()
            } else {
                stop_filter.flush()
            };
            tail = format!("{t1}{t2}");
        } else {
            tail.clear();
        }
        let d1 = if !tail.is_empty() {
            rparser.push(&tail)
        } else {
            Default::default()
        };
        let d2 = rparser.flush();
        let rem_r = format!("{}{}", d1.reasoning_text, d2.reasoning_text);
        let rem_n = format!("{}{}", d1.normal_text, d2.normal_text);
        if !rem_r.is_empty() {
            let mut delta = serde_json::Map::new();
            delta.insert("reasoning_content".into(), Value::String(rem_r));
            push_delta(&mut out_events, &req_id, created, &model_name, delta);
        }
        let mut td_all = if !rem_n.is_empty() {
            tparser.push(&rem_n)
        } else {
            Default::default()
        };
        let td_flush = tparser.flush();
        td_all.normal_text.push_str(&td_flush.normal_text);
        td_all.tool_calls.extend(td_flush.tool_calls);
        if !td_all.normal_text.is_empty() {
            let mut delta = serde_json::Map::new();
            delta.insert("content".into(), Value::String(td_all.normal_text));
            push_delta(&mut out_events, &req_id, created, &model_name, delta);
        }
        for call in td_all.tool_calls {
            let call_id = format!("call_{}", &Uuid::new_v4().simple().to_string()[..24]);
            let idx = emitted_tool_calls;
            emitted_tool_calls += 1;
            let mut delta = serde_json::Map::new();
            delta.insert(
                "tool_calls".into(),
                json!([{
                    "index": idx,
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": call.arguments
                    }
                }]),
            );
            push_delta(&mut out_events, &req_id, created, &model_name, delta);
        }
        if !flush_sse_events(&sse_tx, &mut out_events).await {
            return;
        }

        let fr_str = if emitted_tool_calls > 0 {
            "tool_calls"
        } else {
            finish_reason.as_str()
        };
        let mut fin = json!({
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": fr_str
            }]
        });
        if include_usage {
            fin["usage"] = json!({
                "prompt_tokens": prompt_toks,
                "completion_tokens": comp_toks,
                "total_tokens": prompt_toks + comp_toks,
                "prompt_tokens_details": {
                    "cached_tokens": cached_toks
                }
            });
        }
        let _ = sse_tx.send(Ok(Event::default().data(fin.to_string()))).await;
        let _ = sse_tx.send(Ok(Event::default().data("[DONE]"))).await;
    });
    tokio_stream::wrappers::ReceiverStream::new(sse_rx)
}

// ----------------------------------------------------------------------------
// POST /v1/completions
// ----------------------------------------------------------------------------
#[derive(Debug, Deserialize)]
struct CompletionsReq {
    #[serde(default)]
    model: Option<String>,
    prompt: Value,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<i32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stop: Option<Value>,
    #[serde(default)]
    ignore_eos: Option<bool>,
    #[serde(default)]
    logprobs: Option<i32>,
}

async fn completions(
    State(st): State<Arc<ServerState>>,
    Json(req): Json<CompletionsReq>,
) -> Response {
    let model_name = req
        .model
        .clone()
        .unwrap_or_else(|| st.served_model_name.clone());
    let req_id = format!("cmpl-{}", Uuid::new_v4().simple());
    let created = unix_now();

    let prompt_tokens: Vec<u32> = match &req.prompt {
        Value::String(s) => st.tokenizer.encode(s, true),
        Value::Array(arr) if arr.first().and_then(Value::as_u64).is_some() => arr
            .iter()
            .filter_map(|x| x.as_u64().map(|v| v as u32))
            .collect(),
        Value::Array(arr) if arr.first().and_then(Value::as_str).is_some() => {
            st.tokenizer.encode(arr[0].as_str().unwrap_or(""), true)
        }
        _ => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": {"message": "invalid prompt"}})),
            )
                .into_response();
        }
    };

    let max_tokens = req.max_tokens.unwrap_or(256);
    let ret_lp = req.logprobs.unwrap_or(0) > 0;
    let stops = parse_stop_strings(&req.stop);
    let seed = req.seed.unwrap_or_else(|| {
        let u = Uuid::new_v4();
        u64::from_le_bytes(u.as_bytes()[..8].try_into().unwrap())
    });

    let gen_req = GenerationRequest {
        req_id: req_id.clone(),
        prompt_tokens,
        radix_keys: None,
        positions_3d: None,
        vision_images: Vec::new(),
        max_tokens,
        sampling: MagnonSamplingParams {
            temperature: req.temperature.unwrap_or(0.0),
            top_p: req.top_p.unwrap_or(1.0),
            top_k: req.top_k.unwrap_or(-1),
            seed,
            return_logprobs: if ret_lp { 1 } else { 0 },
            top_logprobs_num: req.logprobs.unwrap_or(0).clamp(0, 16),
            ignore_eos: if req.ignore_eos.unwrap_or(false) { 1 } else { 0 },
        },
        stop_token_ids: Vec::new(),
    };

    let mut rx = match st.scheduler.submit(gen_req) {
        Ok(r) => r,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": {"message": e.to_string()}})),
            )
                .into_response();
        }
    };

    if req.stream.unwrap_or(false) {
        let tok = Arc::clone(&st.tokenizer);
        let (sse_tx, sse_rx) =
            tokio::sync::mpsc::channel::<Result<Event, Infallible>>(SSE_CHANNEL_CAP);
        tokio::spawn(async move {
            let mut dec = IncrementalDecoder::new();
            let mut stop_filter = StreamStopFilter::new(stops);
            let mut fr = FinishReason::Length;
            let mut pending_ev: Option<StreamEvent> = None;
            loop {
                let ev = match pending_ev.take() {
                    Some(e) => e,
                    None => match rx.recv().await {
                        Some(e) => e,
                        None => break,
                    },
                };
                match ev {
                    StreamEvent::Token { token_id, .. } => {
                        let mut piece = dec.push(&tok, token_id);
                        let mut batched = 1usize;
                        while batched < MAX_COALESCE_TOKENS {
                            match rx.try_recv() {
                                Ok(StreamEvent::Token { token_id: nxt, .. }) => {
                                    piece.push_str(&dec.push(&tok, nxt));
                                    batched += 1;
                                }
                                Ok(other) => {
                                    pending_ev = Some(other);
                                    break;
                                }
                                Err(_) => break,
                            }
                        }
                        if piece.is_empty() {
                            continue;
                        }
                        let (emit_piece, stop_hit) = stop_filter.push(&piece);
                        if !emit_piece.is_empty() {
                            let c = json!({
                                "id": req_id,
                                "object": "text_completion",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "text": emit_piece, "finish_reason": Value::Null}]
                            });
                            if sse_tx
                                .send(Ok(Event::default().data(c.to_string())))
                                .await
                                .is_err()
                            {
                                return;
                            }
                        }
                        if stop_hit {
                            fr = FinishReason::Stop;
                            break;
                        }
                    }
                    StreamEvent::Done { finish_reason, .. } => {
                        fr = finish_reason;
                        break;
                    }
                    StreamEvent::Error(_) => return,
                }
            }
            let mut tail = dec.flush(&tok);
            if stop_filter.matched_stop.is_none() {
                let (t1, hit) = stop_filter.push(&tail);
                let t2 = if hit {
                    fr = FinishReason::Stop;
                    String::new()
                } else {
                    stop_filter.flush()
                };
                tail = format!("{t1}{t2}");
            } else {
                tail.clear();
            }
            let fin = json!({
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "text": tail, "finish_reason": fr.as_str()}]
            });
            let _ = sse_tx
                .send(Ok(Event::default().data(fin.to_string())))
                .await;
            let _ = sse_tx.send(Ok(Event::default().data("[DONE]"))).await;
        });
        return Sse::new(tokio_stream::wrappers::ReceiverStream::new(sse_rx)).into_response();
    }

    let mut gen_ids = Vec::new();
    let mut fr = FinishReason::Length;
    let mut pt = 0usize;
    let mut ct = 0usize;
    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::Token { token_id, .. } => gen_ids.push(token_id),
            StreamEvent::Done {
                finish_reason,
                prompt_tokens,
                completion_tokens,
                ..
            } => {
                fr = finish_reason;
                pt = prompt_tokens;
                ct = completion_tokens;
                break;
            }
            StreamEvent::Error(msg) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({"error": {"message": msg}})),
                )
                    .into_response();
            }
        }
    }
    let mut text = st.tokenizer.decode(&gen_ids, true);
    if let Some((cut, _)) = truncate_at_stop(&text, &stops) {
        text = cut;
        fr = FinishReason::Stop;
    }

    Json(json!({
        "id": req_id,
        "object": "text_completion",
        "created": created,
        "model": model_name,
        "choices": [{
            "index": 0,
            "text": text,
            "logprobs": Value::Null,
            "finish_reason": fr.as_str()
        }],
        "usage": {
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": pt + ct
        }
    }))
    .into_response()
}

// ----------------------------------------------------------------------------
// POST /v1/responses (Full OpenAI Responses API — Streaming SSE + Non-Streaming)
// 100% compatible with OpenAI Responses SDK, Codex, deepseek-harness & SGLang!
// ----------------------------------------------------------------------------
#[derive(Debug, Deserialize)]
struct ResponsesReq {
    #[serde(default)]
    model: Option<String>,
    input: Value,
    #[serde(default)]
    instructions: Option<String>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    parallel_tool_calls: Option<bool>,
    #[serde(default)]
    reasoning: Option<Value>,
    #[serde(default)]
    include: Option<Vec<String>>,
    #[serde(default)]
    max_output_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<i32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    store: Option<bool>,
    #[serde(default)]
    metadata: Option<Value>,
    #[serde(default)]
    truncation: Option<String>,
    #[serde(default)]
    user: Option<String>,
}

fn encode_reasoning_state(text: &str) -> String {
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    let _ = enc.write_all(text.as_bytes());
    let compressed = enc.finish().unwrap_or_default();
    let b64 = base64::engine::general_purpose::URL_SAFE.encode(compressed);
    format!("{REASONING_STATE_PREFIX}{b64}")
}

fn decode_reasoning_state(blob: Option<&str>) -> Option<String> {
    let s = blob?.strip_prefix(REASONING_STATE_PREFIX)?;
    let raw = base64::engine::general_purpose::URL_SAFE
        .decode(s)
        .or_else(|_| base64::engine::general_purpose::URL_SAFE_NO_PAD.decode(s))
        .ok()?;
    let mut dec = ZlibDecoder::new(raw.as_slice());
    let mut out = String::new();
    dec.read_to_string(&mut out).ok()?;
    Some(out)
}

fn decode_custom_tool_input(arguments: &str) -> String {
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(arguments) {
        if let Some(s) = map.get("input").and_then(Value::as_str) {
            return s.to_owned();
        }
        if map.len() == 1 {
            if let Some(s) = map.values().next().and_then(Value::as_str) {
                return s.to_owned();
            }
        }
    }
    arguments.to_owned()
}

/// Convert OpenAI Responses `tools` (flat `function` + `custom` shims) into Qwen4 chat tools.
fn responses_tools_to_chat_tools(tools: Option<&[Value]>) -> (Vec<Value>, HashSet<String>) {
    let mut chat_tools = Vec::new();
    let mut custom_names = HashSet::new();
    let Some(list) = tools else {
        return (chat_tools, custom_names);
    };
    for t in list {
        let Some(obj) = t.as_object() else { continue };
        let ttype = obj.get("type").and_then(Value::as_str).unwrap_or("function");
        match ttype {
            "custom" => {
                let Some(name) = obj.get("name").and_then(Value::as_str) else {
                    continue;
                };
                custom_names.insert(name.to_owned());
                let mut desc_parts: Vec<String> = Vec::new();
                if let Some(d) = obj.get("description").and_then(Value::as_str) {
                    if !d.is_empty() {
                        desc_parts.push(d.to_owned());
                    }
                }
                if let Some(fmt) = obj.get("format").and_then(Value::as_object) {
                    if fmt.get("type").and_then(Value::as_str) == Some("grammar") {
                        let syntax = fmt.get("syntax").and_then(Value::as_str).unwrap_or("lark");
                        let def = fmt.get("definition").and_then(Value::as_str).unwrap_or("");
                        desc_parts.push(format!(
                            "The payload must conform to this {syntax} grammar:\n{def}"
                        ));
                    }
                }
                let mut fn_obj = serde_json::Map::new();
                fn_obj.insert("name".into(), Value::String(name.to_owned()));
                if !desc_parts.is_empty() {
                    fn_obj.insert("description".into(), Value::String(desc_parts.join("\n\n")));
                }
                fn_obj.insert(
                    "parameters".into(),
                    json!({
                        "type": "object",
                        "properties": {
                            "input": {
                                "type": "string",
                                "description": "The freeform text payload for this tool."
                            }
                        },
                        "required": ["input"],
                        "additionalProperties": false
                    }),
                );
                chat_tools.push(json!({"type": "function", "function": Value::Object(fn_obj)}));
            }
            "function" => {
                if obj.contains_key("function") {
                    chat_tools.push(t.clone());
                } else {
                    let mut fn_obj = obj.clone();
                    fn_obj.remove("type");
                    fn_obj.remove("strict");
                    chat_tools.push(json!({"type": "function", "function": Value::Object(fn_obj)}));
                }
            }
            _ => {}
        }
    }
    (chat_tools, custom_names)
}

/// Normalize Responses API content (string or array of input_text/output_text/input_image/image_url)
/// into ChatMessage content preserving multimodal image parts.
fn normalize_responses_content(v: &Value, is_developer: bool) -> Value {
    match v {
        Value::String(s) => {
            if is_developer {
                Value::String(format!("Developer instructions:\n{s}"))
            } else {
                Value::String(s.clone())
            }
        }
        Value::Array(arr) => {
            let mut has_non_text = false;
            let mut parts: Vec<Value> = Vec::with_capacity(arr.len());
            let mut labelled = !is_developer;
            for item in arr {
                if let Some(s) = item.as_str() {
                    let t = if !labelled {
                        labelled = true;
                        format!("Developer instructions:\n{s}")
                    } else {
                        s.to_owned()
                    };
                    parts.push(json!({"type": "text", "text": t}));
                    continue;
                }
                let ptype = item.get("type").and_then(Value::as_str).unwrap_or("");
                match ptype {
                    "input_text" | "output_text" | "text" => {
                        let raw = item.get("text").and_then(Value::as_str).unwrap_or("");
                        let t = if !labelled {
                            labelled = true;
                            format!("Developer instructions:\n{raw}")
                        } else {
                            raw.to_owned()
                        };
                        parts.push(json!({"type": "text", "text": t}));
                    }
                    "input_image" | "image_url" | "image" => {
                        has_non_text = true;
                        let url_opt = item
                            .get("image_url")
                            .and_then(|iu| iu.get("url").and_then(Value::as_str).or_else(|| iu.as_str()))
                            .or_else(|| item.get("url").and_then(Value::as_str));
                        if let Some(url) = url_opt {
                            parts.push(json!({"type": "image_url", "image_url": {"url": url}}));
                        }
                    }
                    _ => {
                        if let Some(raw) = item.get("text").and_then(Value::as_str) {
                            let t = if !labelled {
                                labelled = true;
                                format!("Developer instructions:\n{raw}")
                            } else {
                                raw.to_owned()
                            };
                            parts.push(json!({"type": "text", "text": t}));
                        }
                    }
                }
            }
            if !has_non_text {
                let mut joined = String::new();
                for p in &parts {
                    if let Some(t) = p.get("text").and_then(Value::as_str) {
                        joined.push_str(t);
                    }
                }
                if !labelled {
                    Value::String(format!("Developer instructions:\n{joined}"))
                } else {
                    Value::String(joined)
                }
            } else {
                if !labelled {
                    parts.insert(0, json!({"type": "text", "text": "Developer instructions:"}));
                }
                Value::Array(parts)
            }
        }
        other => Value::String(other.to_string()),
    }
}

fn append_assistant_content(existing: &mut Option<Value>, addition: Option<Value>) {
    let Some(add) = addition else { return };
    match (existing.take(), add) {
        (None, a) => *existing = Some(a),
        (Some(Value::String(mut s1)), Value::String(s2)) => {
            if !s2.is_empty() {
                if !s1.is_empty() {
                    s1.push('\n');
                }
                s1.push_str(&s2);
            }
            *existing = Some(Value::String(s1));
        }
        (Some(v1), v2) => {
            let mut parts = match v1 {
                Value::Array(a) => a,
                Value::String(s) if !s.is_empty() => vec![json!({"type": "text", "text": s})],
                _ => Vec::new(),
            };
            match v2 {
                Value::Array(a) => parts.extend(a),
                Value::String(s) if !s.is_empty() => parts.push(json!({"type": "text", "text": s})),
                _ => {}
            }
            *existing = Some(Value::Array(parts));
        }
    }
}

fn responses_input_to_messages(instructions: Option<&str>, input: &Value) -> Vec<ChatMessage> {
    let mut msgs: Vec<ChatMessage> = Vec::new();
    if let Some(ins) = instructions {
        if !ins.is_empty() {
            msgs.push(ChatMessage {
                role: "system".into(),
                content: Some(Value::String(ins.to_owned())),
                reasoning_content: None,
                reasoning: None,
                tool_calls: None,
                tool_call_id: None,
                id: None,
                name: None,
            });
        }
    }
    match input {
        Value::String(s) => {
            msgs.push(ChatMessage {
                role: "user".into(),
                content: Some(Value::String(s.clone())),
                reasoning_content: None,
                reasoning: None,
                tool_calls: None,
                tool_call_id: None,
                id: None,
                name: None,
            });
        }
        Value::Array(arr) => {
            let mut pending_reasoning: Option<String> = None;
            for item in arr {
                let itype = item.get("type").and_then(Value::as_str);
                match itype {
                    Some("reasoning") => {
                        let mut rtxt = String::new();
                        if let Some(arr_c) = item.get("content").and_then(Value::as_array) {
                            for p in arr_c {
                                if let Some(t) = p.get("text").and_then(Value::as_str) {
                                    rtxt.push_str(t);
                                }
                            }
                        }
                        if rtxt.is_empty() {
                            if let Some(arr_s) = item.get("summary").and_then(Value::as_array) {
                                for p in arr_s {
                                    if let Some(t) = p.get("text").and_then(Value::as_str) {
                                        rtxt.push_str(t);
                                    }
                                }
                            }
                        }
                        if rtxt.is_empty() {
                            if let Some(dec) = decode_reasoning_state(
                                item.get("encrypted_content").and_then(Value::as_str),
                            ) {
                                rtxt = dec;
                            }
                        }
                        if !rtxt.is_empty() {
                            if let Some(ref mut pr) = pending_reasoning {
                                pr.push('\n');
                                pr.push_str(&rtxt);
                            } else {
                                pending_reasoning = Some(rtxt);
                            }
                        }
                    }
                    Some("function_call") | Some("custom_tool_call") => {
                        let call_id = item
                            .get("call_id")
                            .or_else(|| item.get("id"))
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned();
                        let name = item
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned();
                        let args = if itype == Some("custom_tool_call") {
                            let inp = item.get("input").and_then(Value::as_str).unwrap_or("");
                            json!({"input": inp}).to_string()
                        } else {
                            item.get("arguments")
                                .and_then(Value::as_str)
                                .unwrap_or("{}")
                                .to_owned()
                        };
                        let tc = json!({
                            "id": call_id,
                            "type": "function",
                            "function": { "name": name, "arguments": args }
                        });
                        if let Some(last) = msgs.last_mut().filter(|m| m.role == "assistant") {
                            if let Some(pr) = pending_reasoning.take() {
                                match last.reasoning_content {
                                    Some(Value::String(ref mut s)) => {
                                        if !s.is_empty() {
                                            s.push('\n');
                                        }
                                        s.push_str(&pr);
                                    }
                                    _ => last.reasoning_content = Some(Value::String(pr)),
                                }
                            }
                            let v = last.tool_calls.get_or_insert_with(Vec::new);
                            v.push(tc);
                        } else {
                            msgs.push(ChatMessage {
                                role: "assistant".into(),
                                content: Some(Value::String(String::new())),
                                reasoning_content: pending_reasoning.take().map(Value::String),
                                reasoning: None,
                                tool_calls: Some(vec![tc]),
                                tool_call_id: None,
                                id: None,
                                name: None,
                            });
                        }
                    }
                    Some("function_call_output") | Some("custom_tool_call_output") => {
                        let call_id = item
                            .get("call_id")
                            .and_then(Value::as_str)
                            .map(str::to_owned);
                        let content = item
                            .get("output")
                            .map(|o| normalize_responses_content(o, false))
                            .unwrap_or_else(|| Value::String(String::new()));
                        msgs.push(ChatMessage {
                            role: "tool".into(),
                            content: Some(content),
                            reasoning_content: None,
                            reasoning: None,
                            tool_calls: None,
                            tool_call_id: call_id,
                            id: None,
                            name: None,
                        });
                    }
                    _ => {
                        let raw_role = item.get("role").and_then(Value::as_str).unwrap_or("user");
                        let is_dev = raw_role == "developer";
                        let role = if is_dev { "system" } else { raw_role };
                        let content = item
                            .get("content")
                            .map(|c| normalize_responses_content(c, is_dev));
                        if role == "assistant" {
                            let rc = pending_reasoning.take();
                            if let Some(last) = msgs.last_mut().filter(|m| m.role == "assistant") {
                                append_assistant_content(&mut last.content, content);
                                if let Some(pr) = rc {
                                    match last.reasoning_content {
                                        Some(Value::String(ref mut s)) => {
                                            if !s.is_empty() {
                                                s.push('\n');
                                            }
                                            s.push_str(&pr);
                                        }
                                        _ => last.reasoning_content = Some(Value::String(pr)),
                                    }
                                }
                                continue;
                            }
                            msgs.push(ChatMessage {
                                role: "assistant".into(),
                                content,
                                reasoning_content: rc.map(Value::String),
                                reasoning: None,
                                tool_calls: None,
                                tool_call_id: None,
                                id: None,
                                name: None,
                            });
                        } else {
                            msgs.push(ChatMessage {
                                role: role.into(),
                                content,
                                reasoning_content: None,
                                reasoning: None,
                                tool_calls: None,
                                tool_call_id: None,
                                id: None,
                                name: None,
                            });
                        }
                    }
                }
            }
        }
        _ => {}
    }
    msgs
}

#[derive(Clone)]
struct ResponsesMeta {
    resp_id: String,
    created: u64,
    model_name: String,
    instructions: Option<String>,
    max_output_tokens: Option<usize>,
    parallel_tool_calls: bool,
    tool_choice: Value,
    reasoning_cfg: Option<Value>,
    store: bool,
    temperature: f32,
    top_p: f32,
    truncation: String,
    user: Option<String>,
    metadata: Value,
}

impl ResponsesMeta {
    fn build_response(
        &self,
        status: &str,
        output: Vec<Value>,
        output_text: &str,
        usage: Value,
    ) -> Value {
        let incomplete_details = if status == "incomplete" {
            json!({"reason": "max_output_tokens"})
        } else {
            Value::Null
        };
        json!({
            "id": self.resp_id,
            "object": "response",
            "created_at": self.created,
            "status": status,
            "error": Value::Null,
            "incomplete_details": incomplete_details,
            "instructions": self.instructions,
            "max_output_tokens": self.max_output_tokens,
            "model": self.model_name,
            "output": output,
            "output_text": output_text,
            "parallel_tool_calls": self.parallel_tool_calls,
            "previous_response_id": Value::Null,
            "reasoning": self.reasoning_cfg,
            "store": self.store,
            "temperature": self.temperature,
            "text": {"format": {"type": "text"}},
            "tool_choice": self.tool_choice,
            "tools": [],
            "top_p": self.top_p,
            "truncation": self.truncation,
            "usage": usage,
            "user": self.user,
            "metadata": self.metadata
        })
    }
}

fn build_reasoning_item(
    id: &str,
    text: &str,
    status: &str,
    wants_summary: bool,
    include_encrypted: bool,
) -> Value {
    let summary = if wants_summary {
        json!([{"type": "summary_text", "text": text}])
    } else {
        json!([])
    };
    let enc = if include_encrypted {
        Value::String(encode_reasoning_state(text))
    } else {
        Value::Null
    };
    json!({
        "id": id,
        "type": "reasoning",
        "status": status,
        "summary": summary,
        "content": [{"type": "reasoning_text", "text": text}],
        "encrypted_content": enc
    })
}

fn build_message_item(id: &str, text: &str, status: &str) -> Value {
    json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "status": status,
        "content": [{"type": "output_text", "text": text, "annotations": [], "logprobs": []}]
    })
}

fn build_responses_tool_item(call: &ParsedToolCall, custom_names: &HashSet<String>) -> Value {
    let call_id = format!("call_{}", &Uuid::new_v4().simple().to_string()[..24]);
    if custom_names.contains(&call.name) {
        let item_id = format!("ctc_{}", &Uuid::new_v4().simple().to_string()[..8]);
        let payload = decode_custom_tool_input(&call.arguments);
        json!({
            "id": item_id,
            "type": "custom_tool_call",
            "status": "completed",
            "call_id": call_id,
            "name": call.name,
            "input": payload
        })
    } else {
        let item_id = format!("fc_{}", &Uuid::new_v4().simple().to_string()[..8]);
        json!({
            "id": item_id,
            "type": "function_call",
            "status": "completed",
            "call_id": call_id,
            "name": call.name,
            "arguments": call.arguments
        })
    }
}

async fn responses_api(
    State(st): State<Arc<ServerState>>,
    Json(req): Json<ResponsesReq>,
) -> Response {
    let model_name = req
        .model
        .clone()
        .unwrap_or_else(|| st.served_model_name.clone());
    let resp_id = format!("resp_{}", Uuid::new_v4().simple());
    let created = unix_now();

    let (chat_tools, custom_names) = responses_tools_to_chat_tools(req.tools.as_deref());
    let tool_choice_none = req
        .tool_choice
        .as_ref()
        .and_then(Value::as_str)
        .map(|s| s == "none")
        .unwrap_or(false);
    let can_call_tools = !chat_tools.is_empty() && !tool_choice_none;
    let tools_slice = if chat_tools.is_empty() {
        None
    } else {
        Some(chat_tools.as_slice())
    };

    let messages = responses_input_to_messages(req.instructions.as_deref(), &req.input);
    let effort = req
        .reasoning
        .as_ref()
        .and_then(|r| r.get("effort").and_then(Value::as_str))
        .map(str::to_owned);
    let wants_summary = req
        .reasoning
        .as_ref()
        .and_then(|r| r.get("summary").and_then(Value::as_str))
        .map(|s| !s.is_empty() && s != "none")
        .unwrap_or(false);
    let include_encrypted = req
        .include
        .as_ref()
        .map(|v| v.iter().any(|s| s == "reasoning.encrypted_content"))
        .unwrap_or(false);

    let enable_thinking = match effort.as_deref() {
        Some("none") | Some("off") | Some("minimal") => Some(false),
        Some(_) => Some(true),
        None if req.reasoning.is_some() => Some(true),
        None => Some(false),
    };
    let opts = ChatTemplateOptions {
        add_generation_prompt: true,
        enable_thinking,
        reasoning_effort: effort,
        preserve_thinking: Some(true),
    };
    let (raw_ids, effective_effort) =
        match st.tokenizer.render_chat_tokens(&messages, tools_slice, &opts) {
            Ok(v) => v,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({"error": {"message": e.to_string(), "type": "invalid_request_error"}})),
                )
                    .into_response();
            }
        };

    let img_urls = extract_image_urls(&messages);
    let (prompt_tokens, radix_keys, positions_3d, vision_images) =
        match expand_vision_tokens(raw_ids, img_urls, st.tokenizer.image_pad_id(), st.tokenizer.is_muse_glimmer(), st.tokenizer.is_hy4_flash()).await {
            Ok(v) => v,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({"error": {"message": e.to_string(), "type": "invalid_request_error"}})),
                )
                    .into_response();
            }
        };

    let max_ctx = st.scheduler.max_kv_tokens.min(1_048_576) as usize;
    let rem_ctx = max_ctx.saturating_sub(prompt_tokens.len()).max(1);
    let max_tokens = req
        .max_output_tokens
        .unwrap_or_else(|| 32768.min(rem_ctx))
        .min(rem_ctx);
    let temp = req.temperature.unwrap_or(st.default_sampling.temperature);
    let top_p = req.top_p.unwrap_or(if temp <= 0.0 {
        1.0
    } else {
        st.default_sampling.top_p
    });
    let top_k = req.top_k.unwrap_or(if temp <= 0.0 {
        -1
    } else {
        st.default_sampling.top_k
    });

    let seed = req.seed.unwrap_or_else(|| {
        let u = Uuid::new_v4();
        u64::from_le_bytes(u.as_bytes()[..8].try_into().unwrap())
    });

    let meta = ResponsesMeta {
        resp_id: resp_id.clone(),
        created,
        model_name,
        instructions: req.instructions.clone(),
        max_output_tokens: req.max_output_tokens,
        parallel_tool_calls: req.parallel_tool_calls.unwrap_or(true),
        tool_choice: req
            .tool_choice
            .clone()
            .unwrap_or_else(|| Value::String("auto".into())),
        reasoning_cfg: req.reasoning.clone(),
        store: req.store.unwrap_or(false),
        temperature: temp,
        top_p,
        truncation: req
            .truncation
            .clone()
            .unwrap_or_else(|| "disabled".into()),
        user: req.user.clone(),
        metadata: req.metadata.clone().unwrap_or_else(|| json!({})),
    };

    let gen_req = GenerationRequest {
        req_id: resp_id.clone(),
        prompt_tokens,
        radix_keys,
        positions_3d,
        vision_images,
        max_tokens,
        sampling: MagnonSamplingParams {
            temperature: temp,
            top_p,
            top_k,
            seed,
            return_logprobs: 0,
            top_logprobs_num: 0,
            ignore_eos: 0,
        },
        stop_token_ids: Vec::new(),
    };
    let rx = match st.scheduler.submit(gen_req) {
        Ok(r) => r,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": {"message": e.to_string()}})),
            )
                .into_response();
        }
    };

    let thinking_enabled = effective_effort != "off" && effective_effort != "no_think";
    if req.stream.unwrap_or(false) {
        let tok = st.tokenizer.clone();
        let (sse_tx, sse_rx) =
            tokio::sync::mpsc::channel::<Result<Event, Infallible>>(SSE_CHANNEL_CAP);
        tokio::spawn(async move {
            let mut rx = rx;
            let mut seq: u64 = 0;
            let mut out_events: Vec<Event> = Vec::with_capacity(16);

            let push_ev = |out: &mut Vec<Event>, seq: &mut u64, ev_type: &str, mut payload: Value| {
                if let Some(m) = payload.as_object_mut() {
                    m.insert("type".into(), Value::String(ev_type.to_owned()));
                    m.insert("sequence_number".into(), json!(*seq));
                }
                *seq += 1;
                out.push(Event::default().event(ev_type).data(payload.to_string()));
            };

            // 1. response.created & response.in_progress
            let init_resp = meta.build_response("in_progress", Vec::new(), "", Value::Null);
            push_ev(&mut out_events, &mut seq, "response.created", json!({"response": init_resp}));
            push_ev(&mut out_events, &mut seq, "response.in_progress", json!({"response": init_resp}));
            if !flush_sse_events(&sse_tx, &mut out_events).await {
                return;
            }

            let mut dec = IncrementalDecoder::new();
            let mut rparser = tok.new_reasoning_parser(thinking_enabled);
            let mut tparser = tok.new_tool_parser(
                can_call_tools,
                if chat_tools.is_empty() {
                    None
                } else {
                    Some(chat_tools.as_slice())
                },
            );

            let mut completed_items: Vec<Value> = Vec::new();
            let mut full_output_text = String::new();
            let mut reasoning_open: Option<(String, usize, String)> = None; // (id, output_index, text)
            let mut message_open: Option<(String, usize, String)> = None;   // (id, output_index, text)
            let mut reasoning_tokens: usize = 0;
            let mut pt = 0usize;
            let mut cached = 0usize;
            let mut ct = 0usize;
            let mut final_status = "completed";

            let close_reasoning =
                |out: &mut Vec<Event>,
                 seq: &mut u64,
                 reasoning_open: &mut Option<(String, usize, String)>,
                 completed_items: &mut Vec<Value>,
                 item_status: &str| {
                    let Some((rs_id, out_idx, rs_text)) = reasoning_open.take() else {
                        return;
                    };
                    if wants_summary {
                        push_ev(
                            out,
                            seq,
                            "response.reasoning_summary_text.done",
                            json!({
                                "item_id": rs_id,
                                "output_index": out_idx,
                                "summary_index": 0,
                                "text": rs_text
                            }),
                        );
                        push_ev(
                            out,
                            seq,
                            "response.reasoning_summary_part.done",
                            json!({
                                "item_id": rs_id,
                                "output_index": out_idx,
                                "summary_index": 0,
                                "part": {"type": "summary_text", "text": rs_text}
                            }),
                        );
                    } else {
                        push_ev(
                            out,
                            seq,
                            "response.reasoning_text.done",
                            json!({
                                "item_id": rs_id,
                                "output_index": out_idx,
                                "content_index": 0,
                                "text": rs_text
                            }),
                        );
                        push_ev(
                            out,
                            seq,
                            "response.content_part.done",
                            json!({
                                "item_id": rs_id,
                                "output_index": out_idx,
                                "content_index": 0,
                                "part": {"type": "reasoning_text", "text": rs_text}
                            }),
                        );
                    }
                    let done_item = build_reasoning_item(
                        &rs_id,
                        &rs_text,
                        item_status,
                        wants_summary,
                        include_encrypted,
                    );
                    push_ev(
                        out,
                        seq,
                        "response.output_item.done",
                        json!({"output_index": out_idx, "item": done_item}),
                    );
                    completed_items.push(done_item);
                };

            let close_message =
                |out: &mut Vec<Event>,
                 seq: &mut u64,
                 message_open: &mut Option<(String, usize, String)>,
                 completed_items: &mut Vec<Value>,
                 item_status: &str| {
                    let Some((msg_id, out_idx, msg_text)) = message_open.take() else {
                        return;
                    };
                    push_ev(
                        out,
                        seq,
                        "response.output_text.done",
                        json!({
                            "item_id": msg_id,
                            "output_index": out_idx,
                            "content_index": 0,
                            "text": msg_text,
                            "logprobs": []
                        }),
                    );
                    push_ev(
                        out,
                        seq,
                        "response.content_part.done",
                        json!({
                            "item_id": msg_id,
                            "output_index": out_idx,
                            "content_index": 0,
                            "part": {"type": "output_text", "text": msg_text, "annotations": [], "logprobs": []}
                        }),
                    );
                    let done_item = build_message_item(&msg_id, &msg_text, item_status);
                    push_ev(
                        out,
                        seq,
                        "response.output_item.done",
                        json!({"output_index": out_idx, "item": done_item}),
                    );
                    completed_items.push(done_item);
                };

            let emit_tool_item =
                |out: &mut Vec<Event>,
                 seq: &mut u64,
                 completed_items: &mut Vec<Value>,
                 call: &ParsedToolCall| {
                    let out_idx = completed_items.len();
                    let call_id = format!("call_{}", &Uuid::new_v4().simple().to_string()[..24]);
                    if custom_names.contains(&call.name) {
                        let item_id = format!("ctc_{}", &Uuid::new_v4().simple().to_string()[..8]);
                        let payload = decode_custom_tool_input(&call.arguments);
                        let added = json!({
                            "id": item_id,
                            "type": "custom_tool_call",
                            "status": "in_progress",
                            "call_id": call_id,
                            "name": call.name,
                            "input": ""
                        });
                        push_ev(
                            out,
                            seq,
                            "response.output_item.added",
                            json!({"output_index": out_idx, "item": added}),
                        );
                        if !payload.is_empty() {
                            push_ev(
                                out,
                                seq,
                                "response.custom_tool_call_input.delta",
                                json!({"item_id": item_id, "output_index": out_idx, "delta": payload}),
                            );
                        }
                        push_ev(
                            out,
                            seq,
                            "response.custom_tool_call_input.done",
                            json!({"item_id": item_id, "output_index": out_idx, "input": payload}),
                        );
                        let done = json!({
                            "id": item_id,
                            "type": "custom_tool_call",
                            "status": "completed",
                            "call_id": call_id,
                            "name": call.name,
                            "input": payload
                        });
                        push_ev(
                            out,
                            seq,
                            "response.output_item.done",
                            json!({"output_index": out_idx, "item": done}),
                        );
                        completed_items.push(done);
                    } else {
                        let item_id = format!("fc_{}", &Uuid::new_v4().simple().to_string()[..8]);
                        let added = json!({
                            "id": item_id,
                            "type": "function_call",
                            "status": "in_progress",
                            "call_id": call_id,
                            "name": call.name,
                            "arguments": ""
                        });
                        push_ev(
                            out,
                            seq,
                            "response.output_item.added",
                            json!({"output_index": out_idx, "item": added}),
                        );
                        if !call.arguments.is_empty() {
                            push_ev(
                                out,
                                seq,
                                "response.function_call_arguments.delta",
                                json!({"item_id": item_id, "output_index": out_idx, "delta": call.arguments}),
                            );
                        }
                        push_ev(
                            out,
                            seq,
                            "response.function_call_arguments.done",
                            json!({"item_id": item_id, "output_index": out_idx, "name": call.name, "arguments": call.arguments}),
                        );
                        let done = json!({
                            "id": item_id,
                            "type": "function_call",
                            "status": "completed",
                            "call_id": call_id,
                            "name": call.name,
                            "arguments": call.arguments
                        });
                        push_ev(
                            out,
                            seq,
                            "response.output_item.done",
                            json!({"output_index": out_idx, "item": done}),
                        );
                        completed_items.push(done);
                    }
                };

            let push_reasoning_text =
                |out: &mut Vec<Event>,
                 rtxt: &str,
                 reasoning_open: &mut Option<(String, usize, String)>,
                 completed_items: &Vec<Value>,
                 seq: &mut u64| {
                    if rtxt.is_empty() {
                        return;
                    }
                    if reasoning_open.is_none() {
                        let rs_id = format!("rs_{}", Uuid::new_v4().simple());
                        let out_idx = completed_items.len();
                        let added = json!({
                            "id": rs_id,
                            "type": "reasoning",
                            "status": "in_progress",
                            "summary": [],
                            "content": [],
                            "encrypted_content": Value::Null
                        });
                        push_ev(
                            out,
                            seq,
                            "response.output_item.added",
                            json!({"output_index": out_idx, "item": added}),
                        );
                        if wants_summary {
                            push_ev(
                                out,
                                seq,
                                "response.reasoning_summary_part.added",
                                json!({
                                    "item_id": rs_id,
                                    "output_index": out_idx,
                                    "summary_index": 0,
                                    "part": {"type": "summary_text", "text": ""}
                                }),
                            );
                        } else {
                            push_ev(
                                out,
                                seq,
                                "response.content_part.added",
                                json!({
                                    "item_id": rs_id,
                                    "output_index": out_idx,
                                    "content_index": 0,
                                    "part": {"type": "reasoning_text", "text": ""}
                                }),
                            );
                        }
                        *reasoning_open = Some((rs_id, out_idx, String::new()));
                    }
                    if let Some((rs_id, out_idx, rs_acc)) = reasoning_open.as_mut() {
                        rs_acc.push_str(rtxt);
                        if wants_summary {
                            push_ev(
                                out,
                                seq,
                                "response.reasoning_summary_text.delta",
                                json!({
                                    "item_id": rs_id,
                                    "output_index": *out_idx,
                                    "summary_index": 0,
                                    "delta": rtxt
                                }),
                            );
                        } else {
                            push_ev(
                                out,
                                seq,
                                "response.reasoning_text.delta",
                                json!({
                                    "item_id": rs_id,
                                    "output_index": *out_idx,
                                    "content_index": 0,
                                    "delta": rtxt
                                }),
                            );
                        }
                    }
                };

            let push_normal_and_tools =
                |out: &mut Vec<Event>,
                 ntxt: &str,
                 calls: &[ParsedToolCall],
                 reasoning_open: &mut Option<(String, usize, String)>,
                 message_open: &mut Option<(String, usize, String)>,
                 completed_items: &mut Vec<Value>,
                 full_output_text: &mut String,
                 seq: &mut u64| {
                    let skip_blank_before_tool =
                        message_open.is_none() && !calls.is_empty() && ntxt.trim().is_empty();
                    if !ntxt.is_empty() && !skip_blank_before_tool {
                        close_reasoning(out, seq, reasoning_open, completed_items, "completed");
                        if message_open.is_none() {
                            let msg_id = format!("msg_{}", Uuid::new_v4().simple());
                            let out_idx = completed_items.len();
                            let added = json!({
                                "id": msg_id,
                                "type": "message",
                                "role": "assistant",
                                "status": "in_progress",
                                "content": []
                            });
                            push_ev(
                                out,
                                seq,
                                "response.output_item.added",
                                json!({"output_index": out_idx, "item": added}),
                            );
                            push_ev(
                                out,
                                seq,
                                "response.content_part.added",
                                json!({
                                    "item_id": msg_id,
                                    "output_index": out_idx,
                                    "content_index": 0,
                                    "part": {"type": "output_text", "text": "", "annotations": [], "logprobs": []}
                                }),
                            );
                            *message_open = Some((msg_id, out_idx, String::new()));
                        }
                        if let Some((msg_id, out_idx, msg_acc)) = message_open.as_mut() {
                            msg_acc.push_str(ntxt);
                            full_output_text.push_str(ntxt);
                            push_ev(
                                out,
                                seq,
                                "response.output_text.delta",
                                json!({
                                    "item_id": msg_id,
                                    "output_index": *out_idx,
                                    "content_index": 0,
                                    "delta": ntxt,
                                    "logprobs": []
                                }),
                            );
                        }
                    }
                    for call in calls {
                        close_reasoning(out, seq, reasoning_open, completed_items, "completed");
                        close_message(out, seq, message_open, completed_items, "completed");
                        emit_tool_item(out, seq, completed_items, call);
                    }
                };

            let mut pending_ev: Option<StreamEvent> = None;
            loop {
                let ev = match pending_ev.take() {
                    Some(e) => e,
                    None => match rx.recv().await {
                        Some(e) => e,
                        None => break,
                    },
                };
                match ev {
                    StreamEvent::Token { token_id, .. } => {
                        let mut piece = dec.push(&tok, token_id);
                        let mut batched = 1usize;
                        while batched < MAX_COALESCE_TOKENS {
                            match rx.try_recv() {
                                Ok(StreamEvent::Token { token_id: nxt, .. }) => {
                                    piece.push_str(&dec.push(&tok, nxt));
                                    batched += 1;
                                }
                                Ok(other) => {
                                    pending_ev = Some(other);
                                    break;
                                }
                                Err(_) => break,
                            }
                        }
                        if piece.is_empty() {
                            continue;
                        }
                        let parsed = rparser.push(&piece);
                        if !parsed.reasoning_text.is_empty() {
                            if parsed.normal_text.is_empty() {
                                reasoning_tokens += batched;
                            } else {
                                reasoning_tokens +=
                                    tok.encode(&parsed.reasoning_text, false).len().max(1);
                            }
                            push_reasoning_text(
                                &mut out_events,
                                &parsed.reasoning_text,
                                &mut reasoning_open,
                                &completed_items,
                                &mut seq,
                            );
                        }
                        if !parsed.normal_text.is_empty() {
                            // Strip leading newline right after `</think>` when message hasn't opened yet
                            let norm_in = if reasoning_open.is_some() && message_open.is_none() {
                                parsed.normal_text.trim_start_matches('\n')
                            } else {
                                parsed.normal_text.as_str()
                            };
                            if !norm_in.is_empty() {
                                let td = tparser.push(norm_in);
                                push_normal_and_tools(
                                    &mut out_events,
                                    &td.normal_text,
                                    &td.tool_calls,
                                    &mut reasoning_open,
                                    &mut message_open,
                                    &mut completed_items,
                                    &mut full_output_text,
                                    &mut seq,
                                );
                            }
                        }
                        if !flush_sse_events(&sse_tx, &mut out_events).await {
                            return;
                        }
                    }
                    StreamEvent::Done {
                        finish_reason,
                        prompt_tokens,
                        cached_tokens,
                        completion_tokens,
                    } => {
                        pt = prompt_tokens;
                        cached = cached_tokens;
                        ct = completion_tokens;
                        if finish_reason == FinishReason::Length {
                            final_status = "incomplete";
                        }
                        break;
                    }
                    StreamEvent::Error(m) => {
                        let err_resp = meta.build_response("failed", completed_items, &full_output_text, Value::Null);
                        push_ev(
                            &mut out_events,
                            &mut seq,
                            "response.failed",
                            json!({"response": err_resp, "error": {"code": "server_error", "message": m}}),
                        );
                        let _ = flush_sse_events(&sse_tx, &mut out_events).await;
                        return;
                    }
                }
            }

            // Flush trailing UTF-8, reasoning, and tool buffers
            let tail = dec.flush(&tok);
            let d1 = if !tail.is_empty() {
                rparser.push(&tail)
            } else {
                Default::default()
            };
            let d2 = rparser.flush();
            let rem_r = format!("{}{}", d1.reasoning_text, d2.reasoning_text);
            let rem_n = format!("{}{}", d1.normal_text, d2.normal_text);
            if !rem_r.is_empty() {
                push_reasoning_text(
                    &mut out_events,
                    &rem_r,
                    &mut reasoning_open,
                    &completed_items,
                    &mut seq,
                );
            }
            let mut td_rem = if !rem_n.is_empty() {
                tparser.push(&rem_n)
            } else {
                Default::default()
            };
            let td_fl = tparser.flush();
            td_rem.normal_text.push_str(&td_fl.normal_text);
            td_rem.tool_calls.extend(td_fl.tool_calls);
            if !td_rem.normal_text.is_empty() || !td_rem.tool_calls.is_empty() {
                let norm_tail = if message_open.is_none() && completed_items.is_empty() && reasoning_open.is_some() {
                    td_rem.normal_text.trim_start_matches('\n')
                } else {
                    td_rem.normal_text.as_str()
                };
                push_normal_and_tools(
                    &mut out_events,
                    norm_tail,
                    &td_rem.tool_calls,
                    &mut reasoning_open,
                    &mut message_open,
                    &mut completed_items,
                    &mut full_output_text,
                    &mut seq,
                );
            }

            // Close any still-open item
            close_reasoning(&mut out_events, &mut seq, &mut reasoning_open, &mut completed_items, final_status);
            close_message(&mut out_events, &mut seq, &mut message_open, &mut completed_items, final_status);

            let usage = json!({
                "input_tokens": pt,
                "output_tokens": ct,
                "total_tokens": pt + ct,
                "input_tokens_details": {
                    "cached_tokens": cached
                },
                "output_tokens_details": {
                    "reasoning_tokens": reasoning_tokens.min(ct)
                }
            });
            let final_resp = meta.build_response(final_status, completed_items, &full_output_text, usage);
            let terminal_ev = if final_status == "incomplete" {
                "response.incomplete"
            } else {
                "response.completed"
            };
            push_ev(&mut out_events, &mut seq, terminal_ev, json!({"response": final_resp}));
            let _ = flush_sse_events(&sse_tx, &mut out_events).await;
        });
        let stream = tokio_stream::wrappers::ReceiverStream::new(sse_rx);
        return Sse::new(stream).into_response();
    }

    // Non-streaming /v1/responses
    let mut rx = rx;
    let mut gen_ids = Vec::new();
    let mut pt = 0usize;
    let mut cached = 0usize;
    let mut ct = 0usize;
    let mut final_status = "completed";
    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::Token { token_id, .. } => gen_ids.push(token_id),
            StreamEvent::Done {
                finish_reason,
                prompt_tokens,
                cached_tokens,
                completion_tokens,
            } => {
                pt = prompt_tokens;
                cached = cached_tokens;
                ct = completion_tokens;
                if finish_reason == FinishReason::Length {
                    final_status = "incomplete";
                }
                break;
            }
            StreamEvent::Error(m) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({"error": {"message": m}})),
                )
                    .into_response();
            }
        }
    }
    let raw_text = st.tokenizer.decode(&gen_ids, false);
    let (reasoning_opt, after_think) = if thinking_enabled || st.tokenizer.is_muse_glimmer() {
        let mut rp = st.tokenizer.new_reasoning_parser(thinking_enabled);
        let d1 = rp.push(&raw_text);
        let d2 = rp.flush();
        let r = format!("{}{}", d1.reasoning_text, d2.reasoning_text);
        let n = format!("{}{}", d1.normal_text, d2.normal_text);
        (if r.is_empty() { None } else { Some(r) }, n)
    } else {
        (None, raw_text)
    };
    let (content_str, tool_calls) = if can_call_tools
        || after_think.contains("<tool_call>")
        || after_think.contains("<atem:function_calls>")
    {
        st.tokenizer.parse_tool_calls_with_schemas(
            &after_think,
            if chat_tools.is_empty() {
                None
            } else {
                Some(chat_tools.as_slice())
            },
        )
    } else {
        (after_think, Vec::new())
    };

    let mut output_items: Vec<Value> = Vec::new();
    if let Some(ref rtxt) = reasoning_opt {
        let rs_id = format!("rs_{}", Uuid::new_v4().simple());
        output_items.push(build_reasoning_item(
            &rs_id,
            rtxt,
            final_status,
            wants_summary,
            include_encrypted,
        ));
    }
    let clean_content = if reasoning_opt.is_some() {
        content_str.trim_start_matches('\n')
    } else {
        content_str.as_str()
    };
    if !clean_content.is_empty() || tool_calls.is_empty() {
        let msg_id = format!("msg_{}", Uuid::new_v4().simple());
        output_items.push(build_message_item(&msg_id, clean_content, final_status));
    }
    for call in &tool_calls {
        output_items.push(build_responses_tool_item(call, &custom_names));
    }

    let reasoning_toks = reasoning_opt
        .as_ref()
        .map(|r| st.tokenizer.encode(r, false).len().min(ct))
        .unwrap_or(0);
    let usage = json!({
        "input_tokens": pt,
        "output_tokens": ct,
        "total_tokens": pt + ct,
        "input_tokens_details": {
            "cached_tokens": cached
        },
        "output_tokens_details": {
            "reasoning_tokens": reasoning_toks
        }
    });

    Json(meta.build_response(final_status, output_items, clean_content, usage)).into_response()
}

// ----------------------------------------------------------------------------
// POST /generate (SGLang Native Endpoint for audit_v27_lossless.py & benches!)
// ----------------------------------------------------------------------------
#[derive(Debug, Deserialize)]
struct NativeGenerateReq {
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    input_ids: Option<Vec<u32>>,
    #[serde(default)]
    sampling_params: Option<Value>,
    #[serde(default)]
    return_logprob: Option<bool>,
    #[serde(default)]
    top_logprobs_num: Option<i32>,
}

async fn native_generate(
    State(st): State<Arc<ServerState>>,
    Json(req): Json<NativeGenerateReq>,
) -> Response {
    let t0 = Instant::now();
    let req_id = format!("gen-{}", Uuid::new_v4().simple());

    let prompt_tokens = if let Some(ids) = req.input_ids {
        ids
    } else if let Some(ref txt) = req.text {
        st.tokenizer.encode(txt, true)
    } else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "missing text or input_ids"})),
        )
            .into_response();
    };

    let sp = req.sampling_params.unwrap_or_else(|| json!({}));
    let max_new = sp
        .get("max_new_tokens")
        .or_else(|| sp.get("max_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(128) as usize;
    let temp = sp.get("temperature").and_then(Value::as_f64).unwrap_or(0.0) as f32;
    let top_p = sp.get("top_p").and_then(Value::as_f64).unwrap_or(1.0) as f32;
    let top_k = sp.get("top_k").and_then(Value::as_i64).unwrap_or(-1) as i32;
    let ignore_eos = sp.get("ignore_eos").and_then(Value::as_bool).unwrap_or(false);
    let stops = parse_stop_strings(&sp.get("stop").cloned());
    let stop_ids: Vec<u32> = sp
        .get("stop_token_ids")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(|x| x.as_u64().map(|v| v as u32)).collect())
        .unwrap_or_default();
    let seed = sp.get("seed").and_then(Value::as_u64).unwrap_or_else(|| {
        let u = Uuid::new_v4();
        u64::from_le_bytes(u.as_bytes()[..8].try_into().unwrap())
    });

    let ret_lp = req.return_logprob.unwrap_or(false);
    let top_lp_n = req.top_logprobs_num.unwrap_or(if ret_lp { 5 } else { 0 }).clamp(0, 16);

    let gen_req = GenerationRequest {
        req_id: req_id.clone(),
        prompt_tokens,
        radix_keys: None,
        positions_3d: None,
        vision_images: Vec::new(),
        max_tokens: max_new,
        sampling: MagnonSamplingParams {
            temperature: temp,
            top_p,
            top_k,
            seed,
            return_logprobs: if ret_lp { 1 } else { 0 },
            top_logprobs_num: top_lp_n,
            ignore_eos: if ignore_eos { 1 } else { 0 },
        },
        stop_token_ids: stop_ids,
    };

    let mut rx = match st.scheduler.submit(gen_req) {
        Ok(r) => r,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": e.to_string()})),
            )
                .into_response();
        }
    };

    let mut gen_ids = Vec::new();
    let mut out_lps = Vec::new();
    let mut out_top_lps = Vec::new();
    let mut fr = FinishReason::Length;
    let mut pt = 0usize;
    let mut ct = 0usize;
    let mut comp = 0usize;

    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::Token {
                token_id,
                logprob,
                top_logprobs,
            } => {
                gen_ids.push(token_id);
                if ret_lp {
                    out_lps.push(json!([logprob, token_id, Value::Null]));
                    let tops: Vec<Value> = top_logprobs
                        .unwrap_or_default()
                        .into_iter()
                        .map(|(id, lp)| json!([lp, id, Value::Null]))
                        .collect();
                    out_top_lps.push(Value::Array(tops));
                }
            }
            StreamEvent::Done {
                finish_reason,
                prompt_tokens,
                cached_tokens,
                completion_tokens,
            } => {
                fr = finish_reason;
                pt = prompt_tokens;
                ct = cached_tokens;
                comp = completion_tokens;
                break;
            }
            StreamEvent::Error(msg) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({"error": msg})),
                )
                    .into_response();
            }
        }
    }

    let mut text = st.tokenizer.decode(&gen_ids, true);
    if let Some((cut, _)) = truncate_at_stop(&text, &stops) {
        text = cut;
        fr = FinishReason::Stop;
    }

    let mut meta = json!({
        "id": req_id,
        "finish_reason": {"type": fr.as_str()},
        "prompt_tokens": pt,
        "completion_tokens": comp,
        "cached_tokens": ct,
        "e2e_latency": t0.elapsed().as_secs_f64()
    });
    if ret_lp {
        meta["output_token_logprobs"] = Value::Array(out_lps);
        meta["output_top_logprobs"] = Value::Array(out_top_lps);
    }

    Json(json!({
        "text": text,
        "output_ids": gen_ids,
        "meta_info": meta
    }))
    .into_response()
}

// ----------------------------------------------------------------------------
// POST /v1/messages & POST /v1/messages/count_tokens
// Full Anthropic Messages API (Streaming SSE + Non-Streaming, Claude Code / SDK / SGLang compatible)
// ----------------------------------------------------------------------------
#[derive(Debug, Deserialize)]
struct AnthropicMessagesReq {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<Value>,
    #[serde(default)]
    system: Option<Value>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<i32>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    thinking: Option<Value>,
    #[serde(default)]
    #[allow(dead_code)]
    metadata: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct AnthropicCountTokensReq {
    #[serde(default)]
    #[allow(dead_code)]
    model: Option<String>,
    messages: Vec<Value>,
    #[serde(default)]
    system: Option<Value>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    thinking: Option<Value>,
}

fn anthropic_error(status: StatusCode, err_type: &str, msg: impl Into<String>) -> Response {
    (
        status,
        Json(json!({
            "type": "error",
            "error": {
                "type": err_type,
                "message": msg.into()
            }
        })),
    )
        .into_response()
}

fn anthropic_image_block_to_part(block: &Value) -> Option<Value> {
    let src = block.get("source")?;
    let stype = src.get("type").and_then(Value::as_str).unwrap_or("");
    match stype {
        "base64" => {
            let media = src
                .get("media_type")
                .and_then(Value::as_str)
                .unwrap_or("image/png");
            let data = src.get("data").and_then(Value::as_str)?;
            Some(json!({
                "type": "image_url",
                "image_url": {"url": format!("data:{media};base64,{data}")}
            }))
        }
        "url" => {
            let url = src.get("url").and_then(Value::as_str)?;
            Some(json!({
                "type": "image_url",
                "image_url": {"url": url}
            }))
        }
        _ => None,
    }
}

fn anthropic_tool_result_content(content_val: Option<&Value>) -> Value {
    let Some(v) = content_val else {
        return Value::String(String::new());
    };
    match v {
        Value::String(s) => Value::String(s.clone()),
        Value::Array(arr) => {
            let mut has_image = false;
            let mut parts: Vec<Value> = Vec::with_capacity(arr.len());
            for item in arr {
                if let Some(s) = item.as_str() {
                    parts.push(json!({"type": "text", "text": s}));
                    continue;
                }
                let btype = item.get("type").and_then(Value::as_str).unwrap_or("");
                match btype {
                    "text" => {
                        if let Some(t) = item.get("text").and_then(Value::as_str) {
                            parts.push(json!({"type": "text", "text": t}));
                        }
                    }
                    "image" => {
                        if let Some(img) = anthropic_image_block_to_part(item) {
                            has_image = true;
                            parts.push(img);
                        }
                    }
                    "search_result" => {
                        let title = item.get("title").and_then(Value::as_str).unwrap_or("");
                        let source = item.get("source").and_then(Value::as_str).unwrap_or("");
                        let mut body = String::new();
                        if let Some(sub) = item.get("content").and_then(Value::as_array) {
                            for s in sub {
                                if let Some(t) = s.get("text").and_then(Value::as_str) {
                                    if !body.is_empty() {
                                        body.push('\n');
                                    }
                                    body.push_str(t);
                                }
                            }
                        }
                        let formatted = format!("[{title}] ({source})\n{body}");
                        parts.push(json!({"type": "text", "text": formatted}));
                    }
                    "tool_reference" => {
                        let name = item.get("tool_name").and_then(Value::as_str).unwrap_or("");
                        parts.push(json!({"type": "text", "text": format!("Tool reference: {name}")}));
                    }
                    _ => {
                        if let Some(t) = item.get("text").and_then(Value::as_str) {
                            parts.push(json!({"type": "text", "text": t}));
                        }
                    }
                }
            }
            if !has_image {
                let mut joined = String::new();
                for p in &parts {
                    if let Some(t) = p.get("text").and_then(Value::as_str) {
                        if !joined.is_empty() && !t.is_empty() {
                            joined.push('\n');
                        }
                        joined.push_str(t);
                    }
                }
                Value::String(joined)
            } else {
                Value::Array(parts)
            }
        }
        other => Value::String(other.to_string()),
    }
}

fn anthropic_extract_system(system: Option<&Value>) -> Option<String> {
    let v = system?;
    match v {
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(s.clone())
            }
        }
        Value::Array(arr) => {
            let mut texts = Vec::new();
            for blk in arr {
                if blk.get("type").and_then(Value::as_str) == Some("text") {
                    if let Some(t) = blk.get("text").and_then(Value::as_str) {
                        if !t.is_empty() {
                            texts.push(t);
                        }
                    }
                } else if let Some(s) = blk.as_str() {
                    if !s.is_empty() {
                        texts.push(s);
                    }
                }
            }
            if texts.is_empty() {
                None
            } else {
                Some(texts.join("\n\n"))
            }
        }
        _ => None,
    }
}

fn anthropic_to_chat_messages(
    system: Option<&Value>,
    messages: &[Value],
) -> Result<Vec<ChatMessage>, String> {
    let mut out = Vec::with_capacity(messages.len() + 1);
    if let Some(sys) = anthropic_extract_system(system) {
        out.push(ChatMessage {
            role: "system".into(),
            content: Some(Value::String(sys)),
            reasoning_content: None,
            reasoning: None,
            tool_calls: None,
            tool_call_id: None,
            id: None,
            name: None,
        });
    }

    for msg in messages {
        let role = msg
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| "each message must have a string 'role'".to_owned())?;
        let content = msg.get("content");

        match role {
            "user" => match content {
                Some(Value::String(s)) => {
                    out.push(ChatMessage {
                        role: "user".into(),
                        content: Some(Value::String(s.clone())),
                        reasoning_content: None,
                        reasoning: None,
                        tool_calls: None,
                        tool_call_id: None,
                        id: None,
                        name: None,
                    });
                }
                Some(Value::Array(blocks)) => {
                    let mut tool_msgs: Vec<ChatMessage> = Vec::new();
                    let mut user_parts: Vec<Value> = Vec::new();
                    let mut has_image = false;
                    for blk in blocks {
                        if let Some(s) = blk.as_str() {
                            user_parts.push(json!({"type": "text", "text": s}));
                            continue;
                        }
                        let btype = blk.get("type").and_then(Value::as_str).unwrap_or("");
                        match btype {
                            "tool_result" => {
                                let tid = blk
                                    .get("tool_use_id")
                                    .and_then(Value::as_str)
                                    .map(str::to_owned);
                                let mut tc = anthropic_tool_result_content(blk.get("content"));
                                if blk.get("is_error").and_then(Value::as_bool) == Some(true) {
                                    if let Value::String(ref mut s) = tc {
                                        if !s.starts_with("Error:") {
                                            *s = format!("Error: {s}");
                                        }
                                    }
                                }
                                tool_msgs.push(ChatMessage {
                                    role: "tool".into(),
                                    content: Some(tc),
                                    reasoning_content: None,
                                    reasoning: None,
                                    tool_calls: None,
                                    tool_call_id: tid,
                                    id: None,
                                    name: None,
                                });
                            }
                            "image" => {
                                if let Some(img) = anthropic_image_block_to_part(blk) {
                                    has_image = true;
                                    user_parts.push(img);
                                }
                            }
                            "text" => {
                                if let Some(t) = blk.get("text").and_then(Value::as_str) {
                                    user_parts.push(json!({"type": "text", "text": t}));
                                }
                            }
                            _ => {
                                if let Some(t) = blk.get("text").and_then(Value::as_str) {
                                    user_parts.push(json!({"type": "text", "text": t}));
                                }
                            }
                        }
                    }
                    out.extend(tool_msgs);
                    if !user_parts.is_empty() || out.is_empty() {
                        let cval = if !has_image {
                            let mut joined = String::new();
                            for p in &user_parts {
                                if let Some(t) = p.get("text").and_then(Value::as_str) {
                                    if !joined.is_empty() && !t.is_empty() {
                                        joined.push('\n');
                                    }
                                    joined.push_str(t);
                                }
                            }
                            Value::String(joined)
                        } else {
                            Value::Array(user_parts)
                        };
                        if !matches!(&cval, Value::String(s) if s.is_empty()) || blocks.is_empty() {
                            out.push(ChatMessage {
                                role: "user".into(),
                                content: Some(cval),
                                reasoning_content: None,
                                reasoning: None,
                                tool_calls: None,
                                tool_call_id: None,
                                id: None,
                                name: None,
                            });
                        }
                    }
                }
                _ => {
                    out.push(ChatMessage {
                        role: "user".into(),
                        content: Some(Value::String(String::new())),
                        reasoning_content: None,
                        reasoning: None,
                        tool_calls: None,
                        tool_call_id: None,
                        id: None,
                        name: None,
                    });
                }
            },
            "assistant" => match content {
                Some(Value::String(s)) => {
                    out.push(ChatMessage {
                        role: "assistant".into(),
                        content: Some(Value::String(s.clone())),
                        reasoning_content: None,
                        reasoning: None,
                        tool_calls: None,
                        tool_call_id: None,
                        id: None,
                        name: None,
                    });
                }
                Some(Value::Array(blocks)) => {
                    let mut texts: Vec<String> = Vec::new();
                    let mut thinkings: Vec<String> = Vec::new();
                    let mut tcalls: Vec<Value> = Vec::new();
                    for blk in blocks {
                        let btype = blk.get("type").and_then(Value::as_str).unwrap_or("");
                        match btype {
                            "thinking" => {
                                if let Some(t) = blk.get("thinking").and_then(Value::as_str) {
                                    if !t.is_empty() {
                                        thinkings.push(t.to_owned());
                                    }
                                }
                            }
                            "redacted_thinking" => {
                                // Safely drop opaque encrypted thinking blocks in local history
                            }
                            "text" => {
                                if let Some(t) = blk.get("text").and_then(Value::as_str) {
                                    if !t.is_empty() {
                                        texts.push(t.to_owned());
                                    }
                                }
                            }
                            "tool_use" => {
                                let id = blk
                                    .get("id")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_owned();
                                let name = blk
                                    .get("name")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_owned();
                                let args = blk
                                    .get("input")
                                    .map(|v| {
                                        if let Some(s) = v.as_str() {
                                            s.to_owned()
                                        } else {
                                            v.to_string()
                                        }
                                    })
                                    .unwrap_or_else(|| "{}".to_owned());
                                tcalls.push(json!({
                                    "id": id,
                                    "type": "function",
                                    "function": {
                                        "name": name,
                                        "arguments": args
                                    }
                                }));
                            }
                            _ => {}
                        }
                    }
                    let rc = if thinkings.is_empty() {
                        None
                    } else {
                        Some(Value::String(thinkings.join("\n")))
                    };
                    let tc_opt = if tcalls.is_empty() {
                        None
                    } else {
                        Some(tcalls)
                    };
                    out.push(ChatMessage {
                        role: "assistant".into(),
                        content: Some(Value::String(texts.join(""))),
                        reasoning_content: rc,
                        reasoning: None,
                        tool_calls: tc_opt,
                        tool_call_id: None,
                        id: None,
                        name: None,
                    });
                }
                _ => {
                    out.push(ChatMessage {
                        role: "assistant".into(),
                        content: Some(Value::String(String::new())),
                        reasoning_content: None,
                        reasoning: None,
                        tool_calls: None,
                        tool_call_id: None,
                        id: None,
                        name: None,
                    });
                }
            },
            other => {
                return Err(format!("unsupported message role '{other}'"));
            }
        }
    }
    Ok(out)
}

fn anthropic_tools_to_chat_tools(
    tools: Option<&[Value]>,
    tool_choice: Option<&Value>,
) -> Result<(Vec<Value>, bool), String> {
    let mut chat_tools: Vec<Value> = Vec::new();
    if let Some(list) = tools {
        for t in list {
            let Some(obj) = t.as_object() else { continue };
            if obj.get("type").and_then(Value::as_str) == Some("function")
                && obj.contains_key("function")
            {
                chat_tools.push(t.clone());
                continue;
            }
            let Some(name) = obj.get("name").and_then(Value::as_str) else {
                continue;
            };
            let mut fn_obj = serde_json::Map::new();
            fn_obj.insert("name".into(), Value::String(name.to_owned()));
            if let Some(desc) = obj.get("description").and_then(Value::as_str) {
                fn_obj.insert("description".into(), Value::String(desc.to_owned()));
            }
            let params = obj
                .get("input_schema")
                .or_else(|| obj.get("parameters"))
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            fn_obj.insert("parameters".into(), params);
            chat_tools.push(json!({"type": "function", "function": Value::Object(fn_obj)}));
        }
    }

    let Some(tc) = tool_choice else {
        let can_call = !chat_tools.is_empty();
        return Ok((chat_tools, can_call));
    };
    let tc_type = tc.get("type").and_then(Value::as_str).unwrap_or("auto");
    match tc_type {
        "none" => Ok((Vec::new(), false)),
        "auto" => {
            let can_call = !chat_tools.is_empty();
            Ok((chat_tools, can_call))
        }
        "any" => {
            if chat_tools.is_empty() {
                return Err("tool_choice='any' requires at least one tool".to_owned());
            }
            Ok((chat_tools, true))
        }
        "tool" => {
            let target = tc
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| "tool_choice='tool' requires 'name'".to_owned())?;
            let filtered: Vec<Value> = chat_tools
                .into_iter()
                .filter(|t| {
                    t.get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str)
                        == Some(target)
                })
                .collect();
            if filtered.is_empty() {
                return Err(format!(
                    "tool_choice references tool '{target}' which is not defined in 'tools'"
                ));
            }
            Ok((filtered, true))
        }
        other => Err(format!("unsupported tool_choice.type '{other}'")),
    }
}

fn anthropic_thinking_enabled(thinking: Option<&Value>) -> Option<bool> {
    let Some(t) = thinking else {
        return Some(false);
    };
    match t.get("type").and_then(Value::as_str) {
        Some("disabled") => Some(false),
        Some("enabled") | Some("adaptive") => Some(true),
        _ => Some(false),
    }
}

fn anthropic_usage_json(
    prompt_tokens: usize,
    cached_tokens: usize,
    output_tokens: usize,
    include_input: bool,
) -> Value {
    let mut m = serde_json::Map::new();
    if include_input {
        m.insert(
            "input_tokens".into(),
            json!(prompt_tokens.saturating_sub(cached_tokens)),
        );
        if cached_tokens > 0 {
            m.insert("cache_read_input_tokens".into(), json!(cached_tokens));
        }
    }
    m.insert("output_tokens".into(), json!(output_tokens));
    Value::Object(m)
}

async fn anthropic_count_tokens(
    State(st): State<Arc<ServerState>>,
    Json(req): Json<AnthropicCountTokensReq>,
) -> Response {
    let messages = match anthropic_to_chat_messages(req.system.as_ref(), &req.messages) {
        Ok(m) => m,
        Err(e) => return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", e),
    };
    let (chat_tools, _) =
        match anthropic_tools_to_chat_tools(req.tools.as_deref(), req.tool_choice.as_ref()) {
            Ok(v) => v,
            Err(e) => return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", e),
        };
    let tools_slice = if chat_tools.is_empty() {
        None
    } else {
        Some(chat_tools.as_slice())
    };
    let opts = ChatTemplateOptions {
        add_generation_prompt: true,
        enable_thinking: anthropic_thinking_enabled(req.thinking.as_ref()),
        reasoning_effort: None,
        preserve_thinking: Some(true),
    };
    let (raw_ids, _) = match st.tokenizer.render_chat_tokens(&messages, tools_slice, &opts) {
        Ok(v) => v,
        Err(e) => {
            return anthropic_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                e.to_string(),
            );
        }
    };
    let img_urls = extract_image_urls(&messages);
    let (prompt_tokens, _, _, _) =
        match expand_vision_tokens(raw_ids, img_urls, st.tokenizer.image_pad_id(), st.tokenizer.is_muse_glimmer(), st.tokenizer.is_hy4_flash()).await {
        Ok(v) => v,
        Err(e) => {
            return anthropic_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                e.to_string(),
            );
        }
    };
    Json(json!({ "input_tokens": prompt_tokens.len() })).into_response()
}

async fn anthropic_messages(
    State(st): State<Arc<ServerState>>,
    Json(req): Json<AnthropicMessagesReq>,
) -> Response {
    if req.messages.is_empty() {
        return anthropic_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "messages: at least one message is required",
        );
    }
    let model_name = req
        .model
        .clone()
        .unwrap_or_else(|| st.served_model_name.clone());
    let msg_id = format!("msg_{}", Uuid::new_v4().simple());

    let messages = match anthropic_to_chat_messages(req.system.as_ref(), &req.messages) {
        Ok(m) => m,
        Err(e) => return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", e),
    };
    let (chat_tools, can_call_tools) =
        match anthropic_tools_to_chat_tools(req.tools.as_deref(), req.tool_choice.as_ref()) {
            Ok(v) => v,
            Err(e) => return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", e),
        };
    let tools_slice = if chat_tools.is_empty() {
        None
    } else {
        Some(chat_tools.as_slice())
    };
    let opts = ChatTemplateOptions {
        add_generation_prompt: true,
        enable_thinking: anthropic_thinking_enabled(req.thinking.as_ref()),
        reasoning_effort: None,
        preserve_thinking: Some(true),
    };
    let (raw_ids, effective_effort) =
        match st.tokenizer.render_chat_tokens(&messages, tools_slice, &opts) {
            Ok(v) => v,
            Err(e) => {
                return anthropic_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    e.to_string(),
                );
            }
        };

    let img_urls = extract_image_urls(&messages);
    let (prompt_tokens, radix_keys, positions_3d, vision_images) =
        match expand_vision_tokens(raw_ids, img_urls, st.tokenizer.image_pad_id(), st.tokenizer.is_muse_glimmer(), st.tokenizer.is_hy4_flash()).await {
            Ok(v) => v,
            Err(e) => {
                return anthropic_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    e.to_string(),
                );
            }
        };

    let prompt_len = prompt_tokens.len();
    let max_ctx = st.scheduler.max_kv_tokens.min(1_048_576) as usize;
    let rem_ctx = max_ctx.saturating_sub(prompt_len).max(1);
    let max_tokens = req.max_tokens.unwrap_or(4096).max(1).min(rem_ctx);
    let temp = req.temperature.unwrap_or(st.default_sampling.temperature);
    let top_p = req.top_p.unwrap_or(if temp <= 0.0 {
        1.0
    } else {
        st.default_sampling.top_p
    });
    let top_k = req.top_k.unwrap_or(if temp <= 0.0 {
        -1
    } else {
        st.default_sampling.top_k
    });
    let seed = {
        let u = Uuid::new_v4();
        u64::from_le_bytes(u.as_bytes()[..8].try_into().unwrap())
    };
    let stops: Vec<String> = req
        .stop_sequences
        .unwrap_or_default()
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect();
    let thinking_enabled = effective_effort != "off" && effective_effort != "no_think";

    let gen_req = GenerationRequest {
        req_id: msg_id.clone(),
        prompt_tokens,
        radix_keys,
        positions_3d,
        vision_images,
        max_tokens,
        sampling: MagnonSamplingParams {
            temperature: temp,
            top_p,
            top_k,
            seed,
            return_logprobs: 0,
            top_logprobs_num: 0,
            ignore_eos: 0,
        },
        stop_token_ids: Vec::new(),
    };

    let mut rx = match st.scheduler.submit(gen_req) {
        Ok(r) => r,
        Err(e) => {
            return anthropic_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "api_error",
                e.to_string(),
            );
        }
    };

    if req.stream.unwrap_or(false) {
        let tok = Arc::clone(&st.tokenizer);
        let (sse_tx, sse_rx) =
            tokio::sync::mpsc::channel::<Result<Event, Infallible>>(SSE_CHANNEL_CAP);
        tokio::spawn(async move {
            #[derive(Clone, Copy, PartialEq, Eq)]
            enum OpenBlock {
                None,
                Thinking(usize),
                Text(usize),
            }

            let mut out_events: Vec<Event> = Vec::with_capacity(16);
            let push_ev = |out: &mut Vec<Event>, ev_type: &str, payload: Value| {
                out.push(Event::default().event(ev_type).data(payload.to_string()));
            };

            // 1. message_start
            push_ev(
                &mut out_events,
                "message_start",
                json!({
                    "type": "message_start",
                    "message": {
                        "id": msg_id,
                        "type": "message",
                        "role": "assistant",
                        "content": [],
                        "model": model_name,
                        "stop_reason": Value::Null,
                        "stop_sequence": Value::Null,
                        "usage": {
                            "input_tokens": prompt_len,
                            "output_tokens": 0
                        }
                    }
                }),
            );
            if !flush_sse_events(&sse_tx, &mut out_events).await {
                return;
            }

            let mut dec = IncrementalDecoder::new();
            let mut stop_filter = StreamStopFilter::new(stops);
            let mut rparser = tok.new_reasoning_parser(thinking_enabled);
            let mut tparser = tok.new_tool_parser(
                can_call_tools,
                if chat_tools.is_empty() {
                    None
                } else {
                    Some(chat_tools.as_slice())
                },
            );

            let mut open = OpenBlock::None;
            let mut next_idx = 0usize;
            let mut emitted_tools = 0usize;
            let mut finish_reason = FinishReason::Stop;
            let mut pt = prompt_len;
            let mut cached = 0usize;
            let mut ct = 0usize;

            let close_block = |out: &mut Vec<Event>, open: &mut OpenBlock| {
                match *open {
                    OpenBlock::Thinking(idx) | OpenBlock::Text(idx) => {
                        push_ev(
                            out,
                            "content_block_stop",
                            json!({"type": "content_block_stop", "index": idx}),
                        );
                        *open = OpenBlock::None;
                    }
                    OpenBlock::None => {}
                }
            };

            let emit_thinking =
                |out: &mut Vec<Event>, open: &mut OpenBlock, next_idx: &mut usize, txt: &str| {
                    if txt.is_empty() {
                        return;
                    }
                    let idx = match *open {
                        OpenBlock::Thinking(i) => i,
                        _ => {
                            close_block(out, open);
                            let i = *next_idx;
                            *next_idx += 1;
                            push_ev(
                                out,
                                "content_block_start",
                                json!({
                                    "type": "content_block_start",
                                    "index": i,
                                    "content_block": {"type": "thinking", "thinking": ""}
                                }),
                            );
                            *open = OpenBlock::Thinking(i);
                            i
                        }
                    };
                    push_ev(
                        out,
                        "content_block_delta",
                        json!({
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": {"type": "thinking_delta", "thinking": txt}
                        }),
                    );
                };

            let emit_text_and_tools =
                |out: &mut Vec<Event>,
                 open: &mut OpenBlock,
                 next_idx: &mut usize,
                 emitted_tools: &mut usize,
                 ntxt: &str,
                 calls: &[ParsedToolCall]| {
                    let skip_blank_before_tool =
                        !matches!(*open, OpenBlock::Text(_)) && !calls.is_empty() && ntxt.trim().is_empty();
                    if !ntxt.is_empty() && !skip_blank_before_tool {
                        let idx = match *open {
                            OpenBlock::Text(i) => i,
                            _ => {
                                close_block(out, open);
                                let i = *next_idx;
                                *next_idx += 1;
                                push_ev(
                                    out,
                                    "content_block_start",
                                    json!({
                                        "type": "content_block_start",
                                        "index": i,
                                        "content_block": {"type": "text", "text": ""}
                                    }),
                                );
                                *open = OpenBlock::Text(i);
                                i
                            }
                        };
                        push_ev(
                            out,
                            "content_block_delta",
                            json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": {"type": "text_delta", "text": ntxt}
                            }),
                        );
                    }
                    for call in calls {
                        close_block(out, open);
                        let i = *next_idx;
                        *next_idx += 1;
                        *emitted_tools += 1;
                        let tool_id =
                            format!("toolu_{}", &Uuid::new_v4().simple().to_string()[..24]);
                        push_ev(
                            out,
                            "content_block_start",
                            json!({
                                "type": "content_block_start",
                                "index": i,
                                "content_block": {
                                    "type": "tool_use",
                                    "id": tool_id,
                                    "name": call.name,
                                    "input": {}
                                }
                            }),
                        );
                        if !call.arguments.is_empty() {
                            push_ev(
                                out,
                                "content_block_delta",
                                json!({
                                    "type": "content_block_delta",
                                    "index": i,
                                    "delta": {
                                        "type": "input_json_delta",
                                        "partial_json": call.arguments
                                    }
                                }),
                            );
                        }
                        push_ev(
                            out,
                            "content_block_stop",
                            json!({"type": "content_block_stop", "index": i}),
                        );
                    }
                };

            let mut pending_ev: Option<StreamEvent> = None;
            loop {
                let ev = match pending_ev.take() {
                    Some(e) => e,
                    None => match rx.recv().await {
                        Some(e) => e,
                        None => break,
                    },
                };
                match ev {
                    StreamEvent::Token { token_id, .. } => {
                        let mut piece = dec.push(&tok, token_id);
                        let mut batched = 1usize;
                        while batched < MAX_COALESCE_TOKENS {
                            match rx.try_recv() {
                                Ok(StreamEvent::Token { token_id: nxt, .. }) => {
                                    piece.push_str(&dec.push(&tok, nxt));
                                    batched += 1;
                                }
                                Ok(other) => {
                                    pending_ev = Some(other);
                                    break;
                                }
                                Err(_) => break,
                            }
                        }
                        ct += batched;
                        if piece.is_empty() {
                            continue;
                        }
                        let (emit_piece, stop_hit) = stop_filter.push(&piece);
                        if !emit_piece.is_empty() {
                            let parsed = rparser.push(&emit_piece);
                            if !parsed.reasoning_text.is_empty() {
                                emit_thinking(
                                    &mut out_events,
                                    &mut open,
                                    &mut next_idx,
                                    &parsed.reasoning_text,
                                );
                            }
                            if !parsed.normal_text.is_empty() {
                                let norm_in = if matches!(open, OpenBlock::Thinking(_)) {
                                    parsed.normal_text.trim_start_matches('\n')
                                } else {
                                    parsed.normal_text.as_str()
                                };
                                if !norm_in.is_empty() {
                                    let td = tparser.push(norm_in);
                                    emit_text_and_tools(
                                        &mut out_events,
                                        &mut open,
                                        &mut next_idx,
                                        &mut emitted_tools,
                                        &td.normal_text,
                                        &td.tool_calls,
                                    );
                                }
                            }
                        }
                        if !flush_sse_events(&sse_tx, &mut out_events).await {
                            return;
                        }
                        if stop_hit {
                            finish_reason = FinishReason::Stop;
                            break;
                        }
                    }
                    StreamEvent::Done {
                        finish_reason: fr,
                        prompt_tokens,
                        cached_tokens,
                        completion_tokens,
                    } => {
                        finish_reason = fr;
                        pt = prompt_tokens;
                        cached = cached_tokens;
                        ct = completion_tokens;
                        break;
                    }
                    StreamEvent::Error(m) => {
                        close_block(&mut out_events, &mut open);
                        push_ev(
                            &mut out_events,
                            "error",
                            json!({
                                "type": "error",
                                "error": {"type": "api_error", "message": m}
                            }),
                        );
                        let _ = flush_sse_events(&sse_tx, &mut out_events).await;
                        return;
                    }
                }
            }

            // Flush trailing buffers
            let mut tail = dec.flush(&tok);
            if stop_filter.matched_stop.is_none() {
                let (t1, hit) = stop_filter.push(&tail);
                let t2 = if hit {
                    finish_reason = FinishReason::Stop;
                    String::new()
                } else {
                    stop_filter.flush()
                };
                tail = format!("{t1}{t2}");
            } else {
                tail.clear();
            }
            let d1 = if !tail.is_empty() {
                rparser.push(&tail)
            } else {
                Default::default()
            };
            let d2 = rparser.flush();
            let rem_r = format!("{}{}", d1.reasoning_text, d2.reasoning_text);
            let rem_n = format!("{}{}", d1.normal_text, d2.normal_text);
            if !rem_r.is_empty() {
                emit_thinking(&mut out_events, &mut open, &mut next_idx, &rem_r);
            }
            let mut td_rem = if !rem_n.is_empty() {
                tparser.push(&rem_n)
            } else {
                Default::default()
            };
            let td_fl = tparser.flush();
            td_rem.normal_text.push_str(&td_fl.normal_text);
            td_rem.tool_calls.extend(td_fl.tool_calls);
            if !td_rem.normal_text.is_empty() || !td_rem.tool_calls.is_empty() {
                let norm_tail = if matches!(open, OpenBlock::Thinking(_)) {
                    td_rem.normal_text.trim_start_matches('\n')
                } else {
                    td_rem.normal_text.as_str()
                };
                emit_text_and_tools(
                    &mut out_events,
                    &mut open,
                    &mut next_idx,
                    &mut emitted_tools,
                    norm_tail,
                    &td_rem.tool_calls,
                );
            }
            close_block(&mut out_events, &mut open);

            let stop_seq = stop_filter.matched_stop.clone();
            let stop_reason = if emitted_tools > 0 {
                "tool_use"
            } else if stop_seq.is_some() {
                "stop_sequence"
            } else if finish_reason == FinishReason::Length {
                "max_tokens"
            } else {
                "end_turn"
            };
            push_ev(
                &mut out_events,
                "message_delta",
                json!({
                    "type": "message_delta",
                    "delta": {
                        "stop_reason": stop_reason,
                        "stop_sequence": stop_seq
                    },
                    "usage": anthropic_usage_json(pt, cached, ct, true)
                }),
            );
            push_ev(&mut out_events, "message_stop", json!({"type": "message_stop"}));
            let _ = flush_sse_events(&sse_tx, &mut out_events).await;
        });
        return Sse::new(tokio_stream::wrappers::ReceiverStream::new(sse_rx)).into_response();
    }

    // Non-streaming /v1/messages
    let mut gen_ids = Vec::new();
    let mut finish_reason = FinishReason::Stop;
    let mut pt = prompt_len;
    let mut cached = 0usize;
    let mut ct = 0usize;
    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::Token { token_id, .. } => gen_ids.push(token_id),
            StreamEvent::Done {
                finish_reason: fr,
                prompt_tokens,
                cached_tokens,
                completion_tokens,
            } => {
                finish_reason = fr;
                pt = prompt_tokens;
                cached = cached_tokens;
                ct = completion_tokens;
                break;
            }
            StreamEvent::Error(m) => {
                return anthropic_error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", m);
            }
        }
    }

    let mut raw_text = st.tokenizer.decode(&gen_ids, false);
    let mut matched_stop: Option<String> = None;
    if !stops.is_empty() {
        if let Some((cut, st_match)) = truncate_at_stop(&raw_text, &stops) {
            raw_text = cut;
            matched_stop = Some(st_match);
            finish_reason = FinishReason::Stop;
        }
    }

    let (reasoning_opt, after_think) = if thinking_enabled || st.tokenizer.is_muse_glimmer() {
        let mut rp = st.tokenizer.new_reasoning_parser(thinking_enabled);
        let d1 = rp.push(&raw_text);
        let d2 = rp.flush();
        let r = format!("{}{}", d1.reasoning_text, d2.reasoning_text);
        let n = format!("{}{}", d1.normal_text, d2.normal_text);
        (if r.is_empty() { None } else { Some(r) }, n)
    } else {
        (None, raw_text)
    };
    let (content_str, tool_calls) = if can_call_tools
        || after_think.contains("<tool_call>")
        || after_think.contains("<atem:function_calls>")
    {
        st.tokenizer.parse_tool_calls_with_schemas(
            &after_think,
            if chat_tools.is_empty() {
                None
            } else {
                Some(chat_tools.as_slice())
            },
        )
    } else {
        (after_think, Vec::new())
    };

    let mut content_blocks: Vec<Value> = Vec::new();
    if let Some(rtxt) = reasoning_opt {
        content_blocks.push(json!({"type": "thinking", "thinking": rtxt}));
    }
    let clean_text = if !content_blocks.is_empty() {
        content_str.trim_start_matches('\n')
    } else {
        content_str.as_str()
    };
    if !clean_text.is_empty() {
        content_blocks.push(json!({"type": "text", "text": clean_text}));
    }
    for call in &tool_calls {
        let tool_id = format!("toolu_{}", &Uuid::new_v4().simple().to_string()[..24]);
        let input_val: Value = serde_json::from_str(&call.arguments).unwrap_or_else(|_| json!({}));
        content_blocks.push(json!({
            "type": "tool_use",
            "id": tool_id,
            "name": call.name,
            "input": input_val
        }));
    }
    if content_blocks.is_empty() {
        content_blocks.push(json!({"type": "text", "text": ""}));
    }

    let stop_reason = if !tool_calls.is_empty() {
        "tool_use"
    } else if matched_stop.is_some() {
        "stop_sequence"
    } else if finish_reason == FinishReason::Length {
        "max_tokens"
    } else {
        "end_turn"
    };

    Json(json!({
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "content": content_blocks,
        "model": model_name,
        "stop_reason": stop_reason,
        "stop_sequence": matched_stop,
        "usage": anthropic_usage_json(pt, cached, ct, true)
    }))
    .into_response()
}

/// Zero-overhead per-request panic isolation layer: ensures an unexpected panic inside any
/// HTTP request handler returns a clean 500 JSON error without ever tearing down the server.
async fn catch_request_panic(req: Request, next: Next) -> Response {
    let path = req.uri().path().to_owned();
    match AssertUnwindSafe(next.run(req)).catch_unwind().await {
        Ok(resp) => resp,
        Err(payload) => {
            let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                (*s).to_owned()
            } else if let Some(s) = payload.downcast_ref::<String>() {
                s.clone()
            } else {
                "unknown panic".to_owned()
            };
            error!("Caught panic in HTTP handler for {path}: {msg}");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({
                    "error": {
                        "message": format!("Internal server error: {msg}"),
                        "type": "server_error"
                    }
                })),
            )
                .into_response()
        }
    }
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => { info!("Received SIGINT, shutting down Magnon HTTP server gracefully..."); }
        _ = terminate => { info!("Received SIGTERM, shutting down Magnon HTTP server gracefully..."); }
    }
}

pub async fn serve_http(host: &str, port: u16, state: Arc<ServerState>) -> anyhow::Result<()> {
    let app = Router::new()
        .route("/health", get(health))
        .route("/server_info", get(server_info))
        .route("/v1/loads", get(v1_loads))
        .route("/v1/models", get(list_models))
        .route("/metrics", get(metrics))
        .route("/flush_cache", post(flush_cache).get(flush_cache))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/v1/responses", post(responses_api))
        .route("/v1/messages", post(anthropic_messages))
        .route("/v1/messages/count_tokens", post(anthropic_count_tokens))
        .route("/generate", post(native_generate))
        .layer(middleware::from_fn(catch_request_panic))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .with_state(state);

    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr).await?;
    info!("Magnon HTTP server listening on http://{addr}");
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}
