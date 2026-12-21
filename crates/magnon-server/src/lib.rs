//! Full OpenAI-compatible & SGLang-compatible Native Rust HTTP/SSE Server:
//! `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/generate`,
//! `/v1/models`, `/health`, `/metrics`, `/flush_cache`.

use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, State},
    http::StatusCode,
    response::{
        IntoResponse, Response,
        sse::{Event, Sse},
    },
    routing::{get, post},
};
use base64::Engine as _;
use flate2::{Compression, read::ZlibDecoder, write::ZlibEncoder};
use futures::stream::Stream;
use magnon_ffi::MagnonSamplingParams;
use magnon_scheduler::{
    FinishReason, GenerationRequest, SchedulerHandle, StreamEvent, VisionImageInput,
};
use magnon_tokenizer::{
    ChatMessage, ChatTemplateOptions, ParsedToolCall, Qwen4ReasoningParser, Qwen4StreamToolParser,
    Qwen4Tokenizer, parse_qwen4_tool_calls_with_schemas, render_chat_tokens,
};
use magnon_vision::{build_mrope_positions, preprocess_image_url};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::HashSet;
use std::convert::Infallible;
use std::io::{Read, Write};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio::net::TcpListener;
use tracing::info;
use uuid::Uuid;

const IMAGE_PAD_ID: u32 = 248056;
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
    pub tokenizer: Arc<Qwen4Tokenizer>,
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

    fn push(&mut self, tok: &Qwen4Tokenizer, tid: u32) -> String {
        self.pending.push(tid);
        let s = tok.decode(&self.pending, false);
        if !s.contains('\u{FFFD}') || self.pending.len() >= 6 {
            self.pending.clear();
            s
        } else {
            String::new()
        }
    }

    fn flush(&mut self, tok: &Qwen4Tokenizer) -> String {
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
                if part.get("type").and_then(Value::as_str) == Some("image_url") {
                    if let Some(url) = part
                        .get("image_url")
                        .and_then(|iu| iu.get("url").and_then(Value::as_str).or_else(|| iu.as_str()))
                    {
                        urls.push(url.to_owned());
                    }
                }
            }
        }
    }
    urls
}

fn expand_vision_tokens(
    raw_ids: &[u32],
    urls: &[String],
) -> anyhow::Result<(Vec<u32>, Option<Vec<i32>>, Vec<VisionImageInput>)> {
    if urls.is_empty() {
        return Ok((raw_ids.to_vec(), None, Vec::new()));
    }
    let mut images = Vec::with_capacity(urls.len());
    let mut grids = Vec::with_capacity(urls.len());
    let mut merged_counts = Vec::with_capacity(urls.len());
    for url in urls {
        let prep = preprocess_image_url(url)?;
        grids.push((prep.grid_t, prep.grid_h / 2, prep.grid_w / 2));
        merged_counts.push(prep.num_merged_tokens);
        images.push(VisionImageInput {
            patches_bf16: prep.patches_bf16,
            num_patches: prep.num_patches,
            grid_t: prep.grid_t,
            grid_h: prep.grid_h,
            grid_w: prep.grid_w,
        });
    }

    let mut expanded = Vec::with_capacity(raw_ids.len() + merged_counts.iter().sum::<usize>());
    let mut img_idx = 0usize;
    for &id in raw_ids {
        if id == IMAGE_PAD_ID && img_idx < merged_counts.len() {
            let n = merged_counts[img_idx];
            img_idx += 1;
            for _ in 0..n {
                expanded.push(IMAGE_PAD_ID);
            }
        } else {
            expanded.push(id);
        }
    }
    let pos3d = build_mrope_positions(&expanded, IMAGE_PAD_ID, &grids);
    Ok((expanded, Some(pos3d), images))
}

fn build_openai_logprobs(
    tok: &Qwen4Tokenizer,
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
    if st.ready.load(Ordering::Acquire) {
        (StatusCode::OK, "OK")
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, "LOADING")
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
        "freed_tokens": freed_pages * magnon_scheduler::KV_PAGE_SIZE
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
        "speculative_num_draft_tokens": 8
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
        match render_chat_tokens(&st.tokenizer, &req.messages, req.tools.as_deref(), &opts) {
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
    let (prompt_tokens, positions_3d, vision_images) = match expand_vision_tokens(&raw_ids, &img_urls)
    {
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
    let thinking_enabled = effective_effort != "off";
    let has_tools = req.tools.as_ref().map_or(false, |t| !t.is_empty());

    let gen_req = GenerationRequest {
        req_id: req_id.clone(),
        prompt_tokens,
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

    let (reasoning_opt, after_think) = if thinking_enabled {
        let mut rp = Qwen4ReasoningParser::new(true);
        let d1 = rp.push(&raw_text);
        let d2 = rp.flush();
        let r = format!("{}{}", d1.reasoning_text, d2.reasoning_text);
        let n = format!("{}{}", d1.normal_text, d2.normal_text);
        (if r.is_empty() { None } else { Some(r) }, n)
    } else {
        (None, raw_text)
    };

    let (content_str, tool_calls) = if has_tools || after_think.contains("<tool_call>") {
        parse_qwen4_tool_calls_with_schemas(&after_think, req.tools.as_deref())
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
    tok: Arc<Qwen4Tokenizer>,
    req_id: String,
    model_name: String,
    created: u64,
    thinking_enabled: bool,
    has_tools: bool,
    tools: Option<Vec<Value>>,
    stops: Vec<String>,
    include_usage: bool,
) -> impl Stream<Item = Result<Event, Infallible>> {
    let (sse_tx, sse_rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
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
        if sse_tx.send(Ok(Event::default().data(init.to_string()))).is_err() {
            return;
        }

        let mut dec = IncrementalDecoder::new();
        let mut rparser = Qwen4ReasoningParser::new(thinking_enabled);
        let mut tparser = Qwen4StreamToolParser::new(has_tools, tools.as_deref());
        let mut emitted_tool_calls = 0usize;
        let mut full_text = String::new();
        let mut finish_reason = FinishReason::Length;
        let mut prompt_toks = 0usize;
        let mut cached_toks = 0usize;
        let mut comp_toks = 0usize;

        let emit_delta_fn = |sse_tx: &tokio::sync::mpsc::UnboundedSender<Result<Event, Infallible>>,
                             req_id: &str,
                             created: u64,
                             model_name: &str,
                             delta: serde_json::Map<String, Value>|
         -> bool {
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
            sse_tx.send(Ok(Event::default().data(chunk.to_string()))).is_ok()
        };

        while let Some(ev) = rx.recv().await {
            match ev {
                StreamEvent::Token { token_id, .. } => {
                    let piece = dec.push(&tok, token_id);
                    if piece.is_empty() {
                        continue;
                    }
                    full_text.push_str(&piece);
                    let mut stop_hit = false;
                    let emit_piece = if !stops.is_empty() && stops.iter().any(|s| full_text.contains(s)) {
                        stop_hit = true;
                        finish_reason = FinishReason::Stop;
                        String::new()
                    } else {
                        piece
                    };

                    if !emit_piece.is_empty() {
                        let d = rparser.push(&emit_piece);
                        if !d.reasoning_text.is_empty() {
                            let mut delta = serde_json::Map::new();
                            delta.insert("reasoning_content".into(), Value::String(d.reasoning_text));
                            if !emit_delta_fn(&sse_tx, &req_id, created, &model_name, delta) {
                                return;
                            }
                        }
                        if !d.normal_text.is_empty() {
                            let td = tparser.push(&d.normal_text);
                            if !td.normal_text.is_empty() {
                                let mut delta = serde_json::Map::new();
                                delta.insert("content".into(), Value::String(td.normal_text));
                                if !emit_delta_fn(&sse_tx, &req_id, created, &model_name, delta) {
                                    return;
                                }
                            }
                            for call in td.tool_calls {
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
                                if !emit_delta_fn(&sse_tx, &req_id, created, &model_name, delta) {
                                    return;
                                }
                            }
                        }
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
                    let _ = sse_tx.send(Ok(Event::default().data(json!({"error": e}).to_string())));
                    return;
                }
            }
        }

        // Flush remaining UTF-8, reasoning, and tool buffers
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
            let mut delta = serde_json::Map::new();
            delta.insert("reasoning_content".into(), Value::String(rem_r));
            if !emit_delta_fn(&sse_tx, &req_id, created, &model_name, delta) {
                return;
            }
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
            if !emit_delta_fn(&sse_tx, &req_id, created, &model_name, delta) {
                return;
            }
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
            if !emit_delta_fn(&sse_tx, &req_id, created, &model_name, delta) {
                return;
            }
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
        let _ = sse_tx.send(Ok(Event::default().data(fin.to_string())));
        let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
    });
    tokio_stream::wrappers::UnboundedReceiverStream::new(sse_rx)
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
        let (sse_tx, sse_rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
        tokio::spawn(async move {
            let mut dec = IncrementalDecoder::new();
            let mut fr = FinishReason::Length;
            while let Some(ev) = rx.recv().await {
                match ev {
                    StreamEvent::Token { token_id, .. } => {
                        let piece = dec.push(&tok, token_id);
                        if !piece.is_empty() {
                            let c = json!({
                                "id": req_id,
                                "object": "text_completion",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "text": piece, "finish_reason": Value::Null}]
                            });
                            if sse_tx.send(Ok(Event::default().data(c.to_string()))).is_err() {
                                return;
                            }
                        }
                    }
                    StreamEvent::Done { finish_reason, .. } => {
                        fr = finish_reason;
                        break;
                    }
                    StreamEvent::Error(_) => return,
                }
            }
            let tail = dec.flush(&tok);
            let fin = json!({
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "text": tail, "finish_reason": fr.as_str()}]
            });
            let _ = sse_tx.send(Ok(Event::default().data(fin.to_string())));
            let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
        });
        return Sse::new(tokio_stream::wrappers::UnboundedReceiverStream::new(sse_rx)).into_response();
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
        match render_chat_tokens(&st.tokenizer, &messages, tools_slice, &opts) {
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
    let (prompt_tokens, positions_3d, vision_images) =
        match expand_vision_tokens(&raw_ids, &img_urls) {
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

    let thinking_enabled = effective_effort != "off";
    if req.stream.unwrap_or(false) {
        let tok = st.tokenizer.clone();
        let (sse_tx, sse_rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
        tokio::spawn(async move {
            let mut rx = rx;
            let mut seq: u64 = 0;

            let send_ev = |sse_tx: &tokio::sync::mpsc::UnboundedSender<Result<Event, Infallible>>,
                           seq: &mut u64,
                           ev_type: &str,
                           mut payload: Value|
             -> bool {
                if let Some(m) = payload.as_object_mut() {
                    m.insert("type".into(), Value::String(ev_type.to_owned()));
                    m.insert("sequence_number".into(), json!(*seq));
                }
                *seq += 1;
                sse_tx
                    .send(Ok(Event::default().event(ev_type).data(payload.to_string())))
                    .is_ok()
            };

            // 1. response.created & response.in_progress
            let init_resp = meta.build_response("in_progress", Vec::new(), "", Value::Null);
            if !send_ev(&sse_tx, &mut seq, "response.created", json!({"response": init_resp})) {
                return;
            }
            if !send_ev(&sse_tx, &mut seq, "response.in_progress", json!({"response": init_resp})) {
                return;
            }

            let mut dec = IncrementalDecoder::new();
            let mut rparser = Qwen4ReasoningParser::new(thinking_enabled);
            let mut tparser = Qwen4StreamToolParser::new(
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
                |sse_tx: &tokio::sync::mpsc::UnboundedSender<Result<Event, Infallible>>,
                 seq: &mut u64,
                 reasoning_open: &mut Option<(String, usize, String)>,
                 completed_items: &mut Vec<Value>,
                 item_status: &str|
                 -> bool {
                    let Some((rs_id, out_idx, rs_text)) = reasoning_open.take() else {
                        return true;
                    };
                    if wants_summary {
                        if !send_ev(
                            sse_tx,
                            seq,
                            "response.reasoning_summary_text.done",
                            json!({
                                "item_id": rs_id,
                                "output_index": out_idx,
                                "summary_index": 0,
                                "text": rs_text
                            }),
                        ) {
                            return false;
                        }
                        if !send_ev(
                            sse_tx,
                            seq,
                            "response.reasoning_summary_part.done",
                            json!({
                                "item_id": rs_id,
                                "output_index": out_idx,
                                "summary_index": 0,
                                "part": {"type": "summary_text", "text": rs_text}
                            }),
                        ) {
                            return false;
                        }
                    } else {
                        if !send_ev(
                            sse_tx,
                            seq,
                            "response.reasoning_text.done",
                            json!({
                                "item_id": rs_id,
                                "output_index": out_idx,
                                "content_index": 0,
                                "text": rs_text
                            }),
                        ) {
                            return false;
                        }
                        if !send_ev(
                            sse_tx,
                            seq,
                            "response.content_part.done",
                            json!({
                                "item_id": rs_id,
                                "output_index": out_idx,
                                "content_index": 0,
                                "part": {"type": "reasoning_text", "text": rs_text}
                            }),
                        ) {
                            return false;
                        }
                    }
                    let done_item = build_reasoning_item(
                        &rs_id,
                        &rs_text,
                        item_status,
                        wants_summary,
                        include_encrypted,
                    );
                    if !send_ev(
                        sse_tx,
                        seq,
                        "response.output_item.done",
                        json!({"output_index": out_idx, "item": done_item}),
                    ) {
                        return false;
                    }
                    completed_items.push(done_item);
                    true
                };

            let close_message =
                |sse_tx: &tokio::sync::mpsc::UnboundedSender<Result<Event, Infallible>>,
                 seq: &mut u64,
                 message_open: &mut Option<(String, usize, String)>,
                 completed_items: &mut Vec<Value>,
                 item_status: &str|
                 -> bool {
                    let Some((msg_id, out_idx, msg_text)) = message_open.take() else {
                        return true;
                    };
                    if !send_ev(
                        sse_tx,
                        seq,
                        "response.output_text.done",
                        json!({
                            "item_id": msg_id,
                            "output_index": out_idx,
                            "content_index": 0,
                            "text": msg_text,
                            "logprobs": []
                        }),
                    ) {
                        return false;
                    }
                    if !send_ev(
                        sse_tx,
                        seq,
                        "response.content_part.done",
                        json!({
                            "item_id": msg_id,
                            "output_index": out_idx,
                            "content_index": 0,
                            "part": {"type": "output_text", "text": msg_text, "annotations": [], "logprobs": []}
                        }),
                    ) {
                        return false;
                    }
                    let done_item = build_message_item(&msg_id, &msg_text, item_status);
                    if !send_ev(
                        sse_tx,
                        seq,
                        "response.output_item.done",
                        json!({"output_index": out_idx, "item": done_item}),
                    ) {
                        return false;
                    }
                    completed_items.push(done_item);
                    true
                };

            let emit_tool_item =
                |sse_tx: &tokio::sync::mpsc::UnboundedSender<Result<Event, Infallible>>,
                 seq: &mut u64,
                 completed_items: &mut Vec<Value>,
                 call: &ParsedToolCall|
                 -> bool {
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
                        if !send_ev(
                            sse_tx,
                            seq,
                            "response.output_item.added",
                            json!({"output_index": out_idx, "item": added}),
                        ) {
                            return false;
                        }
                        if !payload.is_empty()
                            && !send_ev(
                                sse_tx,
                                seq,
                                "response.custom_tool_call_input.delta",
                                json!({"item_id": item_id, "output_index": out_idx, "delta": payload}),
                            )
                        {
                            return false;
                        }
                        if !send_ev(
                            sse_tx,
                            seq,
                            "response.custom_tool_call_input.done",
                            json!({"item_id": item_id, "output_index": out_idx, "input": payload}),
                        ) {
                            return false;
                        }
                        let done = json!({
                            "id": item_id,
                            "type": "custom_tool_call",
                            "status": "completed",
                            "call_id": call_id,
                            "name": call.name,
                            "input": payload
                        });
                        if !send_ev(
                            sse_tx,
                            seq,
                            "response.output_item.done",
                            json!({"output_index": out_idx, "item": done}),
                        ) {
                            return false;
                        }
                        completed_items.push(done);
                        true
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
                        if !send_ev(
                            sse_tx,
                            seq,
                            "response.output_item.added",
                            json!({"output_index": out_idx, "item": added}),
                        ) {
                            return false;
                        }
                        if !call.arguments.is_empty()
                            && !send_ev(
                                sse_tx,
                                seq,
                                "response.function_call_arguments.delta",
                                json!({"item_id": item_id, "output_index": out_idx, "delta": call.arguments}),
                            )
                        {
                            return false;
                        }
                        if !send_ev(
                            sse_tx,
                            seq,
                            "response.function_call_arguments.done",
                            json!({"item_id": item_id, "output_index": out_idx, "name": call.name, "arguments": call.arguments}),
                        ) {
                            return false;
                        }
                        let done = json!({
                            "id": item_id,
                            "type": "function_call",
                            "status": "completed",
                            "call_id": call_id,
                            "name": call.name,
                            "arguments": call.arguments
                        });
                        if !send_ev(
                            sse_tx,
                            seq,
                            "response.output_item.done",
                            json!({"output_index": out_idx, "item": done}),
                        ) {
                            return false;
                        }
                        completed_items.push(done);
                        true
                    }
                };

            let push_reasoning_text =
                |rtxt: &str,
                 reasoning_open: &mut Option<(String, usize, String)>,
                 completed_items: &Vec<Value>,
                 seq: &mut u64|
                 -> bool {
                    if rtxt.is_empty() {
                        return true;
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
                        if !send_ev(
                            &sse_tx,
                            seq,
                            "response.output_item.added",
                            json!({"output_index": out_idx, "item": added}),
                        ) {
                            return false;
                        }
                        if wants_summary {
                            if !send_ev(
                                &sse_tx,
                                seq,
                                "response.reasoning_summary_part.added",
                                json!({
                                    "item_id": rs_id,
                                    "output_index": out_idx,
                                    "summary_index": 0,
                                    "part": {"type": "summary_text", "text": ""}
                                }),
                            ) {
                                return false;
                            }
                        } else if !send_ev(
                            &sse_tx,
                            seq,
                            "response.content_part.added",
                            json!({
                                "item_id": rs_id,
                                "output_index": out_idx,
                                "content_index": 0,
                                "part": {"type": "reasoning_text", "text": ""}
                            }),
                        ) {
                            return false;
                        }
                        *reasoning_open = Some((rs_id, out_idx, String::new()));
                    }
                    let (rs_id, out_idx, rs_acc) = reasoning_open.as_mut().unwrap();
                    rs_acc.push_str(rtxt);
                    if wants_summary {
                        send_ev(
                            &sse_tx,
                            seq,
                            "response.reasoning_summary_text.delta",
                            json!({
                                "item_id": rs_id,
                                "output_index": *out_idx,
                                "summary_index": 0,
                                "delta": rtxt
                            }),
                        )
                    } else {
                        send_ev(
                            &sse_tx,
                            seq,
                            "response.reasoning_text.delta",
                            json!({
                                "item_id": rs_id,
                                "output_index": *out_idx,
                                "content_index": 0,
                                "delta": rtxt
                            }),
                        )
                    }
                };

            let push_normal_and_tools =
                |ntxt: &str,
                 calls: &[ParsedToolCall],
                 reasoning_open: &mut Option<(String, usize, String)>,
                 message_open: &mut Option<(String, usize, String)>,
                 completed_items: &mut Vec<Value>,
                 full_output_text: &mut String,
                 seq: &mut u64|
                 -> bool {
                    let skip_blank_before_tool =
                        message_open.is_none() && !calls.is_empty() && ntxt.trim().is_empty();
                    if !ntxt.is_empty() && !skip_blank_before_tool {
                        if !close_reasoning(&sse_tx, seq, reasoning_open, completed_items, "completed") {
                            return false;
                        }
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
                            if !send_ev(
                                &sse_tx,
                                seq,
                                "response.output_item.added",
                                json!({"output_index": out_idx, "item": added}),
                            ) {
                                return false;
                            }
                            if !send_ev(
                                &sse_tx,
                                seq,
                                "response.content_part.added",
                                json!({
                                    "item_id": msg_id,
                                    "output_index": out_idx,
                                    "content_index": 0,
                                    "part": {"type": "output_text", "text": "", "annotations": [], "logprobs": []}
                                }),
                            ) {
                                return false;
                            }
                            *message_open = Some((msg_id, out_idx, String::new()));
                        }
                        let (msg_id, out_idx, msg_acc) = message_open.as_mut().unwrap();
                        msg_acc.push_str(ntxt);
                        full_output_text.push_str(ntxt);
                        if !send_ev(
                            &sse_tx,
                            seq,
                            "response.output_text.delta",
                            json!({
                                "item_id": msg_id,
                                "output_index": *out_idx,
                                "content_index": 0,
                                "delta": ntxt,
                                "logprobs": []
                            }),
                        ) {
                            return false;
                        }
                    }
                    for call in calls {
                        if !close_reasoning(&sse_tx, seq, reasoning_open, completed_items, "completed") {
                            return false;
                        }
                        if !close_message(&sse_tx, seq, message_open, completed_items, "completed") {
                            return false;
                        }
                        if !emit_tool_item(&sse_tx, seq, completed_items, call) {
                            return false;
                        }
                    }
                    true
                };

            while let Some(ev) = rx.recv().await {
                match ev {
                    StreamEvent::Token { token_id, .. } => {
                        let piece = dec.push(&tok, token_id);
                        if piece.is_empty() {
                            continue;
                        }
                        let parsed = rparser.push(&piece);
                        if !parsed.reasoning_text.is_empty() {
                            reasoning_tokens += 1;
                            if !push_reasoning_text(
                                &parsed.reasoning_text,
                                &mut reasoning_open,
                                &completed_items,
                                &mut seq,
                            ) {
                                return;
                            }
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
                                if !push_normal_and_tools(
                                    &td.normal_text,
                                    &td.tool_calls,
                                    &mut reasoning_open,
                                    &mut message_open,
                                    &mut completed_items,
                                    &mut full_output_text,
                                    &mut seq,
                                ) {
                                    return;
                                }
                            }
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
                        let _ = send_ev(
                            &sse_tx,
                            &mut seq,
                            "response.failed",
                            json!({"response": err_resp, "error": {"code": "server_error", "message": m}}),
                        );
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
                if !push_reasoning_text(&rem_r, &mut reasoning_open, &completed_items, &mut seq) {
                    return;
                }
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
                if !push_normal_and_tools(
                    norm_tail,
                    &td_rem.tool_calls,
                    &mut reasoning_open,
                    &mut message_open,
                    &mut completed_items,
                    &mut full_output_text,
                    &mut seq,
                ) {
                    return;
                }
            }

            // Close any still-open item
            if !close_reasoning(&sse_tx, &mut seq, &mut reasoning_open, &mut completed_items, final_status) {
                return;
            }
            if !close_message(&sse_tx, &mut seq, &mut message_open, &mut completed_items, final_status) {
                return;
            }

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
            let _ = send_ev(&sse_tx, &mut seq, terminal_ev, json!({"response": final_resp}));
        });
        let stream = tokio_stream::wrappers::UnboundedReceiverStream::new(sse_rx);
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
    let (reasoning_opt, after_think) = if thinking_enabled {
        let mut rp = Qwen4ReasoningParser::new(true);
        let d1 = rp.push(&raw_text);
        let d2 = rp.flush();
        let r = format!("{}{}", d1.reasoning_text, d2.reasoning_text);
        let n = format!("{}{}", d1.normal_text, d2.normal_text);
        (if r.is_empty() { None } else { Some(r) }, n)
    } else {
        (None, raw_text)
    };
    let (content_str, tool_calls) = if can_call_tools || after_think.contains("<tool_call>") {
        parse_qwen4_tool_calls_with_schemas(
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
        .route("/generate", post(native_generate))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .with_state(state);

    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr).await?;
    info!("Magnon HTTP server listening on http://{addr}");
    axum::serve(listener, app).await?;
    Ok(())
}
