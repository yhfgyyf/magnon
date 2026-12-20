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
use futures::stream::Stream;
use magnon_ffi::MagnonSamplingParams;
use magnon_scheduler::{
    FinishReason, GenerationRequest, SchedulerHandle, StreamEvent, VisionImageInput,
};
use magnon_tokenizer::{
    ChatMessage, ChatTemplateOptions, Qwen4ReasoningParser, Qwen4Tokenizer,
    parse_qwen4_tool_calls, render_chat_tokens,
};
use magnon_vision::{build_mrope_positions, preprocess_image_url};
use serde::Deserialize;
use serde_json::{Value, json};
use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio::net::TcpListener;
use tracing::info;
use uuid::Uuid;

const IMAGE_PAD_ID: u32 = 248056;

pub struct ServerState {
    pub served_model_name: String,
    pub tokenizer: Arc<Qwen4Tokenizer>,
    pub scheduler: SchedulerHandle,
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

    let max_tokens = req.max_completion_tokens.or(req.max_tokens).unwrap_or(1024);
    let temp = req.temperature.unwrap_or(0.0);
    let top_p = req.top_p.unwrap_or(1.0);
    let top_k = req.top_k.unwrap_or(-1);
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
        parse_qwen4_tool_calls(&after_think)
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
        let _ = sse_tx.send(Ok(Event::default().data(init.to_string())));

        let mut dec = IncrementalDecoder::new();
        let mut rparser = Qwen4ReasoningParser::new(thinking_enabled);
        let mut full_text = String::new();
        let mut finish_reason = FinishReason::Length;
        let mut prompt_toks = 0usize;
        let mut comp_toks = 0usize;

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
                        if !d.reasoning_text.is_empty() || !d.normal_text.is_empty() {
                            let mut delta = serde_json::Map::new();
                            if !d.reasoning_text.is_empty() {
                                delta.insert("reasoning_content".into(), Value::String(d.reasoning_text));
                            }
                            if !d.normal_text.is_empty() {
                                delta.insert("content".into(), Value::String(d.normal_text));
                            }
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
                            if sse_tx.send(Ok(Event::default().data(chunk.to_string()))).is_err() {
                                return;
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
                    completion_tokens: ct,
                    ..
                } => {
                    finish_reason = fr;
                    prompt_toks = pt;
                    comp_toks = ct;
                    break;
                }
                StreamEvent::Error(e) => {
                    let _ = sse_tx.send(Ok(Event::default().data(json!({"error": e}).to_string())));
                    return;
                }
            }
        }

        // Flush remaining UTF-8 & reasoning buffer
        let tail = dec.flush(&tok);
        let d1 = if !tail.is_empty() {
            rparser.push(&tail)
        } else {
            Default::default()
        };
        let d2 = rparser.flush();
        let rem_r = format!("{}{}", d1.reasoning_text, d2.reasoning_text);
        let rem_n = format!("{}{}", d1.normal_text, d2.normal_text);
        if !rem_r.is_empty() || !rem_n.is_empty() {
            let mut delta = serde_json::Map::new();
            if !rem_r.is_empty() {
                delta.insert("reasoning_content".into(), Value::String(rem_r));
            }
            if !rem_n.is_empty() {
                delta.insert("content".into(), Value::String(rem_n));
            }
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
            let _ = sse_tx.send(Ok(Event::default().data(chunk.to_string())));
        }

        let mut fin = json!({
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": finish_reason.as_str()
            }]
        });
        if include_usage {
            fin["usage"] = json!({
                "prompt_tokens": prompt_toks,
                "completion_tokens": comp_toks,
                "total_tokens": prompt_toks + comp_toks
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
// POST /v1/responses (OpenAI Responses API — Streaming SSE + Non-Streaming)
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
    reasoning: Option<Value>,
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
}

fn responses_content_to_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(arr) => {
            let mut out = String::new();
            for item in arr {
                if let Some(t) = item.get("text").and_then(Value::as_str) {
                    out.push_str(t);
                } else if let Some(s) = item.as_str() {
                    out.push_str(s);
                }
            }
            out
        }
        _ => String::new(),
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
                        if !rtxt.is_empty() {
                            pending_reasoning = Some(rtxt);
                        }
                    }
                    Some("function_call") => {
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
                        let args = item
                            .get("arguments")
                            .and_then(Value::as_str)
                            .unwrap_or("{}")
                            .to_owned();
                        let tc = json!({
                            "id": call_id,
                            "type": "function",
                            "function": { "name": name, "arguments": args }
                        });
                        if let Some(last) = msgs.last_mut().filter(|m| m.role == "assistant") {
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
                    Some("function_call_output") => {
                        let call_id = item
                            .get("call_id")
                            .and_then(Value::as_str)
                            .map(str::to_owned);
                        let out_txt = item
                            .get("output")
                            .map(responses_content_to_text)
                            .unwrap_or_default();
                        msgs.push(ChatMessage {
                            role: "tool".into(),
                            content: Some(Value::String(out_txt)),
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
                        let role = if raw_role == "developer" {
                            "system"
                        } else {
                            raw_role
                        };
                        let content = item
                            .get("content")
                            .map(|c| Value::String(responses_content_to_text(c)));
                        let rc = if role == "assistant" {
                            pending_reasoning.take()
                        } else {
                            None
                        };
                        msgs.push(ChatMessage {
                            role: role.into(),
                            content,
                            reasoning_content: rc.map(Value::String),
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
        _ => {}
    }
    msgs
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

    let messages = responses_input_to_messages(req.instructions.as_deref(), &req.input);
    let effort = req
        .reasoning
        .as_ref()
        .and_then(|r| r.get("effort").and_then(Value::as_str))
        .map(str::to_owned);
    let enable_thinking = match effort.as_deref() {
        Some("none") | Some("off") => Some(false),
        Some(_) => Some(true),
        None => Some(false),
    };
    let opts = ChatTemplateOptions {
        add_generation_prompt: true,
        enable_thinking,
        reasoning_effort: effort,
        preserve_thinking: None,
    };
    let (prompt_tokens, effective_effort) =
        match render_chat_tokens(&st.tokenizer, &messages, req.tools.as_deref(), &opts) {
            Ok(v) => v,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({"error": {"message": e.to_string()}})),
                )
                    .into_response();
            }
        };
    let seed = req.seed.unwrap_or_else(|| {
        let u = Uuid::new_v4();
        u64::from_le_bytes(u.as_bytes()[..8].try_into().unwrap())
    });
    let gen_req = GenerationRequest {
        req_id: resp_id.clone(),
        prompt_tokens,
        positions_3d: None,
        vision_images: Vec::new(),
        max_tokens: req.max_output_tokens.unwrap_or(512),
        sampling: MagnonSamplingParams {
            temperature: req.temperature.unwrap_or(0.0),
            top_p: req.top_p.unwrap_or(1.0),
            top_k: req.top_k.unwrap_or(-1),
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
            let mut dec = IncrementalDecoder::new();
            let mut rparser = Qwen4ReasoningParser::new(thinking_enabled);
            let mut pt = 0usize;
            let mut ct = 0usize;
            let mut status = "completed";

            while let Some(ev) = rx.recv().await {
                match ev {
                    StreamEvent::Token { token_id, .. } => {
                        let piece = dec.push(&tok, token_id);
                        if piece.is_empty() {
                            continue;
                        }
                        let parsed = rparser.push(&piece);
                        if !parsed.reasoning_text.is_empty() {
                            let ev_json = json!({
                                "type": "response.reasoning_text.delta",
                                "delta": parsed.reasoning_text
                            });
                            let _ = sse_tx.send(Ok(Event::default().data(ev_json.to_string())));
                        }
                        if !parsed.normal_text.is_empty() {
                            let ev_json = json!({
                                "type": "response.output_text.delta",
                                "delta": parsed.normal_text
                            });
                            let _ = sse_tx.send(Ok(Event::default().data(ev_json.to_string())));
                        }
                    }
                    StreamEvent::Done {
                        finish_reason,
                        prompt_tokens,
                        completion_tokens,
                        ..
                    } => {
                        pt = prompt_tokens;
                        ct = completion_tokens;
                        if finish_reason == FinishReason::Length {
                            status = "incomplete";
                        }
                        break;
                    }
                    StreamEvent::Error(m) => {
                        let _ = sse_tx.send(Ok(Event::default().data(json!({"error": m}).to_string())));
                        return;
                    }
                }
            }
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
                let _ = sse_tx.send(Ok(Event::default().data(
                    json!({"type": "response.reasoning_text.delta", "delta": rem_r}).to_string(),
                )));
            }
            if !rem_n.is_empty() {
                let _ = sse_tx.send(Ok(Event::default().data(
                    json!({"type": "response.output_text.delta", "delta": rem_n}).to_string(),
                )));
            }
            let ev_type = if status == "incomplete" {
                "response.incomplete"
            } else {
                "response.completed"
            };
            let done_json = json!({
                "type": ev_type,
                "response": {
                    "id": resp_id,
                    "object": "response",
                    "created_at": created,
                    "status": status,
                    "model": model_name,
                    "usage": {
                        "input_tokens": pt,
                        "output_tokens": ct,
                        "total_tokens": pt + ct
                    }
                }
            });
            let _ = sse_tx.send(Ok(Event::default().data(done_json.to_string())));
            let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
        });
        let stream = tokio_stream::wrappers::UnboundedReceiverStream::new(sse_rx);
        return Sse::new(stream).into_response();
    }

    let mut rx = rx;
    let mut gen_ids = Vec::new();
    let mut pt = 0usize;
    let mut ct = 0usize;
    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::Token { token_id, .. } => gen_ids.push(token_id),
            StreamEvent::Done {
                prompt_tokens,
                completion_tokens,
                ..
            } => {
                pt = prompt_tokens;
                ct = completion_tokens;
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
    let text = st.tokenizer.decode(&gen_ids, true);
    Json(json!({
        "id": resp_id,
        "object": "response",
        "created_at": created,
        "status": "completed",
        "model": model_name,
        "output": [{
            "id": format!("msg_{}", Uuid::new_v4().simple()),
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": text, "annotations": []}]
        }],
        "output_text": text,
        "usage": {
            "input_tokens": pt,
            "output_tokens": ct,
            "total_tokens": pt + ct
        }
    }))
    .into_response()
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
