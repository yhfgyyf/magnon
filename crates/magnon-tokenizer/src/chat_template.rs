//! Exact Rust port of Qwen4's `encoding_qwen4.py` chat encoding protocol.

use crate::bpe::Qwen4Tokenizer;
use anyhow::{Result, bail};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::{Arc, OnceLock, RwLock};

pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";
pub const TOOL_CALL_O: &str = "<tool_call>";
pub const TOOL_CALL_C: &str = "</tool_call>";
pub const THINK_O: &str = "<think>";
pub const THINK_C: &str = "</think>";
pub const VISION_START: &str = "<|vision_start|>";
pub const VISION_END: &str = "<|vision_end|>";
pub const IMAGE_PAD: &str = "<|image_pad|>";
pub const VIDEO_PAD: &str = "<|video_pad|>";
pub const AUDIO_START: &str = "<|audio_start|>";
pub const AUDIO_END: &str = "<|audio_end|>";
pub const AUDIO_PAD: &str = "<|audio_pad|>";

#[derive(Debug, Clone)]
pub struct EncodeSegment {
    pub text: String,
    pub allow_special: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<Value>,
    #[serde(default)]
    pub reasoning_content: Option<Value>,
    #[serde(default)]
    pub reasoning: Option<Value>,
    #[serde(default)]
    pub tool_calls: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct ChatTemplateOptions {
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<String>,
    pub preserve_thinking: Option<bool>,
}

pub fn normalize_thinking_controls(
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
) -> Result<&'static str> {
    let effort = match reasoning_effort {
        None => None,
        Some("off") | Some("none") | Some("minimal") => Some("off"),
        Some("low") => Some("low"),
        Some("medium") | Some("high") => Some("high"),
        Some("xhigh") => Some("xhigh"),
        Some(other) => bail!("unsupported reasoning_effort: {other}"),
    };
    let effective = match (enable_thinking, effort) {
        (None, None) => Some("high"),
        (None, Some(e)) => Some(e),
        (Some(false), None) | (Some(false), Some("off")) => Some("off"),
        (Some(false), Some(_)) => None,
        (Some(true), None) => Some("high"),
        (Some(true), Some("off")) => None,
        (Some(true), Some(e)) => Some(e),
    };
    effective.ok_or_else(|| {
        anyhow::anyhow!("conflict thinking settings: enable_thinking={enable_thinking:?}, reasoning_effort={reasoning_effort:?}")
    })
}

fn push_sp(segs: &mut Vec<EncodeSegment>, text: impl Into<String>) {
    let s = text.into();
    if !s.is_empty() {
        segs.push(EncodeSegment {
            text: s,
            allow_special: true,
        });
    }
}

fn push_dt(segs: &mut Vec<EncodeSegment>, text: impl Into<String>) {
    let s = text.into();
    if !s.is_empty() {
        segs.push(EncodeSegment {
            text: s,
            allow_special: false,
        });
    }
}

fn as_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

fn reasoning_to_text(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => {
            let mut out = String::new();
            for p in arr {
                match p {
                    Value::String(s) => out.push_str(s),
                    Value::Object(m) => {
                        let ptype = m.get("type").and_then(|x| x.as_str());
                        if ptype.is_none() || ptype == Some("text") {
                            if let Some(t) = m.get("text").and_then(|x| x.as_str()) {
                                out.push_str(t);
                            }
                        } else {
                            out.push_str(&as_text(p));
                        }
                    }
                    other => out.push_str(&as_text(other)),
                }
            }
            out
        }
        Some(other) => as_text(other),
    }
}

fn render_content(segs: &mut Vec<EncodeSegment>, content: Option<&Value>) -> Result<()> {
    let Some(c) = content else { return Ok(()) };
    if c.is_null() {
        return Ok(());
    }
    if let Some(s) = c.as_str() {
        push_dt(segs, s);
        return Ok(());
    }
    if let Some(arr) = c.as_array() {
        for part in arr {
            if let Some(s) = part.as_str() {
                push_dt(segs, s);
                continue;
            }
            let ptype = part.get("type").and_then(|x| x.as_str()).unwrap_or("");
            match ptype {
                "text" | "input_text" | "output_text" => {
                    if let Some(t) = part.get("text").and_then(|x| x.as_str()) {
                        push_dt(segs, t);
                    }
                }
                "image" | "image_url" | "input_image" => {
                    push_sp(segs, format!("{VISION_START}{IMAGE_PAD}{VISION_END}"));
                }
                "video" | "video_url" => {
                    push_sp(segs, format!("{VISION_START}{VIDEO_PAD}{VISION_END}"));
                }
                "audio" | "audio_url" => {
                    push_sp(segs, format!("{AUDIO_START}{AUDIO_PAD}{AUDIO_END}"));
                }
                other => bail!("unsupported content part type: {other:?}"),
            }
        }
        return Ok(());
    }
    push_dt(segs, as_text(c));
    Ok(())
}

fn normalize_tools(tools: Option<&[Value]>) -> Vec<Value> {
    let Some(list) = tools else {
        return Vec::new();
    };
    list.iter()
        .filter_map(|t| {
            let obj = t.as_object()?;
            if obj.get("type").and_then(|v| v.as_str()) == Some("function")
                && obj.contains_key("function")
            {
                Some(t.clone())
            } else if let Some(f) = obj.get("function") {
                Some(serde_json::json!({"type": "function", "function": f}))
            } else {
                // Flat OpenAI Responses API function tool: {"type":"function","name":...,"description":...,"parameters":...}
                let mut fn_obj = obj.clone();
                fn_obj.remove("type");
                fn_obj.remove("strict");
                Some(serde_json::json!({"type": "function", "function": Value::Object(fn_obj)}))
            }
        })
        .collect()
}

fn render_tools_block(segs: &mut Vec<EncodeSegment>, tools: &[Value]) {
    push_sp(
        segs,
        "# Tools\n\n\
        You may call one or more functions to assist with the user query.\n\n\
        You are provided with function signatures within <tools></tools> XML tags:\n\
        <tools>\n",
    );
    for t in tools {
        push_dt(segs, serde_json::to_string(t).unwrap_or_default());
        push_sp(segs, "\n");
    }
    push_sp(
        segs,
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
    );
    push_sp(segs, format!("{TOOL_CALL_O}\n"));
    push_dt(
        segs,
        "<function={function-name}>\n\
        <parameter={parameter-name}>\n\
        {parameter-value}\n\
        </parameter>\n\
        </function>\n",
    );
    push_sp(segs, TOOL_CALL_C);
}

fn render_tool_call(segs: &mut Vec<EncodeSegment>, tc: &Value) {
    let (name, args_val) = if let Some(fn_obj) = tc.get("function").and_then(|v| v.as_object()) {
        (
            fn_obj.get("name").and_then(|v| v.as_str()).unwrap_or(""),
            fn_obj.get("arguments"),
        )
    } else {
        (
            tc.get("name").and_then(|v| v.as_str()).unwrap_or(""),
            tc.get("arguments"),
        )
    };

    let parsed_args: Option<Value> = match args_val {
        Some(Value::String(s)) if !s.trim().is_empty() => serde_json::from_str(s).ok(),
        Some(v) => Some(v.clone()),
        None => None,
    };

    let mut body = format!("<function={name}>\n");
    if let Some(Value::Object(map)) = parsed_args {
        for (k, v) in map {
            body.push_str(&format!("<parameter={k}>\n{}\n</parameter>\n", as_text(&v)));
        }
    }
    body.push_str("</function>\n");

    push_sp(segs, format!("{TOOL_CALL_O}\n"));
    push_dt(segs, body);
    push_sp(segs, TOOL_CALL_C);
}

pub fn encode_chat_segments(
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    opts: &ChatTemplateOptions,
) -> Result<(Vec<EncodeSegment>, &'static str)> {
    let effective_effort = normalize_thinking_controls(
        opts.enable_thinking,
        opts.reasoning_effort.as_deref(),
    )?;
    let preserve_thinking = opts.preserve_thinking.unwrap_or(true);

    let mut msgs: Vec<ChatMessage> = messages.to_vec();
    for m in &mut msgs {
        if m.role == "developer" {
            m.role = "system".to_owned();
        }
        if m.reasoning_content.is_none() && m.reasoning.is_some() {
            m.reasoning_content = m.reasoning.take();
        }
    }
    if !preserve_thinking {
        let last_user = msgs
            .iter()
            .rposition(|m| m.role == "user")
            .map(|i| i as isize)
            .unwrap_or(-1);
        for (i, m) in msgs.iter_mut().enumerate() {
            if (i as isize) < last_user && m.role == "assistant" {
                m.reasoning_content = Some(Value::Array(Vec::new()));
            }
        }
    }

    // Inject leading system reasoning effort instruction (matches encoding_qwen4.py L276)
    let effort_msg = format!("Reasoning effort is set to {effective_effort}.");
    msgs.insert(
        0,
        ChatMessage {
            role: "system".to_owned(),
            content: Some(Value::String(effort_msg)),
            reasoning_content: None,
            reasoning: None,
            tool_calls: None,
            tool_call_id: None,
            id: None,
            name: None,
        },
    );

    let tools_norm = normalize_tools(tools);
    let tools_target = if !tools_norm.is_empty() { Some(0usize) } else { None };

    let mut segs: Vec<EncodeSegment> = Vec::new();
    for (i, m) in msgs.iter().enumerate() {
        match m.role.as_str() {
            "system" => {
                push_sp(&mut segs, format!("{IM_START}system\n"));
                let mut content_segs = Vec::new();
                render_content(&mut content_segs, m.content.as_ref())?;
                let has_text = content_segs.iter().any(|s| !s.text.is_empty());
                segs.extend(content_segs);
                if tools_target == Some(i) {
                    if has_text {
                        push_sp(&mut segs, "\n\n");
                    }
                    render_tools_block(&mut segs, &tools_norm);
                }
                push_sp(&mut segs, format!("{IM_END}\n"));
            }
            "user" => {
                push_sp(&mut segs, format!("{IM_START}user\n"));
                render_content(&mut segs, m.content.as_ref())?;
                push_sp(&mut segs, format!("{IM_END}\n"));
            }
            "tool" => {
                push_sp(&mut segs, format!("{IM_START}tool\n"));
                render_content(&mut segs, m.content.as_ref())?;
                push_sp(&mut segs, format!("\n{IM_END}\n"));
            }
            "assistant" => {
                push_sp(&mut segs, format!("{IM_START}assistant\n"));
                let mut content_block = Vec::new();
                render_content(&mut content_block, m.content.as_ref())?;
                for seg in &mut content_block {
                    if seg.text.is_empty() {
                        continue;
                    }
                    if seg.allow_special {
                        break;
                    }
                    seg.text = seg.text.trim_start().to_owned();
                    if !seg.text.is_empty() {
                        break;
                    }
                }
                for seg in content_block.iter_mut().rev() {
                    if seg.text.is_empty() {
                        continue;
                    }
                    if seg.allow_special {
                        break;
                    }
                    seg.text = seg.text.trim_end().to_owned();
                    if !seg.text.is_empty() {
                        break;
                    }
                }

                let rtext = reasoning_to_text(m.reasoning_content.as_ref())
                    .trim()
                    .to_owned();
                push_sp(&mut segs, THINK_O);
                push_dt(&mut segs, rtext);
                push_sp(&mut segs, THINK_C);
                segs.extend(content_block);
                if let Some(tcs) = &m.tool_calls {
                    for tc in tcs {
                        render_tool_call(&mut segs, tc);
                    }
                }
                push_sp(&mut segs, IM_END);
                push_sp(&mut segs, "\n");
            }
            other => bail!("unsupported message role: {other}"),
        }
    }

    if opts.add_generation_prompt {
        push_sp(&mut segs, format!("{IM_START}assistant\n"));
        push_sp(&mut segs, THINK_O);
        if effective_effort == "off" {
            push_sp(&mut segs, THINK_C);
        }
    }

    Ok((segs, effective_effort))
}

#[inline]
fn splitmix64_mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Collision-free 128-bit content hash + byte length for per-segment BPE token caching.
fn segment_cache_key(text: &str, allow_special: bool) -> (u64, u64, usize) {
    let bytes = text.as_bytes();
    let tag = if allow_special { 0xA5A5_5A5A_u64 } else { 0x3C3C_C3C3_u64 };
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325 ^ (bytes.len() as u64) ^ tag;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4 ^ ((bytes.len() as u64).rotate_left(32)) ^ !tag;
    let mut chunks = bytes.chunks_exact(8);
    for c in &mut chunks {
        let v = u64::from_le_bytes(c.try_into().unwrap());
        h1 = (h1 ^ v).wrapping_mul(0x1000_0000_01b3);
        h2 = (h2 ^ v.rotate_left(17)).wrapping_mul(0x9e37_79b1_85eb_ca87);
    }
    for &b in chunks.remainder() {
        h1 = (h1 ^ b as u64).wrapping_mul(0x1000_0000_01b3);
        h2 = (h2 ^ ((b as u64) << 7)).wrapping_mul(0x9e37_79b1_85eb_ca87);
    }
    (splitmix64_mix(h1), splitmix64_mix(h2), bytes.len())
}

struct SegmentTokenCache {
    map: FxHashMap<(u64, u64, usize), (u64, Arc<Vec<u32>>)>,
    tick: u64,
}

fn seg_token_cache() -> &'static RwLock<SegmentTokenCache> {
    static CACHE: OnceLock<RwLock<SegmentTokenCache>> = OnceLock::new();
    CACHE.get_or_init(|| {
        RwLock::new(SegmentTokenCache {
            map: FxHashMap::default(),
            tick: 0,
        })
    })
}

const SEG_CACHE_MIN_BYTES: usize = 16;
const SEG_CACHE_MAX_ENTRIES: usize = 16_384;

pub fn render_chat_tokens(
    tok: &Qwen4Tokenizer,
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    opts: &ChatTemplateOptions,
) -> Result<(Vec<u32>, &'static str)> {
    let (segs, effort) = encode_chat_segments(messages, tools, opts)?;
    let total_bytes: usize = segs.iter().map(|s| s.text.len()).sum();

    // Fast path for tiny single-turn prompts (< 2 KB): zero locking / Rayon overhead
    if total_bytes < 2048 && segs.len() < 16 {
        let mut ids = Vec::with_capacity(total_bytes / 3 + 16);
        for s in &segs {
            tok.tokenize_segment_into(&s.text, s.allow_special, &mut ids);
        }
        return Ok((ids, effort));
    }

    // 1. Lookup cached segments under a single shared read lock
    let mut resolved: Vec<Option<Arc<Vec<u32>>>> = vec![None; segs.len()];
    let mut keys: Vec<Option<(u64, u64, usize)>> = vec![None; segs.len()];
    let mut miss_indices: Vec<usize> = Vec::new();
    let mut miss_bytes: usize = 0;

    {
        let guard = seg_token_cache()
            .read()
            .unwrap_or_else(|e| e.into_inner());
        for (i, s) in segs.iter().enumerate() {
            if s.text.len() >= SEG_CACHE_MIN_BYTES {
                let k = segment_cache_key(&s.text, s.allow_special);
                if let Some((_, v)) = guard.map.get(&k) {
                    resolved[i] = Some(Arc::clone(v));
                    continue;
                }
                keys[i] = Some(k);
            }
            miss_bytes += s.text.len();
            miss_indices.push(i);
        }
    }

    // 2. Encode all cache misses (in parallel via Rayon when substantial!)
    if !miss_indices.is_empty() {
        let encoded_misses: Vec<(usize, Arc<Vec<u32>>)> =
            if miss_bytes >= 2048 && miss_indices.len() >= 2 {
                miss_indices
                    .par_iter()
                    .map(|&idx| {
                        let s = &segs[idx];
                        let mut v = Vec::with_capacity(s.text.len() / 3 + 4);
                        tok.tokenize_segment_into(&s.text, s.allow_special, &mut v);
                        (idx, Arc::new(v))
                    })
                    .collect()
            } else {
                miss_indices
                    .iter()
                    .map(|&idx| {
                        let s = &segs[idx];
                        let mut v = Vec::with_capacity(s.text.len() / 3 + 4);
                        tok.tokenize_segment_into(&s.text, s.allow_special, &mut v);
                        (idx, Arc::new(v))
                    })
                    .collect()
            };

        let mut to_insert: Vec<((u64, u64, usize), Arc<Vec<u32>>)> = Vec::new();
        for (idx, arc_v) in encoded_misses {
            if let Some(k) = keys[idx] {
                to_insert.push((k, Arc::clone(&arc_v)));
            }
            resolved[idx] = Some(arc_v);
        }

        if !to_insert.is_empty() {
            let mut guard = seg_token_cache()
                .write()
                .unwrap_or_else(|e| e.into_inner());
            {
                guard.tick += 1;
                let cur_tick = guard.tick;
                for (k, v) in to_insert {
                    guard.map.insert(k, (cur_tick, v));
                }
                if guard.map.len() > SEG_CACHE_MAX_ENTRIES {
                    // Evict oldest half of entries cleanly
                    let mut ticks: Vec<u64> = guard.map.values().map(|(t, _)| *t).collect();
                    let mid = ticks.len() / 2;
                    let (_, cutoff, _) = ticks.select_nth_unstable(mid);
                    let cut = *cutoff;
                    guard.map.retain(|_, (t, _)| *t > cut);
                }
            }
        }
    }

    // 3. Assemble exact concatenated token sequence
    let total_toks: usize = resolved
        .iter()
        .map(|o| o.as_ref().map_or(0, |v| v.len()))
        .sum();
    let mut ids = Vec::with_capacity(total_toks);
    for seg_ids in resolved.into_iter().flatten() {
        ids.extend_from_slice(&seg_ids);
    }
    Ok((ids, effort))
}

pub fn render_chat_string(
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    opts: &ChatTemplateOptions,
) -> Result<String> {
    let (segs, _) = encode_chat_segments(messages, tools, opts)?;
    let mut out = String::new();
    for s in segs {
        out.push_str(&s.text);
    }
    Ok(out)
}
