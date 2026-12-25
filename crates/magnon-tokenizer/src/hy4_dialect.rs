//! Exact Rust port of Hy4.1-flash `chat_template.jinja` + `<think:opensource>` Reasoning
//! and `<tool_calls:opensource>` / `<tool_call:opensource>` Streaming Tool Parsers.

use crate::chat_template::{ChatMessage, ChatTemplateOptions};
use crate::hy4_bpe::Hy4Tokenizer;
use crate::parsers::{ParsedToolCall, ReasoningDelta, StreamToolDelta};
use anyhow::Result;
use serde_json::{Map, Value};

const HY_START: &str = "<｜hy_start:opensource｜>";
const HY_MIDDLE: &str = "<｜hy_middle:opensource｜>";
const HY_END: &str = "<｜hy_end:opensource｜>";
const IMG_START: &str = "<｜hy_image▁start:opensource｜>";
const IMG_PAD: &str = "<｜hy_image▁pad:opensource｜>";
const IMG_END: &str = "<｜hy_image▁end:opensource｜>";
const VID_START: &str = "<｜hy_video▁start:opensource｜>";
const VID_PAD: &str = "<｜hy_video▁pad:opensource｜>";
const VID_END: &str = "<｜hy_video▁end:opensource｜>";
const THINK_BEGIN: &str = "<think:opensource>";
const THINK_END: &str = "</think:opensource>";
const TOOLCALLS_BEGIN: &str = "<tool_calls:opensource>";
const TOOLCALLS_END: &str = "</tool_calls:opensource>";
const TOOLCALL_BEGIN: &str = "<tool_call:opensource>";
const TOOLCALL_END: &str = "</tool_call:opensource>";
const ARGKEY_BEGIN: &str = "<arg_key:opensource>";
const ARGKEY_END: &str = "</arg_key:opensource>";
const ARGVAL_BEGIN: &str = "<arg_value:opensource>";
const ARGVAL_END: &str = "</arg_value:opensource>";
const TOOLRESP_BEGIN: &str = "<tool_response:opensource>";
const TOOLRESP_END: &str = "</tool_response:opensource>";
const REASONING_MODE: &str = "<｜reasoning_mode:opensource｜>";

fn write_python_json(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => {
            out.push_str(&serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_owned()));
        }
        Value::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_python_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (k, val)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&serde_json::to_string(k).unwrap_or_else(|_| "\"\"".to_owned()));
                out.push_str(": ");
                write_python_json(val, out);
            }
            out.push('}');
        }
    }
}

fn python_tojson(v: &Value) -> String {
    let mut s = String::new();
    write_python_json(v, &mut s);
    s
}

fn tool_to_json(tool: &Value) -> String {
    let obj = match tool.as_object() {
        Some(m) => m,
        None => return python_tojson(tool),
    };
    let mut out = String::from("{");
    let mut first = true;
    for (k, v) in obj {
        if k == "defer_loading" || k == "strict" {
            continue;
        }
        if !first {
            out.push_str(", ");
        }
        first = false;
        out.push('"');
        out.push_str(k);
        out.push_str("\": ");
        write_python_json(v, &mut out);
    }
    out.push('}');
    out
}

fn render_content(content: Option<&Value>) -> String {
    let Some(c) = content else {
        return String::new();
    };
    if c.is_null() {
        return String::new();
    }
    if let Some(s) = c.as_str() {
        return s.to_owned();
    }
    if let Some(arr) = c.as_array() {
        let mut out = String::new();
        for item in arr {
            if let Some(s) = item.as_str() {
                out.push_str(s);
            } else if let Some(m) = item.as_object() {
                let ty = m.get("type").and_then(Value::as_str).unwrap_or("");
                if ty == "text" {
                    if let Some(t) = m.get("text").and_then(Value::as_str) {
                        out.push_str(t);
                    }
                } else if m.contains_key("image")
                    || m.contains_key("image_url")
                    || ty == "image"
                    || ty == "image_url"
                {
                    out.push_str(IMG_START);
                    out.push_str(IMG_PAD);
                    out.push_str(IMG_END);
                } else if m.contains_key("video")
                    || m.contains_key("video_url")
                    || ty == "video"
                    || ty == "video_url"
                {
                    out.push_str(VID_START);
                    out.push_str(VID_PAD);
                    out.push_str(VID_END);
                } else {
                    out.push_str(&item.to_string());
                }
            } else {
                out.push_str(&item.to_string());
            }
        }
        return out;
    }
    c.to_string()
}

fn render_tools_prompt(tools: &[Value]) -> String {
    let mut out = String::new();
    out.push_str("# Tools\n\nYou may call one or more functions to assist with the user query.");
    out.push_str("\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
    let mut first = true;
    for tool in tools {
        let t = tool.get("function").unwrap_or(tool);
        if t.get("defer_loading").and_then(Value::as_bool).unwrap_or(false) {
            continue;
        }
        if !first {
            out.push('\n');
        }
        first = false;
        out.push_str(&tool_to_json(t));
    }
    out.push_str("\n</tools>\n\n");
    out.push_str("For function call returns, you should first print ");
    out.push_str(TOOLCALLS_BEGIN);
    out.push_str("\nFor each function call, you should return object like:\n");
    out.push_str(TOOLCALL_BEGIN);
    out.push_str("{function-name}");
    out.push_str(ARGKEY_BEGIN);
    out.push_str("{arg-key-1}");
    out.push_str(ARGKEY_END);
    out.push_str(ARGVAL_BEGIN);
    out.push_str("{arg-value-1}");
    out.push_str(ARGVAL_END);
    out.push_str(ARGKEY_BEGIN);
    out.push_str("{arg-key-2}");
    out.push_str(ARGKEY_END);
    out.push_str(ARGVAL_BEGIN);
    out.push_str("{arg-value-2}");
    out.push_str(ARGVAL_END);
    out.push_str("...");
    out.push_str(TOOLCALL_END);
    out.push_str("\nAt the end of function call returns, you should print ");
    out.push_str(TOOLCALLS_END);
    out
}

pub fn normalize_hy4_reasoning_effort(opts: &ChatTemplateOptions) -> &'static str {
    if opts.enable_thinking == Some(false) {
        return "no_think";
    }
    if let Some(ref eff) = opts.reasoning_effort {
        match eff.trim().to_ascii_lowercase().as_str() {
            "none" | "no_think" | "off" => return "no_think",
            _ => return "high",
        }
    }
    "high"
}

pub fn render_hy4_chat_string(
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    opts: &ChatTemplateOptions,
) -> Result<String> {
    let effort = normalize_hy4_reasoning_effort(opts);
    let has_tools = tools.map_or(false, |t| !t.is_empty());
    let preserved_thinking = has_tools;

    // Merge consecutive tool messages
    enum NormMsg<'a> {
        Single(&'a ChatMessage),
        ToolCluster(Vec<&'a ChatMessage>),
    }
    let mut normed: Vec<NormMsg<'_>> = Vec::with_capacity(messages.len());
    let mut cluster: Vec<&ChatMessage> = Vec::new();
    for m in messages {
        if m.role == "tool" {
            cluster.push(m);
        } else {
            if !cluster.is_empty() {
                normed.push(NormMsg::ToolCluster(std::mem::take(&mut cluster)));
            }
            normed.push(NormMsg::Single(m));
        }
    }
    if !cluster.is_empty() {
        normed.push(NormMsg::ToolCluster(cluster));
    }

    let has_leading_system = matches!(normed.first(), Some(NormMsg::Single(m)) if m.role == "system");
    let mut last_user_index: isize = -1;
    for (idx, nm) in normed.iter().enumerate() {
        if let NormMsg::Single(m) = nm {
            if m.role == "user" {
                last_user_index = idx as isize;
            }
        }
    }

    let mut out = String::with_capacity(1024);
    if !has_leading_system {
        out.push_str(HY_START);
        out.push_str("system");
        out.push_str(HY_MIDDLE);
        if let Some(t) = tools.filter(|t| !t.is_empty()) {
            out.push_str(&render_tools_prompt(t));
        }
        out.push_str(REASONING_MODE);
        out.push_str("reasoning_effort:");
        out.push_str(effort);
        out.push_str(HY_END);
    }

    let mut last_is_assistant = false;
    let mut prev_tool_call_ids: Vec<String> = Vec::new();
    let total = normed.len();

    for (idx, nm) in normed.iter().enumerate() {
        let is_first = idx == 0;
        let is_last = idx + 1 == total;
        match nm {
            NormMsg::Single(m) if m.role == "system" => {
                out.push_str(HY_START);
                out.push_str("system");
                out.push_str(HY_MIDDLE);
                if is_first {
                    if let Some(t) = tools.filter(|t| !t.is_empty()) {
                        out.push_str(&render_tools_prompt(t));
                    }
                    let c = render_content(m.content.as_ref());
                    if has_tools && !c.is_empty() {
                        out.push_str("\n\n");
                    }
                    out.push_str(&c);
                    out.push_str(REASONING_MODE);
                    out.push_str("reasoning_effort:");
                    out.push_str(effort);
                } else {
                    out.push_str(&render_content(m.content.as_ref()));
                }
                out.push_str(HY_END);
                prev_tool_call_ids.clear();
            }
            NormMsg::Single(m) if m.role == "user" => {
                out.push_str(HY_START);
                out.push_str("user");
                out.push_str(HY_MIDDLE);
                out.push_str(&render_content(m.content.as_ref()));
                out.push_str(HY_END);
                prev_tool_call_ids.clear();
            }
            NormMsg::Single(m) if m.role == "assistant" => {
                let content_body = render_content(m.content.as_ref());
                let reasoning_text = m
                    .reasoning
                    .as_ref()
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .or_else(|| {
                        m.reasoning_content
                            .as_ref()
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                    })
                    .unwrap_or("");
                let content = if effort != "no_think"
                    && (preserved_thinking || (idx as isize) > last_user_index)
                    && !reasoning_text.is_empty()
                {
                    format!("{THINK_BEGIN}{reasoning_text}{THINK_END}{content_body}")
                } else {
                    format!("{THINK_BEGIN}{THINK_END}{content_body}")
                };
                out.push_str(HY_START);
                out.push_str("assistant");
                out.push_str(HY_MIDDLE);
                if let Some(tcs) = m.tool_calls.as_ref().filter(|v| !v.is_empty()) {
                    let mut ids = Vec::with_capacity(tcs.len());
                    let mut complete = true;
                    for tc in tcs {
                        let id = tc
                            .get("id")
                            .and_then(Value::as_str)
                            .or_else(|| tc.get("tool_call_id").and_then(Value::as_str))
                            .filter(|s| !s.is_empty());
                        if let Some(s) = id {
                            ids.push(s.to_owned());
                        } else {
                            complete = false;
                        }
                    }
                    prev_tool_call_ids = if complete { ids } else { Vec::new() };
                    out.push_str(&content);
                    out.push_str(TOOLCALLS_BEGIN);
                    for tc in tcs {
                        let func = tc.get("function").unwrap_or(tc);
                        let fname = func.get("name").and_then(Value::as_str).unwrap_or("");
                        let args_map: Map<String, Value> = match func.get("arguments") {
                            Some(Value::Object(m)) => m.clone(),
                            Some(Value::String(s)) if !s.trim().is_empty() => {
                                serde_json::from_str(s).unwrap_or_default()
                            }
                            _ => Map::new(),
                        };
                        out.push_str(TOOLCALL_BEGIN);
                        out.push_str(fname);
                        for (k, v) in &args_map {
                            out.push_str(ARGKEY_BEGIN);
                            out.push_str(k);
                            out.push_str(ARGKEY_END);
                            out.push_str(ARGVAL_BEGIN);
                            if let Some(s) = v.as_str() {
                                out.push_str(s);
                            } else {
                                out.push_str(&python_tojson(v));
                            }
                            out.push_str(ARGVAL_END);
                        }
                        out.push_str(TOOLCALL_END);
                    }
                    out.push_str(TOOLCALLS_END);
                } else {
                    prev_tool_call_ids.clear();
                    out.push_str(&content);
                }
                out.push_str(HY_END);
                if is_last {
                    last_is_assistant = true;
                }
            }
            NormMsg::ToolCluster(tmsgs) => {
                out.push_str(HY_START);
                out.push_str("tool");
                out.push_str(HY_MIDDLE);
                let mut ordered: Vec<&ChatMessage> = Vec::new();
                let mut matched =
                    !prev_tool_call_ids.is_empty() && prev_tool_call_ids.len() == tmsgs.len();
                if matched {
                    for cid in &prev_tool_call_ids {
                        let mut hit = None;
                        let mut cnt = 0usize;
                        for tm in tmsgs {
                            let mid = tm.tool_call_id.as_deref().or(tm.id.as_deref());
                            if mid == Some(cid.as_str()) {
                                hit = Some(*tm);
                                cnt += 1;
                            }
                        }
                        if cnt == 1 {
                            ordered.push(hit.unwrap());
                        } else {
                            matched = false;
                            break;
                        }
                    }
                }
                let iter_slice = if matched { &ordered } else { tmsgs };
                for tm in iter_slice {
                    out.push_str(TOOLRESP_BEGIN);
                    out.push_str(&render_content(tm.content.as_ref()));
                    out.push_str(TOOLRESP_END);
                }
                out.push_str(HY_END);
                prev_tool_call_ids.clear();
            }
            NormMsg::Single(m) => {
                out.push_str(HY_START);
                out.push_str(&m.role);
                out.push_str(HY_MIDDLE);
                out.push_str(&render_content(m.content.as_ref()));
                out.push_str(HY_END);
                prev_tool_call_ids.clear();
            }
        }
    }

    if opts.add_generation_prompt && !last_is_assistant {
        out.push_str(HY_START);
        out.push_str("assistant");
        out.push_str(HY_MIDDLE);
        out.push_str(THINK_BEGIN);
        if effort == "no_think" {
            out.push_str(THINK_END);
        }
    }
    Ok(out)
}

pub fn render_hy4_chat_tokens(
    tok: &Hy4Tokenizer,
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    opts: &ChatTemplateOptions,
) -> Result<(Vec<u32>, &'static str)> {
    let effort = normalize_hy4_reasoning_effort(opts);
    let rendered = render_hy4_chat_string(messages, tools, opts)?;
    let ids = tok.encode(&rendered, true);
    Ok((ids, effort))
}

/// Streaming reasoning parser for `<think:opensource>...</think:opensource>`.
pub struct Hy4ReasoningParser {
    in_think: bool,
    buf: String,
}

impl Hy4ReasoningParser {
    pub fn new(thinking_enabled: bool) -> Self {
        Self {
            in_think: thinking_enabled,
            buf: String::new(),
        }
    }

    pub fn push(&mut self, new_text: &str) -> ReasoningDelta {
        let mut out = ReasoningDelta::default();
        self.buf.push_str(new_text);
        loop {
            if self.in_think {
                if let Some(pos) = self.buf.find(THINK_END) {
                    if pos > 0 {
                        out.reasoning_text.push_str(&self.buf[..pos]);
                    }
                    self.buf.drain(..pos + THINK_END.len());
                    self.in_think = false;
                    continue;
                }
                let keep = longest_suffix_prefix(&self.buf, THINK_END);
                let emit = self.buf.len() - keep;
                if emit > 0 {
                    out.reasoning_text.push_str(&self.buf[..emit]);
                    self.buf.drain(..emit);
                }
                break;
            } else {
                if let Some(pos) = self.buf.find(THINK_BEGIN) {
                    if pos > 0 {
                        out.normal_text.push_str(&self.buf[..pos]);
                    }
                    self.buf.drain(..pos + THINK_BEGIN.len());
                    self.in_think = true;
                    continue;
                }
                let keep = longest_suffix_prefix(&self.buf, THINK_BEGIN);
                let emit = self.buf.len() - keep;
                if emit > 0 {
                    out.normal_text.push_str(&self.buf[..emit]);
                    self.buf.drain(..emit);
                }
                break;
            }
        }
        out
    }

    pub fn flush(&mut self) -> ReasoningDelta {
        let mut out = ReasoningDelta::default();
        if !self.buf.is_empty() {
            if self.in_think {
                out.reasoning_text.push_str(&self.buf);
            } else {
                out.normal_text.push_str(&self.buf);
            }
            self.buf.clear();
        }
        out
    }
}

fn longest_suffix_prefix(haystack: &str, needle: &str) -> usize {
    let max_k = haystack.len().min(needle.len().saturating_sub(1));
    for k in (1..=max_k).rev() {
        if haystack.is_char_boundary(haystack.len() - k)
            && needle.is_char_boundary(k)
            && haystack.ends_with(&needle[..k])
        {
            return k;
        }
    }
    0
}

pub fn parse_hy4_tool_calls(text: &str) -> (String, Vec<ParsedToolCall>) {
    let mut normal = String::new();
    let mut calls = Vec::new();
    let mut rest = text;
    while let Some(bs) = rest.find(TOOLCALLS_BEGIN) {
        normal.push_str(&rest[..bs]);
        let after = &rest[bs + TOOLCALLS_BEGIN.len()..];
        let (block, tail) = match after.find(TOOLCALLS_END) {
            Some(be) => (&after[..be], &after[be + TOOLCALLS_END.len()..]),
            None => (after, ""),
        };
        let mut cur = block;
        while let Some(cs) = cur.find(TOOLCALL_BEGIN) {
            let ca = &cur[cs + TOOLCALL_BEGIN.len()..];
            let (body, ctail) = match ca.find(TOOLCALL_END) {
                Some(ce) => (&ca[..ce], &ca[ce + TOOLCALL_END.len()..]),
                None => (ca, ""),
            };
            let (name, mut args_str) = match body.find(ARGKEY_BEGIN) {
                Some(kpos) => (body[..kpos].trim(), &body[kpos..]),
                None => (body.trim(), ""),
            };
            let mut map = Map::new();
            while let Some(ks) = args_str.find(ARGKEY_BEGIN) {
                let ka = &args_str[ks + ARGKEY_BEGIN.len()..];
                let Some(ke) = ka.find(ARGKEY_END) else {
                    break;
                };
                let key = ka[..ke].trim().to_owned();
                let va = &ka[ke + ARGKEY_END.len()..];
                let Some(vs) = va.find(ARGVAL_BEGIN) else {
                    break;
                };
                let vb = &va[vs + ARGVAL_BEGIN.len()..];
                let Some(ve) = vb.find(ARGVAL_END) else {
                    break;
                };
                let raw_v = &vb[..ve];
                let val = serde_json::from_str::<Value>(raw_v)
                    .unwrap_or_else(|_| Value::String(raw_v.to_owned()));
                map.insert(key, val);
                args_str = &vb[ve + ARGVAL_END.len()..];
            }
            if !name.is_empty() {
                calls.push(ParsedToolCall {
                    id: format!("call_{}", calls.len()),
                    name: name.to_owned(),
                    arguments: Value::Object(map).to_string(),
                });
            }
            cur = ctail;
        }
        rest = tail;
    }
    normal.push_str(rest);
    (normal, calls)
}

pub struct Hy4StreamToolParser {
    enabled: bool,
    in_block: bool,
    buf: String,
}

impl Hy4StreamToolParser {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            in_block: false,
            buf: String::new(),
        }
    }

    pub fn push(&mut self, new_text: &str) -> StreamToolDelta {
        let mut out = StreamToolDelta::default();
        if !self.enabled {
            out.normal_text.push_str(new_text);
            return out;
        }
        self.buf.push_str(new_text);
        loop {
            if !self.in_block {
                if let Some(pos) = self.buf.find(TOOLCALLS_BEGIN) {
                    if pos > 0 {
                        out.normal_text.push_str(&self.buf[..pos]);
                    }
                    self.buf.drain(..pos);
                    self.in_block = true;
                    continue;
                }
                let keep = longest_suffix_prefix(&self.buf, TOOLCALLS_BEGIN);
                let emit = self.buf.len() - keep;
                if emit > 0 {
                    out.normal_text.push_str(&self.buf[..emit]);
                    self.buf.drain(..emit);
                }
                break;
            } else {
                if let Some(end_pos) = self.buf.find(TOOLCALLS_END) {
                    let block = self.buf[..end_pos + TOOLCALLS_END.len()].to_owned();
                    self.buf.drain(..end_pos + TOOLCALLS_END.len());
                    let (_, calls) = parse_hy4_tool_calls(&block);
                    out.tool_calls.extend(calls);
                    self.in_block = false;
                    continue;
                }
                break;
            }
        }
        out
    }

    pub fn flush(&mut self) -> StreamToolDelta {
        let mut out = StreamToolDelta::default();
        if !self.buf.is_empty() {
            if self.in_block {
                let (norm, calls) = parse_hy4_tool_calls(&self.buf);
                out.normal_text.push_str(&norm);
                out.tool_calls.extend(calls);
            } else {
                out.normal_text.push_str(&self.buf);
            }
            self.buf.clear();
            self.in_block = false;
        }
        out
    }
}
