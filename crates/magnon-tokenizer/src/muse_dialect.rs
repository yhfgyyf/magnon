//! Exact Rust port of Muse-Glimmer-1.5 `chat_template.jinja` + Channel-Scoped Reasoning & ATEM Tool Parsers.

use crate::chat_template::{ChatMessage, ChatTemplateOptions, EncodeSegment};
use crate::muse_bpe::MuseTokenizer;
use crate::parsers::{ParsedToolCall, ReasoningDelta, StreamToolDelta};
use anyhow::{Result, bail};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use serde_json::{Map, Value};
use std::collections::BTreeSet;
use std::sync::{Arc, OnceLock, RwLock};

/// Exact Python `json.dumps` formatter (`", "` and `": "` separators, matching Jinja2 `| tojson`).
fn python_tojson(v: &Value) -> String {
    let mut out = String::new();
    write_python_json(v, &mut out);
    out
}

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

fn esc(s: &str) -> String {
    s.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

fn esc_header(s: &str) -> String {
    esc(s).replace('\r', " ").replace('\n', " ")
}

fn esc_attr(s: &str) -> String {
    esc_header(s)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn value_as_string(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Bool(b) => if *b { "true" } else { "false" }.to_owned(),
        Value::Null => "null".to_owned(),
        other => other.to_string(),
    }
}

fn render_content_str(content: Option<&Value>) -> String {
    let Some(c) = content else {
        return String::new();
    };
    if c.is_null() {
        return String::new();
    }
    if let Some(s) = c.as_str() {
        return esc(s);
    }
    if let Some(arr) = c.as_array() {
        let mut out = String::new();
        for part in arr {
            if let Some(s) = part.as_str() {
                out.push_str(&esc(s));
                continue;
            }
            let pt = part.get("type").and_then(Value::as_str).unwrap_or("");
            match pt {
                "image" | "input_image" | "image_url" => out.push_str("<|patch|>"),
                "video" | "input_video" | "video_url" => out.push_str("<|video|>"),
                "text" | "input_text" | "output_text" => {
                    if let Some(t) = part.get("text").and_then(Value::as_str) {
                        out.push_str(&esc(t));
                    }
                }
                _ => {}
            }
        }
        return out;
    }
    esc(&value_as_string(c))
}

fn render_atem(tc: &Value) -> Result<String> {
    let fn_obj = tc.get("function").unwrap_or(tc);
    let name = fn_obj.get("name").and_then(Value::as_str).unwrap_or("");
    let args_val = fn_obj.get("arguments");
    let args_map: Map<String, Value> = match args_val {
        Some(Value::Object(m)) => m.clone(),
        Some(Value::String(s)) if !s.trim().is_empty() => serde_json::from_str(s).unwrap_or_default(),
        _ => Map::new(),
    };
    let mut out = format!(
        "<atem:function_calls>\n<atem:invoke name=\"{}\">\n",
        esc_attr(name)
    );
    for (k, v) in &args_map {
        out.push_str(&format!("<atem:parameter name=\"{}\">", esc_attr(k)));
        match v {
            Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Value::Null => out.push_str("null"),
            Value::Object(_) | Value::Array(_) => out.push_str(&esc(&python_tojson(v))),
            Value::String(s) => out.push_str(&esc(s)),
            Value::Number(n) => out.push_str(&esc(&n.to_string())),
        }
        out.push_str("</atem:parameter>\n");
    }
    out.push_str("</atem:invoke>\n</atem:function_calls>");
    Ok(out)
}

fn fn_line(name: &str, fn_obj: &Value, deferred: bool, deferred_mode: &str) -> String {
    let desc = fn_obj
        .get("description")
        .and_then(Value::as_str)
        .unwrap_or("");
    let p_val = fn_obj.get("parameters");
    if deferred {
        let d = if deferred_mode == "tool_name_only" {
            "[deferred: use tool_search to load full schema]".to_owned()
        } else {
            format!("{desc} [deferred: use tool_search to load full schema]")
        };
        format!(
            "\n{{\"name\": {}, \"description\": {}, \"defer_loading\": true}}",
            esc(&python_tojson(&Value::String(name.to_owned()))),
            esc(&python_tojson(&Value::String(d)))
        )
    } else {
        let p_str = match p_val {
            Some(Value::Object(m)) if m.is_empty() => {
                "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".to_owned()
            }
            Some(Value::Object(m)) if !m.contains_key("additionalProperties") => {
                let s = python_tojson(&Value::Object(m.clone()));
                format!("{}, \"additionalProperties\": false}}", &s[..s.len() - 1])
            }
            Some(other) => python_tojson(other),
            None => {
                "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".to_owned()
            }
        };
        format!(
            "\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}",
            esc(&python_tojson(&Value::String(name.to_owned()))),
            esc(&python_tojson(&Value::String(desc.to_owned()))),
            esc(&p_str)
        )
    }
}

fn render_tool_defs(tools: &[Value]) -> String {
    let mut out = String::new();
    out.push_str("In this environment you have access to a set of tools you can use to answer the user's question.\n\n");
    out.push_str("You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n");
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n");
    out.push_str("String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n");
    out.push_str("Here are the functions available in JSONSchema format:\n");

    let mut meta = String::new();
    let mut fns = String::new();
    let mut loose = false;
    let deferred_mode = "tool_name_and_description";

    for tool in tools {
        if tool.get("type").and_then(Value::as_str) == Some("namespace") {
            let ns_name = tool.get("name").and_then(Value::as_str).unwrap_or("");
            let ns_deferred = tool
                .get("defer_loading")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let mut ns_desc = tool
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let members = tool
                .get("tools")
                .and_then(Value::as_array)
                .map(|a| a.as_slice())
                .unwrap_or(&[]);
            let mut flag_t = false;
            let mut flag_f = false;
            for m in members {
                let mfn = m.get("function").unwrap_or(m);
                let d = mfn.get("defer_loading").and_then(Value::as_bool);
                flag_t = flag_t || (d != Some(false));
                flag_f = flag_f || (d == Some(false));
            }
            if ns_deferred {
                if ns_desc.is_empty() {
                    ns_desc = "[deferred: use tool_search to discover functions]".to_owned();
                } else {
                    ns_desc.push_str(" [deferred: use tool_search to discover functions]");
                }
            }
            meta.push_str(&format!(
                "\n{{\"name\": {}, \"description\": {}{}",
                esc(&python_tojson(&Value::String(ns_name.to_owned()))),
                esc(&python_tojson(&Value::String(ns_desc))),
                if ns_deferred {
                    ", \"has_deferred_functions\": true}"
                } else {
                    "}"
                }
            ));
            for m in members {
                let mfn = m.get("function").unwrap_or(m);
                let eager = flag_t
                    && flag_f
                    && mfn.get("defer_loading").and_then(Value::as_bool) == Some(false);
                if !ns_deferred || eager {
                    let mname = mfn.get("name").and_then(Value::as_str).unwrap_or("");
                    let full = format!("{ns_name}.{mname}");
                    let def_flag = if ns_deferred {
                        !eager
                    } else {
                        mfn.get("defer_loading")
                            .and_then(Value::as_bool)
                            .unwrap_or(false)
                    };
                    fns.push_str(&fn_line(&full, mfn, def_flag, deferred_mode));
                }
            }
        } else {
            let fn_obj = tool.get("function").unwrap_or(tool);
            if !loose {
                meta.push_str("\n{\"name\": \"\", \"description\": \"\"}");
                loose = true;
            }
            let fname = fn_obj.get("name").and_then(Value::as_str).unwrap_or("");
            let def_flag = fn_obj
                .get("defer_loading")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            fns.push_str(&fn_line(fname, fn_obj, def_flag, deferred_mode));
        }
    }

    out.push_str("// Tool metadata");
    out.push_str(&meta);
    out.push_str("\n// Function schemas");
    out.push_str(&fns);
    out.push_str("\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n");
    out.push_str("(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n");
    out.push_str("to=example_tool_name_1.example_function_name_1\n\n");
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n");
    out.push_str("<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n");
    out.push_str("</atem:invoke>\n</atem:function_calls>\n\n");
    out.push_str("to=example_tool_name_2.example_function_name_2\n\n");
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n");
    out.push_str("<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n");
    out.push_str("<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n");
    out.push_str("</atem:invoke>\n</atem:function_calls>\n\n");
    out.push_str("Tool Use Constraints:\n");
    out.push_str("You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.");
    out
}

fn render_valid_recipients(tools: Option<&[Value]>) -> String {
    let mut out = String::from("Use the appropriate recipient for each message:\n\n");
    let mut recipients = vec!["\"self\"".to_owned(), "\"commentary\"".to_owned()];
    out.push_str("- \"self\": private reasoning and tool planning.\n");
    out.push_str("- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");

    if let Some(tlist) = tools.filter(|t| !t.is_empty()) {
        let mut first_loose: Option<String> = None;
        let mut unique_names: BTreeSet<String> = BTreeSet::new();
        for tool in tlist {
            if tool.get("type").and_then(Value::as_str) == Some("namespace") {
                let n = tool.get("name").and_then(Value::as_str).unwrap_or("");
                unique_names.insert(format!("{n}.*"));
            } else if first_loose.is_none() {
                let fn_obj = tool.get("function").unwrap_or(tool);
                let n = fn_obj.get("name").and_then(Value::as_str).unwrap_or("");
                first_loose = Some(n.to_owned());
                unique_names.insert(format!("[func_name] (e.g., {n})"));
            }
        }
        for name in unique_names {
            recipients.push(format!("\"{}\"", esc_header(&name)));
        }
        out.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    recipients.push("\"user\"".to_owned());
    out.push_str("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n");
    out.push_str(&format!("\n# Valid recipients: {}.", recipients.join(", ")));
    out
}

pub fn normalize_muse_reasoning_effort(
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
) -> Result<(&'static str, u32)> {
    let eff = match reasoning_effort {
        None => match enable_thinking {
            Some(false) => "low",
            _ => "xhigh",
        },
        Some("off") | Some("none") | Some("minimal") | Some("low") => "low",
        Some("medium") => "medium",
        Some("high") => "high",
        Some("xhigh") => "xhigh",
        Some(other) => bail!("Unsupported reasoning_effort: {other}. Expected one of: low, medium, high, xhigh."),
    };
    let strength = match eff {
        "low" => 8,
        "medium" => 32,
        "high" => 256,
        _ => 512,
    };
    Ok((eff, strength))
}

fn current_utc_date_ymd() -> String {
    // Fast POSIX localtime_r YYYY-MM-DD (zero external chrono dependency!)
    unsafe {
        let now = libc::time(std::ptr::null_mut());
        let mut tm: libc::tm = std::mem::zeroed();
        libc::localtime_r(&now, &mut tm);
        format!("{:04}-{:02}-{:02}", tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday)
    }
}

pub fn encode_muse_chat_segments(
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    opts: &ChatTemplateOptions,
    current_date_override: Option<&str>,
) -> Result<(Vec<EncodeSegment>, &'static str)> {
    let (eff_str, eff_num) = normalize_muse_reasoning_effort(
        opts.enable_thinking,
        opts.reasoning_effort.as_deref(),
    )?;

    let (instructions, rest): (Option<String>, &[ChatMessage]) =
        if !messages.is_empty() && (messages[0].role == "system" || messages[0].role == "developer") {
            let inst = render_content_str(messages[0].content.as_ref())
                .replace("Reasoning effort", "Reasoning strength")
                .replace("Reasoning Effort", "Reasoning Strength")
                .replace("reasoning effort", "reasoning strength")
                .replace("REASONING EFFORT", "REASONING STRENGTH");
            (if inst.is_empty() { None } else { Some(inst) }, &messages[1..])
        } else {
            (None, messages)
        };

    let cur_date = current_date_override
        .map(str::to_owned)
        .unwrap_or_else(current_utc_date_ymd);

    let mut sys_parts: Vec<String> = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs".to_owned(),
        "Knowledge cutoff: 2026-02-28.".to_owned(),
    ];
    if !cur_date.is_empty() {
        sys_parts.push(format!("Current date: {cur_date}."));
    }
    if let Some(ref inst) = instructions {
        sys_parts.push(inst.clone());
    }
    let tools_nonempty = tools.filter(|t| !t.is_empty());
    if let Some(tlist) = tools_nonempty {
        sys_parts.push(render_tool_defs(tlist).trim().to_owned());
    }
    let inst_lower = instructions.as_deref().unwrap_or("").to_lowercase();
    if !inst_lower.contains("reasoning strength:") {
        sys_parts.push(format!("Reasoning strength: {eff_num}."));
    }
    sys_parts.push(render_valid_recipients(tools_nonempty).trim().to_owned());

    let mut segs: Vec<EncodeSegment> = Vec::with_capacity(rest.len() * 4 + 8);
    segs.push(EncodeSegment {
        text: format!("<|begin_of_text|><|start|>system<|message|>{}<|eot|>", sys_parts.join("\n\n")),
        allow_special: true,
    });

    for (idx, msg) in rest.iter().enumerate() {
        let role = msg.role.as_str();
        let end_token = if idx + 1 < rest.len() && rest[idx + 1].role == role {
            "<|eom|>"
        } else {
            "<|eot|>"
        };
        match role {
            "system" | "developer" => {
                let body = render_content_str(msg.content.as_ref());
                segs.push(EncodeSegment {
                    text: format!("<|start|>{role}<|message|>{body}<|eot|>"),
                    allow_special: true,
                });
            }
            "user" => {
                let body = render_content_str(msg.content.as_ref());
                segs.push(EncodeSegment {
                    text: "<|start|>user<|message|>".to_owned(),
                    allow_special: true,
                });
                if !body.is_empty() {
                    segs.push(EncodeSegment {
                        text: body,
                        allow_special: true, // `<|patch|>` / `<|video|>` must be recognized as special tokens; `<|` in user text was escaped to `< |`!
                    });
                }
                segs.push(EncodeSegment {
                    text: "<|eot|>".to_owned(),
                    allow_special: true,
                });
            }
            "tool" => {
                let mut tname = msg.name.clone().unwrap_or_default();
                if tname.is_empty() {
                    if let Some(ref tcid) = msg.tool_call_id {
                        tname = tcid.clone();
                        for m in messages {
                            if let Some(ref tcs) = m.tool_calls {
                                for tc in tcs {
                                    if tc.get("id").and_then(Value::as_str) == Some(tcid.as_str()) {
                                        if let Some(fn_name) = tc
                                            .get("function")
                                            .and_then(|f| f.get("name"))
                                            .and_then(Value::as_str)
                                        {
                                            tname = fn_name.to_owned();
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if tname.is_empty() {
                    bail!("tool message has no name and no matching tool_call_id");
                }
                let body = render_content_str(msg.content.as_ref());
                segs.push(EncodeSegment {
                    text: format!(
                        "<|start|>tool {}<|message|><tool_output name=\"{}\">\n{}\n</tool_output><|eot|>",
                        esc_header(&tname),
                        esc_attr(&tname),
                        body
                    ),
                    allow_special: true,
                });
            }
            "assistant" => {
                let reasoning = msg
                    .reasoning_content
                    .as_ref()
                    .or(msg.reasoning.as_ref())
                    .and_then(|v| match v {
                        Value::String(s) if !s.is_empty() => Some(s.clone()),
                        _ => None,
                    });
                if let Some(ref r) = reasoning {
                    segs.push(EncodeSegment {
                        text: format!("<|start|>assistant to=self<|message|>{}<|eom|>", esc(r)),
                        allow_special: true,
                    });
                }
                let body = render_content_str(msg.content.as_ref());
                if let Some(ref tcs) = msg.tool_calls.as_ref().filter(|v| !v.is_empty()) {
                    if !body.is_empty() {
                        segs.push(EncodeSegment {
                            text: format!("<|start|>assistant to=commentary<|message|>{body}<|eom|>"),
                            allow_special: true,
                        });
                    }
                    for (ti, tc) in tcs.iter().enumerate() {
                        let fn_name = tc
                            .get("function")
                            .and_then(|f| f.get("name"))
                            .or_else(|| tc.get("name"))
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        let atem = render_atem(tc)?;
                        let et = if ti + 1 == tcs.len() { end_token } else { "<|eom|>" };
                        segs.push(EncodeSegment {
                            text: format!(
                                "<|start|>assistant to={}<|message|>{atem}{et}",
                                esc_header(fn_name)
                            ),
                            allow_special: true,
                        });
                    }
                } else if !body.is_empty() || reasoning.is_none() {
                    segs.push(EncodeSegment {
                        text: format!("<|start|>assistant to=user<|message|>{body}<|eot|>"),
                        allow_special: true,
                    });
                }
            }
            _ => {}
        }
    }

    if opts.add_generation_prompt {
        segs.push(EncodeSegment {
            text: "<|start|>assistant".to_owned(),
            allow_special: true,
        });
    }

    Ok((segs, eff_str))
}

pub fn render_muse_chat_string(
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    opts: &ChatTemplateOptions,
    current_date_override: Option<&str>,
) -> Result<String> {
    let (segs, _) = encode_muse_chat_segments(messages, tools, opts, current_date_override)?;
    let mut out = String::new();
    for s in segs {
        out.push_str(&s.text);
    }
    Ok(out)
}

// Segment-level 128-bit hash BPE cache (reused identically from Qwen4 for 50x faster multi-turn CPU tokenization!)
struct MuseSegCache {
    tick: u64,
    map: FxHashMap<(u64, u64, usize), (u64, Arc<Vec<u32>>)>,
}

fn muse_seg_cache() -> &'static RwLock<MuseSegCache> {
    static CACHE: OnceLock<RwLock<MuseSegCache>> = OnceLock::new();
    CACHE.get_or_init(|| {
        RwLock::new(MuseSegCache {
            tick: 0,
            map: FxHashMap::default(),
        })
    })
}

fn seg_key(text: &str, allow_special: bool) -> (u64, u64, usize) {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325 ^ (allow_special as u64);
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4 ^ ((text.len() as u64).rotate_left(17));
    for &b in text.as_bytes() {
        h1 = (h1 ^ b as u64).wrapping_mul(0x1000_0000_01b3);
        h2 = (h2.rotate_left(5) ^ b as u64).wrapping_mul(0x9e37_79b1_85eb_ca87);
    }
    (h1, h2, text.len())
}

pub fn render_muse_chat_tokens(
    tok: &MuseTokenizer,
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    opts: &ChatTemplateOptions,
    current_date_override: Option<&str>,
) -> Result<(Vec<u32>, &'static str)> {
    let (segs, effort) = encode_muse_chat_segments(messages, tools, opts, current_date_override)?;
    let mut resolved: Vec<Option<Arc<Vec<u32>>>> = vec![None; segs.len()];
    let mut keys: Vec<Option<(u64, u64, usize)>> = vec![None; segs.len()];
    let mut miss_indices: Vec<usize> = Vec::new();
    let mut miss_bytes = 0usize;

    {
        let guard = muse_seg_cache().read().unwrap_or_else(|e| e.into_inner());
        for (i, s) in segs.iter().enumerate() {
            if s.text.len() >= 64 {
                let k = seg_key(&s.text, s.allow_special);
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

    if !miss_indices.is_empty() {
        let encoded: Vec<(usize, Arc<Vec<u32>>)> = if miss_bytes >= 2048 && miss_indices.len() >= 2 {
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

        let mut to_insert = Vec::new();
        for (idx, arc_v) in encoded {
            if let Some(k) = keys[idx] {
                to_insert.push((k, Arc::clone(&arc_v)));
            }
            resolved[idx] = Some(arc_v);
        }
        if !to_insert.is_empty() {
            let mut guard = muse_seg_cache().write().unwrap_or_else(|e| e.into_inner());
            guard.tick += 1;
            let t = guard.tick;
            for (k, v) in to_insert {
                guard.map.insert(k, (t, v));
            }
            if guard.map.len() > 16_384 {
                let mut ticks: Vec<u64> = guard.map.values().map(|(tk, _)| *tk).collect();
                let mid = ticks.len() / 2;
                let (_, cutoff, _) = ticks.select_nth_unstable(mid);
                let cut = *cutoff;
                guard.map.retain(|_, (tk, _)| *tk > cut);
            }
        }
    }

    let total: usize = resolved.iter().map(|o| o.as_ref().map_or(0, |v| v.len())).sum();
    let mut ids = Vec::with_capacity(total);
    for seg_ids in resolved.into_iter().flatten() {
        ids.extend_from_slice(&seg_ids);
    }
    Ok((ids, effort))
}

// ============================================================================
// Muse-Glimmer Channel-Scoped Streaming Reasoning + Content + ATEM Tool Parser
// ============================================================================

const MARKERS: &[&str] = &["<|eom|>", "<|eot|>", "<|start|>", "<|message|>"];

fn trim_open_body(mut s: &str) -> &str {
    loop {
        let orig = s;
        for m in MARKERS {
            let max_k = s.len().min(m.len() - 1);
            for k in (1..=max_k).rev() {
                if s.is_char_boundary(s.len() - k) && s.ends_with(&m[..k]) {
                    s = &s[..s.len() - k];
                    break;
                }
            }
        }
        // Hold back trailing " to=..." fragment that could grow into a bare channel header
        if let Some(pos) = s.rfind(|c: char| c.is_whitespace()) {
            let tail = &s[pos + 1..];
            if tail == "t" || tail == "to" || tail.starts_with("to=") && !tail.contains('<') {
                s = &s[..pos];
            }
        }
        if s.len() == orig.len() {
            return s;
        }
    }
}

struct MuseChannelMsg<'a> {
    recipient: Option<&'a str>,
    body: &'a str,
    closed: bool,
}

fn segment_muse_messages(text: &str) -> Vec<MuseChannelMsg<'_>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    let n = text.len();
    while pos < n {
        let Some(rel_msg) = text[pos..].find("<|message|>") else {
            break;
        };
        let msg_pos = pos + rel_msg;
        let header_slice = &text[pos..msg_pos];
        let recipient = header_slice
            .rfind("to=")
            .map(|p| header_slice[p + 3..].trim())
            .filter(|r| !r.is_empty() && !r.contains(char::is_whitespace));
        let body_start = msg_pos + "<|message|>".len();
        let rest = &text[body_start..];
        let mut body_end = n;
        let mut closed = false;
        let mut next_pos = n;
        for term in ["<|eom|>", "<|eot|>"] {
            if let Some(rel) = rest.find(term) {
                let abs = body_start + rel;
                if abs < body_end {
                    body_end = abs;
                    closed = true;
                    next_pos = abs + term.len();
                }
            }
        }
        if let Some(rel_st) = rest.find("<|start|>") {
            let abs = body_start + rel_st;
            if abs < body_end {
                body_end = abs;
                closed = false;
                next_pos = abs;
            }
        }
        // Also check if another `<|message|>` appears without `<|eom|>` (unterminated reasoning before tool call)
        if let Some(rel_nm) = rest.find("<|message|>") {
            let abs_nm = body_start + rel_nm;
            if abs_nm < body_end {
                if let Some(to_rel) = text[body_start..abs_nm].rfind("to=") {
                    let abs_to = body_start + to_rel;
                    body_end = abs_to;
                    closed = true;
                    next_pos = abs_to;
                }
            }
        }
        out.push(MuseChannelMsg {
            recipient,
            body: &text[body_start..body_end],
            closed,
        });
        pos = next_pos;
    }
    out
}

fn normalize_tool_name(emitted: &str, tools: Option<&[Value]>) -> String {
    let Some(tlist) = tools else {
        return emitted.to_owned();
    };
    let mut reg: Vec<&str> = Vec::new();
    for t in tlist {
        let fn_obj = t.get("function").unwrap_or(t);
        if let Some(n) = fn_obj.get("name").and_then(Value::as_str) {
            reg.push(n);
        }
    }
    if reg.is_empty() || reg.contains(&emitted) {
        return emitted.to_owned();
    }
    if let Some((head, tail)) = emitted.split_once('.') {
        if reg.contains(&head) {
            if tail == head {
                return head.to_owned();
            }
            let prefix = format!("{head}.");
            if !reg.iter().any(|r| r.starts_with(&prefix)) {
                return head.to_owned();
            }
        }
    }
    emitted.to_owned()
}

pub fn parse_atem_invokes(text: &str, start_idx: usize, tools: Option<&[Value]>) -> Vec<ParsedToolCall> {
    let mut calls = Vec::new();
    let mut cursor = 0usize;
    let mut idx = start_idx;
    while let Some(rel_inv) = text[cursor..].find("<atem:invoke") {
        let inv_start = cursor + rel_inv;
        let Some(rel_end) = text[inv_start..].find("</atem:invoke>") else {
            break;
        };
        let block = &text[inv_start..inv_start + rel_end];
        let Some(gt) = block.find('>') else {
            cursor = inv_start + rel_end + "</atem:invoke>".len();
            continue;
        };
        let open_tag = &block[..gt];
        let raw_name = open_tag
            .find("name=\"")
            .and_then(|p| {
                let s = &open_tag[p + 6..];
                s.find('"').map(|e| &s[..e])
            })
            .unwrap_or("");
        let name = normalize_tool_name(raw_name, tools);
        let body = &block[gt + 1..];
        let mut args = Map::new();
        let mut pcur = 0usize;
        while let Some(rp) = body[pcur..].find("<atem:parameter") {
            let ps = pcur + rp;
            let Some(pgt) = body[ps..].find('>') else {
                break;
            };
            let ptag = &body[ps..ps + pgt];
            let key = ptag
                .find("name=\"")
                .and_then(|p| {
                    let s = &ptag[p + 6..];
                    s.find('"').map(|e| &s[..e])
                })
                .unwrap_or("")
                .to_owned();
            let vstart = ps + pgt + 1;
            let Some(vend_rel) = body[vstart..].find("</atem:parameter>") else {
                break;
            };
            let raw_val = &body[vstart..vstart + vend_rel];
            let json_val = serde_json::from_str::<Value>(raw_val)
                .unwrap_or_else(|_| Value::String(raw_val.to_owned()));
            args.insert(key, json_val);
            pcur = vstart + vend_rel + "</atem:parameter>".len();
        }
        calls.push(ParsedToolCall {
            id: format!("call_magnon_{idx}"),
            name,
            arguments: Value::Object(args).to_string(),
        });
        idx += 1;
        cursor = inv_start + rel_end + "</atem:invoke>".len();
    }
    calls
}

/// Non-streaming Muse-Glimmer channel + ATEM tool-call extractor.
pub fn parse_muse_output(
    text: &str,
    tools: Option<&[Value]>,
) -> (String, String, Vec<ParsedToolCall>) {
    let msgs = segment_muse_messages(text);
    if msgs.is_empty() {
        // Fallback if framing was absent
        let calls = parse_atem_invokes(text, 0, tools);
        if !calls.is_empty() {
            return (String::new(), String::new(), calls);
        }
        return (String::new(), text.to_owned(), Vec::new());
    }
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut calls = Vec::new();
    for m in msgs {
        match m.recipient {
            Some("self") | None => {
                if !reasoning.is_empty() && !m.body.is_empty() {
                    reasoning.push('\n');
                }
                reasoning.push_str(m.body);
            }
            Some("user") | Some("commentary") => {
                if !m.body.contains("<atem:invoke") && !m.body.contains("<atem:function_calls>") {
                    content.push_str(m.body);
                }
            }
            Some("developer") => {}
            Some(_) => {
                let parsed = parse_atem_invokes(m.body, calls.len(), tools);
                calls.extend(parsed);
            }
        }
    }
    (reasoning, content, calls)
}

/// Streaming Muse-Glimmer channel-aware reasoning parser (`to=self` -> reasoning, `to=user`/`to=commentary` -> normal, `to=<tool>` -> pass framed ATEM to tool parser!).
pub struct MuseReasoningParser {
    full_text: String,
    emitted_reasoning_len: usize,
    emitted_normal_len: usize,
    emitted_tool_msgs: usize,
}

impl MuseReasoningParser {
    pub fn new(_thinking_enabled: bool) -> Self {
        Self {
            full_text: String::new(),
            emitted_reasoning_len: 0,
            emitted_normal_len: 0,
            emitted_tool_msgs: 0,
        }
    }

    pub fn push(&mut self, new_text: &str) -> ReasoningDelta {
        self.full_text.push_str(new_text);
        let msgs = segment_muse_messages(&self.full_text);
        if msgs.is_empty() {
            return ReasoningDelta::default();
        }
        let mut cur_r = String::new();
        let mut cur_n = String::new();
        let mut tool_out = String::new();
        let mut tool_idx = 0usize;

        for m in &msgs {
            let safe_body = if m.closed { m.body } else { trim_open_body(m.body) };
            match m.recipient {
                Some("self") | None => {
                    if !cur_r.is_empty() && !safe_body.is_empty() {
                        cur_r.push('\n');
                    }
                    cur_r.push_str(safe_body);
                }
                Some("user") | Some("commentary") => {
                    if !safe_body.contains("<atem:invoke") && !safe_body.contains("<atem:function_calls>") {
                        cur_n.push_str(safe_body);
                    }
                }
                Some("developer") => {}
                Some(_) => {
                    if m.closed || m.body.contains("</atem:invoke>") {
                        if tool_idx >= self.emitted_tool_msgs {
                            tool_out.push_str(m.body);
                            self.emitted_tool_msgs = tool_idx + 1;
                        }
                    }
                    tool_idx += 1;
                }
            }
        }

        let mut delta = ReasoningDelta::default();
        if cur_r.len() > self.emitted_reasoning_len && cur_r.is_char_boundary(self.emitted_reasoning_len) {
            delta.reasoning_text = cur_r[self.emitted_reasoning_len..].to_owned();
            self.emitted_reasoning_len = cur_r.len();
        }
        if cur_n.len() > self.emitted_normal_len && cur_n.is_char_boundary(self.emitted_normal_len) {
            delta.normal_text.push_str(&cur_n[self.emitted_normal_len..]);
            self.emitted_normal_len = cur_n.len();
        }
        if !tool_out.is_empty() {
            delta.normal_text.push_str(&tool_out);
        }
        delta
    }

    pub fn flush(&mut self) -> ReasoningDelta {
        let msgs = segment_muse_messages(&self.full_text);
        if msgs.is_empty() {
            // If raw text had no channel header at all, flush as normal text
            if !self.full_text.is_empty() && self.emitted_normal_len == 0 {
                let s = std::mem::take(&mut self.full_text);
                self.emitted_normal_len = s.len();
                return ReasoningDelta {
                    reasoning_text: String::new(),
                    normal_text: s,
                };
            }
            return ReasoningDelta::default();
        }
        let mut cur_r = String::new();
        let mut cur_n = String::new();
        let mut tool_out = String::new();
        let mut tool_idx = 0usize;
        for m in &msgs {
            match m.recipient {
                Some("self") | None => {
                    if !cur_r.is_empty() && !m.body.is_empty() {
                        cur_r.push('\n');
                    }
                    cur_r.push_str(m.body);
                }
                Some("user") | Some("commentary") => {
                    if !m.body.contains("<atem:invoke") && !m.body.contains("<atem:function_calls>") {
                        cur_n.push_str(m.body);
                    }
                }
                Some("developer") => {}
                Some(_) => {
                    if tool_idx >= self.emitted_tool_msgs {
                        tool_out.push_str(m.body);
                        self.emitted_tool_msgs = tool_idx + 1;
                    }
                    tool_idx += 1;
                }
            }
        }
        let mut delta = ReasoningDelta::default();
        if cur_r.len() > self.emitted_reasoning_len && cur_r.is_char_boundary(self.emitted_reasoning_len) {
            delta.reasoning_text = cur_r[self.emitted_reasoning_len..].to_owned();
            self.emitted_reasoning_len = cur_r.len();
        }
        if cur_n.len() > self.emitted_normal_len && cur_n.is_char_boundary(self.emitted_normal_len) {
            delta.normal_text.push_str(&cur_n[self.emitted_normal_len..]);
            self.emitted_normal_len = cur_n.len();
        }
        if !tool_out.is_empty() {
            delta.normal_text.push_str(&tool_out);
        }
        delta
    }
}

/// Streaming ATEM tool-call parser (consumes normal/tool output forwarded from `MuseReasoningParser`).
pub struct MuseStreamToolParser {
    enabled: bool,
    buffer: String,
    call_idx: usize,
    tools: Vec<Value>,
}

impl MuseStreamToolParser {
    pub fn new(enabled: bool, tools: Option<&[Value]>) -> Self {
        Self {
            enabled,
            buffer: String::new(),
            call_idx: 0,
            tools: tools.map(|t| t.to_vec()).unwrap_or_default(),
        }
    }

    pub fn push(&mut self, new_text: &str) -> StreamToolDelta {
        if !self.enabled {
            return StreamToolDelta {
                normal_text: new_text.to_owned(),
                tool_calls: Vec::new(),
            };
        }
        let mut cur = std::mem::take(&mut self.buffer);
        cur.push_str(new_text);
        let mut out = StreamToolDelta::default();
        let tools_opt = if self.tools.is_empty() {
            None
        } else {
            Some(self.tools.as_slice())
        };

        loop {
            if let Some(pos) = cur.find("<atem:function_calls>") {
                out.normal_text.push_str(&cur[..pos]);
                let after = &cur[pos..];
                if let Some(end_rel) = after.find("</atem:function_calls>") {
                    let block = &after[..end_rel + "</atem:function_calls>".len()];
                    let calls = parse_atem_invokes(block, self.call_idx, tools_opt);
                    self.call_idx += calls.len();
                    out.tool_calls.extend(calls);
                    cur = after[end_rel + "</atem:function_calls>".len()..].to_owned();
                    continue;
                } else {
                    self.buffer = after.to_owned();
                    break;
                }
            } else if let Some(pos) = cur.find("<atem:invoke") {
                out.normal_text.push_str(&cur[..pos]);
                let after = &cur[pos..];
                if let Some(end_rel) = after.find("</atem:invoke>") {
                    let block = &after[..end_rel + "</atem:invoke>".len()];
                    let calls = parse_atem_invokes(block, self.call_idx, tools_opt);
                    self.call_idx += calls.len();
                    out.tool_calls.extend(calls);
                    cur = after[end_rel + "</atem:invoke>".len()..].to_owned();
                    continue;
                } else {
                    self.buffer = after.to_owned();
                    break;
                }
            } else {
                // Hold back partial `<atem:function_calls>` or `<atem:invoke` prefix
                let mut hold = 0usize;
                for needle in ["<atem:function_calls>", "<atem:invoke"] {
                    let max_k = cur.len().min(needle.len() - 1);
                    for k in (1..=max_k).rev() {
                        if cur.is_char_boundary(cur.len() - k) && cur.ends_with(&needle[..k]) {
                            hold = hold.max(k);
                            break;
                        }
                    }
                }
                let split = cur.len() - hold;
                out.normal_text.push_str(&cur[..split]);
                self.buffer = cur[split..].to_owned();
                break;
            }
        }
        out
    }

    pub fn flush(&mut self) -> StreamToolDelta {
        let rem = std::mem::take(&mut self.buffer);
        if rem.is_empty() {
            return StreamToolDelta::default();
        }
        let tools_opt = if self.tools.is_empty() {
            None
        } else {
            Some(self.tools.as_slice())
        };
        let calls = parse_atem_invokes(&rem, self.call_idx, tools_opt);
        if !calls.is_empty() {
            self.call_idx += calls.len();
            StreamToolDelta {
                normal_text: String::new(),
                tool_calls: calls,
            }
        } else {
            StreamToolDelta {
                normal_text: rem,
                tool_calls: Vec::new(),
            }
        }
    }
}
