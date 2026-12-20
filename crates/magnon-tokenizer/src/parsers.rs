//! Streaming Qwen4 Reasoning Parser (`<think>...</think>`) and Tool Call Parser (`<tool_call>...</tool_call>`).

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const TOOL_OPEN: &str = "<tool_call>";
const TOOL_CLOSE: &str = "</tool_call>";

#[derive(Debug, Clone, Default)]
pub struct ReasoningDelta {
    pub reasoning_text: String,
    pub normal_text: String,
}

/// Exact port of SGLang's `Qwen4ReasoningDetector`.
pub struct Qwen4ReasoningParser {
    in_reasoning: bool,
    at_output_start: bool,
    buffer: String,
}

impl Qwen4ReasoningParser {
    pub fn new(thinking_enabled: bool) -> Self {
        Self {
            in_reasoning: thinking_enabled,
            at_output_start: true,
            buffer: String::new(),
        }
    }

    fn partial_suffix_len(s: &str, needle: &str) -> usize {
        let max_k = s.len().min(needle.len().saturating_sub(1));
        for k in (1..=max_k).rev() {
            if s.is_char_boundary(s.len() - k) && s[s.len() - k..] == needle[..k] {
                return k;
            }
        }
        0
    }

    pub fn push(&mut self, new_text: &str) -> ReasoningDelta {
        if !self.in_reasoning {
            return ReasoningDelta {
                reasoning_text: String::new(),
                normal_text: new_text.to_owned(),
            };
        }
        let mut current = std::mem::take(&mut self.buffer);
        current.push_str(new_text);

        if self.at_output_start {
            if THINK_OPEN.starts_with(&current) && current != THINK_OPEN {
                self.buffer = current;
                return ReasoningDelta::default();
            }
            if let Some(stripped) = current.strip_prefix(THINK_OPEN) {
                current = stripped.to_owned();
            }
            self.at_output_start = false;
        }

        if let Some(pos) = current.find(THINK_CLOSE) {
            let reasoning_text = current[..pos].to_owned();
            let normal_text = current[pos + THINK_CLOSE.len()..].to_owned();
            self.in_reasoning = false;
            return ReasoningDelta {
                reasoning_text,
                normal_text,
            };
        }

        let hold = Self::partial_suffix_len(&current, THINK_CLOSE);
        let split = current.len() - hold;
        self.buffer = current[split..].to_owned();
        ReasoningDelta {
            reasoning_text: current[..split].to_owned(),
            normal_text: String::new(),
        }
    }

    pub fn flush(&mut self) -> ReasoningDelta {
        let rem = std::mem::take(&mut self.buffer);
        if self.in_reasoning {
            ReasoningDelta {
                reasoning_text: rem,
                normal_text: String::new(),
            }
        } else {
            ReasoningDelta {
                reasoning_text: String::new(),
                normal_text: rem,
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String, // JSON string
}

/// Non-streaming Qwen4 tool-call extractor (`<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>`).
pub fn parse_qwen4_tool_calls(text: &str) -> (String, Vec<ParsedToolCall>) {
    let mut normal = String::new();
    let mut calls = Vec::new();
    let mut cursor = 0usize;
    let mut call_idx = 0usize;

    while let Some(rel_open) = text[cursor..].find(TOOL_OPEN) {
        let open_pos = cursor + rel_open;
        normal.push_str(&text[cursor..open_pos]);
        let after_open = open_pos + TOOL_OPEN.len();
        let Some(rel_close) = text[after_open..].find(TOOL_CLOSE) else {
            normal.push_str(&text[open_pos..]);
            return (normal, calls);
        };
        let block = &text[after_open..after_open + rel_close];
        if let Some(call) = parse_single_tool_block(block, call_idx) {
            calls.push(call);
            call_idx += 1;
        } else {
            normal.push_str(&text[open_pos..after_open + rel_close + TOOL_CLOSE.len()]);
        }
        cursor = after_open + rel_close + TOOL_CLOSE.len();
    }
    normal.push_str(&text[cursor..]);
    (normal, calls)
}

fn parse_single_tool_block(block: &str, idx: usize) -> Option<ParsedToolCall> {
    let trimmed = block.trim();
    let rest = trimmed.strip_prefix("<function=")?;
    let gt = rest.find('>')?;
    let name = rest[..gt].trim().to_owned();
    let body_with_close = &rest[gt + 1..];
    let body = body_with_close
        .rsplit_once("</function>")
        .map(|(b, _)| b)
        .unwrap_or(body_with_close);

    let mut args = Map::new();
    let mut pos = 0usize;
    while let Some(rel_p) = body[pos..].find("<parameter=") {
        let p_start = pos + rel_p + "<parameter=".len();
        let Some(rel_gt) = body[p_start..].find('>') else {
            break;
        };
        let key = body[p_start..p_start + rel_gt].trim().to_owned();
        let mut val_start = p_start + rel_gt + 1;
        if body[val_start..].starts_with("\r\n") {
            val_start += 2;
        } else if body[val_start..].starts_with('\n') {
            val_start += 1;
        }
        let Some(rel_end) = body[val_start..].find("</parameter>") else {
            break;
        };
        let mut val_end = val_start + rel_end;
        if val_end >= 2 && &body[val_end - 2..val_end] == "\r\n" {
            val_end -= 2;
        } else if val_end >= 1 && &body[val_end - 1..val_end] == "\n" {
            val_end -= 1;
        }
        let raw_val = &body[val_start..val_end];
        let json_val = serde_json::from_str::<Value>(raw_val)
            .unwrap_or_else(|_| Value::String(raw_val.to_owned()));
        args.insert(key, json_val);
        pos = val_start + rel_end + "</parameter>".len();
    }

    Some(ParsedToolCall {
        id: format!("call_magnon_{idx}"),
        name,
        arguments: Value::Object(args).to_string(),
    })
}
