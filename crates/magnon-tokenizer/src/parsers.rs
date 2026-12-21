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
        let sb = s.as_bytes();
        let nb = needle.as_bytes();
        let max_k = sb.len().min(nb.len().saturating_sub(1));
        for k in (1..=max_k).rev() {
            if sb.ends_with(&nb[..k]) && s.is_char_boundary(sb.len() - k) {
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
    parse_qwen4_tool_calls_with_schemas(text, None)
}

pub fn parse_qwen4_tool_calls_with_schemas(
    text: &str,
    tools: Option<&[Value]>,
) -> (String, Vec<ParsedToolCall>) {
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
        if let Some(call) = parse_single_tool_block(block, call_idx, tools) {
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

#[derive(Debug, Clone, Default)]
pub struct StreamToolDelta {
    pub normal_text: String,
    pub tool_calls: Vec<ParsedToolCall>,
}

/// Incremental streaming Qwen4 tool-call splitter:
/// - Streams normal text immediately without delay (only holding partial `<tool_call>` prefix).
/// - Buffers `<tool_call>...</tool_call>` blocks and emits structured `ParsedToolCall`s upon `</tool_call>`.
pub struct Qwen4StreamToolParser {
    enabled: bool,
    in_tool: bool,
    buffer: String,
    call_idx: usize,
    tools: Vec<Value>,
}

impl Qwen4StreamToolParser {
    pub fn new(enabled: bool, tools: Option<&[Value]>) -> Self {
        Self {
            enabled,
            in_tool: false,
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
            if !self.in_tool {
                if let Some(pos) = cur.find(TOOL_OPEN) {
                    out.normal_text.push_str(&cur[..pos]);
                    cur = cur[pos + TOOL_OPEN.len()..].to_owned();
                    self.in_tool = true;
                    continue;
                }
                let hold = Qwen4ReasoningParser::partial_suffix_len(&cur, TOOL_OPEN);
                let split = cur.len() - hold;
                out.normal_text.push_str(&cur[..split]);
                self.buffer = cur[split..].to_owned();
                break;
            } else {
                if let Some(pos) = cur.find(TOOL_CLOSE) {
                    let block = &cur[..pos];
                    if let Some(call) = parse_single_tool_block(block, self.call_idx, tools_opt) {
                        out.tool_calls.push(call);
                        self.call_idx += 1;
                    } else {
                        out.normal_text.push_str(TOOL_OPEN);
                        out.normal_text.push_str(block);
                        out.normal_text.push_str(TOOL_CLOSE);
                    }
                    cur = cur[pos + TOOL_CLOSE.len()..].to_owned();
                    self.in_tool = false;
                    continue;
                }
                self.buffer = cur;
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
        if self.in_tool {
            self.in_tool = false;
            // Incomplete `<tool_call>` (e.g. hit max_output_tokens) -> return as raw text
            StreamToolDelta {
                normal_text: format!("{TOOL_OPEN}{rem}"),
                tool_calls: Vec::new(),
            }
        } else {
            StreamToolDelta {
                normal_text: rem,
                tool_calls: Vec::new(),
            }
        }
    }
}

fn param_is_string_schema(tools: Option<&[Value]>, fn_name: &str, param_key: &str) -> bool {
    let Some(list) = tools else {
        return false;
    };
    for t in list {
        let fn_obj = t.get("function").unwrap_or(t);
        if fn_obj.get("name").and_then(Value::as_str) == Some(fn_name) {
            if let Some(pt) = fn_obj
                .get("parameters")
                .and_then(|p| p.get("properties"))
                .and_then(|props| props.get(param_key))
                .and_then(|prop| prop.get("type"))
                .and_then(Value::as_str)
            {
                return pt == "string";
            }
        }
    }
    false
}

fn parse_single_tool_block(
    block: &str,
    idx: usize,
    tools: Option<&[Value]>,
) -> Option<ParsedToolCall> {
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
        let val_end = val_start + rel_end;
        let mut raw_val = &body[val_start..val_end];
        if let Some(stripped) = raw_val.strip_suffix("\r\n") {
            raw_val = stripped;
        } else if let Some(stripped) = raw_val.strip_suffix('\n') {
            raw_val = stripped;
        }
        let json_val = if param_is_string_schema(tools, &name, &key) {
            Value::String(raw_val.to_owned())
        } else {
            serde_json::from_str::<Value>(raw_val)
                .unwrap_or_else(|_| Value::String(raw_val.to_owned()))
        };
        args.insert(key, json_val);
        pos = val_start + rel_end + "</parameter>".len();
    }

    Some(ParsedToolCall {
        id: format!("call_magnon_{idx}"),
        name,
        arguments: Value::Object(args).to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_param_ending_with_multibyte_utf8_no_newline() {
        // Exact repro of production crash: parameter value ends with 3-byte Chinese char '装' right before </parameter>
        let raw = "<tool_call>\n<function=shell>\n<parameter=description>\n停止当前任务并用清华源重新安装</parameter>\n<parameter=cmd>\necho 🚀</parameter>\n</function>\n</tool_call>";
        let (normal, calls) = parse_qwen4_tool_calls(raw);
        assert!(normal.is_empty());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "shell");
        let v: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(v["description"], "停止当前任务并用清华源重新安装");
        assert_eq!(v["cmd"], "echo 🚀");
    }

    #[test]
    fn tool_param_empty_after_newline_never_underflows() {
        let raw = "<tool_call>\n<function=noop>\n<parameter=a>\n</parameter>\n<parameter=b></parameter>\n<parameter=c>\r\n</parameter>\n</function>\n</tool_call>";
        let (_, calls) = parse_qwen4_tool_calls(raw);
        assert_eq!(calls.len(), 1);
        let v: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(v["a"], "");
        assert_eq!(v["b"], "");
        assert_eq!(v["c"], "");
    }

    #[test]
    fn streaming_reasoning_and_tool_parser_char_by_char_utf8() {
        let full = "<think>先检查中文装包状态🚀</think>准备调用工具：<tool_call>\n<function=run>\n<parameter=msg>安装完成</parameter>\n</function>\n</tool_call>完成！";
        let mut rp = Qwen4ReasoningParser::new(true);
        let mut tp = Qwen4StreamToolParser::new(true, None);
        let mut r_acc = String::new();
        let mut n_acc = String::new();
        let mut calls = Vec::new();
        for ch in full.chars() {
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            let rd = rp.push(s);
            r_acc.push_str(&rd.reasoning_text);
            if !rd.normal_text.is_empty() {
                let td = tp.push(&rd.normal_text);
                n_acc.push_str(&td.normal_text);
                calls.extend(td.tool_calls);
            }
        }
        let rd = rp.flush();
        r_acc.push_str(&rd.reasoning_text);
        if !rd.normal_text.is_empty() {
            let td = tp.push(&rd.normal_text);
            n_acc.push_str(&td.normal_text);
            calls.extend(td.tool_calls);
        }
        let td = tp.flush();
        n_acc.push_str(&td.normal_text);
        calls.extend(td.tool_calls);

        assert_eq!(r_acc, "先检查中文装包状态🚀");
        assert_eq!(n_acc, "准备调用工具：完成！");
        assert_eq!(calls.len(), 1);
        let v: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(v["msg"], "安装完成");
    }
}
