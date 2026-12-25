pub mod bpe;
pub mod chat_template;
pub mod hy4_bpe;
pub mod hy4_dialect;
pub mod muse_bpe;
pub mod muse_dialect;
pub mod parsers;

use anyhow::Result;
use serde_json::Value;
use std::path::Path;

pub use bpe::{IncrementalDecoder, QWEN4_VOCAB_SIZE, Qwen4Tokenizer};
pub use chat_template::{
    ChatMessage, ChatTemplateOptions, EncodeSegment, encode_chat_segments,
    normalize_thinking_controls, render_chat_string, render_chat_tokens,
};
pub use hy4_bpe::{HY4_VOCAB_SIZE, Hy4Tokenizer};
pub use hy4_dialect::{
    Hy4ReasoningParser, Hy4StreamToolParser, normalize_hy4_reasoning_effort,
    parse_hy4_tool_calls, render_hy4_chat_string, render_hy4_chat_tokens,
};
pub use muse_bpe::{MUSE_VOCAB_SIZE, MuseTokenizer};
pub use muse_dialect::{
    MuseReasoningParser, MuseStreamToolParser, encode_muse_chat_segments,
    normalize_muse_reasoning_effort, parse_atem_invokes, parse_muse_output,
    render_muse_chat_string, render_muse_chat_tokens,
};
pub use parsers::{
    ParsedToolCall, Qwen4ReasoningParser, Qwen4StreamToolParser, ReasoningDelta, StreamToolDelta,
    parse_qwen4_tool_calls, parse_qwen4_tool_calls_with_schemas,
};

/// Unified multi-model tokenizer & chat dialect abstraction (Qwen4 + Muse-Glimmer + Hy4.1-flash).
pub enum ModelTokenizer {
    Qwen4(Qwen4Tokenizer),
    MuseGlimmer(MuseTokenizer),
    Hy4Flash(Hy4Tokenizer),
}

impl ModelTokenizer {
    pub fn from_model_dir(model_dir: impl AsRef<Path>) -> Result<Self> {
        let dir = model_dir.as_ref();
        if dir.join("tiktoken.model").exists() {
            return Ok(Self::Qwen4(Qwen4Tokenizer::from_model_dir(dir)?));
        }
        let cfg_path = dir.join("config.json");
        if let Ok(raw) = std::fs::read_to_string(&cfg_path) {
            if let Ok(v) = serde_json::from_str::<Value>(&raw) {
                let mt = v.get("model_type").and_then(Value::as_str).unwrap_or("");
                let is_hy4 = mt == "hy_v4_flash"
                    || v.get("architectures")
                        .and_then(Value::as_array)
                        .map_or(false, |arr| {
                            arr.iter()
                                .filter_map(Value::as_str)
                                .any(|s| s.contains("HYV4Flash"))
                        });
                if is_hy4 {
                    return Ok(Self::Hy4Flash(Hy4Tokenizer::from_model_dir(dir)?));
                }
            }
        }
        Ok(Self::MuseGlimmer(MuseTokenizer::from_model_dir(dir)?))
    }

    pub fn is_muse_glimmer(&self) -> bool {
        matches!(self, Self::MuseGlimmer(_))
    }

    pub fn is_hy4_flash(&self) -> bool {
        matches!(self, Self::Hy4Flash(_))
    }

    pub fn vocab_size(&self) -> usize {
        match self {
            Self::Qwen4(t) => t.vocab_size(),
            Self::MuseGlimmer(t) => t.vocab_size(),
            Self::Hy4Flash(t) => t.vocab_size(),
        }
    }

    pub fn eos_token_ids(&self) -> Vec<u32> {
        match self {
            Self::Qwen4(_) => vec![248_044, 248_046],
            Self::MuseGlimmer(t) => t.eos_token_ids.clone(),
            Self::Hy4Flash(t) => t.eos_token_ids.clone(),
        }
    }

    pub fn image_pad_id(&self) -> u32 {
        match self {
            Self::Qwen4(t) => t.image_pad_id,
            Self::MuseGlimmer(t) => t.patch_token_id,
            Self::Hy4Flash(t) => t.image_pad_id,
        }
    }

    pub fn is_special_id(&self, id: u32) -> bool {
        match self {
            Self::Qwen4(t) => t.is_special_id(id),
            Self::MuseGlimmer(t) => t.is_special_id(id),
            Self::Hy4Flash(t) => t.is_special_id(id),
        }
    }

    pub fn encode(&self, text: &str, allow_special: bool) -> Vec<u32> {
        match self {
            Self::Qwen4(t) => t.encode(text, allow_special),
            Self::MuseGlimmer(t) => t.encode(text, allow_special),
            Self::Hy4Flash(t) => t.encode(text, allow_special),
        }
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        match self {
            Self::Qwen4(t) => t.decode(ids, skip_special_tokens),
            Self::MuseGlimmer(t) => t.decode(ids, skip_special_tokens),
            Self::Hy4Flash(t) => t.decode(ids, skip_special_tokens),
        }
    }

    pub fn decode_single_token_bytes(&self, id: u32) -> &[u8] {
        match self {
            Self::Qwen4(t) => t.decode_single_token_bytes(id),
            Self::MuseGlimmer(t) => t.decode_single_token_bytes(id),
            Self::Hy4Flash(t) => t.decode_single_token_bytes(id),
        }
    }

    pub fn render_chat_tokens(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Value]>,
        opts: &ChatTemplateOptions,
    ) -> Result<(Vec<u32>, &'static str)> {
        match self {
            Self::Qwen4(t) => render_chat_tokens(t, messages, tools, opts),
            Self::MuseGlimmer(t) => render_muse_chat_tokens(t, messages, tools, opts, None),
            Self::Hy4Flash(t) => render_hy4_chat_tokens(t, messages, tools, opts),
        }
    }

    pub fn render_chat_string(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Value]>,
        opts: &ChatTemplateOptions,
    ) -> Result<String> {
        match self {
            Self::Qwen4(_) => render_chat_string(messages, tools, opts),
            Self::MuseGlimmer(_) => render_muse_chat_string(messages, tools, opts, None),
            Self::Hy4Flash(_) => render_hy4_chat_string(messages, tools, opts),
        }
    }

    pub fn new_reasoning_parser(&self, thinking_enabled: bool) -> UnifiedReasoningParser {
        match self {
            Self::Qwen4(_) => UnifiedReasoningParser::Qwen4(Qwen4ReasoningParser::new(thinking_enabled)),
            Self::MuseGlimmer(_) => {
                UnifiedReasoningParser::MuseGlimmer(MuseReasoningParser::new(thinking_enabled))
            }
            Self::Hy4Flash(_) => {
                UnifiedReasoningParser::Hy4Flash(Hy4ReasoningParser::new(thinking_enabled))
            }
        }
    }

    pub fn new_tool_parser(&self, enabled: bool, tools: Option<&[Value]>) -> UnifiedStreamToolParser {
        match self {
            Self::Qwen4(_) => UnifiedStreamToolParser::Qwen4(Qwen4StreamToolParser::new(enabled, tools)),
            Self::MuseGlimmer(_) => {
                UnifiedStreamToolParser::MuseGlimmer(MuseStreamToolParser::new(enabled, tools))
            }
            Self::Hy4Flash(_) => UnifiedStreamToolParser::Hy4Flash(Hy4StreamToolParser::new(enabled)),
        }
    }

    pub fn parse_tool_calls_with_schemas(
        &self,
        text: &str,
        tools: Option<&[Value]>,
    ) -> (String, Vec<ParsedToolCall>) {
        match self {
            Self::Qwen4(_) => parse_qwen4_tool_calls_with_schemas(text, tools),
            Self::MuseGlimmer(_) => {
                let mut tp = MuseStreamToolParser::new(true, tools);
                let mut d = tp.push(text);
                let fl = tp.flush();
                d.normal_text.push_str(&fl.normal_text);
                d.tool_calls.extend(fl.tool_calls);
                (d.normal_text, d.tool_calls)
            }
            Self::Hy4Flash(_) => parse_hy4_tool_calls(text),
        }
    }
}

pub enum UnifiedReasoningParser {
    Qwen4(Qwen4ReasoningParser),
    MuseGlimmer(MuseReasoningParser),
    Hy4Flash(Hy4ReasoningParser),
}

impl UnifiedReasoningParser {
    pub fn push(&mut self, new_text: &str) -> ReasoningDelta {
        match self {
            Self::Qwen4(p) => p.push(new_text),
            Self::MuseGlimmer(p) => p.push(new_text),
            Self::Hy4Flash(p) => p.push(new_text),
        }
    }

    pub fn flush(&mut self) -> ReasoningDelta {
        match self {
            Self::Qwen4(p) => p.flush(),
            Self::MuseGlimmer(p) => p.flush(),
            Self::Hy4Flash(p) => p.flush(),
        }
    }
}

pub enum UnifiedStreamToolParser {
    Qwen4(Qwen4StreamToolParser),
    MuseGlimmer(MuseStreamToolParser),
    Hy4Flash(Hy4StreamToolParser),
}

impl UnifiedStreamToolParser {
    pub fn push(&mut self, new_text: &str) -> StreamToolDelta {
        match self {
            Self::Qwen4(p) => p.push(new_text),
            Self::MuseGlimmer(p) => p.push(new_text),
            Self::Hy4Flash(p) => p.push(new_text),
        }
    }

    pub fn flush(&mut self) -> StreamToolDelta {
        match self {
            Self::Qwen4(p) => p.flush(),
            Self::MuseGlimmer(p) => p.flush(),
            Self::Hy4Flash(p) => p.flush(),
        }
    }
}

#[cfg(test)]
mod muse_tests {
    use super::*;

    #[test]
    fn muse_tokenizer_and_chat_template_bit_exact_golden() {
        let model_dir_str = match std::env::var("MUSE_MODEL_DIR") {
            Ok(v) if !v.is_empty() => v,
            _ => return,
        };
        let model_dir = Path::new(&model_dir_str);
        let golden_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/golden_muse_tokenizer.json");
        if !model_dir.exists() || !golden_path.exists() {
            return;
        }
        let tok = MuseTokenizer::from_model_dir(model_dir).expect("load MuseTokenizer");
        let data: Value = serde_json::from_str(&std::fs::read_to_string(&golden_path).unwrap()).unwrap();

        for (i, item) in data["raw"].as_array().unwrap().iter().enumerate() {
            let text = item["text"].as_str().unwrap();
            let exp_ids: Vec<u32> = item["ids_no_bos"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let exp_dec = item["decoded"].as_str().unwrap();
            let exp_dec_skip = item["decoded_skip_special"].as_str().unwrap();
            let got_ids = tok.encode(text, true);
            assert_eq!(got_ids, exp_ids, "RAW #{i} ids mismatch for {text:?}");
            assert_eq!(tok.decode(&got_ids, false), exp_dec, "RAW #{i} decode mismatch");
            assert_eq!(tok.decode(&got_ids, true), exp_dec_skip, "RAW #{i} decode(skip_special) mismatch");
        }

        for item in data["chat"].as_array().unwrap() {
            let name = item["name"].as_str().unwrap();
            let msgs: Vec<ChatMessage> = serde_json::from_value(item["messages"].clone()).unwrap();
            let tools: Option<Vec<Value>> = item
                .get("tools")
                .and_then(Value::as_array)
                .cloned();
            let eff = item["reasoning_effort"].as_str().unwrap();
            let cur_date = item["current_date"].as_str().unwrap();
            let exp_str = item["rendered"].as_str().unwrap();
            let exp_ids: Vec<u32> = item["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let opts = ChatTemplateOptions {
                add_generation_prompt: true,
                enable_thinking: None,
                reasoning_effort: Some(eff.to_owned()),
                preserve_thinking: Some(true),
            };
            let got_str = render_muse_chat_string(&msgs, tools.as_deref(), &opts, Some(cur_date)).unwrap();
            assert_eq!(got_str, exp_str, "CHAT {name} rendered string mismatch");
            let (got_ids, _) = render_muse_chat_tokens(&tok, &msgs, tools.as_deref(), &opts, Some(cur_date)).unwrap();
            assert_eq!(got_ids, exp_ids, "CHAT {name} token IDs mismatch");
        }
    }

    #[test]
    fn muse_streaming_reasoning_and_atem_tool_parser() {
        let stream = " to=self<|message|>Let me check Tokyo weather.<|eom|><|start|>assistant to=commentary<|message|>Checking now...<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather.get_weather\">\n<atem:parameter name=\"city\">Tokyo</atem:parameter>\n<atem:parameter name=\"days\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>";
        let tools = vec![serde_json::json!({"type":"function","function":{"name":"get_weather"}})];
        let mut rp = MuseReasoningParser::new(true);
        let mut tp = MuseStreamToolParser::new(true, Some(&tools));
        let mut r_acc = String::new();
        let mut n_acc = String::new();
        let mut calls = Vec::new();
        for ch in stream.chars() {
            let mut b = [0u8; 4];
            let s = ch.encode_utf8(&mut b);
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

        assert_eq!(r_acc, "Let me check Tokyo weather.");
        assert_eq!(n_acc, "Checking now...");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        let v: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(v["city"], "Tokyo");
        assert_eq!(v["days"], 3);
    }

    #[test]
    fn hy4_tokenizer_and_chat_template_bit_exact_golden() {
        let model_dir_str = match std::env::var("HY4_MODEL_DIR") {
            Ok(v) if !v.is_empty() => v,
            _ => return,
        };
        let model_dir = Path::new(&model_dir_str);
        let golden_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/golden_hy4_tokenizer.json");
        if !model_dir.exists() || !golden_path.exists() {
            return;
        }
        let tok = Hy4Tokenizer::from_model_dir(model_dir).expect("load Hy4Tokenizer");
        let data: Value = serde_json::from_str(&std::fs::read_to_string(&golden_path).unwrap()).unwrap();

        for (i, item) in data["tokenizer_cases"].as_array().unwrap().iter().enumerate() {
            let text = item["text"].as_str().unwrap();
            let exp_ids: Vec<u32> = item["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let exp_dec = item["decoded"].as_str().unwrap();
            let got_ids = tok.encode(text, true);
            assert_eq!(got_ids, exp_ids, "HY4 RAW #{i} ids mismatch for {text:?}");
            assert_eq!(tok.decode(&got_ids, false), exp_dec, "HY4 RAW #{i} decode mismatch");
        }

        for item in data["chat_cases"].as_array().unwrap() {
            let eff_raw = item["effort"].as_str().unwrap();
            let eff = if eff_raw.starts_with("no_think") { "no_think" } else { "high" };
            let msgs: Vec<ChatMessage> = serde_json::from_value(item["messages"].clone()).unwrap();
            let exp_str = item["rendered"].as_str().unwrap();
            let exp_ids: Vec<u32> = item["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let opts = ChatTemplateOptions {
                add_generation_prompt: true,
                enable_thinking: None,
                reasoning_effort: Some(eff.to_owned()),
                preserve_thinking: None,
            };
            let got_str = render_hy4_chat_string(&msgs, None, &opts).unwrap();
            assert_eq!(got_str, exp_str, "HY4 CHAT {eff_raw} string mismatch");
            let (got_ids, _) = render_hy4_chat_tokens(&tok, &msgs, None, &opts).unwrap();
            assert_eq!(got_ids, exp_ids, "HY4 CHAT {eff_raw} token IDs mismatch");
        }

        // Verify streaming reasoning + tool call parser
        let stream = "Thinking step 1.</think:opensource>Final answer.<tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Shenzhen</arg_value:opensource><arg_key:opensource>days</arg_key:opensource><arg_value:opensource>2</arg_value:opensource></tool_call:opensource></tool_calls:opensource>";
        let mut rp = Hy4ReasoningParser::new(true);
        let mut tp = Hy4StreamToolParser::new(true);
        let (mut r_acc, mut n_acc, mut calls) = (String::new(), String::new(), Vec::new());
        for ch in stream.chars() {
            let mut b = [0u8; 4];
            let rd = rp.push(ch.encode_utf8(&mut b));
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
        assert_eq!(r_acc, "Thinking step 1.");
        assert_eq!(n_acc, "Final answer.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        let v: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(v["city"], "Shenzhen");
        assert_eq!(v["days"], 2);
    }
}
