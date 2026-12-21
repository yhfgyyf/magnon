//! Pure-Rust Tiktoken BPE implementation matching Qwen4's exact `tokenization_qwen4.py`.

use anyhow::{Context, Result, bail};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as B64;
use fancy_regex::Regex;
use rustc_hash::FxHashMap;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

pub const QWEN4_VOCAB_SIZE: usize = 248_320;
pub const QWEN4_NUM_BASE_TOKENS: usize = 248_044;
pub const QWEN4_NUM_RESERVED_SPECIAL: usize = 276;

pub const QWEN4_PAT_STR: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+"
);

#[derive(Debug, Deserialize)]
struct AddedTokenEntry {
    content: String,
}

#[derive(Debug, Deserialize)]
struct TokenizerConfigJson {
    #[serde(default)]
    added_tokens_decoder: HashMap<String, AddedTokenEntry>,
    #[serde(default)]
    eos_token: Option<String>,
    #[serde(default)]
    pad_token: Option<String>,
}

pub struct Qwen4Tokenizer {
    encoder: FxHashMap<Vec<u8>, u32>,
    special_encoder: FxHashMap<String, u32>,
    decoder: Vec<Vec<u8>>,
    special_ids: Vec<bool>,
    pat_regex: Regex,
    special_regex: Regex,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub im_start_id: u32,
    pub im_end_id: u32,
    pub think_open_id: u32,
    pub think_close_id: u32,
    pub tool_call_open_id: u32,
    pub tool_call_close_id: u32,
    pub vision_start_id: u32,
    pub vision_end_id: u32,
    pub image_pad_id: u32,
    pub mask_token_id: u32,
}

impl Qwen4Tokenizer {
    pub fn from_model_dir(model_dir: impl AsRef<Path>) -> Result<Self> {
        let dir = model_dir.as_ref();
        let vocab_path = dir.join("tiktoken.model");
        let cfg_path = dir.join("tokenizer_config.json");

        let cfg_str = fs::read_to_string(&cfg_path)
            .with_context(|| format!("failed reading {}", cfg_path.display()))?;
        let cfg: TokenizerConfigJson = serde_json::from_str(&cfg_str)
            .with_context(|| format!("failed parsing {}", cfg_path.display()))?;

        let mut known_specials: FxHashMap<u32, String> = FxHashMap::default();
        for (k, v) in cfg.added_tokens_decoder {
            if let Ok(id) = k.parse::<u32>() {
                known_specials.insert(id, v.content);
            }
        }

        let vocab_data = fs::read_to_string(&vocab_path)
            .with_context(|| format!("failed reading {}", vocab_path.display()))?;

        let mut encoder: FxHashMap<Vec<u8>, u32> =
            FxHashMap::with_capacity_and_hasher(QWEN4_NUM_BASE_TOKENS, Default::default());
        let mut decoder: Vec<Vec<u8>> = vec![Vec::new(); QWEN4_VOCAB_SIZE];
        let mut special_ids = vec![false; QWEN4_VOCAB_SIZE];

        let mut base_count = 0usize;
        for line in vocab_data.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let (b64_tok, rank_str) = line
                .split_once(' ')
                .with_context(|| format!("malformed tiktoken line: {line}"))?;
            let bytes = B64.decode(b64_tok)?;
            let rank: u32 = rank_str.parse()?;
            if (rank as usize) >= QWEN4_VOCAB_SIZE {
                bail!("rank out of bounds: {rank}");
            }
            decoder[rank as usize] = bytes.clone();
            encoder.insert(bytes, rank);
            base_count += 1;
        }
        if base_count != QWEN4_NUM_BASE_TOKENS {
            bail!(
                "expected {QWEN4_NUM_BASE_TOKENS} base tokens in tiktoken.model, got {base_count}"
            );
        }

        let mut special_encoder: FxHashMap<String, u32> =
            FxHashMap::with_capacity_and_hasher(QWEN4_NUM_RESERVED_SPECIAL, Default::default());
        let mut special_patterns: Vec<String> = Vec::with_capacity(QWEN4_NUM_RESERVED_SPECIAL);

        for tid in (base_count as u32)..(QWEN4_VOCAB_SIZE as u32) {
            let content = known_specials
                .get(&tid)
                .cloned()
                .unwrap_or_else(|| format!("<|reserved_token_{tid}|>"));
            decoder[tid as usize] = content.as_bytes().to_vec();
            special_ids[tid as usize] = true;
            special_patterns.push(fancy_regex::escape(&content).into_owned());
            special_encoder.insert(content, tid);
        }

        // Longest special token first to avoid prefix shadowing
        special_patterns.sort_by(|a, b| b.len().cmp(&a.len()));
        let special_regex = Regex::new(&special_patterns.join("|"))?;
        let pat_regex = Regex::new(QWEN4_PAT_STR)?;

        let lookup = |s: &str, fallback: u32| -> u32 {
            special_encoder.get(s).copied().unwrap_or(fallback)
        };

        let eos_tok = cfg.eos_token.as_deref().unwrap_or("<|im_end|>");
        let pad_tok = cfg.pad_token.as_deref().unwrap_or("<|endoftext|>");

        Ok(Self {
            eos_token_id: lookup(eos_tok, 248_046),
            pad_token_id: lookup(pad_tok, 248_044),
            im_start_id: lookup("<|im_start|>", 248_045),
            im_end_id: lookup("<|im_end|>", 248_046),
            think_open_id: lookup("<think>", 248_068),
            think_close_id: lookup("</think>", 248_069),
            tool_call_open_id: lookup("<tool_call>", 248_058),
            tool_call_close_id: lookup("</tool_call>", 248_059),
            vision_start_id: lookup("<|vision_start|>", 248_053),
            vision_end_id: lookup("<|vision_end|>", 248_054),
            image_pad_id: lookup("<|image_pad|>", 248_056),
            mask_token_id: 248_077,
            encoder,
            special_encoder,
            decoder,
            special_ids,
            pat_regex,
            special_regex,
        })
    }

    pub fn vocab_size(&self) -> usize {
        QWEN4_VOCAB_SIZE
    }

    pub fn is_special_id(&self, id: u32) -> bool {
        self.special_ids.get(id as usize).copied().unwrap_or(false)
    }

    /// Exact OpenAI tiktoken byte-pair merge algorithm.
    fn byte_pair_encode(&self, piece: &[u8], out: &mut Vec<u32>) {
        if let Some(&rank) = self.encoder.get(piece) {
            out.push(rank);
            return;
        }
        if piece.len() <= 1 {
            if let Some(&rank) = self.encoder.get(piece) {
                out.push(rank);
            }
            return;
        }

        // parts[i] = (start_byte_index, rank_of_pair_starting_at_i)
        let mut parts: Vec<(usize, u32)> = Vec::with_capacity(piece.len() + 1);
        let mut min_rank = (u32::MAX, usize::MAX);
        for i in 0..piece.len() - 1 {
            let rank = self
                .encoder
                .get(&piece[i..i + 2])
                .copied()
                .unwrap_or(u32::MAX);
            if rank < min_rank.0 {
                min_rank = (rank, i);
            }
            parts.push((i, rank));
        }
        parts.push((piece.len() - 1, u32::MAX));
        parts.push((piece.len(), u32::MAX));

        let get_rank = |parts: &[(usize, u32)], i: usize| -> u32 {
            if i + 3 < parts.len() {
                self.encoder
                    .get(&piece[parts[i].0..parts[i + 3].0])
                    .copied()
                    .unwrap_or(u32::MAX)
            } else {
                u32::MAX
            }
        };

        while min_rank.0 != u32::MAX {
            let i = min_rank.1;
            if i > 0 {
                parts[i - 1].1 = get_rank(&parts, i - 1);
            }
            parts[i].1 = get_rank(&parts, i);
            parts.remove(i + 1);

            min_rank = (u32::MAX, usize::MAX);
            for (idx, &(_, rank)) in parts[..parts.len() - 1].iter().enumerate() {
                if rank < min_rank.0 {
                    min_rank = (rank, idx);
                }
            }
        }

        for w in parts.windows(2) {
            let slice = &piece[w[0].0..w[1].0];
            if let Some(&rank) = self.encoder.get(slice) {
                out.push(rank);
            }
        }
    }

    fn encode_ordinary_into(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        let mut pos = 0;
        let bytes = text.as_bytes();
        while pos < bytes.len() {
            match self.pat_regex.find_from_pos(text, pos) {
                Ok(Some(m)) => {
                    let s = m.start();
                    let e = m.end();
                    if e == s {
                        // defensive progress guard (always advance to next valid UTF-8 char boundary!)
                        let step = text[pos..].chars().next().map_or(1, char::len_utf8);
                        pos += step;
                        continue;
                    }
                    self.byte_pair_encode(&bytes[s..e], out);
                    pos = e;
                }
                _ => break,
            }
        }
    }

    pub fn tokenize_segment(&self, text: &str, allow_special: bool) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        self.tokenize_segment_into(text, allow_special, &mut out);
        out
    }

    pub fn tokenize_segment_into(&self, text: &str, allow_special: bool, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        if !allow_special {
            self.encode_ordinary_into(text, out);
            return;
        }
        let mut start = 0usize;
        while start < text.len() {
            match self.special_regex.find_from_pos(text, start) {
                Ok(Some(m)) => {
                    if m.start() > start {
                        self.encode_ordinary_into(&text[start..m.start()], out);
                    }
                    let tok_str = &text[m.start()..m.end()];
                    if let Some(&id) = self.special_encoder.get(tok_str) {
                        out.push(id);
                    }
                    start = m.end();
                }
                _ => {
                    self.encode_ordinary_into(&text[start..], out);
                    break;
                }
            }
        }
    }

    pub fn encode(&self, text: &str, allow_special: bool) -> Vec<u32> {
        self.tokenize_segment(text, allow_special)
    }

    pub fn decode_bytes(&self, ids: &[u32], skip_special_tokens: bool) -> Vec<u8> {
        let mut out = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            let idx = id as usize;
            if idx >= self.decoder.len() {
                continue;
            }
            if skip_special_tokens && self.special_ids[idx] {
                continue;
            }
            out.extend_from_slice(&self.decoder[idx]);
        }
        out
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids, skip_special_tokens)).into_owned()
    }

    pub fn decode_single_token_bytes(&self, id: u32) -> &[u8] {
        self.decoder
            .get(id as usize)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }
}

/// Incremental UTF-8 safe streaming detokenizer (holds incomplete multibyte UTF-8 sequences).
pub struct IncrementalDecoder {
    pending: Vec<u8>,
    skip_special: bool,
}

impl IncrementalDecoder {
    pub fn new(skip_special: bool) -> Self {
        Self {
            pending: Vec::new(),
            skip_special,
        }
    }

    pub fn push(&mut self, tok: &Qwen4Tokenizer, id: u32) -> String {
        if self.skip_special && tok.is_special_id(id) {
            return String::new();
        }
        self.pending.extend_from_slice(tok.decode_single_token_bytes(id));
        let mut res = String::new();
        while !self.pending.is_empty() {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    res.push_str(s);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid_up_to = e.valid_up_to();
                    if valid_up_to > 0 {
                        res.push_str(
                            std::str::from_utf8(&self.pending[..valid_up_to]).unwrap_or(""),
                        );
                    }
                    if let Some(err_len) = e.error_len() {
                        // Truly invalid UTF-8 byte sequence: emit replacement and continue draining
                        res.push('\u{FFFD}');
                        let skip = (valid_up_to + err_len).min(self.pending.len());
                        self.pending.drain(..skip);
                    } else {
                        // Incomplete trailing UTF-8 sequence: keep remainder until next token
                        if valid_up_to > 0 {
                            self.pending.drain(..valid_up_to);
                        }
                        break;
                    }
                }
            }
        }
        res
    }

    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}
