//! Pure-Rust HuggingFace `tokenizer.json` ByteLevel BPE Tokenizer (for Muse-Glimmer-1.5 & general HF BPE models).
//! Uses Aho-Corasick LeftmostLongest for O(N) scanning across 2,048+ special tokens + Rayon parallel encoding.

use aho_corasick::{AhoCorasick, AhoCorasickBuilder, MatchKind};
use anyhow::{Context, Result, bail};
use fancy_regex::Regex;
use rustc_hash::FxHashMap;
use serde_json::Value;
use std::fs;
use std::path::Path;

pub const MUSE_VOCAB_SIZE: usize = 202_048;

const DEFAULT_MUSE_PAT_STR: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|\p{N}{1,3}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+"
);

/// Standard GPT-2 ByteLevel bijection: byte `0..=255` <-> Unicode scalar.
fn build_byte_level_tables() -> ([char; 256], FxHashMap<char, u8>) {
    let mut b2c = ['\0'; 256];
    let mut c2b = FxHashMap::with_capacity_and_hasher(256, Default::default());
    let mut next_cp = 256u32;
    for b in 0u32..=255u32 {
        let is_direct = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        let cp = if is_direct {
            b
        } else {
            let v = next_cp;
            next_cp += 1;
            v
        };
        let ch = char::from_u32(cp).unwrap();
        b2c[b as usize] = ch;
        c2b.insert(ch, b as u8);
    }
    (b2c, c2b)
}

pub struct MuseTokenizer {
    vocab_size: usize,
    /// Single byte `0..=255` -> base token id
    byte_to_id: [u32; 256],
    /// Direct lookup from raw UTF-8/byte piece -> token id (fast path for whole pieces)
    piece_bytes_to_id: FxHashMap<Vec<u8>, u32>,
    /// BPE merge table: `(left_id, right_id) -> (merge_rank, merged_id)`
    merges: FxHashMap<(u32, u32), (u32, u32)>,
    /// Token id -> decoded raw bytes
    decoder: Vec<Vec<u8>>,
    /// Token id -> is_special
    special_ids: Vec<bool>,
    /// Pre-tokenizer Split regex
    pat_regex: Regex,
    /// Fast O(N) LeftmostLongest matcher for all 2,048 added/special tokens
    special_ac: AhoCorasick,
    special_ac_ids: Vec<u32>,
    pub bos_token_id: u32,
    pub eos_token_ids: Vec<u32>,
    pub pad_token_id: u32,
    pub eom_token_id: u32,
    pub eot_token_id: u32,
    pub start_token_id: u32,
    pub message_token_id: u32,
    pub image_start_id: u32,
    pub image_end_id: u32,
    pub patch_token_id: u32,
    pub mask_token_id: u32,
}

impl MuseTokenizer {
    pub fn from_model_dir(model_dir: impl AsRef<Path>) -> Result<Self> {
        let dir = model_dir.as_ref();
        let tok_path = dir.join("tokenizer.json");
        let raw = fs::read_to_string(&tok_path)
            .with_context(|| format!("failed reading {}", tok_path.display()))?;
        let root: Value = serde_json::from_str(&raw)
            .with_context(|| format!("failed parsing {}", tok_path.display()))?;

        let (b2c, c2b) = build_byte_level_tables();

        let model = root
            .get("model")
            .and_then(Value::as_object)
            .context("tokenizer.json missing model object")?;
        let vocab_map = model
            .get("vocab")
            .and_then(Value::as_object)
            .context("tokenizer.json missing model.vocab")?;
        let merges_arr = model
            .get("merges")
            .and_then(Value::as_array)
            .context("tokenizer.json missing model.merges")?;
        let added_arr = root
            .get("added_tokens")
            .and_then(Value::as_array)
            .map(|v| v.as_slice())
            .unwrap_or(&[]);

        // Determine max vocab size (pad to at least MUSE_VOCAB_SIZE when matching)
        let mut max_id = 0usize;
        for (_, v) in vocab_map {
            if let Some(id) = v.as_u64() {
                max_id = max_id.max(id as usize + 1);
            }
        }
        for at in added_arr {
            if let Some(id) = at.get("id").and_then(Value::as_u64) {
                max_id = max_id.max(id as usize + 1);
            }
        }
        let vocab_size = max_id.max(MUSE_VOCAB_SIZE);

        let mut str_to_id: FxHashMap<&str, u32> =
            FxHashMap::with_capacity_and_hasher(vocab_map.len(), Default::default());
        let mut piece_bytes_to_id: FxHashMap<Vec<u8>, u32> =
            FxHashMap::with_capacity_and_hasher(vocab_map.len(), Default::default());
        let mut decoder: Vec<Vec<u8>> = vec![Vec::new(); vocab_size];
        let mut special_ids = vec![false; vocab_size];

        for (tok_s, id_v) in vocab_map {
            let id = id_v.as_u64().context("non-integer vocab id")? as u32;
            str_to_id.insert(tok_s.as_str(), id);
            let mut raw_bytes = Vec::with_capacity(tok_s.len());
            let mut all_mapped = true;
            for ch in tok_s.chars() {
                if let Some(&b) = c2b.get(&ch) {
                    raw_bytes.push(b);
                } else {
                    all_mapped = false;
                    break;
                }
            }
            if all_mapped {
                decoder[id as usize] = raw_bytes.clone();
                piece_bytes_to_id.insert(raw_bytes, id);
            } else {
                decoder[id as usize] = tok_s.as_bytes().to_vec();
            }
        }

        let mut byte_to_id = [0u32; 256];
        for b in 0..256usize {
            let mut buf = [0u8; 4];
            let s = b2c[b].encode_utf8(&mut buf);
            byte_to_id[b] = *str_to_id
                .get(s)
                .with_context(|| format!("missing single-byte token for byte {b}"))?;
        }

        // Parse BPE merges (supports both ["a", "b"] and "a b" formats)
        let mut merges: FxHashMap<(u32, u32), (u32, u32)> =
            FxHashMap::with_capacity_and_hasher(merges_arr.len(), Default::default());
        let mut scratch = String::with_capacity(64);
        for (rank, entry) in merges_arr.iter().enumerate() {
            let (a, b): (&str, &str) = if let Some(pair) = entry.as_array() {
                if pair.len() != 2 {
                    continue;
                }
                match (pair[0].as_str(), pair[1].as_str()) {
                    (Some(x), Some(y)) => (x, y),
                    _ => continue,
                }
            } else if let Some(s) = entry.as_str() {
                match s.split_once(' ') {
                    Some(p) => p,
                    None => continue,
                }
            } else {
                continue;
            };
            let (Some(&id_a), Some(&id_b)) = (str_to_id.get(a), str_to_id.get(b)) else {
                continue;
            };
            scratch.clear();
            scratch.push_str(a);
            scratch.push_str(b);
            if let Some(&id_ab) = str_to_id.get(scratch.as_str()) {
                merges.entry((id_a, id_b)).or_insert((rank as u32, id_ab));
            }
        }

        // Parse added/special tokens & build O(N) Aho-Corasick LeftmostLongest matcher
        let mut sp_pairs: Vec<(String, u32)> = Vec::with_capacity(added_arr.len());
        let mut sp_map: FxHashMap<String, u32> =
            FxHashMap::with_capacity_and_hasher(added_arr.len(), Default::default());
        for at in added_arr {
            let Some(id) = at.get("id").and_then(Value::as_u64).map(|x| x as u32) else {
                continue;
            };
            let Some(content) = at.get("content").and_then(Value::as_str) else {
                continue;
            };
            let is_special = at.get("special").and_then(Value::as_bool).unwrap_or(true);
            if (id as usize) < vocab_size {
                decoder[id as usize] = content.as_bytes().to_vec();
                special_ids[id as usize] = is_special;
            }
            if !content.is_empty() {
                sp_pairs.push((content.to_owned(), id));
                sp_map.insert(content.to_owned(), id);
            }
        }
        // Sort longest first so Aho-Corasick LeftmostLongest deterministically prefers longest match
        sp_pairs.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));
        let patterns: Vec<&str> = sp_pairs.iter().map(|(s, _)| s.as_str()).collect();
        let special_ac_ids: Vec<u32> = sp_pairs.iter().map(|(_, id)| *id).collect();
        let special_ac = AhoCorasickBuilder::new()
            .match_kind(MatchKind::LeftmostLongest)
            .build(&patterns)
            .context("failed building AhoCorasick for special tokens")?;

        // Extract Split pre-tokenizer regex dynamically from tokenizer.json
        let mut pat_str = DEFAULT_MUSE_PAT_STR.to_owned();
        if let Some(pts) = root
            .get("pre_tokenizer")
            .and_then(|pt| pt.get("pretokenizers"))
            .and_then(Value::as_array)
        {
            for p in pts {
                if p.get("type").and_then(Value::as_str) == Some("Split") {
                    if let Some(rx) = p
                        .get("pattern")
                        .and_then(|pat| pat.get("Regex"))
                        .and_then(Value::as_str)
                    {
                        pat_str = rx.to_owned();
                        break;
                    }
                }
            }
        }
        let pat_regex = Regex::new(&pat_str)
            .with_context(|| format!("failed compiling Muse pre-tokenizer regex: {pat_str}"))?;

        let lookup = |s: &str, fb: u32| sp_map.get(s).copied().unwrap_or(fb);
        let bos_token_id = lookup("<|begin_of_text|>", 200_000);
        let eot_token_id = lookup("<|eot|>", 200_008);
        let end_of_text_id = lookup("<|end_of_text|>", 200_001);
        let eom_token_id = lookup("<|eom|>", 200_007);
        let pad_token_id = lookup("<|pad|>", 200_018);

        if vocab_size == 0 {
            bail!("empty MuseTokenizer vocab");
        }

        Ok(Self {
            vocab_size,
            byte_to_id,
            piece_bytes_to_id,
            merges,
            decoder,
            special_ids,
            pat_regex,
            special_ac,
            special_ac_ids,
            bos_token_id,
            eos_token_ids: vec![end_of_text_id, eot_token_id],
            pad_token_id,
            eom_token_id,
            eot_token_id,
            start_token_id: lookup("<|start|>", 200_022),
            message_token_id: lookup("<|message|>", 200_023),
            image_start_id: lookup("<|image_start|>", 200_080),
            image_end_id: lookup("<|image_end|>", 200_081),
            patch_token_id: lookup("<|patch|>", 200_092),
            mask_token_id: 201_818,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn is_special_id(&self, id: u32) -> bool {
        self.special_ids.get(id as usize).copied().unwrap_or(false)
    }

    /// Exact HF BPE merge on a single pre-tokenized byte slice.
    fn bpe_encode_piece(&self, piece: &[u8], out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        if let Some(&id) = self.piece_bytes_to_id.get(piece) {
            out.push(id);
            return;
        }
        if piece.len() == 1 {
            out.push(self.byte_to_id[piece[0] as usize]);
            return;
        }

        let mut word: Vec<u32> = Vec::with_capacity(piece.len());
        for &b in piece {
            word.push(self.byte_to_id[b as usize]);
        }

        while word.len() >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_pair = (0u32, 0u32);
            let mut best_merged = 0u32;
            for i in 0..word.len() - 1 {
                let pair = (word[i], word[i + 1]);
                if let Some(&(rank, merged)) = self.merges.get(&pair) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pair = pair;
                        best_merged = merged;
                    }
                }
            }
            if best_rank == u32::MAX {
                break;
            }
            // Merge all non-overlapping occurrences of best_pair left-to-right (exact HF Word::merge_all)
            let mut w = 0usize;
            let mut r = 0usize;
            let n = word.len();
            while r < n {
                if r + 1 < n && word[r] == best_pair.0 && word[r + 1] == best_pair.1 {
                    word[w] = best_merged;
                    w += 1;
                    r += 2;
                } else {
                    word[w] = word[r];
                    w += 1;
                    r += 1;
                }
            }
            word.truncate(w);
        }
        out.extend_from_slice(&word);
    }

    fn encode_ordinary_into(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        let bytes = text.as_bytes();
        let mut pos = 0usize;
        while pos < bytes.len() {
            match self.pat_regex.find_from_pos(text, pos) {
                Ok(Some(m)) => {
                    let s = m.start();
                    let e = m.end();
                    if e == s {
                        let step = text[pos..].chars().next().map_or(1, char::len_utf8);
                        pos += step;
                        continue;
                    }
                    self.bpe_encode_piece(&bytes[s..e], out);
                    pos = e;
                }
                _ => break,
            }
        }
    }

    pub fn tokenize_segment_into(&self, text: &str, allow_special: bool, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        if !allow_special {
            self.encode_ordinary_into(text, out);
            return;
        }
        let mut last = 0usize;
        for m in self.special_ac.find_iter(text) {
            if m.start() > last {
                self.encode_ordinary_into(&text[last..m.start()], out);
            }
            out.push(self.special_ac_ids[m.pattern().as_usize()]);
            last = m.end();
        }
        if last < text.len() {
            self.encode_ordinary_into(&text[last..], out);
        }
    }

    pub fn encode(&self, text: &str, allow_special: bool) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        self.tokenize_segment_into(text, allow_special, &mut out);
        out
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
