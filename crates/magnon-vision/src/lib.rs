//! Pure-Rust Qwen4 Vision Image Preprocessor (exact match to `Qwen2VLImageProcessorFast`
//! with patch_size=16, temporal_patch_size=2, spatial_merge_size=2, mean=0.5, std=0.5)
//! and 3D interleaved MRoPE position generator (`mrope_section=[11, 11, 10]`).

use anyhow::{Context, Result, bail};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as B64;
use image::imageops::FilterType;

pub const PATCH_SIZE: usize = 16;
pub const TEMPORAL_PATCH_SIZE: usize = 2;
pub const MERGE_SIZE: usize = 2;
pub const MIN_PIXELS: usize = 65_536;     // shortest_edge in preprocessor_config.json
pub const MAX_PIXELS: usize = 16_777_216; // longest_edge in preprocessor_config.json

#[derive(Debug, Clone)]
pub struct PreprocessedImage {
    pub grid_t: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    pub num_patches: usize,       // grid_t * grid_h * grid_w
    pub num_merged_tokens: usize, // grid_t * (grid_h/2) * (grid_w/2)
    /// BF16 patches packed as [num_patches, 3 * 2 * 16 * 16] (= [num_patches, 1536])
    pub patches_bf16: Vec<u16>,
}

#[inline]
fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let round = ((bits >> 16) & 1) + 0x7FFF;
    ((bits.wrapping_add(round)) >> 16) as u16
}

/// Exact Qwen2VL/Qwen4 smart_resize rounding dimensions to multiples of factor = patch_size * merge_size = 32.
pub fn smart_resize(height: usize, width: usize) -> Result<(usize, usize)> {
    let factor = PATCH_SIZE * MERGE_SIZE; // 32
    if height < factor || width < factor {
        // Upscale small images cleanly while preserving aspect ratio
        let scale = (factor as f64 / height as f64).max(factor as f64 / width as f64);
        let nh = ((height as f64 * scale).round() as usize).max(factor);
        let nw = ((width as f64 * scale).round() as usize).max(factor);
        return smart_resize(nh, nw);
    }
    let mut h_bar = ((height as f64 / factor as f64).round() as usize * factor).max(factor);
    let mut w_bar = ((width as f64 / factor as f64).round() as usize * factor).max(factor);
    if h_bar * w_bar > MAX_PIXELS {
        let beta = ((height * width) as f64 / MAX_PIXELS as f64).sqrt();
        h_bar = (((height as f64 / beta / factor as f64).floor() as usize) * factor).max(factor);
        w_bar = (((width as f64 / beta / factor as f64).floor() as usize) * factor).max(factor);
    } else if h_bar * w_bar < MIN_PIXELS {
        let beta = (MIN_PIXELS as f64 / (height * width) as f64).sqrt();
        h_bar = (((height as f64 * beta / factor as f64).ceil() as usize) * factor).max(factor);
        w_bar = (((width as f64 * beta / factor as f64).ceil() as usize) * factor).max(factor);
    }
    Ok((h_bar, w_bar))
}

/// Decode data URL (`data:image/png;base64,...`) or raw base64 into normalized BF16 Qwen4 ViT patches.
pub fn preprocess_image_url(url: &str) -> Result<PreprocessedImage> {
    let raw_bytes = if let Some(rest) = url.strip_prefix("data:") {
        let (_, b64) = rest
            .split_once("base64,")
            .ok_or_else(|| anyhow::anyhow!("unsupported data URL (missing base64,)"))?;
        B64.decode(b64.trim()).context("failed decoding base64 image")?
    } else if let Some(path) = url.strip_prefix("file://") {
        std::fs::read(path).with_context(|| format!("failed reading image {path}"))?
    } else {
        bail!("unsupported image URL scheme (expected data:image/...;base64, or file://)");
    };
    preprocess_image_bytes(&raw_bytes)
}

pub fn preprocess_image_bytes(bytes: &[u8]) -> Result<PreprocessedImage> {
    let img = image::load_from_memory(bytes).context("failed decoding image")?;
    let rgb = img.to_rgb8();
    preprocess_rgb_image(&rgb)
}

pub fn preprocess_rgb_raw(width: u32, height: u32, rgb_bytes: Vec<u8>) -> Result<PreprocessedImage> {
    let rgb = image::RgbImage::from_raw(width, height, rgb_bytes)
        .ok_or_else(|| anyhow::anyhow!("invalid raw RGB buffer size for {width}x{height}"))?;
    preprocess_rgb_image(&rgb)
}

fn preprocess_rgb_image(rgb: &image::RgbImage) -> Result<PreprocessedImage> {
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    let (rh, rw) = smart_resize(h, w)?;
    let resized = if rh != h || rw != w {
        image::imageops::resize(rgb, rw as u32, rh as u32, FilterType::CatmullRom)
    } else {
        rgb.clone()
    };

    let grid_t = 1usize; // single image duplicated across temporal_patch_size=2
    let grid_h = rh / PATCH_SIZE;
    let grid_w = rw / PATCH_SIZE;
    let num_patches = grid_t * grid_h * grid_w;
    let num_merged_tokens = grid_t * (grid_h / MERGE_SIZE) * (grid_w / MERGE_SIZE);
    let patch_dim = 3 * TEMPORAL_PATCH_SIZE * PATCH_SIZE * PATCH_SIZE; // 1536
    let mut patches_bf16 = vec![0u16; num_patches * patch_dim];

    // Exact Qwen2VL/Qwen4 patch ordering:
    // reshape to (grid_t, gh/2, merge_h, gw/2, merge_w, C, T_p, P_h, P_w) -> flattened by merged blocks
    let mut patch_idx = 0usize;
    for bh in 0..(grid_h / MERGE_SIZE) {
        for bw in 0..(grid_w / MERGE_SIZE) {
            for mh in 0..MERGE_SIZE {
                for mw in 0..MERGE_SIZE {
                    let ph = bh * MERGE_SIZE + mh;
                    let pw = bw * MERGE_SIZE + mw;
                    let dst = &mut patches_bf16[patch_idx * patch_dim..(patch_idx + 1) * patch_dim];
                    let mut out_i = 0usize;
                    for c in 0..3usize {
                        for _tp in 0..TEMPORAL_PATCH_SIZE {
                            for dy in 0..PATCH_SIZE {
                                let y = (ph * PATCH_SIZE + dy) as u32;
                                for dx in 0..PATCH_SIZE {
                                    let x = (pw * PATCH_SIZE + dx) as u32;
                                    let px = resized.get_pixel(x, y).0[c] as f32;
                                    // normalize: (px / 255.0 - 0.5) / 0.5
                                    let norm = (px * (1.0f32 / 255.0) - 0.5) * 2.0;
                                    dst[out_i] = f32_to_bf16(norm);
                                    out_i += 1;
                                }
                            }
                        }
                    }
                    patch_idx += 1;
                }
            }
        }
    }

    Ok(PreprocessedImage {
        grid_t,
        grid_h,
        grid_w,
        num_patches,
        num_merged_tokens,
        patches_bf16,
    })
}

/// Build 3D MRoPE positions [3 * seq_len] (t, h, w planes) for expanded token sequence.
pub fn build_mrope_positions(
    token_ids: &[u32],
    image_pad_id: u32,
    image_grids: &[(usize, usize, usize)], // (grid_t, grid_h/2, grid_w/2) per image
) -> Vec<i32> {
    let n = token_ids.len();
    let mut pos = vec![0i32; 3 * n];
    let mut cur_pos = 0i32;
    let mut i = 0usize;
    let mut img_idx = 0usize;

    while i < n {
        if token_ids[i] == image_pad_id && img_idx < image_grids.len() {
            let (gt, mh, mw) = image_grids[img_idx];
            img_idx += 1;
            let count = gt * mh * mw;
            for t in 0..gt {
                for h in 0..mh {
                    for w in 0..mw {
                        if i >= n {
                            break;
                        }
                        pos[i] = cur_pos + t as i32;
                        pos[n + i] = cur_pos + h as i32;
                        pos[2 * n + i] = cur_pos + w as i32;
                        i += 1;
                    }
                }
            }
            let _ = count;
            cur_pos += gt.max(mh).max(mw) as i32;
        } else {
            pos[i] = cur_pos;
            pos[n + i] = cur_pos;
            pos[2 * n + i] = cur_pos;
            cur_pos += 1;
            i += 1;
        }
    }
    pos
}
