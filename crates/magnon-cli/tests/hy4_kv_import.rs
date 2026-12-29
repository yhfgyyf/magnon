//! Exercise the real L3 page codec and rollback without a disk cache.
//! MAGNON_HY4_TEST_MODEL=/path/to/hy4 cargo test --release -p magnon-cli \
//!   --test hy4_kv_import -- --ignored --nocapture --test-threads=1

use anyhow::Result;
use magnon_ffi::{EngineHandle, MagnonEngineConfig, MagnonModelArch};
use magnon_loader::{PleLoadMode, load_safetensors_into_engine};

const HOST: usize = 2 << 30;
const GROUP: usize = 4608;
const LAYERS: usize = 12;
const PAGE: usize = LAYERS * (4 * GROUP + 528);

fn exercise(arch: i32) -> Result<()> {
    let cfg = MagnonEngineConfig {
        model_arch: MagnonModelArch::Hy4Flash as i32,
        kv_dtype: 1,
        kv_arch: arch,
        kv_host_budget_bytes: HOST as u64,
        kv_hot_groups_per_layer: 512,
        ..Default::default()
    };
    let mut engine = EngineHandle::create(&cfg)?;
    load_safetensors_into_engine(
        std::env::var("MAGNON_HY4_TEST_MODEL")?,
        None,
        &mut engine,
        PleLoadMode::Sync,
    )?;
    let stats = engine.get_tiered_kv_stats()?;
    eprintln!("HY4 import {stats:?}");
    assert_eq!(stats.kv_arch, arch);
    assert_eq!(engine.kv_page_export_bytes()?.0 as usize, PAGE);
    let slots = HOST / 50 / LAYERS / GROUP;
    assert_eq!(slots % 4, 0);
    let n = slots / 4;
    let ids: Vec<i32> = (0..n as i32 + 1).map(|i| i * 7 + 3).collect();
    // All 256 BF16 exponents occur in every group. The index bytes also
    // vary by page, independently of the KV codec and hot directory.
    let mut data = vec![0u8; (n + 1) * PAGE];
    for (i, word) in data.chunks_exact_mut(2).enumerate() {
        word.copy_from_slice(&((i * 131 + i / 256) as u16).to_le_bytes());
    }
    let mut actual = vec![0u8; n * PAGE];
    // A malformed restore must not invalidate a page before validation.
    engine.import_pages_from_host(&ids[..1], &data[..PAGE])?;
    let invalid = (stats.logical_kv_tokens_capacity / 16) as i32;
    for page in [ids[0], -1, invalid] {
        assert!(
            engine
                .import_pages_from_host(&[ids[0], page], &data[PAGE..3 * PAGE])
                .is_err()
        );
    }
    for page in [-1, invalid] {
        assert!(
            engine
                .export_pages_to_host(&[page], &mut actual[..PAGE])
                .is_err()
        );
    }
    engine.export_pages_to_host(&ids[..1], &mut actual[..PAGE])?;
    assert!(actual[..PAGE] == data[..PAGE]);
    let split = n - 1;
    engine.import_pages_from_host(&ids[..split], &data[..split * PAGE])?;
    // Eight more raw groups need four more slots than remain. Do not
    // publish either destination, leak the first four or overwrite live data.
    assert!(
        engine
            .import_pages_from_host(&ids[split..], &data[split * PAGE..])
            .is_err()
    );
    engine.export_pages_to_host(&ids[..split], &mut actual[..split * PAGE])?;
    assert!(actual[..split * PAGE] == data[..split * PAGE]);
    engine.import_pages_from_host(&ids[split..n], &data[split * PAGE..n * PAGE])?;
    assert!(
        engine
            .import_pages_from_host(&ids[n..], &data[n * PAGE..])
            .is_err()
    );
    for _ in 0..11 {
        engine.import_pages_from_host(&ids[..n], &data[..n * PAGE])?;
        engine.export_pages_to_host(&ids[..n], &mut actual)?;
        if let Some(i) = actual.iter().zip(&data).position(|(a, b)| a != b) {
            anyhow::bail!(
                "arch {arch} mismatch on page {} byte {}",
                i / PAGE,
                i % PAGE
            );
        }
    }
    engine.invalidate_kv_pages(&ids)?;
    engine.invalidate_kv_pages(&ids)?;
    // Reuse the full capacity, this time starting with a different GID.
    engine.import_pages_from_host(&ids[1..], &data[PAGE..])?;
    engine.export_pages_to_host(&ids[1..], &mut actual)?;
    assert!(actual == data[PAGE..]);
    engine.invalidate_kv_pages(&ids[1..])?;
    Ok(())
}

#[test]
#[ignore = "needs HY4 weights and a dedicated SM120 GPU"]
fn uva_raw_fallback_roundtrip() -> Result<()> {
    exercise(3)
}

#[test]
#[ignore = "needs HY4 weights and a dedicated SM120 GPU"]
fn dma_raw_fallback_roundtrip() -> Result<()> {
    exercise(4)
}
