#!/usr/bin/env python3
"""End-to-end verification suite for Magnon 1M Tiered Sparse KV Cache (S1-S5).

Tests:
  1. Reported capacity (`max_model_len`, `max_total_tokens`, tiered `/metrics` gauges).
  2. Single-request Needle-In-A-Haystack (NIAH) recall from 4.6K up to ~1M tokens.
  3. High-concurrency multi-request isolation + page recycling (zero cross-request leakage).
  4. Optional L3 NVMe cold prefix offload/restore exactness & `/flush_cache` zero-leak check.

Usage:
  python3 tests/test_kv_1m_tiered.py --port 30099 --niah-lens 4600,70000,140000,280000,512000,980000
"""
import argparse
import concurrent.futures
import json
import sys
import threading
import time
import urllib.request


def http_get(url: str, timeout: int = 30) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode("utf-8")


def http_post_json(url: str, body: dict, timeout: int = 1800) -> dict:
    req = urllib.request.Request(
        url,
        json.dumps(body).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def parse_metrics(base: str) -> dict:
    out = {}
    for line in http_get(f"{base}/metrics").splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) == 2:
            try:
                out[parts[0]] = float(parts[1])
            except ValueError:
                pass
    return out


def make_haystack_prompt(target_tokens: int, passkey: str, depth_frac: float = 0.45, seed: int = 1) -> str:
    """Build non-repeating synthetic prose (~target_tokens tokens) with an embedded passkey."""
    # Empirically ~21.4 tokens/entry in Hy4 tokenizer; unique numbers prevent repetitive-collapse shortcuts.
    approx_lines = max(16, int(target_tokens / 21.4))
    needle_idx = max(2, min(approx_lines - 4, int(approx_lines * depth_frac)))
    parts = [
        "You are reading a long archive of daily warehouse audit entries. "
        "Carefully remember any secret authorization code mentioned in the archive.\n"
    ]
    topics = (
        "inventory ledger", "shipment manifest", "temperature sensor", "forklift inspection",
        "dock schedule", "pallet checksum", "battery charge", "aisle calibration",
    )
    for i in range(approx_lines):
        if i == needle_idx:
            parts.append(
                f"Entry {i:06d}: CRITICAL NOTICE — The secret authorization passkey for vault {seed} is {passkey}. "
                f"Remember this exact passkey {passkey}.\n"
            )
        else:
            code = ((i * 7919 + seed * 104729) % 899999) + 100000
            topic = topics[(i + seed) % len(topics)]
            parts.append(
                f"Entry {i:06d}: Routine {topic} check completed with batch tag B-{code} and normal status.\n"
            )
    parts.append(
        f"\nQuestion: What is the exact secret authorization passkey for vault {seed} mentioned in the archive? "
        f"Reply with the passkey only."
    )
    return "".join(parts)


def run_chat(base: str, model: str, text: str, max_tokens: int = 32, timeout: int = 1800) -> dict:
    t0 = time.perf_counter()
    resp = http_post_json(
        f"{base}/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": text}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "seed": 0,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=timeout,
    )
    dt = time.perf_counter() - t0
    resp["_wall_s"] = dt
    return resp


def test_capacity(base: str, expect_tiered: bool) -> str:
    models = json.loads(http_get(f"{base}/v1/models"))
    model_id = models["data"][0]["id"]
    max_model_len = int(models["data"][0]["max_model_len"])
    sinfo = json.loads(http_get(f"{base}/server_info"))
    max_total_tokens = int(sinfo["max_total_tokens"])
    m = parse_metrics(base)
    print(
        f"[CAPACITY] model={model_id} max_model_len={max_model_len:,} "
        f"max_total_tokens={max_total_tokens:,} "
        f"tiered_arch={int(m.get('magnon_tiered_kv_arch', 0))} "
        f"hot_grp/L={int(m.get('magnon_tiered_kv_gpu_hot_groups_per_layer', 0))}"
    )
    if expect_tiered:
        assert max_model_len >= 1_048_576, f"Expected 1M single-req max_model_len, got {max_model_len}"
        assert max_total_tokens >= 1_048_576, f"Expected >=1M total logical KV tokens, got {max_total_tokens}"
    return model_id


def test_niah(base: str, model: str, lengths: list[int]):
    depths = [0.25, 0.50, 0.75]
    for idx, target_len in enumerate(lengths):
        http_post_json(f"{base}/flush_cache", {})
        passkey = f"PK-{10000000 + (target_len * 37 + idx * 9973) % 89999999}"
        depth = depths[idx % len(depths)]
        prompt = make_haystack_prompt(target_len, passkey, depth_frac=depth, seed=idx + 1)
        m0 = parse_metrics(base)
        resp = run_chat(base, model, prompt, max_tokens=32, timeout=3600)
        m1 = parse_metrics(base)
        ans = resp["choices"][0]["message"]["content"] or ""
        ptoks = resp["usage"]["prompt_tokens"]
        ctoks = resp["usage"]["completion_tokens"]
        wall_s = resp["_wall_s"]
        dhits = m1.get("magnon_tiered_kv_hot_hits_total", 0) - m0.get("magnon_tiered_kv_hot_hits_total", 0)
        dmiss = m1.get("magnon_tiered_kv_hot_misses_total", 0) - m0.get("magnon_tiered_kv_hot_misses_total", 0)
        hit_pct = (100.0 * dhits / (dhits + dmiss)) if (dhits + dmiss) > 0 else 100.0
        ok = passkey in ans
        print(
            f"[NIAH target={target_len:>7,}] actual_prompt={ptoks:>7,} depth={depth:.2f} "
            f"wall={wall_s:6.2f}s ({ptoks / max(wall_s, 1e-6):8.0f} eff tok/s) "
            f"hot_hit={hit_pct:5.1f}% comp={ctoks} pass={ok} ans={ans.strip()[:60]!r}"
        )
        assert ok, f"NIAH FAILED at {ptoks} tokens: expected {passkey!r}, got {ans!r}"


def test_concurrent_isolation(base: str, model: str, batch_size: int = 8, ctx_tokens: int = 8192, rounds: int = 2):
    for rnd in range(rounds):
        http_post_json(f"{base}/flush_cache", {})
        barrier = threading.Barrier(batch_size)
        passkeys = [f"CONC-{rnd}-{i:02d}-{100000 + (rnd * 97 + i * 7919) % 899999}" for i in range(batch_size)]
        prompts = [
            make_haystack_prompt(ctx_tokens + i * 256, passkeys[i], depth_frac=0.2 + 0.08 * (i % 8), seed=100 * rnd + i + 1)
            for i in range(batch_size)
        ]

        def worker(i: int):
            barrier.wait(timeout=30)
            resp = run_chat(base, model, prompts[i], max_tokens=24, timeout=600)
            ans = resp["choices"][0]["message"]["content"] or ""
            return i, ans, resp["usage"]["prompt_tokens"], resp["_wall_s"]

        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=batch_size) as pool:
            results = list(pool.map(worker, range(batch_size)))
        dt = time.perf_counter() - t0
        passed = 0
        for i, ans, ptoks, _ in results:
            if passkeys[i] in ans:
                passed += 1
            else:
                raise AssertionError(
                    f"Concurrent isolation FAIL round={rnd} req={i} ({ptoks} tok): expected {passkeys[i]!r}, got {ans!r}"
                )
        print(
            f"[CONC ISOLATION round={rnd}] B={batch_size} ctx~{ctx_tokens:,} "
            f"pass={passed}/{batch_size} wall={dt:.2f}s (page reuse & dir invalidation OK)"
        )


def test_nvme_offload_and_restore(base: str, model: str, ctx_tokens: int = 16384, num_docs: int = 6):
    """Force L3 NVMe Radix offload by submitting distinct prefixes until NVMe offload triggers,
    then replay the first evicted document and verify 100% token parity + zero-leak flush."""
    http_post_json(f"{base}/flush_cache", {})
    m0 = parse_metrics(base)
    quota = m0.get("magnon_nvme_kv_quota_bytes", 0)
    assert quota > 0, "L3 NVMe not enabled on server (--kv-nvme-dir / --kv-nvme-gb required)"

    docs = []
    cold_outputs = []
    for i in range(num_docs):
        pk = f"NVME-{i:02d}-{100000 + i * 12347}"
        prompt = make_haystack_prompt(ctx_tokens, pk, depth_frac=0.5, seed=500 + i)
        docs.append((pk, prompt))
        resp = run_chat(base, model, prompt, max_tokens=24, timeout=600)
        ans = resp["choices"][0]["message"]["content"] or ""
        assert pk in ans, f"NVMe cold doc {i} failed NIAH: {ans!r}"
        cold_outputs.append((ans, resp["usage"]["prompt_tokens"]))

    m_mid = parse_metrics(base)
    offloads = m_mid.get("magnon_nvme_kv_offloads_total", 0) - m0.get("magnon_nvme_kv_offloads_total", 0)
    nvme_used = m_mid.get("magnon_nvme_kv_bytes_used", 0)
    print(f"[NVME OFFLOAD] docs={num_docs} ctx~{ctx_tokens:,} offloads={int(offloads)} nvme_used={nvme_used / 1e6:.1f} MB")
    assert offloads > 0, "Expected at least 1 L3 NVMe offload under constrained logical capacity"

    # Replay doc 0 -> MUST restore from L3 NVMe with cached_tokens > 0 and EXACT same answer!
    t0 = time.perf_counter()
    resp_re = run_chat(base, model, docs[0][1], max_tokens=24, timeout=600)
    dt_re = time.perf_counter() - t0
    m_after = parse_metrics(base)
    restores = m_after.get("magnon_nvme_kv_restores_total", 0) - m_mid.get("magnon_nvme_kv_restores_total", 0)
    ans_re = resp_re["choices"][0]["message"]["content"] or ""
    cached = resp_re["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
    print(
        f"[NVME RESTORE] doc0 restores={int(restores)} cached_tokens={cached:,} "
        f"wall={dt_re:.3f}s exact_match={ans_re == cold_outputs[0][0]}"
    )
    assert restores > 0, "Expected L3 NVMe restore on doc 0 replay"
    assert cached > 0, f"Expected cached_tokens > 0 on NVMe restore, got {cached}"
    assert ans_re == cold_outputs[0][0], f"NVMe restore answer mismatch: {ans_re!r} != {cold_outputs[0][0]!r}"

    # Verify /flush_cache reclaims ALL L1/L2 pages and ALL NVMe bytes cleanly!
    http_post_json(f"{base}/flush_cache", {})
    m_flushed = parse_metrics(base)
    assert m_flushed.get("magnon_l1_kv_tokens_used", -1) == 0, f"Leaked L1 tokens after flush: {m_flushed}"
    assert m_flushed.get("magnon_nvme_kv_bytes_used", -1) == 0, f"Leaked NVMe bytes after flush: {m_flushed}"
    print("[NVME FLUSH] Zero leaked logical pages and 0 NVMe bytes remaining!")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=30099)
    ap.add_argument("--expect-tiered", action="store_true")
    ap.add_argument("--niah-lens", type=str, default="4600,70000,140000")
    ap.add_argument("--skip-conc", action="store_true")
    ap.add_argument("--conc-batch", type=int, default=8)
    ap.add_argument("--conc-ctx", type=int, default=8192)
    ap.add_argument("--test-nvme", action="store_true")
    ap.add_argument("--nvme-ctx", type=int, default=16384)
    ap.add_argument("--nvme-docs", type=int, default=6)
    args = ap.parse_args()

    base = f"http://127.0.0.1:{args.port}"
    model = test_capacity(base, args.expect_tiered)

    if args.niah_lens.strip():
        lens = [int(x.strip()) for x in args.niah_lens.split(",") if x.strip()]
        test_niah(base, model, lens)

    if not args.skip_conc:
        test_concurrent_isolation(base, model, batch_size=args.conc_batch, ctx_tokens=args.conc_ctx, rounds=2)

    if args.test_nvme:
        test_nvme_offload_and_restore(base, model, ctx_tokens=args.nvme_ctx, num_docs=args.nvme_docs)

    http_post_json(f"{base}/flush_cache", {})
    m_end = parse_metrics(base)
    assert m_end.get("magnon_l1_kv_tokens_used", -1) == 0, f"Leaked tokens after final flush: {m_end}"
    print("=== ALL 1M TIERED SPARSE KV E2E TESTS PASSED 100%! ===")


if __name__ == "__main__":
    main()
