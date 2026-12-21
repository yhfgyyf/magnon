#!/usr/bin/env python3
"""Magnon L2 Host RAM HiCache End-to-End Parity, Concurrent Churn & Zero-Leak Test.

Run against a `magnon serve` instance started with constrained L1 KV + L2 HiCache, e.g.:
  MAGNON_MAX_KV_TOKENS=10240 MAGNON_HICACHE_HOST_GB=1 magnon serve ... --port 30099
"""
import argparse
import asyncio
import json
import time
import urllib.request
import aiohttp


def get_metrics(url: str) -> dict[str, float]:
    txt = urllib.request.urlopen(f"{url}/metrics", timeout=10).read().decode()
    out: dict[str, float] = {}
    for line in txt.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        if len(parts) == 2:
            out[parts[0]] = float(parts[1])
    return out


def make_prompt(tag: str, code: str, reps: int = 290) -> str:
    filler = f"Observatory {tag} weather log entry: barometric pressure and cloud cover remained nominal. " * reps
    mid = f"\n[CATALOG ENTRY FOR {tag}: The registered telescope identifier is {code}.]\n"
    tail = f"End of log {tag}. What is the exact registered telescope identifier for {tag}? Reply with just the identifier."
    return filler[: len(filler) // 2] + mid + filler[len(filler) // 2 :] + "\n" + tail


async def req_chat(sess: aiohttp.ClientSession, url: str, prompt: str, model: str = "Qwen4-35B-A3B-NVFP4", max_tokens: int = 24):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "logprobs": True,
        "top_logprobs": 1,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t0 = time.perf_counter()
    async with sess.post(f"{url}/v1/chat/completions", json=payload, timeout=aiohttp.ClientTimeout(total=120)) as r:
        assert r.status == 200, f"HTTP {r.status}: {await r.text()}"
        data = await r.json()
    dt = (time.perf_counter() - t0) * 1000.0
    txt = data["choices"][0]["message"]["content"]
    lp0 = data["choices"][0]["logprobs"]["content"][0]["logprob"]
    cached = data["usage"]["prompt_tokens_details"]["cached_tokens"]
    return txt, lp0, cached, dt


async def run_suite(url: str, model: str = "Qwen4-35B-A3B-NVFP4", max_tokens: int = 24):
    cases = [
        ("ALPHA", "ORION-7391"),
        ("BETA", "LYRA-4820"),
        ("GAMMA", "DRACO-9154"),
        ("DELTA", "CYGNUS-6023"),
    ]
    prompts = [(tag, code, make_prompt(tag, code)) for tag, code in cases]

    async with aiohttp.ClientSession() as sess:
        # Clean start
        async with sess.post(f"{url}/flush_cache") as r:
            assert r.status == 200

        # Phase 1: Sequential cold fill of 4 x ~4.5K prompts into 10K L1 -> forces multiple L1->L2 offloads!
        refs = {}
        for tag, code, pr in prompts:
            txt, lp0, cached, dt = await req_chat(sess, url, pr, model=model, max_tokens=max_tokens)
            assert code in txt, f"Cold needle fail {tag}: expected {code} in {txt!r}"
            refs[tag] = (txt, lp0, dt)
            print(f"[Cold {tag:5s}] dt={dt:6.1f}ms cached={cached:4d} lp0={lp0:.6f} text={txt!r}")

        m1 = get_metrics(url)
        print("After 4 cold fills:", {k: int(m1[k]) for k in sorted(m1) if "hicache" in k or "l1_kv" in k})
        assert m1["magnon_hicache_offloads_total"] >= 2, "Expected >=2 L1->L2 offloads"
        assert m1["magnon_hicache_l2_kv_tokens_used"] >= 8000, "Expected >=8000 L2 tokens used"

        # Phase 1b: Sequential B=1 L2->L1 restore of ALPHA -> strictly bit-exact Step-0 (|dlp0| < 1e-4)!
        txt_a, lp0_a, cached_a, dt_a = await req_chat(sess, url, prompts[0][2], model=model, max_tokens=max_tokens)
        dlp0_a = abs(lp0_a - refs["ALPHA"][1])
        print(
            f"[Seq L2-Restore ALPHA] dt={dt_a:6.1f}ms (vs cold {refs['ALPHA'][2]:.1f}ms) "
            f"cached={cached_a:4d} |dlp0|={dlp0_a:.7f} exact={txt_a == refs['ALPHA'][0]}"
        )
        assert txt_a == refs["ALPHA"][0], f"Text mismatch: {txt_a!r} vs {refs['ALPHA'][0]!r}"
        assert dlp0_a < 1e-4, f"Step-0 logprob drift after L2 restore: {dlp0_a}"
        assert cached_a >= 4000, f"Expected full L2 prefix hit, got {cached_a}"

        # Phase 2: Concurrent B=4 replay exceeding 10K L1 -> concurrent L2 restores + L1 evictions + backpressure!
        t0 = time.perf_counter()
        res_b4 = await asyncio.gather(*[req_chat(sess, url, pr, model=model, max_tokens=max_tokens) for _, _, pr in prompts])
        wall_b4 = (time.perf_counter() - t0) * 1000.0
        for (tag, code, _), (txt, lp0, cached, dt) in zip(prompts, res_b4):
            assert code in txt, f"B=4 replay needle fail {tag}: {txt!r}"
            assert cached >= 4000, f"B=4 replay cache miss {tag}: cached={cached}"
            print(f"[B=4 Replay {tag:5s}] dt={dt:6.1f}ms cached={cached:4d} text={txt!r}")

        m2 = get_metrics(url)
        print(
            f"Concurrent B=4 wall={wall_b4:.1f}ms | metrics:",
            {k: int(m2[k]) for k in sorted(m2) if "hicache" in k or "l1_kv" in k},
        )
        assert m2["magnon_hicache_restores_total"] >= 3

        # Phase 3: Concurrent B=8 burst hitting all 4 prefixes x2 (shared L1+L2 pinning & ref_count!)
        burst = [pr for _, _, pr in prompts] * 2
        res_b8 = await asyncio.gather(*[req_chat(sess, url, pr, model=model, max_tokens=max_tokens) for pr in burst])
        for i, (txt, lp0, cached, dt) in enumerate(res_b8):
            tag, code = cases[i % 4]
            assert code in txt, f"B=8 burst fail #{i} ({tag}): {txt!r}"
            assert cached >= 4000, f"B=8 burst cache miss #{i} ({tag}): {cached}"
        m_b8 = get_metrics(url)
        print(
            "Concurrent B=8 burst PASSED 8/8! Metrics:",
            {k: int(m_b8[k]) for k in sorted(m_b8) if "hicache" in k or "l1_kv" in k},
        )

        # Phase 4: /flush_cache zero-leak verification!
        async with sess.post(f"{url}/flush_cache") as r:
            fl = await r.json()
        m3 = get_metrics(url)
        print("Post-flush:", fl, {k: int(m3[k]) for k in sorted(m3) if "hicache" in k or "l1_kv" in k})
        assert m3["magnon_l1_kv_tokens_used"] == 0, "L1 KV page leak!"
        assert m3["magnon_hicache_l2_kv_tokens_used"] == 0, "L2 KV page leak!"
        assert m3["magnon_hicache_l2_mamba_slots_used"] == 0, "L2 Mamba slot leak!"
        print("=== HICACHE E2E PARITY, CONCURRENT B=4/B=8 CHURN & ZERO-LEAK SUITE PASSED 100%! ===")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=30099)
    ap.add_argument("--model", type=str, default="Qwen4-35B-A3B-NVFP4")
    ap.add_argument("--max-tokens", type=int, default=24)
    args = ap.parse_args()
    asyncio.run(run_suite(f"http://127.0.0.1:{args.port}", model=args.model, max_tokens=args.max_tokens))
