#!/usr/bin/env python3
"""HY4 regression and unprofiled service measurements. Flushes a dedicated local service.

Example: python3 tests/bench_hy4_kv.py --port 30100 --cases warmup,C1,C2 --out run1
Use --progress-log SERVER_LOG with MAGNON_HY4_PROGRESS=1 for server commit times.
Each case starts with a cache flush. Run shape-specific warmups in a separate output
directory. D1 records the cold 512-token result in warmups and then the warm replay.
Use --require-replay-match to reject any cold/warm ID divergence in a deterministic audit.
Run parity on full_gpu, then repeat with --parity-reference DIR/parity.json
on the tiered service with the same deterministic and speculation settings.
SSE timestamps measure content events, which can contain multiple tokens.
F1 and F1_fit need MAGNON_MAX_KV_TOKENS=65536 and a dedicated 4 GiB L3.
Their _reference variants run the same pressure inputs on a larger pool.
"""
import argparse
import concurrent.futures
import hashlib
import http.client
import itertools
import json
import math
import re
import threading
import time
from pathlib import Path

from test_kv_1m_tiered import make_haystack_prompt


# Same prompt, key and seed regardless of which other lengths are requested.
LENGTHS = {"70K": 70_000, "280K": 280_000, "512K": 512_000, "1M": 1_000_000}
CASES = (
    "warmup", "parity", "U1", "L1", "L1_70K", "L1_280K", "L1_512K", "L1_exact", "L2",
    "D1", "D1_128K", "D1_512K", "D1_B4", "D1_B8", "D1_code", "D1_suffix", "B4_wait",
    "C1", "C1_ready", "C2", "C3", "R1", "R1_replay", "V1", "V1_short",
    "V1_70K", "V1_280K", "V1_512K", "V1_1M", "V1_tasks",
    "F1", "F1_fit", "F1_reference", "F1_fit_reference", "cancel",
)


def gap_stats(times):
    gaps = sorted((b - a) * 1000 for a, b in zip(times, times[1:]))
    stats = {f"p{p}_gap_ms": gaps[math.ceil(len(gaps) * p / 100) - 1] if gaps else None
             for p in (50, 95, 99)}
    return dict(stats, max_gap_ms=max(gaps, default=None))


def read_stream(response, start, ready=None, cancel=False):
    stamps, pieces = [], []
    usage, finish = None, None
    for line in response:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        msg = json.loads(data)
        if "error" in msg:
            raise ValueError(msg["error"])
        usage = msg.get("usage") or usage
        if not msg.get("choices"):
            continue
        choice = msg["choices"][0]
        finish = choice.get("finish_reason") or finish
        delta = choice["delta"]
        text = delta.get("content") or delta.get("reasoning_content")
        if text:
            stamps.append(time.perf_counter() - start)
            pieces.append(text)
            if ready:
                ready.set()
            if cancel:
                return dict(cancelled_id=msg["id"], text=text, first_s=stamps[0])
    else:
        raise ValueError("SSE closed before [DONE]")
    if not stamps or not usage or not finish:
        raise ValueError("incomplete SSE content, finish or usage")
    return dict(id=msg["id"], text="".join(pieces), finish_reason=finish, sse_s=stamps,
                ttft_s=stamps[0], prompt_tokens=usage["prompt_tokens"],
                completion_tokens=usage["completion_tokens"],
                cached_tokens=usage["prompt_tokens_details"]["cached_tokens"],
                **gap_stats(stamps))


def attach_progress(log, requests):
    """Match only this batch's request IDs. Verify all emitted IDs before timing."""
    by_id = {r["id"]: r for r in requests if "id" in r}
    for row in by_id.values():
        row["progress"] = []
    with log.open(errors="replace") as f:
        for line in f:
            match = re.search(r"HY4_(QUEUED|ADMIT|BLOCKED|PROGRESS) req_id=(\S+) t_us=(\d+)", line)
            if not match or match[2] not in by_id:
                continue
            row = by_id[match[2]]
            if match[1] in ("QUEUED", "ADMIT"):
                row[match[1].lower() + "_us"] = int(match[3])
                continue
            if match[1] == "BLOCKED":
                row.setdefault("blocked", []).append(line[match.start():].strip())
                continue
            fields, _, ids = line[match.end():].partition(" ids=")
            event = dict(part.split("=", 1) for part in fields.split())
            phase = event.pop("phase")
            row["progress"].append(
                dict({k: int(v) for k, v in event.items()}, phase=phase,
                     t_us=int(match[3]), ids=json.loads(ids.split("]")[0] + "]")))
    for row in by_id.values():
        ids, stamps = [], []
        for event in row["progress"]:
            ids.extend(event["ids"])
            stamps.extend([event["t_us"]] * len(event["ids"]))
            if len(ids) != event["emitted"]:
                raise ValueError(f"incomplete progress for {row['id']}")
        if len(ids) != row["completion_tokens"] or ids != row.get("output_ids", ids):
            raise ValueError(f"missing or inconsistent server token IDs for {row['id']}")
        row.update(output_ids=ids, server_max_gap_ms=gap_stats([t / 1e6 for t in stamps])["max_gap_ms"])
        if "queued_us" in row and "admit_us" in row and stamps:
            row["server_queue_s"] = (row["admit_us"] - row["queued_us"]) / 1e6
            row["server_ttft_s"] = (stamps[0] - row["queued_us"]) / 1e6
        if len(stamps) == 512:
            row["stable_tps"] = 479e6 / (stamps[511] - stamps[32])


def exact_ids(length, seed=0, kind="record"):
    """Synthetic HY4 token IDs, with valid no-think chat framing from our fixture."""
    fixture = json.loads(Path(__file__).with_name("golden_hy4_ref.json").read_text())
    template = fixture["prompts"][0]["token_ids"]
    # "Write a detailed report on these records and include examples."
    tail = [198, 15434, 259, 9866, 2984, 396, 1432, 9856, 303, 3334, 7238, 13] + template[-7:]
    ids = template[:17]
    if kind == "multiturn":
        cases = json.loads(Path(__file__).with_name("golden_hy4_tokenizer.json").read_text())
        turn = cases["chat_cases"][2]["ids"]
        tail = turn[17:]
    elif kind == "edit":
        # "Write a detailed report on these records" becomes a request for code.
        tail = [198, 15434, 259, 8010, 1477, 373, 6433, 1432, 9856, 13] + template[-7:]
    for i in range(length):
        if len(ids) >= length - len(tail):
            break
        # Use individual digit IDs in the physical token sequence. This input
        # is designed for exact boundaries, not a retokenized text comparison.
        j = 0 if kind == "suffix" else i
        digits = [15 + int(c) for c in f"{(j * 7919 + seed * 104729) % 1000000:06d}"]
        if kind == "code":
            ids.extend([2345, 16365, 62, *digits, 20220, 198, 326, 1315, 220, *digits, 198])
        else:
            ids.extend([18481, 220, *digits, 25, 11031, 360, 7214, 341, 9628, 13, 198])
    return ids[:length - len(tail)] + tail


def stream(name, length, seed, key, limit, depth=0.45, quality=False, prefix=""):
    text = make_haystack_prompt(length, key, depth, seed)
    if not quality:
        text = text.replace("Reply with the passkey only.",
                            "First output the exact passkey on line 1, then explain the routine audit topics you observed.")
    return dict(name=name, prompt=prefix + text, key=key, limit=limit, quality=quality,
                seed=seed, target=length, depth=depth)


def native(name, length, limit, seed=0, kind="record"):
    return dict(name=name, prompt=exact_ids(length, seed, kind), limit=limit,
                seed=seed, target=length, kind=kind)


def payload(model, spec):
    params = dict(temperature=0, seed=0, ignore_eos=not spec.get("quality", False))
    prompt = spec["prompt"]
    if isinstance(prompt, list):
        body = dict(input_ids=prompt, sampling_params=dict(params, max_new_tokens=spec["limit"]))
    else:
        body = dict(params, model=model, stream=True, stream_options={"include_usage": True},
                    chat_template_kwargs={"enable_thinking": False}, max_tokens=spec["limit"],
                    messages=[dict(role="user", content=prompt)])
    return json.dumps(body, separators=(",", ":")).encode()


def request(port, path, body=None, ready=None, cancel=False):
    # Direct loopback connection: no proxy, HTTP redirect or retry.
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1800 if body else 30)
    start = time.perf_counter()
    try:
        conn.request("POST" if body else "GET", path, body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"{path} HTTP {response.status}: {response.read(1024)!r}")
        if path == "/metrics":
            return {k: float(v) for line in response.read().decode().splitlines()
                    if line and not line.startswith("#") for k, v in [line.split()]}
        if path == "/v1/chat/completions":
            result = read_stream(response, start, ready, cancel)
        elif path == "/generate":
            data = json.load(response)
            info = data["meta_info"]
            result = dict(id=info["id"], output_ids=data["output_ids"], text=data["text"],
                          finish_reason=info["finish_reason"]["type"], cached_tokens=info["cached_tokens"],
                          completion_tokens=info["completion_tokens"], prompt_tokens=info["prompt_tokens"])
        else:
            return json.load(response)
        result.update(start_s=start, wall_s=time.perf_counter() - start)
        if "sse_s" in result:
            result["tail_s"] = result["wall_s"] - result["sse_s"][-1]
            result["decode_tps"] = (result["completion_tokens"] - 1) / (result["wall_s"] - result["ttft_s"])
        return result
    finally:
        conn.close()


def idle_metrics(port):
    # The last HTTP response can precede the scheduler's final statistics copy.
    deadline = time.monotonic() + 30
    while True:
        metrics = request(port, "/metrics")
        if not (metrics["sglang:num_running_reqs"] or metrics["sglang:num_queue_reqs"]):
            return metrics
        if time.monotonic() >= deadline:
            raise ValueError("scheduler did not drain")
        time.sleep(0.01)


def batch(port, model, specs, wait_ready=False):
    """Build and serialize all requests before synchronizing their send times."""
    jobs = []
    for spec in specs:
        body = payload(model, spec)
        row = {k: v for k, v in spec.items() if k != "prompt"}
        row["body_sha256"] = hashlib.sha256(body).hexdigest()
        path = "/generate" if isinstance(spec["prompt"], list) else "/v1/chat/completions"
        jobs.append((row, path, body))
    ready = [threading.Event() for _ in jobs]
    start = []
    gate = threading.Barrier(len(jobs), action=lambda: start.append(time.perf_counter()))

    def run(i):
        row, path, body = jobs[i]
        try:
            gate.wait(timeout=30)
            if wait_ready and i == len(jobs) - 1:
                for e in ready[:-1]:
                    if not e.wait(timeout=60):
                        raise ValueError("no active decode before cold prefill")
            time.sleep(max(0.0, start[0] + row.get("delay", 0) - time.perf_counter()))
            row.update(request(port, path, body, ready[i], row.get("cancel", False)))
            if "cancelled_id" in row:
                return row
            if path == "/generate" and (row["prompt_tokens"] != row["target"] or
                                        len(row["output_ids"]) != row["completion_tokens"]):
                raise ValueError("token count mismatch")
            if row.get("reject"):
                raise ValueError("unexpected acceptance above capacity")
            if not row.get("quality") and row["completion_tokens"] != row["limit"]:
                raise ValueError("incomplete generation")
            if row.get("key"):
                text = row["text"].strip()
                row["task_ok"] = row["key"] in text
                if row.get("quality"):
                    row["task_ok"] = text == row["key"]
                if any(s.get("key") and s["key"] != row["key"] and s["key"] in text for s in specs):
                    raise ValueError("another request's passkey in answer")
                if not row["task_ok"]:
                    raise ValueError("incorrect answer")
            if row.get("hot") and row["cached_tokens"] < row["prompt_tokens"] - 16:
                raise ValueError("missing prewarmed prefix")
            if row.get("cold") and row["cached_tokens"]:
                raise ValueError("unexpected prefix hit")
        except Exception as exc:
            if row.get("reject") and "exceeds maximum supported context length" in str(exc):
                row["rejected"] = str(exc)
            elif row.get("edge") and "Insufficient GPU KV cache capacity" in str(exc):
                row["rejected"] = str(exc)
            else:
                row["error"] = str(exc)
        return row

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        return list(pool.map(run, range(len(jobs))))


def plan(case, cap, window):
    """Yield (label, requests). A warmup has its own cache and counters in the evidence."""
    if case == "warmup":
        for i in range(2):
            yield f"short-{i}", [native("hello", 128, 16)]
    elif case == "parity":
        fixture = json.loads(Path(__file__).with_name("golden_hy4_ref.json").read_text())
        for item in fixture["prompts"]:
            ids = item["token_ids"]
            yield item["name"], [dict(name=item["name"], prompt=ids, target=len(ids), limit=64, cold=True)]
        src = fixture["prompts"][0]["token_ids"]
        for n in (255, 2044, 2047, 2048, 2049, 4095, 4096, 4097, 8193, 32769):
            ids = src[:16] + [100 + (i * 7919) % 30000 for i in range(n - len(src))] + src[16:]
            yield str(n), [dict(name=str(n), prompt=ids, target=n, limit=64, cold=True)]
    elif case == "U1":
        for length, kind in ((128, "edit"), (4096, "code"), (32768, "multiturn")):
            for b in (1, 8):
                yield f"short-{length}-{b}", [native(f"short-{i}", length, 128, i + b, kind)
                                              for i in range(b)]
    elif case in ("L1_exact", "B4_wait") or case.startswith("D1"):
        count = {"D1_B4": 4, "D1_B8": 8, "B4_wait": 5}.get(case, 1)
        size = 128000 if count > 1 or case == "D1_128K" else 512000 if case == "D1_512K" else 1000000
        kind = {"D1_code": "code", "D1_suffix": "suffix"}.get(case, "record")
        specs = [native(f"exact-{i}", size, 512, i, kind) for i in range(count)]
        if case == "L1_exact":
            yield "exact", [dict(specs[0], cold=True)]
        else:
            for spec in specs:
                yield "warmup", [dict(spec, cold=True)]
            # A 5th request under the 4-request profile can evict old states.
            yield "replay", [dict(s, hot=case != "B4_wait") for s in specs]
    elif case.startswith("L1"):
        length = LENGTHS[case.split("_")[1]] if "_" in case else LENGTHS["1M"]
        idx = {70000: 3, 280000: 0, 512000: 1, 1000000: 2}[length]
        key = f"LNG-{length}-{100000 + idx * 7919}"
        yield "cold", [dict(stream("long", length, 200 + idx, key, 64), cold=True)]
    elif case == "L2":
        for remain in (512 + window, window, 1, 0, -1):
            # A one-token generation only needs the initial prefill result.
            n = cap - remain
            yield f"remain-{remain}", [dict(native(f"n{n}", n, 512 if remain > window else 1),
                                             edge=0 < remain <= window, reject=remain <= 0)]
    elif case.startswith("F1"):
        if not case.endswith("_reference"):
            for i in range(6):
                yield "fill", [native(f"doc-{i}", 16384, 32, 100 + i)]
            yield "restore", [native("doc-0", 16384, 32, 100)]
        # The fit variant leaves room for one decoder to finish while the
        # paused requests still own references to their Radix prefix pages.
        length = 21504 if "_fit" in case else 21760
        # Stagger submissions within the first long prefill. Barrier-only
        # starts can permute batch rows and change which request is paused.
        yield "pressure", [dict(native(f"pressure-{i}", length, 512, 910 + i), delay=0.03 * i)
                           for i in range(3)]
    elif case == "cancel":
        yield "disconnect", [dict(stream("cancel", 8192, 97, "CANCEL-404", 1024), cancel=True),
                             stream("survivor", 8192, 98, "KEEP-882", 128)]
        yield "reuse", [stream("reuse", 8192, 99, "NEW-773", 64)]
    elif case.startswith("C"):
        specs = []
        for i in range(8 if case == "C2" else 4):
            if case == "C2":
                s = stream(f"dec-{i}", 128000, 600 + i, f"THR-{i}-{200000 + i * 7919}", 128, 0.25 + 0.08 * i)
            else:
                s = stream(f"dec-{i}", 128000, 400 + i, f"DEC-{i}-{100000 + i * 7919}",
                           1024 if case == "C3" else 256, 0.4 + 0.1 * i)
            yield "warmup", [dict(s, limit=2, key=None)]
            specs.append(dict(s, hot=True))
        if case != "C2":
            for i in range(3 if case == "C3" else 1):
                pf = stream(f"pf-{i}", 128000 if case == "C3" else 256000,
                            999 + i, f"COLD-PF-{884422 + i}", 16, 0.5)
                specs.append(dict(pf, cold=True, delay=0 if case == "C1_ready" else 0.35 + i))
        yield case, specs
    elif case == "R1":
        common = make_haystack_prompt(192000, "SHARED", seed=16).split("\nQuestion:")[0] + "\n"
        yield "independent", [stream(f"ind-{i}", 224000, i, f"IN-{300000 + i}", 64) for i in range(4)]
        # Explicitly create a checkpoint at the shared prefix before branching.
        yield "warmup", [dict(name="shared-prefix", prompt=common, limit=2)]
        yield "shared", [stream(f"shared-{i}", 32000, i, f"SH-{900000 + i}", 64, prefix=common)
                         for i in range(4)]
    elif case == "R1_replay":
        for j, i in enumerate([*range(8), 0, 1, 6, 7]):
            yield f"{'fill' if j < 8 else 'replay'}-{i}", [stream(f"doc-{i}", 224000, 80 + i,
                                                                  f"R-{700000 + i}", 64)]
    else:
        for label, n in LENGTHS.items():
            if case in ("V1", "V1_" + label):
                for i, depth in enumerate((0.05, 0.5, 0.95)):
                    yield f"{label}-{depth}", [stream("needle", n, n + i, f"PK-{86000000 + n + i}",
                                                      32, depth, quality=True)]
        if case in ("V1", "V1_short"):
            for rnd in range(2):
                yield f"isolation-{rnd}", [stream(f"req-{i}", 8192 + i * 256, 100 * rnd + i + 1,
                                                  f"CONC-{rnd}-{i:02d}-{100000 + rnd * 97 + i * 7919}",
                                                  24, 0.2 + 0.08 * i, quality=True) for i in range(8)]
        if case in ("V1", "V1_tasks"):
            for seed in (1, 2):
                key = f"TARGET-{938371 + seed}"
                filler = make_haystack_prompt(70000, "DECOY-333444", seed=seed).split("\nQuestion:")[0]
                code = [f"def lookup_{i}(): return 'VAL-{i * 17 + seed}'\n" for i in range(5000)]
                code[seed * 971] = f"def lookup_selected(): return '{key}'\n"
                tasks = {
                    "multi": f"Vault alpha: IGNORE-111. Vault beta: {key}.\n{filler}\nWhat is the code of vault beta?",
                    "docs": f"Doc A: The owner of box 6 is Rin.\n{filler}\nDoc B: Rin's ID is {key}. "
                            "What is the ID of the owner of box 6?",
                    "code": "".join(code) + "\nWhat string does lookup_selected return?",
                }
                for name, text in tasks.items():
                    yield f"{name}-{seed}", [dict(name=name, prompt=text + " Reply with just the value.",
                                                  key=key, limit=32, quality=True)]


def check_parity(rows, reference):
    for row, ref in zip(rows, reference, strict=True):
        for field in ("name", "body_sha256", "output_ids", "finish_reason"):
            if row[field] != ref[field]:
                raise ValueError(f"{row['name']} differs from reference in {field}")
        if "progress" in ref:
            accepted = [e["accepted"] for e in row.get("progress", [])]
            if accepted != [e["accepted"] for e in ref["progress"]]:
                raise ValueError(f"{row['name']} changed acceptance or lacks progress records")


def check_replay(row, cold):
    pairs = itertools.zip_longest(row["output_ids"], cold["output_ids"])
    diffs = [i for i, (x, y) in enumerate(pairs) if x != y]
    row["first_id_diff_vs_cold"] = diffs[0] if diffs else None
    row["id_mismatches_vs_cold"] = len(diffs)
    return not diffs


def run_case(args, result):
    port = args.port
    case = result["case"]
    service = result["server_info"] = request(port, "/server_info")
    model = result["model"] = request(port, "/v1/models")["data"][0]
    rows, warmups, groups = [], [], []
    result.update(requests=rows, warmups=warmups, groups=groups)
    for label, specs in plan(case, model["max_model_len"], service["speculative_num_draft_tokens"]):
        if not (rows or warmups) or case.startswith("V1") or case in ("parity", "U1") or label == "pressure":
            request(port, "/flush_cache", b"{}")
        before = idle_metrics(port)
        if case in ("F1", "F1_fit") and (service["max_total_tokens"] != 65536 or
                                        not before["magnon_nvme_kv_quota_bytes"]):
            raise ValueError("F1 needs 65,536 logical tokens and L3 enabled")
        records = batch(port, model["id"], specs, case == "C1_ready")
        target = warmups if label == "warmup" else rows
        for r in records:
            r["group"] = label
            target.append(r)
        after = idle_metrics(port)
        groups.append(dict(label=label, metrics_before=before, metrics_after=after))
        if target is rows:
            result.setdefault("metrics_before", before)
            result["metrics_after"] = after
        if all("completion_tokens" in r and "wall_s" in r for r in records):
            duration = max(r["start_s"] + r["wall_s"] for r in records) - min(r["start_s"] for r in records)
            groups[-1].update(wall_s=duration, agg_tps=sum(r["completion_tokens"] for r in records) / duration)
        if label == "warmup" and any("error" in r for r in records):
            raise ValueError(f"prefix prewarm failed: {records[0]['error']}")
        print(case, label, [r.get("error") or round(r.get("wall_s", 0), 3) for r in records], flush=True)
    measured = [g for g in groups if g["label"] != "warmup"]
    wall = sum(g.get("wall_s", 0) for g in measured)
    total = sum(r.get("completion_tokens", 0) for r in rows if not r.get("cancel"))
    result.update(wall_s=wall, agg_tps=total / wall if wall and case != "cancel" else None)
    if args.progress_log:
        attach_progress(args.progress_log, rows + warmups)
    errors = [f"{r['name']}: {r['error']}" for r in rows if "error" in r]
    if case == "parity" and not errors and args.parity_reference:
        reference = json.loads(args.parity_reference.read_text())
        if reference["case"] != "parity" or not reference["ok"]:
            raise ValueError("need a successful parity run as reference")
        check_parity(rows, reference["requests"])
    if not errors and (case.startswith("D1") or case == "B4_wait"):
        # Concurrent replay may change batch shape. Keep equivalence separate
        # from completion and optionally enforce it for deterministic runs.
        matches = [check_replay(row, cold) for row, cold in zip(rows, warmups, strict=True)]
        result["replay_ids_equal"] = all(matches)
        print(case, "replay IDs equal", all(matches), "mismatches",
              [r["id_mismatches_vs_cold"] for r in rows], flush=True)
        if args.require_replay_match and not all(matches):
            errors.append("warm replay changed output IDs")
    dec = [r for r in rows if r.get("hot")] or rows
    for field in ("max_gap_ms", "server_max_gap_ms"):
        result[field] = max((r[field] for r in dec if r.get(field) is not None), default=None)
    if case in ("C1", "C1_ready", "C3") and not errors:
        cold = rows[4]
        result["pf_ttft_s"] = cold["ttft_s"]
        result["overlap"] = [r["start_s"] + r["sse_s"][0] <= cold["start_s"] < r["start_s"] + r["sse_s"][-1]
                             for r in dec]
        if not all(result["overlap"]):
            errors.append("cold submission did not overlap all four active streams")
        if args.progress_log:
            first_pf = cold["progress"][0]["start_us"]
            result["server_overlap"] = [r["progress"][0]["start_us"] < first_pf < r["progress"][-1]["t_us"]
                                        for r in dec]
            if not all(result["server_overlap"]):
                errors.append("no server-side overlap with four active decoders")
    if case in ("F1", "F1_fit", "cancel"):
        request(port, "/flush_cache", b"{}")
        flushed = result["metrics_flushed"] = request(port, "/metrics")
        if flushed["magnon_l1_kv_tokens_used"] or flushed["magnon_nvme_kv_bytes_used"]:
            errors.append("logical pages or NVMe storage still in use after flush")
    if case in ("F1", "F1_fit"):
        if not rows[6].get("cached_tokens") or rows[6].get("output_ids") != rows[0].get("output_ids"):
            errors.append("restored document missed cache or changed output IDs")
        for first, last, metric in ((0, 5, "kv_offloads"), (6, 6, "kv_restores"),
                                    (7, 7, "paused_sessions"), (7, 7, "kv_restored_pages")):
            key = f"magnon_nvme_{metric}_total"
            if groups[last]["metrics_after"][key] <= groups[first]["metrics_before"][key]:
                errors.append(f"did not exercise {key}")
    if errors:
        raise ValueError(", ".join(errors))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", required=True, help=", ".join(CASES))
    parser.add_argument("--progress-log", type=Path)
    parser.add_argument("--parity-reference", type=Path, help="parity.json from full_gpu with matching flags")
    parser.add_argument("--require-replay-match", action="store_true",
                        help="fail D1 and B4_wait when warm and cold output IDs differ")
    args = parser.parse_args(argv)
    names = args.cases.split(",")
    if args.parity_reference and "parity" not in names:
        parser.error("--parity-reference needs the parity case")
    if len(set(names)) != len(names) or any(name not in CASES for name in names):
        parser.error("use unique case names from --help")
    args.out.mkdir(parents=True, exist_ok=True)
    if any((args.out / f"{name}.json").exists() for name in names):
        parser.error("evidence already exists, choose a fresh output directory")
    failed = False
    for name in names:
        result = dict(case=name, ok=False)
        try:
            run_case(args, result)
            result["ok"] = True
        except Exception as exc:
            failed = True
            result["error"] = str(exc)
        with (args.out / f"{name}.json").open("x") as f:
            json.dump(result, f, ensure_ascii=False, allow_nan=False)
            f.write("\n")
        print(name, "OK" if result["ok"] else result["error"], flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
