"""Run against a dedicated Hy4 server with segmented prefill and prefix reuse.

The test flushes the server's prefix cache. Pass its HTTP port as the only argument.
"""
import concurrent.futures
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path


def check(port):
    base = f"http://127.0.0.1:{port}"
    ref = json.loads(Path(__file__).with_name("golden_hy4_ref.json").read_text())
    template = ref["prompts"][0]["token_ids"]

    def post(route, body):
        req = urllib.request.Request(
            base + route, json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=120) as response:
            return json.load(response)

    def batch(prompts, reverse=False, flush=True, split=0):
        if flush:
            post("/flush_cache", {})
        barrier = threading.Barrier(len(prompts))

        def submit(i):
            params = dict(max_new_tokens=8, temperature=0, ignore_eos=True, seed=0)
            barrier.wait(timeout=10)
            if split and i >= split:
                time.sleep(0.007)
            row = post("/generate", dict(input_ids=prompts[i], sampling_params=params))
            assert len(row["output_ids"]) == 8
            return i, row["output_ids"], row["meta_info"]["cached_tokens"]

        order = list(range(len(prompts)))
        with concurrent.futures.ThreadPoolExecutor(len(prompts)) as pool:
            rows = sorted(pool.map(submit, reversed(order) if reverse else order))
        return [r[1] for r in rows], [r[2] for r in rows]

    # A changed question diverges before the last page-aligned state. Compare
    # warm branches with fresh requests and check both exact replays.
    original = template[:17] + [220] * (4681 - len(template)) + template[17:]
    changed = original.copy()
    changed[-32] = 17
    expected, _ = batch([changed])
    first, hits = batch([original])
    assert hits == [0]
    assert batch([original], flush=False) == (first, [4672])
    assert batch([changed], flush=False) == (expected, [4096])
    assert batch([changed], flush=False) == (expected, [4672])
    assert batch([original], flush=False) == (first, [4672])
    unrelated = changed.copy()
    unrelated[40] = 18
    assert batch([unrelated], flush=False)[1] == [0]

    # One-token digits and spaces in the checkpoint's tokenizer. Keep the
    # last 16 tokens distinct, changing the multiplier in the golden question.
    prompts = []
    for i in range(9):
        ids = template[:17] + [220] * (128 - len(template)) + template[17:]
        ids[-15] = 16 + i
        prompts.append(ids)

    cold, hits = batch(prompts[:4])
    assert hits == [0] * 4
    cached, hits = batch(prompts[:4], reverse=True, flush=False)
    assert hits == [112] * 4 and cold == cached, (hits, cold, cached)
    assert batch(prompts[:4], reverse=True)[0] == cold

    for i, ids in enumerate(prompts):
        ids[17] = 16 + i  # independent prefix
    for size in (1, 2, 3, 4, 8, 9):
        expected, hits = batch(prompts[:size])
        assert not any(hits)
        assert batch(prompts[:size], reverse=True)[0] == expected, size
        if size == 4:
            for split in (1, 2):
                assert batch(prompts[:4], split=split)[0] == expected
    mixed = [prompts[0][:30] + prompts[0][31:], *prompts[1:4]]
    assert batch(mixed)[0] == batch(mixed, reverse=True)[0]

    # Cover the small-token fallback, unequal final chunks, checkpoint
    # groups larger than 128 rows, and groups split at the 512-row limit.
    for lengths in (
        (16, 17, 35, 127),
        (37, 41, 38, 41),
        (43, 61, 127, 128),
        (129, 145, 161, 177),
        (193, 205, 213, 239),
        (256, 256, 256, 256),
        (35, 41, 64, 49, 95, 111, 123, 127, 128),
    ):
        mixed = []
        for i, length in enumerate(lengths):
            ids = template[:17] + [220] * (length - len(template)) + template[17:]
            ids = ids[:length]
            ids[min(17, length - 1)] = 16 + i
            mixed.append(ids)
        cold, hits = batch(mixed)
        assert not any(hits), (lengths, hits)
        if min(lengths) > 128:
            cached, hits = batch(mixed, reverse=True, flush=False)
            assert hits == [(n - 1) // 16 * 16 for n in lengths], (lengths, hits)
            assert cached == cold, lengths
        assert batch(mixed, reverse=True)[0] == cold, lengths
        if lengths[0] == 129:
            # A different projection height must not replace the first KV
            # page even when the cache reports a miss for the full state.
            isolated, _ = batch(mixed[:1])
            for prior in mixed[1:]:
                batch([prior])
                assert batch(mixed[:1], flush=False) == (isolated, [0])
                assert batch(mixed[:1], flush=False) == (isolated, [128])

    # At 256 tokens, an existing sibling checkpoint saves more work than
    # running the same 240 rows on each request in a cold group.
    shared = [[220] * 128 + ids for ids in prompts[:4]]
    for i, ids in enumerate(shared):
        ids[128 + 17] = 220
        ids[-15] = 16 + i
    cold, hits = batch(shared)
    assert sorted(hits) == [0, 240, 240, 240], hits
    assert batch(shared, reverse=True, flush=False) == (cold, [240] * 4)
    print("Hy4 prefill order, shared prefix, cache hits and mixed lengths passed")


if __name__ == "__main__":
    check(int(sys.argv[1]))
