"""Regression checks on a dedicated default-chunk Muse or Qwen4 server.

This test generates synthetic documents and flushes the prefix cache.
Use --qwen4 for Qwen4, and add --prefix-reuse for MAGNON_PREFIX_REUSE=1.
"""

import argparse
import concurrent.futures
import json
import threading
import urllib.request


def check(port, qwen4, prefix_reuse):
    base = f"http://127.0.0.1:{port}"
    model = "Qwen4-35B-A3B-NVFP4" if qwen4 else "Muse-Glimmer-1.5-30B-NVFP4"

    def post(path, data):
        req = urllib.request.Request(
            base + path, json.dumps(data).encode(), {"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=180) as reply:
            return json.load(reply)

    def generate(ids):
        result = post("/generate", dict(
            input_ids=ids, return_logprob=True, top_logprobs_num=8,
            sampling_params=dict(max_new_tokens=1, temperature=0, seed=0, ignore_eos=True),
        ))
        info = result["meta_info"]
        return info["cached_tokens"], result["output_ids"], info["output_top_logprobs"][0]

    def chat(text, code):
        result = post("/v1/chat/completions", dict(
            model=model, messages=[dict(role="user", content=text)], max_tokens=96,
            temperature=0, seed=0, chat_template_kwargs=dict(enable_thinking=False),
        ))
        answer = result["choices"][0]["message"]["content"]
        assert answer and code in answer, (code, answer)
        usage = result["usage"]
        return usage["prompt_tokens"], usage["prompt_tokens_details"]["cached_tokens"]

    # Reuse a request slot after an unrelated document of exactly the same
    # size. The stale page table bug passes a cached-token-only assertion.
    if not qwen4:
        for size in (257, 3073, 9217):
            post("/flush_cache", {})
            ids = [254 + (19 * i + 11 * i * i) % 4796 for i in range(size)]
            cold = generate(ids)
            generate([token + 10872 for token in ids])
            warm = generate(ids)
            assert (cold[0], warm[0]) == (0, size - 1)
            assert cold[1:] == warm[1:], (size, cold, warm)

    post("/flush_cache", {})
    def parcel_id(index):
        return f"BOX-{1000 + (index * 317 + 53) % 9000:04d}"

    target = parcel_id(42)
    report = "Every entry describes an empty shelf. " * 1210
    report += f"The parcel ID is {target}. " + "The warehouse is open. " * 100
    questions = ["What is the parcel ID?", "Find the parcel ID in the inventory."]
    rows = [chat(report + "\n" + questions[i] + " Reply with the ID only.", target)
            for i in (0, 0, 1, 1)]
    page = 4 if qwen4 else 16
    branch = 8192 if not qwen4 or prefix_reuse else 0
    assert [hit for _, hit in rows] == [
        0, (rows[0][0] - 1) // page * page, branch, (rows[2][0] - 1) // page * page
    ], rows
    print("Document replay and changed question", rows)

    for batch in (1, 4, 8, 9):
        post("/flush_cache", {})
        barrier = threading.Barrier(batch)

        def submit(i):
            code = parcel_id(i)
            prompt = f"The parcel ID is {code}. " + "The shelf is empty. " * (24 + 3 * i)
            barrier.wait(timeout=10)
            return chat(prompt + "What is the parcel ID? Reply with the ID only.", code)

        with concurrent.futures.ThreadPoolExecutor(batch) as pool:
            cold = list(pool.map(submit, range(batch)))
            warm = list(pool.map(submit, range(batch)))
        assert all(hit == 0 for _, hit in cold), cold
        assert all(hit == (size - 1) // page * page for size, hit in warm), warm
        print(f"B={batch} cold and warm retrieval passed")
    post("/flush_cache", {})
    with urllib.request.urlopen(base + "/metrics", timeout=10) as reply:
        metrics = dict(line.split() for line in reply.read().decode().splitlines()
                       if line.startswith("magnon_") and len(line.split()) == 2)
    for key in ("magnon_l1_kv_tokens_used", "magnon_hicache_l2_kv_tokens_used",
                "magnon_hicache_l2_mamba_slots_used"):
        assert float(metrics[key]) == 0, (key, metrics[key])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("port", type=int)
    parser.add_argument("--qwen4", action="store_true")
    parser.add_argument("--prefix-reuse", action="store_true")
    args = parser.parse_args()
    check(args.port, args.qwen4, args.prefix_reuse)
