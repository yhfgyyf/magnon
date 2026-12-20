#!/usr/bin/env bash
set -euo pipefail

cd /home/tc/magnon
pkill -f "magnon serve" 2>/dev/null || true
sleep 1

LD_LIBRARY_PATH=$PWD/build ./target/release/magnon serve \
  --model-dir /home/tc/models/Qwen4-35B-A3B-NVFP4 \
  --pack-path /home/tc/magnon_cache/qwen4_nvfp4_dflash2_bf16.magnon \
  --host 127.0.0.1 --port 30099 > /tmp/magnon_serve.log 2>&1 &
SPID=$!
trap 'kill $SPID 2>/dev/null || true' EXIT

for i in $(seq 1 120); do
  if curl -sf http://127.0.0.1:30099/health >/dev/null 2>&1; then
    echo "Server ready after ${i}s!"
    break
  fi
  if ! kill -0 $SPID 2>/dev/null; then
    echo "Server died! Log:"
    cat /tmp/magnon_serve.log
    exit 1
  fi
  sleep 1
done

python3 - <<'PY'
import base64, io, json, urllib.request
from PIL import Image

BASE = "http://127.0.0.1:30099"
def post(path, payload):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode())

print("1. /v1/models:", json.loads(urllib.request.urlopen(BASE + "/v1/models").read())["data"][0]["id"])

r = post("/v1/chat/completions", {
    "model": "Qwen4-35B-A3B-NVFP4",
    "messages": [{"role": "user", "content": "Say hi in 3 words."}],
    "max_tokens": 32, "temperature": 0.0, "logprobs": True, "top_logprobs": 3,
    "chat_template_kwargs": {"enable_thinking": False},
})
print("2. Chat(t=0,lp):", repr(r["choices"][0]["message"]["content"]), "usage=", r["usage"], "lp0=", r["choices"][0]["logprobs"]["content"][0]["logprob"])

r = post("/v1/chat/completions", {
    "model": "Qwen4-35B-A3B-NVFP4",
    "messages": [{"role": "user", "content": "What is 17 * 23?"}],
    "max_tokens": 256, "temperature": 0.0,
    "chat_template_kwargs": {"enable_thinking": True},
})
m = r["choices"][0]["message"]
print("3. Chat(think): reasoning=", repr((m.get("reasoning_content") or "")[:80]), "content=", repr((m.get("content") or "")[:80]), "finish=", r["choices"][0]["finish_reason"])

r = post("/v1/chat/completions", {
    "model": "Qwen4-35B-A3B-NVFP4",
    "messages": [{"role": "user", "content": "Write a one-sentence haiku about GPUs."}],
    "max_tokens": 48, "temperature": 0.8, "top_p": 0.9, "top_k": 20, "seed": 123,
    "chat_template_kwargs": {"enable_thinking": False},
})
print("4. Chat(t=0.8):", repr(r["choices"][0]["message"]["content"]))

r = post("/v1/chat/completions", {
    "model": "Qwen4-35B-A3B-NVFP4",
    "messages": [{"role": "user", "content": "What is the weather in Tokyo?"}],
    "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get current weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
    "max_tokens": 128, "temperature": 0.0,
    "chat_template_kwargs": {"enable_thinking": False},
})
print("5. ToolCall:", r["choices"][0]["message"].get("tool_calls"), "content=", repr(r["choices"][0]["message"].get("content")), "finish=", r["choices"][0]["finish_reason"])

img = Image.new("RGB", (256, 256))
for y in range(256):
    for x in range(256):
        img.putpixel((x, y), (255, 0, 0) if x < 128 else (0, 0, 255))
buf = io.BytesIO()
img.save(buf, format="PNG")
b64 = base64.b64encode(buf.getvalue()).decode()
r = post("/v1/chat/completions", {
    "model": "Qwen4-35B-A3B-NVFP4",
    "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}, {"type": "text", "text": "What two colors are in this image? Answer in 3 words."}]}],
    "max_tokens": 32, "temperature": 0.0,
    "chat_template_kwargs": {"enable_thinking": False},
})
print("6. Vision:", repr(r["choices"][0]["message"]["content"]), "prompt_toks=", r["usage"]["prompt_tokens"])

req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps({
    "model": "Qwen4-35B-A3B-NVFP4",
    "messages": [{"role": "user", "content": "Count 1 to 5."}],
    "max_tokens": 32, "temperature": 0.0, "stream": True,
    "chat_template_kwargs": {"enable_thinking": False},
}).encode(), headers={"Content-Type": "application/json"})
chunks = []
with urllib.request.urlopen(req, timeout=60) as resp:
    for line in resp:
        s = line.decode().strip()
        if s.startswith("data: ") and s != "data: [DONE]":
            d = json.loads(s[6:])["choices"][0]["delta"]
            if "content" in d: chunks.append(d["content"])
print("7. SSE stream:", repr("".join(chunks)), "chunks=", len(chunks))

r8 = post("/v1/completions", {"prompt": "The capital of France is", "max_tokens": 16, "temperature": 0.0})
print("8. /v1/completions:", repr(r8["choices"][0]["text"]))
r9 = post("/v1/responses", {"input": "Say ok.", "max_output_tokens": 16})
print("9. /v1/responses:", repr(r9["output_text"]))
r10 = post("/generate", {"text": "1 + 1 =", "sampling_params": {"max_new_tokens": 16, "temperature": 0.0}})
print("10. /generate:", repr(r10["text"]), "meta=", r10["meta_info"])
PY

echo "=== 11. EXACT SGLang bench_true_hh.py B=1,10,24,32 ==="
/home/tc/miniconda3/envs/llm/bin/python3 /home/tc/qwen4_dmtp_20261209/bench_true_hh.py --port 30099 --bs 1 10 24 32 --max-tokens 512
echo "=== /metrics ==="
curl -s http://127.0.0.1:30099/metrics
echo "=== Server log tail ==="
tail -n 20 /tmp/magnon_serve.log
