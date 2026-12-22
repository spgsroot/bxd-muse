"""Exercise the local BXD API paths around the DFlash prompt index. Synthetic data only."""

import json
import subprocess

from bench import MODEL, URL, api

h = api("health")
assert h["model"] == MODEL and h["bpe_cache"] and h["ngram_index"] and h["dflash"]
common = ("Entry ABC = 001. Entry XYZ = 009.\n" * 220) + "What is the code for XYZ? Answer 009 only."
base = {"model": MODEL, "max_tokens": 96, "temperature": 0, "reasoning_effort": "none"}
chat = dict(**base, messages=[{"role": "user", "content": common}])


def check(r, enabled):
    m = r["meta_info"]
    assert 0 <= m["tokenize_ms"] < 60000 and m["ngram_ms"] >= 0
    assert (m["ngram_index_bytes"] > 0) == enabled, m
    assert r["usage"]["prompt_tokens"] > 512
    assert m["recycling_hits"] <= m["recycling_lookups"]
    return m


rows = []
for switch in (
    {"bxd_ngram_index": False, "bxd_bpe_cache": False},
    {"bxd_ngram_index": False},
    {"bxd_bpe_cache": False},
    {},
):
    data = api("v1/chat/completions", {**chat, **switch})
    m = check(data, switch.get("bxd_ngram_index", True))
    assert "009" in data["choices"][0]["message"]["content"]
    rows.append(data["usage"]["prompt_tokens"])
assert len(set(rows)) == 1
print("PASS independent switches: same prompt length and correct answer", rows)
shape = {
    "type": "object",
    "properties": {"code": {"type": "string", "enum": ["009"]}},
    "required": ["code"],
    "additionalProperties": False,
}
fmt = {"type": "json_schema", "json_schema": {"name": "code", "strict": True, "schema": shape}}
r = api("v1/chat/completions", {**chat, "response_format": fmt})
m = check(r, False)
assert json.loads(r["choices"][0]["message"]["content"]) == {"code": "009"} and m["ngram_queries"] == 0
print("PASS JSON grammar: index skipped")
r = api("v1/completions", {**base, "prompt": common, "max_tokens": 1})
m = check(r, False)
assert r["usage"]["completion_tokens"] == 1 and m["ngram_queries"] == 0
print("PASS completions: no index build for a single token")
r = api("v1/chat/completions", {**chat, "temperature": 0.15, "seed": 887})
m = check(r, True)
assert m["recycling_lookups"] == 0 and "009" in r["choices"][0]["message"]["content"]
print("PASS sampled decoding: suffix lookup, no greedy recycling")
body = {**chat, "stream": True, "stream_options": {"include_usage": True}}
raw = subprocess.run(
    [
        "curl.exe",
        "--noproxy",
        "*",
        "--max-time",
        "60",
        "-fsS",
        URL + "v1/chat/completions",
        "-H",
        "Content-Type: application/json",
        "--data-binary",
        "@-",
    ],
    input=json.dumps(body).encode(),
    timeout=65,
    check=True,
    capture_output=True,
).stdout.decode()
frames = [x[6:] for x in raw.splitlines() if x.startswith("data: ")]
assert frames[-1] == "[DONE]"
chunks = [json.loads(x) for x in frames[:-1]]
check(next(r for r in chunks if r.get("usage")), True)
assert "009" in "".join(
    c.get("delta", {}).get("content", "") or "" for r in chunks for c in r.get("choices", [])
)
print("PASS SSE: content, usage, timings and [DONE]")
