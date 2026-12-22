"""Synthetic validation: exact prefix reuse across changes, growth, switches and SWA wrap."""

import hashlib
import secrets
import time

from bench import MODEL, api

nonce = secrets.token_hex(4)

stats = api("health")
assert stats["ram_kv_mib"] >= 4096 and stats["dflash"] and stats["spec_window"] == 16
assert stats["incremental_kv"] and stats["token_prefix"] and stats["ngram_index"] and stats["bpe_cache"]
assert stats["max_context"] == 260000 and stats["q8_one_exp"] and stats["dma_ahead"]
chunks = "The bridge across the valley is closed.\n"
keys = {"a": "CV-4129", "b": "RT-0157", "c": "ZZ-6481"}
checks = []


def run(k, n, repeat, require, enabled=True):
    info = api("health")
    p = f"Case {nonce}-{k} unique.\nTicket: {keys[k]}.\n" + chunks * n
    q = "Provide only the ticket code." if repeat else "Which ticket is at the start? Return just its code."
    req = {
        "model": MODEL,
        "max_tokens": 120,
        "temperature": 0,
        "reasoning_effort": "none",
        "messages": [
            {"role": "user", "content": p},
            {"role": "assistant", "content": "Read."},
            {"role": "user", "content": q},
        ],
        "bxd_token_prefix": enabled,
    }
    t = time.perf_counter()
    r = api("v1/chat/completions", req)
    elapsed = time.perf_counter() - t
    usage = r["timings"]
    cp = usage["cache_n"]
    choice = r["choices"][0]
    answer = choice["message"]["content"].strip()
    h = api("health")
    row = {
        "k": k,
        "n": n,
        "repeat": repeat,
        "prefix": enabled,
        "cached": cp,
        "fresh": usage["prompt_n"],
        "hits": h["ram_kv_hits"] - info["ram_kv_hits"],
        "prefix_hits": h["prefix_hits"] - info["prefix_hits"],
        "delta": h["kv_delta_saved_bytes"] - info["kv_delta_saved_bytes"],
        "seconds": round(elapsed, 4),
        "sha256": hashlib.sha256(answer.encode()).hexdigest(),
    }
    print(row, flush=True)
    assert (
        choice["finish_reason"] == "stop"
        and keys[k] in answer
        and all(code not in answer for a, code in keys.items() if a != k)
    )
    assert (
        (cp >= 4096) == (require != "cold")
        and (row["hits"] == 1) == (require == "ram")
        and cp + usage["prompt_n"] > n * 7
    )
    if not enabled:
        assert not row["prefix_hits"]
    assert h["ram_kv_used_mib"] <= h["ram_kv_mib"]
    checks.append(row)
    return row


one = run("a", 870, 0, "cold")
run("a", 870, 1, "resident")
same = run("a", 870, 0, "resident", False)
assert same["sha256"] == one["sha256"]
run("b", 900, 1, "cold")
r = run("a", 870, 0, "ram")
assert one["sha256"] == r["sha256"]
run("a", 876, 1, "resident")
run("b", 900, 0, "ram")
run("a", 876, 0, "ram")
run("c", 1010, 0, "cold")
run("c", 1080, 1, "resident")
run("b", 900, 1, "ram")
run("c", 1080, 1, "ram")
assert sum(r["delta"] for r in checks) > 0 and sum(r["prefix_hits"] for r in checks) > 0
print(
    "PASS", len(checks), "switch/checkpoint/append tests, bytes skipped:", sum(r["delta"] for r in checks)
)
