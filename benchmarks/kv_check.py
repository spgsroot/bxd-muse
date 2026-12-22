"""A/B regression: unchanged GPU continuation, two interleaved long prefixes and a near miss.
Only artificial test data, no user sessions. Set BXD_TEST_PORT to use another loopback port.
"""

import json
import secrets
import statistics
import sys
import time

from bench import MODEL, ROOT, api

h = api("health")
assert h["model"] == MODEL and h["dflash"] and h["max_context"] == 260000
ram = h.get("ram_kv_mib", 0) > 0
print(h, flush=True)
records = {"a": "RT-82417", "b": "LM-71936", "c": "ZF-16902"}
chunk = "The bridge across the valley is closed.\n" * 530
# A fresh namespace prevents a previous run from satisfying the intentional near miss.
nonce = secrets.token_hex(4) if h.get("ram_kv_saves", 0) else ""
rows = []
for i, key in enumerate("aababbacba"):
    # C diverges after > 4096 tokens but too far back for the saved SWA ring.
    prefix = "Paperwork A.\n" if key != "b" else "Paperwork B.\n"
    prompt = nonce + prefix + chunk + "Ticket code: " + records[key] + ".\n" + chunk
    task = (
        "What is the ticket code? Reply only with the code."
        if i not in (1, 5, 8, 9)
        else "Return just the ticket code, without punctuation at the end."
    )
    start = time.monotonic()
    r = api(
        "v1/chat/completions",
        {
            "model": MODEL,
            "max_tokens": 120,
            "temperature": 0,
            "reasoning_effort": "low",
            "messages": [{"role": "user", "content": prompt + task}],
        },
    )
    sec = time.monotonic() - start
    t = r["timings"]
    choice = r["choices"][0]
    answer = choice["message"]["content"].strip()
    status = api("health")
    row = {
        "i": i,
        "key": key,
        "sec": round(sec, 4),
        "cached": t["cache_n"],
        "fresh": t["prompt_n"],
        "prefill_ms": t["prompt_ms"],
        "tps": t["predicted_per_second"],
        "answer": answer,
        "used": status.get("ram_kv_used_mib", 0),
        "hits": status.get("ram_kv_hits", 0) - h.get("ram_kv_hits", 0),
        "saves": status.get("ram_kv_saves", 0) - h.get("ram_kv_saves", 0),
    }
    print(row, flush=True)
    rows.append(row)
    assert (
        choice["finish_reason"] == "stop"
        and records[key] in answer
        and all(v not in answer for k, v in records.items() if k != key)
    ), row
    assert row["used"] <= h.get("ram_kv_mib", 0)
    if i in (1, 5):
        assert row["cached"] > 8000, row
    if i == 7:
        assert row["cached"] == 0, row
    if i in (3, 4, 6, 8, 9):
        assert (row["cached"] > 8000) == ram, row
if ram:
    assert rows[-1]["hits"] >= 5, rows
print(
    "PASS total",
    round(sum(x["sec"] for x in rows), 3),
    "switch median",
    statistics.median(rows[i]["sec"] for i in [3, 4, 6, 8, 9]),
    "resident median",
    statistics.median(rows[i]["sec"] for i in [1, 5]),
)
if len(sys.argv) > 1:
    if not sys.argv[1].replace("-", "").replace("_", "").isalnum():
        raise ValueError("Invalid output label")
    (ROOT / "results").mkdir(exist_ok=True)
    with (ROOT / "results" / (sys.argv[1] + "-kv.json")).open("x") as out:
        json.dump(rows, out, indent=2)
