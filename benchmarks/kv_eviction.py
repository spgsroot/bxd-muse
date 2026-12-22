"""Independent cache eviction check. Completions use a single generated token; never process user text."""

from secrets import token_hex

from bench import MODEL, api

h = api("health")
budget = h["ram_kv_mib"]
assert 4096 <= budget <= 16384, h
entries = max(12, 3 * (budget // 1024))
peak = 0
suite = token_hex(5)


def run(i):
    global peak
    p = (
        f"Fixture {suite}-{i:02} only.\n"
        + "The bridge across the valley is closed.\n" * 530
        + "Repeat the number."
    )
    r = api("v1/completions", {"model": MODEL, "prompt": p, "temperature": 0, "max_tokens": 1})
    t = r["timings"]
    stats = api("health")
    cached = t["cache_n"]
    assert t["prompt_n"] + cached > 4096
    assert stats["ram_kv_used_mib"] <= budget
    peak = max(peak, stats["ram_kv_used_mib"])
    print(i, cached, stats["ram_kv_used_mib"], flush=True)
    return cached, r["choices"][0]["text"]


first = []
for i in range(entries + 2):
    cached, text = run(i)
    assert cached < 4096
    first.append(text)
for i in [entries, entries + 1, entries - 1]:
    cached, text = run(i)
    assert cached >= 4096 and first[i] == text
cached, text = run(0)
assert cached < 4096 and first[0] == text
if budget >= 12288:
    assert peak > 4096, peak
print(
    "PASS: evicted oldest, three hits, identical continuation, memory bounded; entries",
    entries,
    "peak MiB",
    peak,
)
