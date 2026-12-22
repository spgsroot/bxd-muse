"""Synthetic BXD A/B. No user prompts, completions or model reasoning in output files."""

import argparse
import hashlib
import json
import statistics
import time

from bench import MODEL, ROOT, api
from ngram_bench import inputs


def cases(name):
    if name in ("short", "code", "copy", "capacity"):
        return inputs(name)
    if name == "medium":
        return [
            (
                p.replace(
                    "The bridge across the valley is closed.\n" * 16150,
                    "The bridge across the valley is closed.\n" * 7400,
                ),
                e,
            )
            for p, e in inputs("capacity")
        ]
    if name == "work":
        context = "".join(
            f"def fn_{i:04d}(x): return x + {i}\n" if i != 423 else "def fn_0423(x): return x + LIMIT\n"
            for i in range(650)
        )
        return [
            (context + q, ["fn_0423", "LIMIT"])
            for q in [
                "Find the undefined symbol. Name it and the function, and suggest two possible fixes in English.",
                "Which function uses an undefined constant? Name it and give three short tests for the corrected function.",
            ]
        ]
    raise ValueError(name)


def sample(name, i, phase, rep):
    prompt, expected = cases(name)[i]
    body = {
        "model": MODEL,
        "max_tokens": 512,
        "temperature": 0,
        "reasoning_effort": "low",
        "messages": [{"role": "user", "content": prompt}],
    }
    start = time.perf_counter()
    result = api("v1/chat/completions", body)
    wall = time.perf_counter() - start
    t = result["timings"]
    m = result["meta_info"]
    c = result["choices"][0]
    answer = c["message"].get("content") or ""
    ok = c["finish_reason"] == "stop" and all(v in answer for v in expected)
    tokens = t["prompt_n"] + t["cache_n"]
    if name in ("medium", "capacity"):
        ok &= (
            answer.find(expected[0]) < answer.find(expected[1]) < answer.find(expected[2])
            and abs(tokens - (118590 if name == "medium" else 258590)) < 100
        )
    row = {
        "case": name,
        "i": i,
        "phase": phase,
        "rep": rep,
        "ok": ok,
        "total": round(wall, 4),
        "tokens": tokens,
        "cached": t["cache_n"],
        "new": t["prompt_n"],
        "out": t["predicted_n"],
        "tps": round(t["predicted_per_second"], 3),
        "decode_ms": round(t["predicted_ms"], 3),
        "prefill_ms": round(t["prompt_ms"], 3),
        "tau": round(m["spec_accept_length"], 4),
        "rounds": m["spec_verify_ct"],
        "sha256": hashlib.sha256(answer.encode()).hexdigest(),
    }
    row.update(
        {
            k: v
            for k, v in m.items()
            if k.startswith(
                ("tokenize_", "prefix_", "graph_", "ffn_", "dma_", "ram_kv_", "kv_tail_", "prefill_")
            )
        }
    )
    return row


def run(label, names, runs, restore=False):
    meta = api("health")
    assert (
        meta["model"] == MODEL
        and meta["max_context"] == 260000
        and meta["dflash"]
        and meta["spec_window"] == 16
    )
    print("health", meta, flush=True)
    if not label.replace("-", "").replace("_", "").isalnum() or not 1 <= runs <= 100:
        raise ValueError("Use a simple label and 1–100 runs")
    if restore and (not meta.get("ram_kv_mib") or names[-1] == "short"):
        raise ValueError("Restoration requires RAM KV and a long final input")
    (ROOT / "results").mkdir(exist_ok=True)
    path = ROOT / "results" / (label + "-infer.jsonl")
    rows = []
    with path.open("x", encoding="utf8") as fp:

        def log(row):
            print(json.dumps(row), file=fp, flush=True)

        log({"health": meta})

        def record(name, i, phase, rep):
            r = sample(name, i, phase, rep)
            rows.append(r)
            log(r)
            print(
                name,
                phase,
                rep,
                i,
                "ok",
                r["ok"],
                "n",
                r["tokens"],
                "cached",
                r["cached"],
                "prefill",
                r["prefill_ms"],
                "gen",
                r["out"],
                r["tps"],
                "t/s",
                "wall",
                r["total"],
                r["sha256"][:8],
                flush=True,
            )
            return r

        for name in names:
            record(name, len(cases(name)) - 1, "first", -1)
            for run in range(runs):
                for i in range(len(cases(name))):
                    record(name, i, "warm", run)
            series = [r for r in rows if r["case"] == name and r["phase"] == "warm"]
            print(
                name,
                "median",
                round(statistics.median(r["tps"] for r in series), 2),
                "t/s, aggregate",
                round(1000 * sum(r["out"] for r in series) / sum(r["decode_ms"] for r in series), 2),
                flush=True,
            )
        if restore:
            before = api("health")
            record("short", 0, "switch", 0)
            r = record(names[-1], 0, "restore", 0)
            after = api("health")
            log({"before": before, "after": after})
            print("restore", r["cached"], after, flush=True)
            if r["cached"] < r["tokens"] - 256 or after["ram_kv_hits"] <= before["ram_kv_hits"]:
                raise RuntimeError("restoration failed")
    print("checks", sum(r["ok"] for r in rows), "/", len(rows), flush=True)
    return all(r["ok"] for r in rows)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("label")
    a.add_argument("cases", nargs="+", choices=["short", "work", "copy", "code", "medium", "capacity"])
    a.add_argument("--runs", type=int, default=2)
    a.add_argument("--restore", action="store_true")
    args = a.parse_args()
    raise SystemExit(0 if run(args.label, args.cases, args.runs, args.restore) else 1)
