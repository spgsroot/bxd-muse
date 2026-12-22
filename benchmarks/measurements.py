"""Load synthetic counters. Keep unrelated workloads separate; never infer missing measurements."""

import json
import re
from math import isfinite
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
# The last task of each group is also its first (cold or partially cached) request.
CASES = {"short": "178", "work": "8,6K", "code": "30,7K", "medium": "118,6K", "capacity": "258,6K"}
TOKENS = {
    "short": (178, 178),
    "work": (8612, 8612),
    "code": (30662, 30662),
    "medium": (118588, 118598, 118602),
    "capacity": (258588, 258598, 258602),
}
STAGES = ("stock", "gqa", "graph", "clean", "final")
METRICS = {
    "tps": "Генерация · медиана, ток/с",
    "prefill": "Первое чтение · с",
    "wall": "Полный ответ · медиана, с",
    "weighted": "Σ токенов / Σ секунд генерации",
    "step": "На проверку черновика · мс",
    "tau": "Принято токенов за шаг · медиана",
}
LOWER = {"prefill", "wall", "step"}
SWITCH = (3, 4, 6, 8, 9)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def delta(old, new):
    return None if old in (None, 0) or new is None else 100 * (new / old - 1)


def numbers(rows, key):
    return [r[key] for r in rows]


def summarize(rows):
    first = next(r for r in rows if r["phase"] == "first")
    warm = [r for r in rows if r["phase"] == "warm"]
    ms = sum(numbers(warm, "decode_ms"))
    return {
        "tps": median(numbers(warm, "tps")),
        "weighted": 1000 * sum(numbers(warm, "out")) / ms,
        "wall": median(numbers(warm, "total")),
        "prefill": first["prefill_ms"] / 1000,
        "step": ms / sum(numbers(warm, "rounds")),
        "tau": median(numbers(warm, "tau")),
        "warm_seconds": sum(numbers(warm, "total")),
        "warm_count": len(warm),
        "fresh": first["new"],
        "input": first["tokens"],
        "passed": sum(numbers(rows, "ok")),
        "count": len(rows),
    }


def validate_run(name, run, complete):
    rows = run["requests"]
    expected = list(CASES) if complete else list(CASES)[:3]
    require(rows and all(r["case"] in expected for r in rows), f"{name}: unexpected case")
    for r in rows:
        require(
            type(r["ok"]) is bool and re.fullmatch("[a-f0-9]{64}", r["sha256"]), f"{name}: invalid check"
        )
        for k in ("tokens", "new", "cached", "out", "i", "rounds"):
            require(type(r[k]) is int and r[k] >= 0, f"{name}: invalid {k}")
        for k in ("total", "decode_ms", "tps", "tau", "prefill_ms"):
            require(isinstance(r[k], (int, float)) and isfinite(r[k]) and r[k] >= 0, f"{name}: invalid {k}")
        require(
            r["out"] and r["rounds"] and r["decode_ms"] and r["tps"] and r["total"], f"{name}: empty timing"
        )
        require(
            r["new"] + r["cached"] == r["tokens"] and r["tokens"] == TOKENS[r["case"]][r["i"]],
            f"{name}: input length or cache mismatch",
        )
    schedule = []
    for case in expected:
        count = len(TOKENS[case])
        schedule.append((case, "first", -1, count - 1))
        reps = (
            2 if complete else 1 + max(r["rep"] for r in rows if r["case"] == case and r["phase"] == "warm")
        )
        require(1 <= reps <= 100, f"{name}: invalid repetitions")
        schedule.extend((case, "warm", j, i) for j in range(reps) for i in range(count))
    if any(r["phase"] == "restore" for r in rows):
        schedule += [("short", "switch", 0, 0), (expected[-1], "restore", 0, 0)]
        require(rows[-1]["cached"] >= rows[-1]["tokens"] - 256, f"{name}: restore miss")
    require(
        [(r["case"], r["phase"], r["rep"], r["i"]) for r in rows] == schedule,
        f"{name}: incomplete, duplicate or reordered requests",
    )
    return {
        case: summarize([r for r in rows if r["case"] == case and r["phase"] in ("first", "warm")])
        for case in expected
    }


def signature(r):
    return tuple(r[k] for k in ("case", "phase", "rep", "i", "tokens", "new", "cached"))


def custom_run(path):
    # Accept only infer_bench.py's fixed schedule. Do not copy arbitrary metadata to the terminal.
    require(path.stat().st_size <= 2_000_000, "Custom benchmark too large")
    data = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    h = data[0]["health"]
    require(
        h["max_context"] == 260000
        and h["spec_window"] == 16
        and h["dflash"] is True
        and h["model"] == "muse-glimmer-uncensored",
        "Expected Muse 260K + DFlash 16",
    )
    rows = data[1:]
    if rows and "before" in rows[-1] and "after" in rows[-1]:
        rows.pop()
    return {"title": "Личный прогон", "config": {}, "requests": rows}


class Results:
    def __init__(self, path=None):
        self.runs = load("windows-runs.json")
        self.stages = list(STAGES)
        if path:
            self.runs["user"] = custom_run(path)
            self.stages.append("user")
        self.full = self.stages + ["live"]
        self.metrics = {key: validate_run(key, run, key in self.full) for key, run in self.runs.items()}
        ref = [signature(r) for r in self.warm("final")]
        for key in self.full:
            require(ref == [signature(r) for r in self.warm(key)], f"{key}: warm cache sizes differ")
        # Trials have two or three repetitions; compare identical task IDs and cache
        # lengths, not merely two medians that happen to use the same case name.
        expected = {(r["case"], r["i"]): signature(r)[4:] for r in self.warm("final")}
        for key in self.runs:
            for case, values in self.metrics[key].items():
                require(
                    values["fresh"] == self.metrics["final"][case]["fresh"],
                    f"{key}: first {case} input has a different cached prefix; start with a fresh server",
                )
            for r in self.warm(key):
                require(signature(r)[4:] == expected[r["case"], r["i"]], f"{key}: different cached prefix")
        self.history = load("history.json")
        require(len(self.history["kernel"]) == 255, "Incomplete kernel sweep")
        self.switch = {
            "wave2-before": load("wave2-before.json"),
            **self.history["switch"],
            "wave2-512": load("wave2-512.json"),
        }
        for name, rows in self.switch.items():
            require(
                numbers(rows, "i") == list(range(10)) and "".join(numbers(rows, "key")) == "aababbacba",
                f"{name}: invalid switch sequence",
            )
        self.ab = {}
        lookup = load("windows-ab.json") + load("windows-cap.json")
        for case in ("short", "copy", "code", "capacity"):
            off, on = [
                [r for r in lookup if r["case"] == case and r["mode"] == mode] for mode in ("off", "on")
            ]
            require(len(off) == len(on) == (6 if case == "capacity" else 8), f"{case}: missing A/B pairs")
            require(
                all(
                    a["ok"]
                    and b["ok"]
                    and all(a[k] == b[k] for k in ("i", "tokens", "new", "cached", "sha256"))
                    for a, b in zip(off, on)
                ),
                f"{case}: A/B mismatch",
            )
            self.ab[case] = off, on
        self.linux = load("linux-wsl2.json")
        self.calibration = load("calibration.json")
        self.restore = load("restore.json")
        require(sum(len(x["requests"]) for x in self.linux.values()) == 170, "Incomplete WSL2 data")
        for name, run in self.linux.items():
            require(
                sum(r["case"].startswith("marker") for r in run["requests"]) == 3,
                f"{name}: missing markers",
            )
        require(
            self.restore["ok"]
            and self.restore["sha256"] == self.linux["long2-q8"]["requests"][0]["sha256"],
            "WSL2 restore does not match the first answer",
        )
        for name, rows in self.history["pi"].items():
            require(
                len(rows) in (7, 13) and len(set(numbers(rows, "case"))) == len(rows),
                f"{name}: partial Pi suite",
            )
        require(len(self.history["q8"]) == 56, "Incomplete Q8 timings")

    def warm(self, key):
        return [r for r in self.runs[key]["requests"] if r["phase"] == "warm"]

    def title(self, key):
        return self.runs[key]["title"]

    def compare(self, base, target):
        a, b = self.warm(base), self.warm(target)
        totals = [sum(numbers(group, "total")) for group in (a, b)]
        return {
            "base": base,
            "target": target,
            "warm_seconds": totals,
            "warm_change": delta(*totals),
            "warm_count": len(a),
            "same_answers": sum(x["sha256"] == y["sha256"] for x, y in zip(a, b)),
            "failures": [sum(not r["ok"] for r in rows) for rows in (a, b)],
            "changes": {
                case: {
                    k: delta(self.metrics[base][case][k], self.metrics[target][case][k]) for k in METRICS
                }
                for case in CASES
            },
        }

    def export(self, base, target):
        return {
            "comparison": self.compare(base, target),
            "windows": self.metrics,
            "profiles": {k: {"title": self.title(k), "config": r["config"]} for k, r in self.runs.items()},
            "tests": self.history["checks"],
        }
