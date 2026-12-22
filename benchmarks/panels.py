"""Text-only benchmark panels. All calculations use the bundled request records."""

import re
from statistics import median
from textwrap import wrap

from measurements import CASES, LOWER, METRICS, SWITCH, delta, numbers

PAGES = {
    "summary": "Сравнение",
    "stages": "Этапы Windows",
    "profiles": "Профили Windows",
    "cache": "Переключение чатов",
    "lookup": "N-граммы и BPE",
    "gpu": "Ядро Q8",
    "early": "Ранние сборки",
    "linux": "Ubuntu / WSL2",
    "pi": "Pi Muse Lite",
    "checks": "Проверки",
}
ANSI = re.compile(r"\x1b\[[0-9;]*m")
COLORS = {"muted": "90", "header": "1;36", "text": "1", "up": "32", "down": "33", "error": "31"}


def fmt(value, digits=2):
    if value is None:
        return "—"
    return f"{value:.{digits}f}".replace(".", ",")


def pct(value):
    return "—" if value is None else f"{value:+.1f}%".replace(".", ",")


def pair(rows, column):
    return [median(numbers(group, column)) for group in rows]


def size(value):
    return len(ANSI.sub("", value))


class Panel:
    def __init__(
        self, data, width, color=False, metric="tps", base="stock", target="final", relative=False
    ):
        self.relative = relative
        self.d, self.width, self.color = data, width, color
        self.metric, self.base, self.target = metric, base, target
        self.lines = []

    def ink(self, s, style):
        return f"\033[{COLORS[style]}m{s}\033[0m" if self.color else str(s)

    def line(self, text="", style=None):
        for part in wrap(text, self.width, break_on_hyphens=False) or [""]:
            self.lines.append(self.ink(part, style) if style else part)

    def note(self, text):
        self.line(text, "muted")

    def heading(self, text):
        if self.lines:
            self.line()
        self.line(text, "header")

    def change(self, value, lower=False):
        if value is None or abs(value) < 0.05:
            return self.ink(pct(value), "muted")
        return self.ink(pct(value), "up" if (value < 0) == lower else "down")

    def table(self, headers, rows, highlight=()):
        # Split wide tables by columns, repeating the label; never drop measurements.
        rows = [[str(x) for x in row] for row in rows]
        cells = [headers, *rows]
        widths = [max(size(row[i]) for row in cells) for i in range(len(headers))]
        start = 1
        while start < len(headers):
            end = start + 1
            while (
                end < len(headers)
                and widths[0] + sum(widths[start : end + 1]) + end - start + 1 <= self.width
            ):
                end += 1
            cols = [0, *range(start, end)]
            gap = min(4, (self.width - sum(widths[i] for i in cols)) // (len(cols) - 1))
            sep = " " * max(1, gap)
            if start != 1:
                self.line()
            for n, row in enumerate(cells):
                values = []
                for i in cols:
                    padding = " " * (widths[i] - size(row[i]))
                    values.append(padding + row[i] if i else row[i] + padding)
                line = sep.join(values).rstrip()
                if n == 0:
                    self.lines.append(self.ink(line, "muted"))
                    self.lines.append(self.ink("─" * self.width, "muted"))
                else:
                    self.lines.append(self.ink(line, "text") if n - 1 in highlight else line)
            start = end

    def summary(self):
        d, a, b = self.d, self.base, self.target
        comparison = d.compare(a, b)
        self.heading(f"{d.title(a)}  →  {d.title(b)}   /   Windows · 260K")
        self.line(
            f"{METRICS[self.metric]}   {'↓ меньше лучше' if self.metric in LOWER else '↑ больше лучше'}"
        )
        data = [
            (label, d.metrics[a][key][self.metric], d.metrics[b][key][self.metric])
            for key, label in CASES.items()
        ]
        scale = max(max(x, y) for _, x, y in data)
        count = min(52, max(0, self.width - 50))
        rows = []
        for label, x, y in data:
            factor = fmt(y / x) + "×" if x else "—"
            row = [label, fmt(x), fmt(y), factor, self.change(delta(x, y), self.metric in LOWER)]
            if count >= 8:
                # One common linear axis. The thin tick denotes the baseline.
                length = round(count * y / scale) if scale else 0
                bar = ["█" if k < length else "·" for k in range(count)]
                bar[min(count - 1, round(count * x / scale) if scale else 0)] = "│"
                row.append(self.ink("".join(bar), "header"))
            rows.append(row)
        headers = ["Ввод", "База", "Цель", "Отн.", "Δ"] + (
            ["│ база  █ цель"] if count >= 14 else ["│ и █"] if count >= 8 else []
        )
        self.table(headers, rows)
        self.heading("Время выполнения")
        x, y = comparison["warm_seconds"]
        self.line(f"24 прогретых запроса: {fmt(x)} → {fmt(y)} с  ({pct(delta(x, y))})")
        x, y = (d.metrics[k]["capacity"]["prefill"] for k in (a, b))
        self.line(f"Первое чтение 258 602 токенов: {fmt(x)} → {fmt(y)} с")
        self.line(
            f"Текст совпал: {comparison['same_answers']}/24. Ошибки проверок: {comparison['failures'][0]} → {comparison['failures'][1]}."
        )
        self.note("Синтетика. 4–6 прогретых ответов на строку; первое чтение — один замер.")
        self.note("Меняются длина ответа и доля принятых черновиков. Это не TTFT.")

    def measure(self, key, case):
        value = self.d.metrics[key][case][self.metric]
        if not self.relative:
            return fmt(value)
        ref = self.d.metrics[self.base][case][self.metric]
        return self.change(delta(ref, value), self.metric in LOWER)

    def metric_title(self):
        mode = f" · Δ к {self.d.title(self.base)}" if self.relative else ""
        return METRICS[self.metric] + mode

    def stages(self):
        self.heading(self.metric_title())
        keys = self.d.stages + ["live"]
        self.table(
            ["Сборка", *CASES.values()],
            [[self.d.title(k), *[self.measure(k, c) for c in CASES]] for k in keys],
            [keys.index("final")],
        )
        self.heading("Одинаковые 24 запроса после прогрева")
        rows = []
        for k in keys:
            run = self.d.runs[k]
            conf = run["config"]
            x, y = self.d.compare(self.base, k)["warm_seconds"]
            restored = next((r["total"] for r in run["requests"] if r["phase"] == "restore"), None)
            rows.append(
                [
                    self.d.title(k),
                    fmt(y),
                    self.change(delta(x, y), True),
                    fmt(restored),
                    conf.get("prefill_batch", "—"),
                    conf.get("margin", "—"),
                ]
            )
        self.table(["Сборка", "Всего, с", "Δ", "RAM, с", "Батч", "Запас"], rows, [keys.index("final")])
        self.note(f"Δ к {self.d.title(self.base)}. RAM — отдельный возврат к 258K. Запас WDDM в МиБ.")
        self.note("1.0 до рестарта: та же сборка, но веса размещены до очистки VRAM.")

    def profiles(self):
        self.heading("Подбор параметров 260K  /  " + self.metric_title())
        keys = [k for k in self.d.runs if k not in ("stock", "gqa", "graph", "user")]
        rows = []
        for k in keys:
            h = self.d.runs[k]["config"]
            rows.append(
                [
                    self.d.title(k),
                    *[self.measure(k, c) for c in ("short", "work", "code")],
                    h["prefill_batch"],
                    h["margin"],
                    h["ffn_dma_mib"],
                    f"{h['kv_tail_layers']}/{h['ffn_dma_layers']}",
                ]
            )
        self.table(
            ["Профиль", "178", "8,6K", "30,7K", "Батч", "Рез.", "DMA", "KV/сл."],
            rows,
            [keys.index("final")],
        )
        self.note(
            "Рез. и DMA в МиБ. KV/сл. — сколько слоёв DMA помещается в свободные строки KV на старте."
        )
        self.note("Разные старты, 2–3 повтора. Не все варианты вошли в релиз. Флаги: --json.")

    def cache(self):
        self.heading("Префиксы 8,6K · время до полного ответа, с")
        rows = []
        for key in (
            "wave2-before",
            "wave2-after",
            "wave2-ram2",
            "wave2-tail",
            "wave2-graph",
            "wave2-512",
            "ngram",
            "lookup-final",
            "t4-clean",
            "t4-fuse",
            "t4-final",
        ):
            data = self.d.switch[key]

            def latency(ids, data=data):
                return fmt(median(data[i]["sec"] for i in ids), 3)

            rows.append(
                [
                    key,
                    latency((0, 2, 7)),
                    latency((1, 5)),
                    latency(SWITCH),
                    fmt(sum(numbers(data, "sec")), 3),
                    sum(data[i]["cached"] >= 8000 for i in SWITCH),
                ]
            )
        self.table(["Серия", "Чтение", "В чате", "Возврат", "Σ 10", "Хиты/5"], rows, [0, len(rows) - 1])
        self.note("3 чтения, 2 продолжения, 5 возвратов. Суффиксы тестов и ответы могут отличаться.")
        self.heading("Возврат к длинному чату после короткого запроса")
        rows = []
        for key in self.d.stages:
            r = next((x for x in self.d.runs[key]["requests"] if x["phase"] == "restore"), None)
            if r:
                rows.append([self.d.title(key), r["cached"], r["new"], r["out"], fmt(r["total"], 3)])
        self.table(["Сборка", "Из KV", "Заново", "Ответ, ток.", "Всего, с"], rows)
        self.note("Где восстановления нет, замер не подменяется временем первого чтения.")

    def lookup(self):
        self.heading("Windows 1.0 · парный A/B в одном процессе")
        rows = []
        for case, groups in self.d.ab.items():
            a, b = pair(groups, "tps")
            rows.append(
                [
                    CASES.get(case, "Копия 12K"),
                    len(groups[0]),
                    fmt(a),
                    fmt(b),
                    self.change(delta(a, b)),
                    *[fmt(x, 3) for x in pair(groups, "total")],
                ]
            )
        self.table(["Ввод", "Пар", "Выкл.", "Вкл.", "Δ ток/с", "До, с", "После, с"], rows)
        self.heading("Время обработки за запрос · медиана, мс")
        self.table(
            ["Ввод", "Поиск до", "После", "BPE до", "После"],
            [
                [
                    CASES.get(k, "Копия 12K"),
                    *[fmt(x, 3) for x in pair(g, "ngram_ms") + pair(g, "tokenize_ms")],
                ]
                for k, g in self.d.ab.items()
            ],
        )
        self.line("Совпало 30/30 пар: вход, новый ввод, объём KV и SHA-256 ответа.")
        self.note("Переключали только индекс N-грамм и кеш BPE. «Выкл.» не означает штатный BXD.")

    def gpu(self):
        self.heading("Q8 · ядро attention, мкс за вызов · меньше лучше")
        rows = []
        for r in self.d.history["q8"]:
            if r["m"] != 16:
                continue
            a, b = r["stock_us"], r["tuned_us"]
            rows.append(
                [
                    str(r["n"]) + (" SWA" if r["swa"] else ""),
                    fmt(a, 1),
                    fmt(b, 1),
                    fmt(a / b) + "×",
                    self.change(delta(a, b), True),
                ]
            )
        self.table(["Ввод", "Upstream", "Muse 1.1", "Отношение", "Δ времени"], rows)
        self.heading("Подбор глубины загрузки · 258 588 токенов")
        rows = []
        for m, version in [(1, "1ae"), (4, "18e"), (8, "26e"), (12, "26e"), (16, "48e")]:
            times = {
                r["version"]: r["microseconds"]
                for r in self.d.history["kernel"]
                if r["n"] == 258588 and r["m"] == m
            }
            a, b = times["old"], times[version]
            rows.append([m, fmt(a, 1), fmt(b, 1), self.change(delta(a, b), True)])
        self.table(["M", "Прошлое ядро", "Кандидат", "Δ времени"], rows)
        self.note("Сверху M=16. Снизу отдельный микротест. Не переносите ускорение ядра на весь ответ.")

    def early(self):
        self.heading("Ранние сборки · три задачи в каждом профиле")
        rows = []
        for ctx, variants in self.d.history["contexts"].items():
            for key, group in variants.items():
                full = len(group) == 3
                rows.append(
                    [
                        key,
                        ctx,
                        group[0]["in_tokens"],
                        fmt(group[0]["prefill_ms"] / 1000),
                        fmt(median(numbers(group, "tps")) if full else None),
                        fmt(sum(numbers(group, "sec")) if full else None),
                    ]
                )
        self.table(["Серия", "Окно", "Ввод", "Чтение, с", "ток/с", "Σ, с"], rows)
        self.note(
            "Для 131072 использованы другие вопросы. Сопоставляйте варианты только внутри одного окна."
        )
        self.note(
            "wave2-graph: сохранилось 2/3 запросов, медиана и сумма не показаны. Это не серия 260K из сводки."
        )

    def linux(self):
        self.heading("Ubuntu 24.04 через WSL2 · не нативный Linux")
        rows = []
        for key, run in self.d.linux.items():
            data, conf = run["requests"], run["config"]
            group = [r for r in data if r["case"].startswith("marker")]
            rows.append(
                [
                    key,
                    group[0]["tokens"],
                    conf.get("prefill_batch", "—"),
                    conf.get("kv_mib", "—"),
                    fmt(group[0]["prefill_ms"] / 1000),
                    fmt(median(numbers(group, "tps"))),
                    f"{sum(numbers(data, 'ok'))}/{len(data)}",
                ]
            )
        self.table(["Профиль", "Ввод", "Батч", "МиБ", "Ввод, с", "ток/с", "Тесты"], rows)
        self.note(
            "Чтение: первый ввод. Генерация: медиана трёх задач с маркерами. МиБ — расчёт KV, не вся VRAM."
        )
        self.line(
            f"Возврат из RAM: {self.d.restore['cached']} токенов, {fmt(self.d.restore['sec'], 3)} с до полного ответа."
        )
        self.heading("Калибровка · медиана времени пары, с")
        parts = []
        for label, group in zip(("База", "Fast", "1024"), self.d.calibration):
            tests = group["requests"]
            value = median(tests[i]["sec"] + tests[i + 1]["sec"] for i in (0, 2, 4))
            parts.append(f"{label}: {fmt(value, 3)} {'прошёл' if group['eligible'] else 'отклонён'}")
        self.line("  /  ".join(parts))

    def pi(self):
        self.heading("Pi · запуск CLI + модель + инструменты, с")
        runs = self.d.history["pi"]
        a, b = [sum(numbers(runs[k], "sec")) for k in ("public-profile", "public-win11")]
        self.line(
            f"Переносимый Pi, 13 задач · BXD 1.0 → 1.1: {fmt(a, 3)} → {fmt(b, 3)} с ({pct(delta(a, b))})"
        )
        self.note("Один прогон каждой версии. В том числе время работы инструментов, не TTFT.")
        rows = []
        for key, group in self.d.history["pi"].items():
            times = numbers(group, "sec")
            passed = sum(numbers(group, "ok"))
            checks = f"{passed}/{len(group)}"
            rows.append(
                [
                    key,
                    checks if passed == len(group) else self.ink(checks, "error"),
                    fmt(median(times), 3),
                    fmt(sum(times), 3),
                    sum(numbers(group, "calls")),
                    sum(numbers(group, "errors")),
                ]
            )
        self.table(["Профиль", "Тесты", "Медиана", "Всего", "Вызовы", "Ошибки"], rows, [0, len(rows) - 1])
        self.note(
            "7 и 13 задач — разные серии. public-* — переносимый профиль. Ошибки относятся к инструментам; 12/13 — расхождение в retry."
        )

    def checks(self):
        self.heading("Windows · результаты проверок")
        table = []
        for key in self.d.full:
            rows = self.d.runs[key]["requests"]
            info = self.d.compare(self.base, key)
            table.append(
                [
                    self.d.title(key),
                    f"{sum(numbers(rows, 'ok'))}/{len(rows)}",
                    f"{info['same_answers']}/24",
                    sum(numbers(self.d.warm(key), "out")),
                ]
            )
        self.table(["Сборка", "Проверки", "Совпало", "Выход, ток."], table)
        self.note(
            f"Сравнение текста по SHA-256 с {self.d.title(self.base)}. Два дополнительных запроса — смена чата и восстановление."
        )
        checks = self.d.history["checks"]
        self.heading("Контрольный стенд · Windows 1.1")
        self.line(f"Q8: {checks['shapes']} побитовых сравнений. Win16G Mixed: OK.")
        self.line(
            f"kcheck: {checks['kcheck_failed']} прежних сбоя — Pure QAT NVFP4 и Volta VTQ_T4.", "down"
        )
        self.line(f"Пик RAM KV в тесте вытеснения: {checks['eviction_peak_mib']} МиБ из лимита 16384 МиБ.")
        self.line(
            f"При записи снимков пропущено повторное копирование {fmt(checks['incremental_saved_bytes'] / 2**20, 1)} МиБ."
        )
        self.note(
            "Данные встроены. Это не проверка текущего ПК. В обзоре функциональный успех не означает совпадения полного текста."
        )

    def render(self, page):
        self.lines = []
        index = list(PAGES).index(page) + 1
        self.line(f"BXD Muse   /   {index:02}  {PAGES[page]}", "text")
        self.note("RTX 5070 Ti 16 ГБ  ·  Ryzen 7 9700X  ·  RAM 32 ГБ  ·  Muse Glimmer 1.5 30B")
        getattr(self, page)()
        return self.lines
