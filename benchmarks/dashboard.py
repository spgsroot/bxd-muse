#!/usr/bin/env python3
"""Terminal comparison of measured BXD Muse runs. Python 3.11+, no external packages."""

import argparse
import http.client
import json
import os
import shutil
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from measurements import METRICS, STAGES, Results
from panels import ANSI, PAGES, Panel, size


def health():
    """Optional read-only loopback probe. No credentials, generation, redirects or proxies."""
    conn = http.client.HTTPConnection("127.0.0.1", 8080, timeout=0.6)
    try:
        conn.request("GET", "/health")
        response = conn.getresponse()
        if response.status != 200:
            return f"Локальный BXD: HTTP {response.status}"
        info = json.loads(response.read(16384))
        if not isinstance(info, dict) or info.get("status") != "ok" or info.get("family") != "MuseGlimmer":
            return "Локальный BXD: неизвестный ответ"

        def field(name):
            value = info.get(name)
            return str(value) if type(value) is int and 0 <= value < 10**10 else "—"

        return (
            f"Сейчас · 127.0.0.1:8080   окно {field('max_context')}   батч {field('prefill_batch')}   "
            f"RAM KV {field('ram_kv_used_mib')}/{field('ram_kv_mib')} МиБ   хиты {field('ram_kv_hits')}"
        )
    except (OSError, ValueError, http.client.HTTPException):
        return "Локальный BXD недоступен. Таблицы читаются с диска."
    finally:
        conn.close()


def command_line():
    cli = argparse.ArgumentParser(
        description="BXD Muse · сравнение сохранённых замеров, без запуска модели."
    )
    cli.add_argument("--page", choices=PAGES, default="summary", help="первая страница")
    cli.add_argument("--metric", choices=METRICS, default="tps", help="метрика на страницах 1–3")
    cli.add_argument("--base", choices=(*STAGES, "live"), default="stock", help="базовый прогон")
    cli.add_argument("--target", choices=(*STAGES, "live"), default="final", help="сравниваемый прогон")
    cli.add_argument("--run", type=Path, help="свой полный JSONL от infer_bench.py вместо цели")
    cli.add_argument(
        "--live",
        action="store_true",
        help="добавить статус localhost:8080/health; никаких запросов к модели",
    )
    cli.add_argument("--width", type=int, help="ширина статического вывода (48–160)")
    cli.add_argument(
        "--delta", action="store_true", help="показывать изменения в процентах на страницах 2–3"
    )
    cli.add_argument("--no-color", action="store_true", help="без цветовой разметки")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--plain", action="store_true", help="вывести одну страницу без ANSI и выйти")
    mode.add_argument("--all", action="store_true", help="вывести все страницы и выйти")
    mode.add_argument("--json", action="store_true", help="вывести числовую сводку Windows для скриптов")
    mode.add_argument(
        "--check", action="store_true", help="проверить данные и вёрстку всех страниц без GPU"
    )
    args = cli.parse_args()
    if args.width is not None and not 48 <= args.width <= 160:
        cli.error("--width: 48–160")
    if args.live and (args.json or args.check):
        cli.error("--live несовместим с --json и --check")
    if args.run:
        args.target = "user"
    return args


@contextmanager
def terminal():
    """Enter alternate screen only for a real console. Restore modes even on Ctrl+C."""
    if os.name == "nt":
        import ctypes as ct
        from ctypes import wintypes

        kernel = ct.WinDLL("kernel32", use_last_error=True)
        kernel.GetStdHandle.restype = wintypes.HANDLE
        handle = wintypes.HANDLE(kernel.GetStdHandle(-11))
        mode = wintypes.DWORD()
        if not kernel.GetConsoleMode(handle, ct.byref(mode)) or not kernel.SetConsoleMode(
            handle, mode.value | 4
        ):
            yield False
            return

        def undo():
            kernel.SetConsoleMode(handle, mode.value)
    else:
        import termios
        import tty

        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        tty.setcbreak(fd)

        def undo():
            termios.tcsetattr(fd, termios.TCSADRAIN, old)

    try:
        print("\033[?1049h\033[?25l", end="", flush=True)
        yield True
    finally:
        try:
            print("\033[0m\033[?25h\033[?1049l", end="", flush=True)
        finally:
            undo()


def getkey():
    if os.name == "nt":
        import msvcrt

        if not msvcrt.kbhit():
            time.sleep(0.06)
            return None
        c = msvcrt.getwch()
        if c in ("\x00", "\xe0"):
            return {
                "K": "left",
                "M": "right",
                "H": "up",
                "P": "down",
                "I": "pgup",
                "Q": "pgdn",
                "G": "home",
                "O": "end",
            }.get(msvcrt.getwch())
    else:
        import select

        fd = sys.stdin.fileno()
        if not select.select([fd], [], [], 0.12)[0]:
            return None
        c = os.read(fd, 1).decode("latin1")
        if not c:
            return "q"
        if c == "\x1b":
            seq = ""
            while len(seq) < 6 and select.select([fd], [], [], 0.035)[0]:
                x = os.read(fd, 1).decode("latin1")
                if not x:
                    break
                seq += x
                if x.isalpha() or x == "~":
                    break
            return {
                "[D": "left",
                "[C": "right",
                "[A": "up",
                "[B": "down",
                "[5~": "pgup",
                "[6~": "pgdn",
                "[H": "home",
                "[F": "end",
                "": "q",
            }.get(seq)
    return c.lower()


def cycle(seq, key, step=1):
    keys = list(seq)
    return keys[(keys.index(key) + step) % len(keys)]


def menu(panel):
    panel.heading("BXD Muse   /   Страницы и управление")
    for i, title in enumerate(PAGES.values(), 1):
        panel.line(f"{i % 10}  {title}")
    panel.line()
    panel.line("← → или Tab: страница. ↑ ↓, PgUp, PgDn, Home, End: прокрутка.")
    panel.line("M: метрика (1–3). B: база. T: цель. D: проценты на 2–3. L: статус API.")
    panel.line("?: вернуться. Q или Esc: выход. Переключение не меняет конфиг BXD.")
    return panel.lines


def interactive(data, args):
    page, metric, base, target = args.page, args.metric, args.base, args.target
    live, showing_menu, offset = args.live, False, 0
    relative = args.delta
    status, deadline, last = "", 0, None
    color = not args.no_color and "NO_COLOR" not in os.environ
    while True:
        cols, rows = shutil.get_terminal_size((96, 28))
        width = min(130, cols - 1)
        if live and time.monotonic() >= deadline:
            status, deadline = health(), time.monotonic() + 4
        state = (cols, rows, page, metric, base, target, showing_menu, offset, live, status, relative)
        if state != last:
            last = state
            if width < 48 or rows < 8:
                frame = ["Минимум 49×8 · Q выход"[: max(1, width)]]
            else:
                panel = Panel(data, width, color, metric, base, target, relative)
                content = menu(panel) if showing_menu else panel.render(page)
                footer = "← →  1–0 стр.  M метрика  B база  T цель  D %  L статус  ? меню  Q выход"
                if width < len(footer):
                    footer = "← →  1–0  M/B/T  D %  L статус  ? меню  Q выход"
                status_lines = [panel.ink(status[:width], "header")] if live else []
                space = rows - 3 - len(status_lines)
                offset = max(0, min(offset, max(0, len(content) - space)))
                if len(content) > space:
                    extra = f" ↑↓ {offset + 1}–{offset + space}/{len(content)}"
                    footer = footer if len(footer) + len(extra) <= width else "← →  M/B/T  ? меню  Q выход"
                    footer += extra
                frame = (
                    content[offset : offset + space]
                    + status_lines
                    + [panel.ink("─" * width, "muted"), panel.ink(footer, "text")]
                )
            print("\033[H" + "\r\n".join(line + "\033[K" for line in frame) + "\033[J", end="", flush=True)
        key = getkey()
        if key is None:
            continue
        if key in ("q", "й", "\x03", "\x1b"):
            return
        if key in ("up", "down", "pgup", "pgdn", "home", "end"):
            offset += {
                "up": -1,
                "down": 1,
                "pgup": -max(1, rows - 6),
                "pgdn": max(1, rows - 6),
                "home": -10000,
                "end": 10000,
            }[key]
            continue
        offset = 0
        if key in ("?", "h", "р"):
            showing_menu = not showing_menu
            continue
        showing_menu = False
        if key in ("right", "\t", " "):
            page = cycle(PAGES, page)
        elif key == "left":
            page = cycle(PAGES, page, -1)
        elif key in "1234567890":
            page = list(PAGES)["1234567890".index(key)]
        elif key in ("m", "ь"):
            metric = cycle(METRICS, metric)
            if page not in ("summary", "stages", "profiles"):
                page = "summary"
        elif key in ("b", "и"):
            base = cycle(data.full, base)
            if page not in ("summary", "stages", "checks", "profiles"):
                page = "summary"
            if page == "profiles":
                relative = True
        elif key in ("d", "в"):
            if page not in ("stages", "profiles"):
                page = "stages"
            relative = not relative
        elif key in ("t", "е"):
            target = cycle(data.full, target)
            page = "summary"
        elif key in ("l", "д"):
            live = not live
            deadline = 0


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = command_line()
    data = Results(args.run)
    if args.json:
        print(
            json.dumps(data.export(args.base, args.target), ensure_ascii=False, indent=2, allow_nan=False)
        )
        return
    if args.check:
        for width in (48, 60, 79, 96, 120):
            for page in PAGES:
                for metric in METRICS if page in ("summary", "stages", "profiles") else ["tps"]:
                    for relative in (False, True):
                        lines = Panel(data, width, True, metric, args.base, args.target, relative).render(
                            page
                        )
                        for row in lines:
                            if size(row) > width:
                                raise ValueError(f"Overflow {page}/{width}: {ANSI.sub('', row)}")
        print(
            f"OK: {len(data.runs)} Windows profiles, {len(data.history['pi'])} Pi runs, "
            f"30 paired A/B, 170 WSL2 requests, {len(PAGES)} pages × 5 widths"
        )
        return
    if (
        sys.stdout.isatty()
        and sys.stdin.isatty()
        and os.getenv("TERM") != "dumb"
        and not (args.plain or args.all or args.width)
    ):
        with terminal() as ready:
            if ready:
                interactive(data, args)
                return
    width = args.width or max(48, min(110, shutil.get_terminal_size((92, 25)).columns - 1))
    panel = Panel(data, width, False, args.metric, args.base, args.target, args.delta)
    print("\n\n".join("\n".join(panel.render(page)) for page in (PAGES if args.all else [args.page])))
    if args.live:
        print(health())


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except BrokenPipeError:
        pass
    except (OSError, KeyError, ValueError, TypeError, IndexError, ZeroDivisionError) as e:
        print(f"BXD dashboard: {e}", file=sys.stderr)
        sys.exit(2)
