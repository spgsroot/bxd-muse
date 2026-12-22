"""Offline regression tests. Run with python -B benchmarks/test_dashboard.py."""

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import dashboard
from measurements import CASES, HERE, METRICS, Results, delta, load
from panels import ANSI, PAGES, Panel, size


class DashboardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = Results()

    def test_summary(self):
        data = self.data
        comparison = data.compare("stock", "final")
        self.assertEqual(comparison["warm_count"], 24)
        self.assertEqual(comparison["same_answers"], 10)
        self.assertEqual(comparison["failures"], [0, 0])
        self.assertAlmostEqual(comparison["warm_seconds"][0], 154.0105)
        self.assertAlmostEqual(comparison["warm_seconds"][1], 63.9279)
        self.assertAlmostEqual(comparison["warm_change"], -58.49120676837)
        self.assertAlmostEqual(data.metrics["final"]["capacity"]["prefill"], 194.24519)
        self.assertAlmostEqual(data.metrics["stock"]["capacity"]["prefill"], 228.743806)
        self.assertAlmostEqual(data.metrics["final"]["capacity"]["tps"], 53.107)
        self.assertEqual(round(comparison["changes"]["capacity"]["tps"], 1), 196.1)
        self.assertEqual(round(data.metrics["final"]["capacity"]["weighted"], 2), 50.71)
        self.assertEqual(round(data.compare("clean", "final")["changes"]["medium"]["wall"], 1), 8.3)
        self.assertIsNone(delta(0, 1))
        for name in data.full:
            self.assertEqual(data.compare(name, name)["same_answers"], 24)
            self.assertEqual(set(data.metrics[name]), set(CASES))

    def test_render(self):
        for width in (48, 57, 58, 60, 79, 91, 120, 160):
            for page in PAGES:
                for metric in METRICS if page in ("summary", "stages", "profiles") else ["tps"]:
                    for relative in (False, True):
                        args = (metric, "stock", "final", relative)
                        color = Panel(self.data, width, True, *args).render(page)
                        plain = Panel(self.data, width, False, *args).render(page)
                        self.assertEqual(plain, [ANSI.sub("", s) for s in color])
                        self.assertTrue(all(size(s) <= width for s in color), (page, width, metric))
                        self.assertTrue(all("\x1b" not in s for s in plain))
        self.assertIn("2,96×", "\n".join(Panel(self.data, 90).render("summary")))
        self.assertIn("12/13", "\n".join(Panel(self.data, 90).render("pi")))
        self.assertIn("2/3", "\n".join(Panel(self.data, 90).render("early")))

    def test_offline_cli(self):
        cmd = [sys.executable, "-B", str(HERE / "dashboard.py")]
        for flags in (
            ["--check"],
            ["--all"],
            ["--plain", "--width", "79", "--page", "profiles", "--delta"],
            ["--json"],
        ):
            p = subprocess.run(cmd + flags, cwd=HERE.parent, capture_output=True, timeout=15, check=True)
            self.assertNotIn(b"\x1b", p.stdout)
            if "--json" in flags:
                self.assertEqual(json.loads(p.stdout)["comparison"]["warm_count"], 24)
        with (
            patch.object(dashboard, "health", side_effect=AssertionError("unexpected network request")),
            patch.object(dashboard.sys, "argv", ["dashboard.py", "--plain"]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            dashboard.main()

    def test_invalid_input(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "my run.jsonl"
            header = {
                "health": {
                    "model": "muse-glimmer-uncensored",
                    "max_context": 260000,
                    "spec_window": 16,
                    "dflash": True,
                }
            }

            def save(rows):
                path.write_text("\n".join(map(json.dumps, [header, *rows])), encoding="utf8")

            rows = load("windows-runs.json")["final"]["requests"]
            save(rows)
            self.assertEqual(Results(path).compare("final", "user")["same_answers"], 24)
            save(rows[:-3])
            with self.assertRaises(ValueError):
                Results(path)
            save([rows[0], rows[1], rows[1], *rows[3:]])
            with self.assertRaises(ValueError):
                Results(path)
            rows[1]["cached"] -= 1
            rows[1]["new"] += 1
            save(rows)
            with self.assertRaisesRegex(ValueError, "cache"):
                Results(path)
            rows[1]["tps"] = float("nan")
            save(rows)
            with self.assertRaisesRegex(ValueError, "tps"):
                Results(path)

    def test_keys_and_local_service(self):
        args = dashboard.argparse.Namespace(
            page="summary",
            metric="tps",
            base="stock",
            target="final",
            live=False,
            no_color=True,
            delta=False,
        )
        keys = ["right", "d", "m", "b", "3", "down", "pgdn", "home", "?", "?", "0", "t", "l", "q"]
        with (
            patch.object(dashboard, "getkey", side_effect=keys),
            patch.object(dashboard, "health", return_value="probe") as probe,
            patch.object(dashboard.shutil, "get_terminal_size", return_value=(100, 36)),
            contextlib.redirect_stdout(io.StringIO()) as capture,
        ):
            dashboard.interactive(self.data, args)
        for token in ("Подбор параметров", "Страницы и управление", "прежних сбоя", "probe"):
            self.assertIn(token, capture.getvalue())
        probe.assert_called_once()
        with patch.object(dashboard.http.client, "HTTPConnection") as conn:
            response = conn.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = (
                b'{"status":"ok","family":"MuseGlimmer","max_context":260000,"ram_kv_mib":"bad"}'
            )
            self.assertIn("260000", dashboard.health())
            self.assertNotIn("bad", dashboard.health())
            conn.return_value.request.assert_called_with("GET", "/health")
            conn.return_value.request.side_effect = ConnectionRefusedError()
            self.assertIn("недоступен", dashboard.health())


if __name__ == "__main__":
    unittest.main()
