"""#4968: power and temperature averages weigh each active poll by the seconds since the previous
one (at most 2), leave missing readings out and reset with a new totals window or another model.

    python -m pytest serve/test_web_monitor_windows.py
"""
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

WEB = Path(__file__).resolve().parent / "web"
NODE = shutil.which("node")


def block(text: str, start: str, end: str) -> str:
    a = text.index(start)
    return text[a:text.index(end, a)]


def run(script: str):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "monitor_windows.js"
        path.write_text(script, encoding="utf-8")
        out = subprocess.run([NODE, str(path)], capture_output=True, text=True, encoding="utf-8", timeout=60, check=True)
    return json.loads(out.stdout)


@unittest.skipUnless(NODE, "node is needed to run the page's own code")
class MonitorWindows(unittest.TestCase):
    def setUp(self):
        hardware = (WEB / "hardware.js").read_text(encoding="utf-8")
        self.code = ("const els = {}; const $ = (id) => (els[id] ||= {id, textContent: '', title: ''});\n"
                     "const fmt = (n, d = 0) => (n == null ? '–' : Number(n).toFixed(d));\n"
                     "const tr = (k, s, vars) => s.replace(/{(\\w+)}/g, (_, name) => vars[name]);\n"
                     + block(hardware, "const HW_GAP_S", "function spark("))

    def test_averages_weigh_time_cap_gaps_and_leave_idle_and_missing_sensors_out(self):
        # polls (seconds, working, power W, temps): one second apart, then a 60 s gap (a background tab), an idle stretch, a card that
        # stops reporting its temperature
        polls = [(0, True, 100, [40, 50]), (1, True, 100, [40, 50]), (2, True, 200, [60, None]), (62, True, 300, [70, 70]),
                 (63, False, 900, [99, 99]), (64, False, 900, [99, 99]), (65, True, None, [80, 80])]
        got = run(self.code + f"""
let now = 0; Date.now = () => now * 1000;
const out = [];
for (const [t, working, p, temps] of {json.dumps(polls)}) {{
  now = t; sampleHw({{gpu_power: p, gpus: temps.map((x, i) => ({{index: i, temp: x, name: 'GPU ' + i}}))}}, working, '1|m');
  out.push([$('sr-power').textContent, $('sr-temp').textContent]);
}}
process.stdout.write(JSON.stringify({{out, avg: hwAverages(hwWin), power: $('sr-power').title, temp: $('sr-temp').title}}));""")
        # weights: 1 (first poll), 1, 1, 2 (60 s gap capped), idle polls out, 1 (the poll after an idle one)
        avg = got["avg"]
        self.assertEqual(avg["seconds"], 6)
        self.assertAlmostEqual(avg["power"], (100 + 100 + 200 + 2 * 300) / 5)    # the last sample has no power reading
        self.assertAlmostEqual(avg["temps"][0], (40 + 40 + 60 + 2 * 70 + 80) / 6)
        self.assertAlmostEqual(avg["temps"][1], (50 + 50 + 2 * 70 + 80) / 5)       # its missing reading is left out, not counted as 0
        self.assertEqual(got["out"][4], got["out"][3])                             # idle polls change nothing
        self.assertEqual(got["power"], "Average power while the server was working, over the 6 s this page has watched. Idle time is left out.")
        self.assertTrue(got["temp"].startswith("GPU 0: 60 °C · GPU 1: 64 °C\nAverage temperature of each card while the server was working, over the 6 s"))

    def test_a_new_totals_window_or_another_model_starts_afresh(self):
        got = run(self.code + """
let now = 0; Date.now = () => now * 1000;
const hw = (p) => ({gpu_power: p, gpus: [{index: 0, temp: 50, name: 'A'}]});
const seen = [];
for (const [t, p, key] of [[0, 100, '1|a'], [1, 100, '1|a'], [2, 300, '1|b'], [3, 300, '1|b'], [4, 500, '2|b']]) {
  now = t; sampleHw(hw(p), true, key); seen.push($('sr-power').textContent);
}
process.stdout.write(JSON.stringify(seen));""")
        self.assertEqual(got, ["avg 100 W", "avg 100 W", "avg 300 W", "avg 300 W", "avg 500 W"])

    def test_no_samples_and_no_cards_show_nothing(self):
        got = run(self.code + """
sampleHw({gpus: []}, true, 'k'); sampleHw({gpu_power: null, gpus: []}, false, 'k');
process.stdout.write(JSON.stringify([$('sr-power').textContent, $('sr-temp').textContent]));""")
        self.assertEqual(got, ["", ""])


if __name__ == "__main__":
    unittest.main()
