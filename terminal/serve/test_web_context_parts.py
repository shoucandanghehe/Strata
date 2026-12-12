"""#4636 (PR by thisisspartan, revised): the Monitor's Context fill gauge in parts - Cached (the RESUME prefix), Reading, Answer, Free -
with the row of what the server does now in bold and a queued request said in words. Runs app.js's own contextParts() and
renderContext() under node with stand-ins (the PR's browser test needs puppeteer-core, which no test runner has).

    python -m pytest serve/test_web_context_parts.py
"""
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

WEB = Path(__file__).resolve().parent / "web"
NODE = shutil.which("node")


def function_source(text: str, name: str) -> str:
    start = text.index(f"function {name}(")
    return text[start:text.index("\n}\n", start) + 3]


@unittest.skipUnless(NODE, "node is needed to run the page's own code")
class ContextParts(unittest.TestCase):
    def run_js(self, body: str):
        app = (WEB / "app.js").read_text(encoding="utf-8")
        script = ("const els = {}; const $ = (id) => (els[id] ||= {id, textContent: '', hidden: false, dataset: {}, style: {}, attrs: {},\n"
                  "  setAttribute(k, v) { this.attrs[k] = v; }, classList: {set: new Set(), toggle(c, on) { on ? this.set.add(c) : this.set.delete(c); }}});\n"
                  "const fmt = String, kfmt = String, ctxfmt = String;\n"
                  + function_source(app, "contextParts") + function_source(app, "renderContext") + body)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "context_parts.js"
            path.write_text(script, encoding="utf-8")
            out = subprocess.run([NODE, str(path)], capture_output=True, text=True, encoding="utf-8", timeout=60, check=True)
        return json.loads(out.stdout)

    def parts(self, request, eng):
        return self.run_js(f"process.stdout.write(JSON.stringify(contextParts({json.dumps(request)}, {json.dumps(eng)})));")

    def test_reading_counts_the_cached_prefix_apart_from_what_is_read(self):
        c = self.parts({"state": "reading", "prompt_tokens": 10000, "reused": 4000, "position": 6500, "generated": 0}, {"max_context": 32768})
        self.assertEqual((c["cached"], c["read"], c["answer"], c["used"], c["free"]), (4000, 2500, 0, 6500, 26268))
        self.assertEqual((c["now"], c["queued"], c["tone"]), ("read", False, ""))

    def test_a_suspended_reader_keeps_progress_but_lights_no_row(self):
        c = self.parts({"state": "parked", "prompt_tokens": 10000, "reused": 4000, "position": 6500, "generated": 0}, {"max_context": 32768})
        self.assertEqual((c["cached"], c["read"], c["now"]), (4000, 2500, None))

    def test_generating_has_the_whole_prompt_in_and_the_answer_so_far(self):
        c = self.parts({"state": "decoding", "position": 10000, "prompt_tokens": 10000, "reused": 9000, "generated": 300}, {"max_context": 16384})
        self.assertEqual((c["cached"], c["read"], c["answer"], c["used"]), (9000, 1000, 300, 10300))
        self.assertEqual(c["now"], "answer")

    def test_a_queued_request_has_not_read_any_tokens(self):
        c = self.parts({"state": "queued", "prompt_tokens": 100, "position": 0, "generated": 0}, {"max_context": 16384})
        self.assertEqual((c["now"], c["queued"], c["used"]), (None, True, 0))

    def test_completed_request_reports_its_own_hit_and_output_even_after_restart(self):
        row = {"prompt_tokens": 5000, "reused": 4096, "output_tokens": 500, "gen": 3}
        c = self.parts(row, {"max_context": 16384, "gen": 4})
        self.assertEqual((c["cached"], c["read"], c["answer"], c["used"], c["now"]), (4096, 904, 500, 5500, None))

    def test_warn_from_85_percent_and_danger_only_past_the_window(self):
        self.assertEqual(self.parts({"prompt_tokens": 840, "output_tokens": 0}, {"max_context": 1000})["tone"], "")
        self.assertEqual(self.parts({"prompt_tokens": 850, "output_tokens": 0}, {"max_context": 1000})["tone"], "warn")
        over = self.parts({"prompt_tokens": 900, "output_tokens": 300}, {"max_context": 1000})
        self.assertEqual((over["tone"], over["pct"], over["free"]), ("danger", 100, 0))
        self.assertAlmostEqual(over["scale"], 1000 / 1200)

    def test_an_unknown_window_shows_a_dash(self):
        c = self.parts({"state": "reading", "prompt_tokens": 10, "position": 5, "generated": 0}, {"max_context": 0})
        self.assertEqual((c["pct"], c["tone"]), (None, ""))

    def test_the_gauge_draws_the_parts_end_to_end_and_bolds_the_row_of_now(self):
        got = self.run_js("""renderContext({state: "decoding", prompt_tokens: 600, position: 600, reused: 200, generated: 200}, {max_context: 1000});
const seg = (k) => [Number(els['ctx-seg-' + k].attrs['stroke-dasharray'].split(' ')[0]), Number(els['ctx-seg-' + k].attrs['stroke-dashoffset'])];
process.stdout.write(JSON.stringify({cached: seg('cached'), read: seg('read'), answer: seg('answer'), pct: els['ctx-pct'].textContent,
  sub: els['ctx-sub'].textContent, now: ['cached', 'read', 'answer', 'free'].filter(k => els['ctx-row-' + k].classList.set.has('is-now')),
  legend: ['cached', 'read', 'answer', 'free'].map(k => els['ctx-leg-' + k].textContent), note: els['ctx-note'].hidden}));""")
        self.assertEqual(got["cached"], [47.1, -0.0])
        self.assertEqual(got["read"], [94.2, -47.1])
        self.assertEqual(got["answer"], [47.1, -141.4])
        self.assertEqual((got["pct"], got["sub"], got["now"], got["legend"], got["note"]), ("80%", "800 / 1000", ["answer"], ["200", "400", "200", "200"], True))

    def test_small_requests_still_show_as_nonempty_in_a_million_token_window(self):
        got = self.run_js("""renderContext({prompt_tokens: 500, reused: 400, output_tokens: 28}, {max_context: 1048576});
process.stdout.write(JSON.stringify(els['ctx-pct'].textContent));""")
        self.assertEqual(got, "<1%")


if __name__ == "__main__":
    unittest.main()
