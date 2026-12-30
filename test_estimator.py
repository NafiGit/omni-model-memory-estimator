import contextlib
import io
import json
import shutil
import subprocess
import unittest
from pathlib import Path

from estimator import PRESETS, estimate, main

HTML = Path(__file__).with_name("index.html")


def run(*argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        try:
            code = main(list(argv))
        except SystemExit as err:
            code = err.code
    return code, out.getvalue()


class EstimatorTests(unittest.TestCase):
    def test_fit(self):
        code, out = run("--variant", "gptq", "--memory-gb", "32")
        self.assertEqual(code, 0)
        self.assertIn("28.97 GB", out)
        self.assertIn("Result:          FIT", out)

    def test_no_fit(self):
        code, out = run("--variant", "gptq", "--memory-gb", "24")
        self.assertEqual(code, 1)
        self.assertIn("-4.97 GB", out)
        self.assertIn("NO FIT", out)

    def test_extra_parts_are_counted(self):
        code, out = run("--variant", "gguf-q4", "--memory-gb", "28", "--json")
        data = json.loads(out)
        self.assertEqual(data["weights_gb"], 24.67)
        self.assertEqual(data["total_gb"], 29.6)
        self.assertFalse(data["fits"])  # main file alone would have fit
        self.assertEqual(code, 1)

    def test_extra_gb_is_added_after_overhead(self):
        self.assertAlmostEqual(
            estimate(10, 20, overhead_percent=50, extra_gb=4)["total_gb"], 19)

    def test_custom_weights(self):
        code, out = run("--weights-gb", "10", "--memory-gb", "12", "--json")
        data = json.loads(out)
        self.assertEqual(data["variant"], "custom")
        self.assertEqual(data["total_gb"], 12)
        self.assertTrue(data["fits"])  # exact fit counts
        self.assertEqual(code, 0)

    def test_bad_input_is_rejected(self):
        for argv in (["--weights-gb", "-1", "--memory-gb", "8"],
                     ["--weights-gb", "nan", "--memory-gb", "8"],
                     ["--variant", "bf16", "--memory-gb", "0"],
                     ["--variant", "bf16", "--weights-gb", "1",
                      "--memory-gb", "8"],
                     ["--memory-gb", "8"]):
            with self.subTest(argv=argv):
                self.assertEqual(run(*argv)[0], 2)


@unittest.skipUnless(shutil.which("node"), "node not installed")
class WebParityTests(unittest.TestCase):
    def test_js_matches_python(self):
        script = HTML.read_text().split("<script>")[1].split("const $ =")[0]
        cases = [(name, memory, overhead, extra)
                 for name in PRESETS for memory in (24, 32, 48, 96)
                 for overhead in (0, 20, 35) for extra in (0, 2.5)]
        script += f"""
        const out = {json.dumps(cases)}.map(([n, m, o, e]) => {{
          const r = estimate(PRESETS[n][0], m, PRESETS[n][1], o, e);
          return [r.total, r.fits];
        }});
        console.log(JSON.stringify({{presets: PRESETS, out}}));
        """
        result = json.loads(subprocess.run(
            ["node", "-e", script], capture_output=True, text=True,
            check=True).stdout)
        self.assertEqual(result["presets"],
                         {k: list(v) for k, v in PRESETS.items()})
        for (name, memory, overhead, extra), (total, fits) in zip(
                cases, result["out"]):
            main_gb, parts = PRESETS[name]
            r = estimate(main_gb, memory, parts, overhead, extra)
            self.assertAlmostEqual(total, r["total_gb"])
            self.assertEqual(fits, r["fits"])


if __name__ == "__main__":
    unittest.main()
