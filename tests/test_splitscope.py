"""Public CLI behavior on original synthetic rows."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
CONTENTS = ROOT / "examples"
FILES = {name: CONTENTS / f"{name}.jsonl" for name in ("train", "test", "review", "outcomes")}


def fixture_fingerprint(path):
    raw = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = sorted((x["id"], x["text"], x.get("source_id")) for x in raw)
    canonical = "splitscope/split-v1\n" + "".join(
        json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows
    )
    return sha256(canonical.encode("utf-8")).hexdigest()


class SplitscopeTest(unittest.TestCase):
    def command(self, train=None, test=None, *extra, pins=True):
        train = FILES["train"] if train is None else train
        test = FILES["test"] if test is None else test
        if pins and ("--review" in extra or "--outcomes" in extra):
            if "--expect-train-sha256" not in extra:
                extra += ("--expect-train-sha256", fixture_fingerprint(train))
            if "--expect-test-sha256" not in extra:
                extra += ("--expect-test-sha256", fixture_fingerprint(test))
        return subprocess.run(
            [sys.executable, "-B", str(ROOT / "splitscope.py"), str(train), str(test), "--json", *extra],
            cwd=ROOT, text=True, capture_output=True, timeout=15,
        )


    def good(self, result):
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def bad(self, result, message):
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn(message, result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_exact_near_same_source_and_empty_are_distinct(self):
        result = self.command()
        obj = self.good(result)
        self.assertEqual(obj["algorithm"]["ngram_size"], 3)
        self.assertEqual(obj["algorithm"]["threshold"], "0.72")
        self.assertEqual(
            [(r["train_id"], r["test_id"], r["kind"]) for r in obj["content_candidates"]],
            [("train-001", "test-001", "normalized_exact"), ("train-002", "test-002", "near"),
             ("train-003", "test-003", "near")],
        )
        self.assertEqual(obj["same_source_pairs"], [{"train_id": "train-004", "test_id": "test-004"}])
        self.assertEqual(obj["inputs"]["test_empty_normalized"], 1)
        self.assertNotIn("station clock", result.stdout)
        self.assertNotIn("shared-log", result.stdout)
        self.assertEqual(obj["review"]["excluded_test_ids"], [])

    def test_review_retains_boilerplate_and_computes_cohorts(self):
        obj = self.good(self.command(None, None, "--review", str(FILES["review"]),
                                     "--outcomes", str(FILES["outcomes"])))
        self.assertEqual(obj["review"]["excluded_test_ids"], ["test-001", "test-002"])
        keep = {r["test_id"]: r["decision"] for r in obj["review"]["decisions"]}
        self.assertEqual(keep["test-003"], "keep")
        self.assertEqual(keep["test-004"], "keep")
        cohorts = obj["cohorts"]
        self.assertEqual((cohorts["all"]["n"], cohorts["all"]["correct"]), (6, 4))
        self.assertEqual((cohorts["retained"]["n"], cohorts["retained"]["correct"]), (4, 2))
        self.assertAlmostEqual(cohorts["retained"]["accuracy"], 0.5)
        self.assertIn("not causal", cohorts["interpretation"].lower())

    def test_without_exclusions_keeps_both_denominators(self):
        with TemporaryDirectory() as d:
            review = Path(d) / "keep.jsonl"
            review.write_text('{"test_id":"test-003","decision":"keep"}\n')
            for flags in (("--outcomes", str(FILES["outcomes"])),
                          ("--review", str(review), "--outcomes", str(FILES["outcomes"]))):
                with self.subTest(flags=flags):
                    obj = self.good(self.command(None, None, *flags))
                    self.assertEqual(obj["cohorts"]["all"], obj["cohorts"]["retained"])
                    self.assertEqual(obj["cohorts"]["accuracy_shift_percentage_points"], 0.0)

    def test_output_order_is_stable_when_input_rows_are_reversed(self):
        with TemporaryDirectory() as d:
            paths = {}
            for name, path in FILES.items():
                paths[name] = Path(d) / f"{name}.jsonl"
                rows = path.read_text(encoding="utf-8").splitlines()
                paths[name].write_text("\n".join(reversed(rows)) + "\n", encoding="utf-8")
            original = self.command(None, None, "--review", str(FILES["review"]),
                                    "--outcomes", str(FILES["outcomes"]))
            reverse = self.command(paths["train"], paths["test"], "--review", str(paths["review"]),
                                   "--outcomes", str(paths["outcomes"]))
            self.good(original)
            self.good(reverse)
            self.assertEqual(original.stdout, reverse.stdout)

    def test_rejects_malformed_json_empty_id_duplicates_and_empty_dataset(self):
        cases = [
            ("{bad json}\n", "invalid JSON"),
            ('{"id":"","text":"local private sample"}\n', "invalid id"),
            ('{"id":"dupe","text":"x"}\n{"id":"dupe","text":"y"}\n', "duplicate id"),
            ('{"id":"a","id":"b","text":"x"}\n', "duplicate JSON key"),
            ('{"id":"a","text":4}\n', "text must be"),
            ("\n  \n", "no records"),
        ]
        with TemporaryDirectory() as d:
            fixture = Path(d) / "malformed.jsonl"
            for content, error in cases:
                with self.subTest(error=error):
                    fixture.write_text(content, encoding="utf-8")
                    result = self.command(fixture)
                    self.bad(result, error)
                    self.assertNotIn("local private sample", result.stderr)

    def test_outcomes_must_cover_original_cohort_and_pin_identity(self):
        rows = FILES["outcomes"].read_text(encoding="utf-8").splitlines()
        with TemporaryDirectory() as d:
            fixture = Path(d) / "wrong.jsonl"
            for content, error in [
                (rows[:-1], "exactly match all test ids"),
                ([rows[0].replace("fixture-v1", "fixture-v2"), *rows[1:]], "same task/model/model_version"),
                ([rows[0].replace("true", "1"), *rows[1:]], "correct must be boolean"),
            ]:
                with self.subTest(error=error):
                    fixture.write_text("\n".join(content) + "\n", encoding="utf-8")
                    self.bad(self.command(None, None, "--outcomes", str(fixture)), error)

    def test_threshold_and_manual_decisions_validated(self):
        self.bad(self.command(None, None, "--threshold", "NaN"), "threshold")
        self.bad(self.command(None, None, "--threshold", "0"), "threshold")
        self.bad(self.command(None, None, "--threshold", "1.001"), "threshold")
        high = self.good(self.command(None, None, "--threshold", "1"))
        self.assertEqual([row["kind"] for row in high["content_candidates"]], ["normalized_exact"])
        with TemporaryDirectory() as d:
            fixture = Path(d) / "bad-review.jsonl"
            fixture.write_text('{"test_id":"test-005","decision":"exclude"}\n')
            self.bad(self.command(None, None, "--review", str(fixture)), "no review signal")

    def test_sidecars_cannot_be_reused_without_both_split_pins(self):
        self.bad(self.command(None, None, "--review", str(FILES["review"]), pins=False), "requires both")
        self.bad(self.command(None, None, "--outcomes", str(FILES["outcomes"]), pins=False), "requires both")
        digest = self.good(self.command())["inputs"]["test_sha256"]
        self.bad(self.command(None, None, "--outcomes", str(FILES["outcomes"]),
                              "--expect-test-sha256", digest, pins=False), "requires both")

    def test_expected_fingerprint_pins_content_even_with_the_same_ids(self):
        before = self.good(self.command())
        test_hash = before["inputs"]["test_sha256"]
        args = ("--expect-test-sha256", test_hash, "--expect-train-sha256", before["inputs"]["train_sha256"])
        pinned = self.good(self.command(None, None, *args))
        self.assertTrue(pinned["inputs"]["fingerprints_pinned"])
        self.assertEqual(pinned["content_candidates"], before["content_candidates"])
        with TemporaryDirectory() as d:
            changed = Path(d) / "same-ids.jsonl"
            changed.write_text(FILES["test"].read_text(encoding="utf-8").replace(
                "guarding its egg", "standing beside its nest"), encoding="utf-8")
            self.bad(self.command(None, changed, *args), "test: split fingerprint mismatch")
            self.bad(self.command(None, changed, *args, "--outcomes", str(FILES["outcomes"]), pins=False),
                     "test: split fingerprint mismatch")

    def test_short_text_near_guard_and_same_source_are_independent(self):
        with TemporaryDirectory() as d:
            train, test = Path(d) / "train", Path(d) / "test"
            train.write_text('{"id":"a","text":"ab","source_id":"same"}\n')
            test.write_text('{"id":"b","text":"ac","source_id":"same"}\n'
                            '{"id":"c","text":"Ab","source_id":"same"}\n')
            obj = self.good(self.command(train, test, "--threshold", "0.1"))
            self.assertEqual(obj["content_candidates"], [{"train_id": "a", "test_id": "c", "kind": "normalized_exact",
                                                          "jaccard": None, "shared_trigrams": 0, "union_trigrams": 0}])
            self.assertEqual(obj["same_source_pairs"], [{"train_id": "a", "test_id": "b"},
                                                        {"train_id": "a", "test_id": "c"}])

    def test_empty_retained_metrics_are_null(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            train, test, reviews, outcomes = [root / n for n in ("train", "test", "review", "outcomes")]
            train.write_text('{"id":"a","text":"duplicate sample"}\n')
            test.write_text('{"id":"b","text":"duplicate sample"}\n')
            reviews.write_text('{"test_id":"b","decision":"exclude"}\n')
            outcomes.write_text('{"test_id":"b","task":"toy","model":"f","model_version":"1","correct":true}\n')
            obj = self.good(self.command(train, test, "--review", str(reviews), "--outcomes", str(outcomes)))
            self.assertEqual(obj["cohorts"]["retained"], {"n": 0, "correct": 0, "accuracy": None})
            self.assertIsNone(obj["cohorts"]["accuracy_shift_percentage_points"])


if __name__ == "__main__":
    unittest.main()
