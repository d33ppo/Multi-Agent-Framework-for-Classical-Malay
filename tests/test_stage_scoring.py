"""
Tests for the offline scoring in stage_metrics.py: entity F1 with "|" variants and
n/a fields, per-article/micro/macro averages, quadratic weighted kappa for the
translation rubric, and the locked-reference hash check.

The locked references are only read. Tests that need reference files build their
own copies in a temporary folder.
"""

import contextlib
import hashlib
import importlib.util
import io
import json
import unittest
from pathlib import Path

import stage_metrics as sm
from tests.support import TempDirTestCase

FIELDS = ("people", "places")


class VariantMatchingTests(unittest.TestCase):
    def test_prediction_matches_any_variant_case_and_space_insensitive(self):
        result = sm.match_field(["  syeikh   HASSAN "], ["as-Syeikh Hassan Al-Banna | Syeikh Hassan"])
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 0, 0))
        self.assertEqual(result["matched"], [["syeikh   HASSAN", "as-Syeikh Hassan Al-Banna | Syeikh Hassan"]])

    def test_each_gold_item_is_matched_once(self):
        result = sm.match_field(["Mesir", "Kaherah"], ["Mesir | Kaherah"])  # two variants of one item
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 1, 0))
        self.assertEqual(result["unmatched_predictions"], ["Kaherah"])

    def test_repeated_predictions_count_once(self):
        result = sm.match_field(["Mesir", "mesir ", "MESIR"], ["Mesir"])
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 0, 0))

    def test_matching_is_one_to_one_and_maximal(self):
        # A greedy match would give "A" the first item and leave "B" unmatched.
        result = sm.match_field(["A", "B"], ["A | B", "A"])
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (2, 0, 0))

    def test_missed_gold_and_blank_values(self):
        result = sm.match_field(["", "  ", "Hatta"], ["Sukarno", " | ", "Hatta"])
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 0, 1))
        self.assertEqual(result["missed_gold"], ["Sukarno"])


class EntityF1Tests(unittest.TestCase):
    PREDICTIONS = [
        {"people": ["sukarno"], "places": ["Jakarta"]},
        {"people": ["Tunku", "Onn"], "places": []},
    ]
    GOLDS = [
        {"people": ["Sukarno", "Hatta"], "places": []},
        {"people": ["Tunku | Tunku Abdul Rahman"], "places": ["Mesir"]},
    ]

    def score(self):
        return sm.entity_f1(self.PREDICTIONS, self.GOLDS, fields=FIELDS, ids=["a1", "a2"])

    def test_per_article_scores(self):
        articles = self.score()["per_article"]
        people = articles["a1"]["per_field"]["people"]
        self.assertEqual((people["precision"], people["recall"], people["f1"]), (1.0, 0.5, 0.6667))
        self.assertEqual(people["missed_gold"], ["Hatta"])
        self.assertEqual(articles["a1"]["overall"], {"precision": 1.0, "recall": 0.5, "f1": 0.6667, "tp": 1, "fp": 0, "fn": 1})
        self.assertEqual(articles["a2"]["overall"], {"precision": 0.5, "recall": 0.5, "f1": 0.5, "tp": 1, "fp": 1, "fn": 1})
        self.assertEqual(articles["a2"]["per_field"]["places"]["f1"], 0.0)

    def test_empty_gold_field_is_na_and_its_predictions_are_listed_separately(self):
        result = self.score()
        self.assertEqual(result["per_article"]["a1"]["per_field"]["places"], "n/a")
        self.assertEqual(result["na_field_predictions"], {"a1": {"places": ["Jakarta"]}})
        # "Jakarta" is not a false positive anywhere: places micro is a2 only (tp 0, fp 0, fn 1).
        self.assertEqual(result["micro"]["per_field"]["places"], {"precision": 0.0, "recall": 0.0, "f1": 0.0})

    def test_micro_averages_pool_the_counts(self):
        micro = self.score()["micro"]
        self.assertEqual(micro["overall"], {"precision": 0.6667, "recall": 0.5, "f1": 0.5714})  # tp 2, fp 1, fn 2
        self.assertEqual(micro["per_field"]["people"], {"precision": 0.6667, "recall": 0.6667, "f1": 0.6667})

    def test_macro_averages_are_the_mean_of_article_scores(self):
        macro = self.score()["macro"]
        self.assertEqual(macro["overall"], {"precision": 0.75, "recall": 0.5, "f1": 0.5833})
        self.assertEqual(macro["per_field"]["people"], {"precision": 0.75, "recall": 0.75, "f1": 0.6667})
        self.assertEqual(macro["per_field"]["places"], {"precision": 0.0, "recall": 0.0, "f1": 0.0})

    def test_article_with_only_empty_gold_fields_is_na_and_left_out_of_the_averages(self):
        result = sm.entity_f1(
            [{"people": ["X"]}, {"people": ["Sukarno"]}],
            [{"people": [], "places": []}, {"people": ["Sukarno"]}],  # a missing key counts as empty too
            fields=FIELDS, ids=["empty", "full"],
        )
        self.assertEqual(result["per_article"]["empty"]["overall"], "n/a")
        self.assertEqual(result["na_field_predictions"], {"empty": {"people": ["X"]}})
        self.assertEqual(result["macro"]["overall"], {"precision": 1.0, "recall": 1.0, "f1": 1.0})
        self.assertEqual(result["micro"]["per_field"]["places"], "n/a")
        self.assertEqual(result["macro"]["per_field"]["places"], "n/a")

    def test_all_gold_empty_does_not_crash(self):
        result = sm.entity_f1([{}], [{}], fields=FIELDS)
        self.assertEqual((result["micro"]["overall"], result["macro"]["overall"]), ("n/a", "n/a"))
        self.assertEqual(result["per_article"]["0"]["overall"], "n/a")

    def test_misaligned_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            sm.entity_f1([{}], [{}, {}])
        with self.assertRaises(ValueError):
            sm.entity_f1([{}], [{}], ids=["a", "b"])


class KappaTests(unittest.TestCase):
    def test_hand_computed_example(self):
        # Rater A: 1 3 5 5, rater B: 1 4 5 4, scale 1-5, w = (i-j)^2 / 16.
        # Observed weighted disagreement: (3,4) and (5,4) give 1/16 each, total 2/16 = 0.125.
        # Marginals A {1:1, 3:1, 5:2}, B {1:1, 4:2, 5:1}; expected = sum w * a_i * b_j / 4
        #   = (34/16 + 10/16 + 36/16) / 4 = 5 / 4 = 1.25.
        # kappa = 1 - 0.125 / 1.25 = 0.9
        self.assertEqual(sm.quadratic_weighted_kappa([1, 3, 5, 5], [1, 4, 5, 4]), 0.9)

    def test_perfect_and_undefined_agreement(self):
        self.assertEqual(sm.quadratic_weighted_kappa([1, 2, 5], [1, 2, 5]), 1.0)
        self.assertIsNone(sm.quadratic_weighted_kappa([4, 4], [4, 4]))  # no expected disagreement
        self.assertIsNone(sm.quadratic_weighted_kappa([], []))
        with self.assertRaises(ValueError):
            sm.quadratic_weighted_kappa([1, 6], [1, 2])

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "scikit-learn not installed")
    def test_matches_scikit_learn(self):
        from sklearn.metrics import cohen_kappa_score

        a, b = [1, 2, 3, 4, 5, 3, 2], [2, 2, 3, 5, 4, 3, 1]
        expected = cohen_kappa_score(a, b, weights="quadratic", labels=[1, 2, 3, 4, 5])
        self.assertAlmostEqual(sm.quadratic_weighted_kappa(a, b), expected, places=4)


class RubricSummaryTests(unittest.TestCase):
    ROWS = [
        {"item_id": item, "rater": rater, "adequacy": str(adequacy), "fluency": str(fluency)}
        for item, (a1, a2, f1, f2) in zip("1234", [(1, 1, 4, 4), (3, 4, 5, 5), (5, 5, 3, 4), (5, 4, 2, 2)])
        for rater, adequacy, fluency in (("student", a1, f1), ("supervisor", a2, f2))
    ]

    def test_kappa_means_and_stdev_for_two_raters(self):
        result = sm.rubric_summary(self.ROWS)
        self.assertEqual((result["items"], result["ratings"], result["raters"]), (4, 8, ["student", "supervisor"]))
        adequacy = result["adequacy"]
        self.assertEqual(adequacy["kappa_quadratic"], 0.9)  # the hand-computed example above
        self.assertEqual(adequacy["kappa_items"], 4)
        self.assertEqual(adequacy["mean"], 3.5)
        self.assertEqual(adequacy["stdev"], 1.69)  # sample stdev of 1 1 3 4 5 5 5 4: sqrt(20 / 7)
        self.assertEqual(adequacy["per_rater"]["student"], {"mean": 3.5, "stdev": 1.915})
        self.assertEqual(adequacy["per_rater"]["supervisor"], {"mean": 3.5, "stdev": 1.732})
        self.assertIsNotNone(result["fluency"]["kappa_quadratic"])

    def test_kappa_uses_only_items_both_raters_scored(self):
        rows = self.ROWS + [{"item_id": "5", "rater": "student", "adequacy": "1", "fluency": "1"}]
        self.assertEqual(sm.rubric_summary(rows)["adequacy"]["kappa_items"], 4)
        self.assertEqual(sm.rubric_summary(rows)["adequacy"]["kappa_quadratic"], 0.9)

    def test_kappa_needs_exactly_two_raters(self):
        result = sm.rubric_summary([r for r in self.ROWS if r["rater"] == "student"])
        self.assertIsNone(result["adequacy"]["kappa_quadratic"])
        self.assertIn("exactly 2 raters", result["adequacy"]["kappa_note"])

    def test_out_of_range_rating_is_rejected(self):
        with self.assertRaises(ValueError):
            sm.rubric_summary([{"item_id": "1", "rater": "a", "adequacy": "7", "fluency": "3"}])


def write_references(root: Path, files: dict[str, dict]) -> Path:
    folder = root / sm.REFERENCES_DIR
    folder.mkdir(parents=True)
    lines = []
    for name, data in files.items():
        path = folder / f"{name}.json"
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {sm.REFERENCES_DIR.as_posix()}/{name}.json")
    hash_file = root / sm.REFERENCES_HASH_FILE
    hash_file.parent.mkdir(parents=True)
    hash_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return folder


REFERENCE = {"article_id": "a1", "summary": "Ibu pada masa dahulu.", "people": ["Sukarno | Bung Karno"],
             "places": [], "dates": ["1950"], "organizations": []}


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = sm.main(list(argv))
    return code, out.getvalue(), err.getvalue()


class VerifyReferencesTests(TempDirTestCase):
    def test_matching_hashes_pass(self):
        write_references(self.tmp, {"a1": REFERENCE, "a2": {**REFERENCE, "article_id": "a2"}})
        report = sm.verify_references(self.tmp)
        self.assertTrue(report["ok"])
        self.assertEqual(report["checked"], 2)

    def test_sha256sum_binary_marker_is_accepted(self):
        write_references(self.tmp, {"a1": REFERENCE})
        hash_file = self.tmp / sm.REFERENCES_HASH_FILE
        hash_file.write_text(hash_file.read_text(encoding="utf-8").replace("  data/", " *data/"), encoding="utf-8")
        self.assertTrue(sm.verify_references(self.tmp)["ok"])

    def test_changed_missing_and_unlisted_files_fail(self):
        folder = write_references(self.tmp, {"a1": REFERENCE, "a2": REFERENCE})
        (folder / "a1.json").write_text(json.dumps({**REFERENCE, "summary": "edited"}), encoding="utf-8")
        (folder / "a2.json").unlink()
        (folder / "a3.json").write_text("{}", encoding="utf-8")
        report = sm.verify_references(self.tmp)
        self.assertFalse(report["ok"])
        self.assertEqual(report["mismatched"], ["data/gold/references/a1.json"])
        self.assertEqual(report["missing"], ["data/gold/references/a2.json"])
        self.assertEqual(report["unlisted"], ["data/gold/references/a3.json"])

    def test_missing_hash_file_fails(self):
        report = sm.verify_references(self.tmp)
        self.assertFalse(report["ok"])
        self.assertIn("Hash file not found", report["error"])

    def test_verification_only_reads_the_references(self):
        folder = write_references(self.tmp, {"a1": REFERENCE})
        before = [((folder / "a1.json").read_bytes(), (folder / "a1.json").stat().st_mtime_ns)]
        sm.verify_references(self.tmp)
        run_cli("verify-references", "--root", str(self.tmp))
        self.assertEqual(before, [((folder / "a1.json").read_bytes(), (folder / "a1.json").stat().st_mtime_ns)])

    def test_cli_exit_codes(self):
        folder = write_references(self.tmp, {"a1": REFERENCE})
        code, out, _ = run_cli("verify-references", "--root", str(self.tmp))
        self.assertEqual((code, json.loads(out)["ok"]), (0, True))
        (folder / "a1.json").write_text("{}", encoding="utf-8")
        code, out, _ = run_cli("verify-references", "--root", str(self.tmp))
        self.assertEqual((code, json.loads(out)["mismatched"]), (1, ["data/gold/references/a1.json"]))

    def test_knowledge_is_scored_against_the_locked_reference(self):
        write_references(self.tmp, {"a1": REFERENCE})
        predictions = self.tmp / "knowledge.jsonl"
        predictions.write_text(json.dumps({"id": "a1", "prediction": {"people": ["bung karno"], "dates": ["1951"],
                                                                     "places": ["Jakarta"]}}) + "\n", encoding="utf-8")
        code, out, _ = run_cli("knowledge", str(predictions), "--root", str(self.tmp))
        self.assertEqual(code, 0)
        result = json.loads(out)
        article = result["per_article"]["a1"]
        self.assertEqual(article["per_field"]["people"]["tp"], 1)
        self.assertEqual(article["per_field"]["dates"]["unmatched_predictions"], ["1951"])
        self.assertEqual(article["per_field"]["places"], "n/a")
        self.assertEqual(result["na_field_predictions"], {"a1": {"places": ["Jakarta"]}})

    def test_summary_and_knowledge_scoring_refuse_changed_references(self):
        folder = write_references(self.tmp, {"a1": REFERENCE})
        (folder / "a1.json").write_text(json.dumps({**REFERENCE, "people": ["Someone"]}), encoding="utf-8")
        rows = self.tmp / "rows.jsonl"
        rows.write_text(json.dumps({"id": "a1", "prediction": {}, "hypothesis": "x"}) + "\n", encoding="utf-8")
        for stage in ("knowledge", "summary"):
            with self.subTest(stage=stage):
                code, out, err = run_cli(stage, str(rows), "--root", str(self.tmp))
                self.assertEqual((code, out), (2, ""))
                self.assertIn("refusing to score", err)
                self.assertIn("a1.json", err)

    def test_romanisation_and_rubric_do_not_need_the_references(self):
        rubric = self.tmp / "rubric.csv"
        rubric.write_text("item_id,rater,adequacy,fluency\n1,a,4,5\n1,b,4,4\n", encoding="utf-8")
        code, out, _ = run_cli("rubric", str(rubric), "--root", str(self.tmp))  # no hash file in tmp
        self.assertEqual((code, json.loads(out)["adequacy"]["mean"]), (0, 4.0))

    @unittest.skipUnless(importlib.util.find_spec("rouge_score"), "rouge-score not installed")
    def test_summary_is_scored_against_the_locked_reference(self):
        write_references(self.tmp, {"a1": REFERENCE})
        rows = self.tmp / "summaries.jsonl"
        rows.write_text(json.dumps({"id": "a1", "hypothesis": "Ibu pada masa dahulu."}) + "\n", encoding="utf-8")
        code, out, _ = run_cli("summary", str(rows), "--root", str(self.tmp))
        self.assertEqual((code, json.loads(out)["rouge1"]), (0, 1.0))


@unittest.skipUnless((sm.PROJECT_DIR / sm.REFERENCES_DIR).is_dir(), "locked references are gitignored and not present")
class RepositoryReferencesTests(unittest.TestCase):
    def test_locked_references_match_their_hashes(self):
        report = sm.verify_references()
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["checked"], 8)  # 6 test and 2 train articles, locked 19 Dec 2026


if __name__ == "__main__":
    unittest.main()
