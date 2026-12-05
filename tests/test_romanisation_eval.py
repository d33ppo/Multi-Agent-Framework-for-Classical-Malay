"""
Tests for the romanisation gold builder and evaluation scripts, on synthetic
sheets and fake romanisers. No model is loaded and nothing touches the network.
"""

import csv
import importlib.util
import json
from types import SimpleNamespace
from unittest import mock

from stage_metrics import cer
from tests.support import TempDirTestCase

import ocr_trocr

SCRIPTS = ocr_trocr.PROJECT_DIR / "scripts"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build = load_script("build_romanisation_gold")
evaluate = load_script("eval_romanisation")

AUTO = ["ايبو ڤد", "دان ايت", "اين", "كيت"]
CORRECTED = ["ايبو فد⹁", "دان\nايت", "", "كيت"]
RUMI = ["ibu pada,", "dan\n  itu", "ini", ""]


def write_sheet(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def done_rows():
    return [[f"{i}.pdf", r, a, c] for i, (r, a, c) in enumerate(zip(RUMI, AUTO, CORRECTED))]


class ColumnDetectionTests(TempDirTestCase):
    def test_corrected_jawi_is_the_last_jawi_column_even_without_a_header(self):
        rumi, jawi = build.find_columns(["file_name", "rumi_sentence", "jawi_autotransliterated", ""], done_rows())
        self.assertEqual((rumi, jawi), (1, 3))

    def test_rumi_column_found_by_content_when_the_header_differs(self):
        rows = [[a, r, c, f"{i}.pdf"] for i, (r, a, c) in enumerate(zip(RUMI, AUTO, CORRECTED))]
        self.assertEqual(build.find_columns(["jawi", "Rumi text", "jawi2", "file"], rows), (1, 2))

    def test_named_corrected_column_wins_when_autotransliterated_holds_latin(self):
        rows = [[f"{i}.pdf", r, r, c] for i, (r, c) in enumerate(zip(RUMI, CORRECTED))]
        header = ["file_name", "rumi_sentence", "jawi_autotransliterated", "jawi_corrected"]
        self.assertEqual(build.find_columns(header, rows), (1, 3))

    def test_empty_named_corrected_column_is_refused(self):
        rows = [[f"{i}.pdf", r, a, ""] for i, (r, a) in enumerate(zip(RUMI, AUTO))]
        with self.assertRaisesRegex(ValueError, "_DONE sheet"):
            build.find_columns(["file_name", "rumi_sentence", "jawi_autotransliterated", "jawi_corrected"], rows)

    def test_a_sheet_without_corrected_jawi_is_refused(self):
        rows = [[f"{i}.pdf", r, a] for i, (r, a) in enumerate(zip(RUMI, AUTO))]
        with self.assertRaisesRegex(ValueError, "_DONE sheet"):
            build.find_columns(["file_name", "rumi_sentence", "jawi_autotransliterated"], rows)


class ReadSheetTests(TempDirTestCase):
    def test_rows_are_normalised_and_keep_jawi_line_breaks(self):
        path = self.tmp / "a.csv"
        write_sheet(path, ["file_name", "rumi_sentence", "jawi_autotransliterated", ""], done_rows())
        records = build.read_sheet(path, "1950_11_005")
        self.assertEqual([r["id"] for r in records], [f"1950_11_005_r00{i}" for i in (1, 2, 3, 4)])
        # LABEL_MAP from the OCR labels: the reversed comma becomes the Arabic comma.
        self.assertEqual(records[0]["jawi_sentence"], "ايبو فد،")
        self.assertEqual(records[1]["jawi_sentence"], "دان\nايت")
        self.assertEqual(records[1]["rumi_sentence"], "dan itu")
        gold = build.gold_rows(records)
        self.assertEqual([r["id"] for r in gold], ["1950_11_005_r001", "1950_11_005_r002"])  # empty sides dropped
        self.assertEqual(set(gold[0]), {"id", "article_id", "jawi_sentence", "rumi_sentence"})
        self.assertEqual(build.rumi_article_text(records), "ibu pada,\n\ndan itu\n\nini\n")

    def test_pa_spelling_is_normalised_like_the_ocr_labels(self):
        self.assertEqual(build.normalise_jawi(" ڤد  ايبو \n\n كيت "), "فد ايبو\nكيت")


class FindSheetsTests(TempDirTestCase):
    def test_done_sheet_is_preferred_and_missing_or_ambiguous_are_errors(self):
        for name in ("1950_11_005.csv", "1950_11_005_DONE - Sheet1.csv", "1950_11_014 - x.csv"):
            (self.tmp / name).write_text("a\n", encoding="utf-8")
        sheets = build.find_sheets(self.tmp, ["1950_11_005", "1950_11_014"])
        self.assertEqual({a: p.name for a, p in sheets.items()},
                         {"1950_11_005": "1950_11_005_DONE - Sheet1.csv", "1950_11_014": "1950_11_014 - x.csv"})
        with self.assertRaises(FileNotFoundError):
            build.find_sheets(self.tmp, ["1950_11_015"])
        (self.tmp / "1950_11_014 - y.csv").write_text("a\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Several sheets"):
            build.find_sheets(self.tmp, ["1950_11_014"])


class BuildTests(TempDirTestCase):
    def test_build_writes_gold_per_split_and_rumi_per_article(self):
        sheets = self.tmp / "sheets"
        sheets.mkdir()
        for article in ("1950_11_005", "1950_11_009"):
            write_sheet(sheets / f"{article}_DONE.csv", ["file_name", "rumi_sentence", "jawi_autotransliterated", ""],
                        done_rows())
        gold, rumi = self.tmp / "gold", self.tmp / "rumi"
        summary = build.build(sheets, {"validation": ["1950_11_005"], "test": ["1950_11_009"]}, gold, rumi)
        rows = [json.loads(line) for line in (gold / "test.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["article_id"] for r in rows], ["1950_11_009", "1950_11_009"])
        self.assertTrue((gold / "validation.jsonl").exists())
        self.assertEqual((rumi / "1950_11_009.txt").read_text(encoding="utf-8"), "ibu pada,\n\ndan itu\n\nini\n")
        self.assertEqual(summary["splits"]["test"]["per_article"]["1950_11_009"], {"sheet_rows": 4, "gold_rows": 2})
        self.assertEqual(summary["label_fixes"], {"⹁->،": 2})
        self.assertNotIn("ibu", json.dumps(summary))  # the summary carries no source text

    def test_separator_rows_are_dropped_but_number_rows_stay(self):
        sheets = self.tmp / "sheets"
        sheets.mkdir()
        rows = done_rows()[:2] + [
            ["s.pdf", "-----✳-----✳----- Kopi Pahit", "-----٣-٣------", "-----٣-٣------"],
            ["n.pdf", "2", "٢.", "٢."],
            ["d.pdf", "Kata - kata", "كات - كات", "كات - كات"],
        ]
        write_sheet(sheets / "1950_12_007_DONE.csv", ["file_name", "rumi_sentence", "jawi_autotransliterated",
                                                      "jawi_corrected"], rows)
        gold, rumi = self.tmp / "gold", self.tmp / "rumi"
        summary = build.build(sheets, {"test": ["1950_12_007"]}, gold, rumi)
        ids = [json.loads(line)["id"] for line in (gold / "test.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(ids, ["1950_12_007_r001", "1950_12_007_r002", "1950_12_007_r004", "1950_12_007_r005"])
        self.assertEqual(summary["splits"]["test"]["separator_rows"], ["1950_12_007_r003"])
        self.assertTrue(build.is_separator_row("----------١٩-١٩-١٩-١٩"))
        self.assertFalse(build.is_separator_row("٢."))
        self.assertFalse(build.is_separator_row("دان ------ ايت"))

    def test_refused_train_sheet_is_skipped_but_refused_test_sheet_stops(self):
        sheets = self.tmp / "sheets"
        sheets.mkdir()
        good = ["file_name", "rumi_sentence", "jawi_autotransliterated", ""]
        write_sheet(sheets / "1950_11_002.csv", good, done_rows())
        write_sheet(sheets / "1950_11_009.csv", ["file_name", "rumi_sentence", "jawi_autotransliterated"],
                    [[f"{i}.pdf", r, a] for i, (r, a) in enumerate(zip(RUMI, AUTO))])
        gold, rumi = self.tmp / "gold", self.tmp / "rumi"
        summary = build.build(sheets, {"train": ["1950_11_002", "1950_11_009"]}, gold, rumi)
        self.assertEqual(list(summary["refused"]), ["1950_11_009"])
        self.assertEqual(summary["splits"]["train"]["articles"], ["1950_11_002"])
        with self.assertRaisesRegex(ValueError, "_DONE sheet"):
            build.build(sheets, {"test": ["1950_11_009"]}, gold, rumi)

    def test_validation_articles_follow_the_training_split(self):
        pages = [{"article_id": a} for a in ("t1", "a", "b", "c", "d", "e", "f", "g", "h", "i")]
        with mock.patch("yolo_prefill.load_pages", return_value=(pages, {})):
            validation = build.validation_articles(self.tmp / "export.json", ["t1"])
        import trocr_dataset as td
        expected = sorted(a for a, s in td.split_articles({p["article_id"] for p in pages}, ["t1"]).items()
                          if s == "val")
        self.assertEqual(validation, expected)
        self.assertNotIn("t1", validation)


class MetricTests(TempDirTestCase):
    def test_cer(self):
        self.assertEqual(cer(["abxd", "ef"], ["abcd", "ef"]), round(1 / 6, 4))


class FakeNeural:
    def __init__(self, answers):
        self.answers = answers

    def romanise(self, jawi):
        return self.answers[jawi]


class FakeDictionary:
    def __init__(self, answers):
        self.answers = answers

    def romanise(self, jawi):
        return SimpleNamespace(text=self.answers[jawi], coverage=1.0)


ROWS = [
    {"id": "x_r001", "article_id": "x", "jawi_sentence": "j1", "rumi_sentence": "Ibu pada, masa."},
    {"id": "x_r002", "article_id": "x", "jawi_sentence": "j2", "rumi_sentence": "dan itu"},
    {"id": "y_r001", "article_id": "y", "jawi_sentence": "j3", "rumi_sentence": "kita semua"},
]
NEURAL = FakeNeural({"j1": "ibu pada\nmasa", "j2": "dan itu", "j3": "kata semuanya"})
DICTIONARY = FakeDictionary({"j1": "ibu pada masa", "j2": "dan ita", "j3": "kita semua"})


class EvaluationTests(TempDirTestCase):
    def scored(self):
        return evaluate.score_rows(evaluate.romanise_rows(ROWS, NEURAL, DICTIONARY))

    def test_rows_are_compared_after_normalisation(self):
        scored = self.scored()
        self.assertEqual([r["cer_a"] for r in scored], [0.0, 0.0, cer(["kata semuanya"], ["kita semua"])])
        self.assertEqual(scored[1]["cer_b"], cer(["dan ita"], ["dan itu"]))
        self.assertEqual(scored[0]["agreement"], 1.0)

    def test_threshold_report_and_choice(self):
        scored = self.scored()
        report = evaluate.threshold_report(scored, 0.9)
        # Agreements: 1.0, 6/7 (dan itu / dan ita), and y_r001 well below 0.9.
        self.assertEqual((report["flagged"], report["bad_rows"]), (2, 1))
        self.assertEqual((report["bad_recall"], report["bad_precision"]), (1.0, 0.5))
        # Method B is primary: only x_r002 ("dan ita") is bad.
        self.assertEqual(report["cer_primary_unflagged"], 0.0)
        self.assertEqual(report["youden_j"], 0.5)
        sweep = [evaluate.threshold_report(scored, t) for t in evaluate.THRESHOLDS]
        best = max(row["youden_j"] for row in sweep)
        self.assertEqual(evaluate.choose_threshold(sweep),
                         min(row["threshold"] for row in sweep if row["youden_j"] == best))

    def test_ties_go_to_the_lower_threshold_and_no_bad_rows_keeps_the_default(self):
        sweep = [{"threshold": 0.8, "youden_j": 0.6}, {"threshold": 0.75, "youden_j": 0.6},
                 {"threshold": 0.9, "youden_j": 0.2}]
        self.assertEqual(evaluate.choose_threshold(sweep), 0.75)
        self.assertEqual(evaluate.choose_threshold([{"threshold": 0.9, "youden_j": None}]),
                         evaluate.AGREEMENT_THRESHOLD)

    def test_validation_report_has_calibration_and_no_source_text(self):
        report = evaluate.evaluate("validation", ROWS, NEURAL, DICTIONARY)
        self.assertEqual([row["threshold"] for row in report["calibration"]["sweep"]],
                         [0.70, 0.75, 0.80, 0.85, 0.90, 0.95])
        self.assertIn(report["calibration"]["chosen_threshold"], evaluate.THRESHOLDS)
        self.assertEqual(set(report["per_article"]), {"x", "y"})
        text = json.dumps(report)
        for fragment in ("ibu", "semua", "dan it", "j1"):
            self.assertNotIn(fragment, text)

    def test_methods_report_cer_bleu_and_chrf(self):
        if importlib.util.find_spec("sacrebleu") is None:
            self.skipTest("sacrebleu not installed")
        report = evaluate.method_scores(self.scored())
        self.assertEqual(set(report["method_a"]), {"cer", "bleu", "chrf"})

    def test_calibration_split_reads_train_and_validation(self):
        gold, results = self.tmp / "gold", self.tmp / "results"
        gold.mkdir()
        (gold / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ROWS[:2]), encoding="utf-8")
        (gold / "validation.jsonl").write_text(json.dumps(ROWS[2]) + "\n", encoding="utf-8")
        with mock.patch("romanisation_agent.default_neural_romaniser", lambda: NEURAL), \
                mock.patch("romanisation_agent.default_dictionary", lambda: DICTIONARY), \
                mock.patch.object(evaluate, "romanisation_scores", lambda h, r: {"bleu": 0.0, "chrf": 0.0}), \
                mock.patch("builtins.print"):
            self.assertEqual(evaluate.main(["--split", "calibration", "--gold-dir", str(gold),
                                            "--results-dir", str(results)]), 0)
        report = json.loads((results / "calibration_metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(report["rows"], 3)
        self.assertIn("calibration", report)

    def test_test_split_needs_calibration_and_runs_once(self):
        gold, results = self.tmp / "gold", self.tmp / "results"
        gold.mkdir()
        (gold / "test.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ROWS), encoding="utf-8")
        args = ["--split", "test", "--gold-dir", str(gold), "--results-dir", str(results)]
        with self.assertRaises(SystemExit):
            evaluate.main(args)  # no calibration result yet

        results.mkdir()
        (results / "calibration_metrics.json").write_text(json.dumps({"calibration": {"chosen_threshold": 0.8}}),
                                                         encoding="utf-8")
        with mock.patch("romanisation_agent.default_neural_romaniser", lambda: NEURAL), \
                mock.patch("romanisation_agent.default_dictionary", lambda: DICTIONARY), \
                mock.patch("builtins.print"):
            self.assertEqual(evaluate.main(args), 0)
        report = json.loads((results / "test_metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(report["gate"]["threshold"], 0.8)
        self.assertNotIn("calibration", report)
        with self.assertRaises(SystemExit):
            evaluate.main(args)  # a second test run is refused
