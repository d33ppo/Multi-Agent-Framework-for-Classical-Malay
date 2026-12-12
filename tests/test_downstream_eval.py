"""
Tests for the downstream evaluation harness (scripts/eval_downstream.py) and the
scoring it adds to stage_metrics.py: passages, generation guards, blind rating sheets,
merging, the rubric report, normalised entity matching, empty-gold false positives,
bootstrap intervals and the end-to-end report. Every LLM call is the mock runtime;
gold rows, OCR predictions and references are synthetic files in a temporary folder.
"""

import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest import mock

import stage_metrics as sm
from llm_text_runtime import LLMTextRuntime
from tests.support import LIVE, TempDirTestCase, make_dictionary

import ocr_trocr

SCRIPTS = ocr_trocr.PROJECT_DIR / "scripts"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ev = load_script("eval_downstream")


def words(n, word="kata"):
    return " ".join([word] * n)


def gold_row(article, n, rumi_words, jawi="ايبو ڤد"):
    return {"id": f"{article}_r{n:03d}", "article_id": article, "jawi_sentence": jawi,
            "rumi_sentence": rumi_words}


class PassageTests(TempDirTestCase):
    def test_passage_rule(self):
        rows = [
            gold_row("A", 1, words(50)), gold_row("A", 2, words(50)),  # 100 words, next row would pass 150
            gold_row("A", 3, words(60)), gold_row("A", 4, words(200)),  # under 80, so the long row is added
            gold_row("A", 5, words(10)),  # an article's last passage may be short
            gold_row("B", 1, words(200)), gold_row("B", 2, words(10)),  # a long row alone closes at once
        ]
        passages = ev.build_passages(rows)
        self.assertEqual([p["row_ids"] for p in passages], [
            ["A_r001", "A_r002"], ["A_r003", "A_r004"], ["A_r005"], ["B_r001"], ["B_r002"],
        ])
        self.assertEqual([p["words"] for p in passages], [100, 260, 10, 200, 10])
        self.assertEqual([p["passage_id"] for p in passages], ["A_p01", "A_p02", "A_p03", "B_p01", "B_p02"])
        self.assertEqual(passages[0]["rumi"], words(50) + "\n\n" + words(50))

    def test_ocr_text_follows_page_and_reading_order(self):
        path = self.tmp / "pred.jsonl"
        pages = [
            {"article_id": "A", "page_index": 1, "pred": [{"order": 0, "text": "c"}]},
            {"article_id": "A", "page_index": 0, "pred": [{"order": 1, "text": "b"}, {"order": 0, "text": "a"},
                                                          {"order": 2, "text": "  "}]},
            {"article_id": "Z", "page_index": 0, "pred": [{"order": 0, "text": "other"}]},
        ]
        path.write_text("".join(json.dumps(p) + "\n" for p in pages), encoding="utf-8")
        self.assertEqual(ev.load_ocr_articles(path, ["A"]), {"A": "a\nb\nc"})
        with self.assertRaises(ValueError):
            ev.load_ocr_articles(path, ["A", "missing"])


class HarnessCase(TempDirTestCase):
    def setUp(self):
        super().setUp()
        self.gold = self.tmp / "gold"
        self.gold.mkdir()
        test_rows = [gold_row("T1", i, words(45, "rumah") + " Kuala Lumpur 1950.") for i in range(1, 6)]
        test_rows += [gold_row("T2", i, words(90, "orang")) for i in range(1, 3)]
        for split, rows in (("test", test_rows), ("validation", [gold_row("V1", 1, words(85))]),
                            ("train", [gold_row("R1", 1, words(85))])):
            (self.gold / ev.SPLIT_FILES[split]).write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        self.ocr = self.tmp / "pred.jsonl"
        self.ocr.write_text("".join(json.dumps({"article_id": a, "page_index": 0,
                                                "pred": [{"order": 0, "text": "ايبو ڤد"}]}) + "\n"
                                    for a in ("T1", "T2")), encoding="utf-8")
        self.runtime = LLMTextRuntime(provider="mock")

    def generate(self, split="test", **kwargs):
        kwargs.setdefault("out_dir", self.tmp / "runs" / split)
        return ev.generate(split, self.runtime, gold_dir=self.gold, ocr_predictions=self.ocr,
                           dictionary=make_dictionary(), **kwargs)


class GenerateTests(HarnessCase):
    def test_test_run_writes_every_output_with_provenance_and_manifest(self):
        result = self.generate()
        out = self.tmp / "runs" / "test"
        passages = ev.read_jsonl(out / "passages.jsonl")
        translations = ev.read_jsonl(out / "translations.jsonl")
        articles = ev.read_jsonl(out / "articles.jsonl")
        self.assertEqual(result["passages"], len(passages))
        self.assertEqual(len(translations), 2 * len(passages))  # C1 and C2 per passage
        self.assertEqual({(a["article_id"], a["condition"]) for a in articles},
                         {(a, c) for a in ("T1", "T2") for c in ("C1", "C2", "C3")})
        c2 = next(t for t in translations if t["condition"] == "C2")
        self.assertIn("ibu pada", c2["input"])  # Method B text, not the Jawi
        c1 = next(t for t in translations if t["condition"] == "C1")
        self.assertIn("rumah", c1["input"])
        provenance = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
        self.assertEqual(provenance["split"], "test")
        self.assertEqual(provenance["response_models"], [])  # the mock runtime calls no model
        self.assertIn("prompt_sha256", provenance)
        self.assertIsNotNone(provenance["ocr_predictions_sha256"])
        ev.verify_manifest(out)  # unchanged files pass

    def test_test_split_is_never_overwritten(self):
        self.generate()
        with self.assertRaises(SystemExit):
            self.generate(overwrite=True)

    def test_other_splits_need_overwrite_and_cannot_use_c3(self):
        self.generate("validation", conditions=("C1", "C2"))
        with self.assertRaises(SystemExit):
            self.generate("validation", conditions=("C1", "C2"))
        self.generate("validation", conditions=("C1", "C2"), overwrite=True)
        with self.assertRaises(SystemExit):
            self.generate("train", conditions=("C1", "C3"))

    def test_article_filter_and_no_passages(self):
        result = self.generate("test", conditions=("C1",), articles=["T2"], passages=False)
        self.assertEqual((result["passages"], result["articles"]), (0, 1))
        with self.assertRaises(ValueError):
            self.generate("validation", articles=["nope"], overwrite=True, conditions=("C1",))

    def test_live_test_run_needs_a_clean_checkout(self):
        live = SimpleNamespace(is_mock=False, model="m", mode="live", response_models=set())
        with mock.patch.object(ev, "run_provenance", return_value={"git_dirty": True}):
            with self.assertRaises(SystemExit):
                ev.generate("test", live, out_dir=self.tmp / "live", gold_dir=self.gold,
                            ocr_predictions=self.ocr, dictionary=make_dictionary())
        self.assertFalse((self.tmp / "live").exists())

    def test_a_changed_output_fails_the_manifest(self):
        self.generate()
        out = self.tmp / "runs" / "test"
        with open(out / "translations.jsonl", "a", encoding="utf-8") as handle:
            handle.write("{}\n")
        with self.assertRaises(SystemExit):
            ev.verify_manifest(out)


class SheetTests(HarnessCase):
    def setUp(self):
        super().setUp()
        self.generate()
        self.run_dir = self.tmp / "runs" / "test"
        self.result = ev.make_sheets(self.run_dir)
        self.sheets = self.run_dir / "sheets"
        record = json.loads((self.run_dir / "rating_key.json").read_text(encoding="utf-8"))
        self.raters, self.key = record["raters"], record["items"]

    def read(self, name):
        return ev._read_xlsx(self.sheets / name)

    def test_default_raters_are_not_the_developer(self):
        self.assertEqual(self.raters, ["zaba", "hasnoor"])
        self.assertEqual(sorted(p.name for p in self.sheets.iterdir()), [
            "hasnoor_rating.xlsx", "zaba_rating.xlsx"])  # one sheet per rater (amendment of 10 Dec 2026)

    def test_default_is_four_passages_about_ten_minutes(self):
        self.assertEqual((ev.RUBRIC_PASSAGES, ev.MINUTES_PER_ITEM), (4, 1.2))
        self.assertLessEqual(2 * ev.RUBRIC_PASSAGES * ev.MINUTES_PER_ITEM, 15)  # supervisor's limit

    def test_raters_must_be_two_different_primary_people(self):
        run_dir = self.tmp / "runs" / "other"
        for bad in (("zaba",), ("zaba", "zaba"), ("a", "b", "c"), ("Zaba", "b"), ("a b", "c")):
            with self.assertRaises(SystemExit):
                ev.make_sheets(run_dir, raters=bad)
        with self.assertRaises(SystemExit):  # a backup cannot share a primary rater's name
            ev.make_sheets(run_dir, raters=("a", "b"), backups=("a",))

    def test_sheets_are_blind_and_split_into_halves(self):
        passages = {v["passage_id"] for v in self.key.values()}
        first = self.read("zaba_rating.xlsx")
        self.assertEqual(len(first), 2 * len(passages))
        self.assertNotIn("condition", first[0])
        self.assertNotIn("passage_id", first[0])
        half = len(first) // 2
        for passage in passages:
            positions = [i for i, row in enumerate(first) if self.key[row["item_id"]]["passage_id"] == passage]
            self.assertEqual(len(positions), 2)
            self.assertTrue(positions[0] < half <= positions[1])  # different halves
            self.assertGreater(positions[1] - positions[0], 1)  # never next to each other

    def test_two_outputs_of_a_passage_are_never_adjacent_at_the_halfway_point(self):
        for seed in range(30):  # small runs make a clash at the halfway point likely for some seed
            run_dir = self.tmp / f"seed{seed}"
            ev.shutil.copytree(self.run_dir, run_dir, ignore=ev.shutil.ignore_patterns("sheets", "rating_key.json"))
            ev.make_sheets(run_dir, seed=seed, n_passages=2)
            key = json.loads((run_dir / "rating_key.json").read_text(encoding="utf-8"))["items"]
            order = [key[r["item_id"]]["passage_id"] for r in ev._read_xlsx(run_dir / "sheets" / "zaba_rating.xlsx")]
            self.assertTrue(all(a != b for a, b in zip(order, order[1:])), (seed, order))

    def test_both_raters_get_the_same_items_in_the_same_order(self):
        zaba = [r["item_id"] for r in self.read("zaba_rating.xlsx")]
        hasnoor = [r["item_id"] for r in self.read("hasnoor_rating.xlsx")]
        self.assertEqual(zaba, hasnoor)
        self.assertEqual(sorted(zaba), sorted(self.key))
        self.assertEqual(self.result["items_per_rater"], {"zaba": len(self.key), "hasnoor": len(self.key)})
        self.assertEqual(self.result["minutes_per_rater"], round(len(self.key) * ev.MINUTES_PER_ITEM, 1))

    def test_xlsx_has_one_score_and_one_tick(self):
        from openpyxl import load_workbook
        ws = load_workbook(self.sheets / "zaba_rating.xlsx").active
        headers = [c.value for c in ws[1]]
        # amendment of 12 Dec 2026: source, translation, one meaning score, one NAME tick
        self.assertEqual(headers, ["ID Item", "Teks Sumber (Rumi)", "Terjemahan", "Ketepatan Makna (1-5)",
                                   "Nama/Nombor/Tarikh Salah (NAME)", "Catatan"])
        lists = {dv.formula1: str(dv.sqref) for dv in ws.data_validations.dataValidation}
        last = ws.max_row
        self.assertEqual(lists['"1,2,3,4,5"'], f"D2:D{last}")
        self.assertEqual(lists['"TRUE,FALSE"'], f"E2:E{last}")
        self.assertIs(ws.cell(row=2, column=5).value, False)

    def test_reading_a_sheet_closes_the_file(self):
        # Windows cannot delete or move a file that is still open (WinError 32).
        import openpyxl
        opened = []
        real = openpyxl.load_workbook

        def spy(*args, **kwargs):
            opened.append(real(*args, **kwargs))
            return opened[-1]

        with mock.patch.object(openpyxl, "load_workbook", spy):
            self.read("zaba_rating.xlsx")
        self.assertEqual(len(opened), 1)
        self.assertIsNone(opened[0]._archive.fp)  # closed

    def test_sheets_are_made_once(self):
        with self.assertRaises(SystemExit):
            ev.make_sheets(self.run_dir)

    def fill(self, name, column, value, tags=None, rows=None):
        from openpyxl import load_workbook
        path = self.sheets / name
        wb = load_workbook(path)
        ws = wb.active
        headers = [c.value for c in ws[1]]
        for row in rows or range(2, ws.max_row + 1):
            ws.cell(row=row, column=headers.index(ev.HEADERS_MS[column]) + 1, value=value)
            for tag, tag_value in (tags or {}).items():
                ws.cell(row=row, column=headers.index(ev.HEADERS_MS[tag]) + 1, value=tag_value)
        wb.save(path)

    def test_merge_refuses_when_nothing_is_returned_then_writes_the_rubric(self):
        with self.assertRaises(SystemExit):
            ev.merge_ratings(self.run_dir)
        for rater in self.raters:
            self.fill(f"{rater}_rating.xlsx", "adequacy", 5.0, {"NAME": True})  # Excel may store 5.0
        result = ev.merge_ratings(self.run_dir)
        with open(self.run_dir / "rubric.csv", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(result["ratings"], len(rows))
        self.assertEqual((result["returned"], result["not_returned"]), (["zaba", "hasnoor"], []))
        self.assertEqual(list(rows[0]), ["item_id", "passage_id", "condition", "rater", "group", "adequacy", "NAME"])
        self.assertEqual({r["group"] for r in rows}, {"primary"})
        self.assertEqual({r["NAME"] for r in rows}, {"1"})
        report = sm.rubric_report(rows)
        self.assertEqual((report["criteria"], report["tags"]), (["adequacy"], ["NAME"]))
        self.assertNotIn("fluency", report["conditions"]["C1"])  # not rated, so absent, not zero
        self.assertEqual(report["conditions"]["C1"]["adequacy"]["mean"], 5)
        self.assertEqual(report["conditions"]["C1"]["tag_rates"], {"NAME": 1})
        self.assertEqual(report["agreement"]["raters"], ["hasnoor", "zaba"])
        targets = ev.targets_report(report, {}, {})
        self.assertIsNone(targets["translation_c1_mean_fluency"])  # not judged
        self.assertTrue(targets["translation_c1_mean_adequacy"])

    def test_a_blank_sheet_is_not_returned_but_a_partly_filled_one_stops_the_merge(self):
        self.fill("zaba_rating.xlsx", "adequacy", 4)
        result = ev.merge_ratings(self.run_dir)
        self.assertEqual((result["returned"], result["not_returned"]), (["zaba"], ["hasnoor"]))
        self.fill("hasnoor_rating.xlsx", "adequacy", 4, rows=[2])
        with self.assertRaises(SystemExit):
            ev.merge_ratings(self.run_dir)

    def test_merge_refuses_out_of_range(self):
        for rater in self.raters:
            self.fill(f"{rater}_rating.xlsx", "adequacy", 6)
        with self.assertRaises(SystemExit):
            ev.merge_ratings(self.run_dir)

    def test_merge_refuses_a_sheet_with_a_row_missing(self):
        from openpyxl import load_workbook
        for rater in self.raters:
            self.fill(f"{rater}_rating.xlsx", "adequacy", 4)
        path = self.sheets / "zaba_rating.xlsx"
        wb = load_workbook(path)
        wb.active.delete_rows(2)
        wb.save(path)
        with self.assertRaises(SystemExit):
            ev.merge_ratings(self.run_dir)

    def make_old_sheets(self):
        """Turn the sheets into the layout of 10 Dec 2026, with the header edited by hand on 12 Dec."""
        old_columns = ("item_id", "translation", "fluency", "source_rumi", "adequacy", *sm.RUBRIC_TAGS, "comment")
        rows = ev._sheet_rows(self.run_dir, self.key)
        for rater in self.raters:
            ev._write_xlsx(self.sheets / f"{rater}_rating.xlsx", old_columns, rows)
        from openpyxl import load_workbook
        path = self.sheets / "hasnoor_rating.xlsx"
        wb = load_workbook(path)
        wb.active.cell(row=1, column=4, value="Teks Sumber (Rumi Ground Truth)")
        wb.save(path)
        key_path = self.run_dir / "rating_key.json"
        record = json.loads(key_path.read_text(encoding="utf-8"))
        for field in ("design", "groups", "added"):
            record.pop(field)
        key_path.write_text(json.dumps(record), encoding="utf-8")
        return record

    def test_unrated_old_sheets_are_replaced_and_kept(self):
        old = self.make_old_sheets()
        result = ev.make_sheets(self.run_dir, replace_unrated=True, backups=("zaba2",))
        archive = Path(result["replaced_unrated_sheets"])
        self.assertTrue((archive / "rating_key.json").exists())
        self.assertEqual(sorted(p.name for p in (archive / "sheets").iterdir()),
                         ["hasnoor_rating.xlsx", "zaba_rating.xlsx"])
        record = json.loads((self.run_dir / "rating_key.json").read_text(encoding="utf-8"))
        self.assertEqual(record["items"], old["items"])  # the same items in the same order
        self.assertEqual(record["groups"], {"zaba": "primary", "hasnoor": "primary", "zaba2": "backup"})
        new = ev._read_xlsx(self.sheets / "zaba2_rating.xlsx")
        self.assertEqual(list(new[0]), list(ev.RATING_COLUMNS))  # the new layout
        self.assertEqual([r["item_id"] for r in new], sorted(old["items"]))

    def test_rated_old_sheets_are_never_replaced(self):
        self.make_old_sheets()
        self.fill("hasnoor_rating.xlsx", "fluency", 3, rows=[2])
        with self.assertRaises(SystemExit):
            ev.make_sheets(self.run_dir, replace_unrated=True)
        self.assertTrue((self.sheets / "hasnoor_rating.xlsx").exists())
        self.assertFalse((self.run_dir / "superseded_sheets").exists())

    def test_replacing_refuses_other_items(self):
        self.make_old_sheets()
        with self.assertRaises(SystemExit):
            ev.make_sheets(self.run_dir, replace_unrated=True, n_passages=1)

    def test_add_raters_gives_the_same_items_and_records_the_group(self):
        result = ev.add_raters(self.run_dir, ("friend1",), "peer")
        self.assertEqual(result["raters"]["friend1"], "peer")
        self.assertEqual([r["item_id"] for r in self.read("friend1_rating.xlsx")],
                         [r["item_id"] for r in self.read("zaba_rating.xlsx")])
        for bad in ((("friend1",), "peer"), (("zaba",), "backup"), (("x",), "primary")):
            with self.assertRaises(SystemExit):
                ev.add_raters(self.run_dir, *bad)


class RaterRuleTests(TempDirTestCase):
    GROUPS = {"zaba": "primary", "hasnoor": "primary", "zaba2": "backup", "friend1": "peer"}

    def test_primary_pair_and_backup(self):
        rule = ev.primary_raters
        self.assertEqual(rule(["hasnoor", "zaba", "zaba2", "friend1"], self.GROUPS), ["zaba", "hasnoor"])
        self.assertEqual(rule(["zaba", "zaba2", "friend1"], self.GROUPS), ["zaba", "zaba2"])  # backup steps in
        self.assertEqual(rule(["zaba", "friend1"], self.GROUPS), ["zaba"])  # a peer never steps in
        self.assertEqual(rule(["friend1"], self.GROUPS), [])

    def rows(self, raters):
        out = []
        for rater in raters:
            for n, (passage, condition) in enumerate([("p1", "C1"), ("p1", "C2"), ("p2", "C1"), ("p2", "C2")]):
                out.append({"item_id": f"T{n}", "passage_id": passage, "condition": condition, "rater": rater,
                            "group": self.GROUPS[rater], "adequacy": str(4 + (n + len(rater)) % 2), "NAME": "0"})
        return out

    def test_every_returned_sheet_is_reported(self):
        result = ev.rubric_by_rule(self.rows(["zaba", "zaba2", "hasnoor", "friend1"]), self.GROUPS)
        self.assertEqual(result["primary_raters"], ["zaba", "hasnoor"])
        self.assertEqual(result["agreement"]["raters"], ["hasnoor", "zaba"])
        self.assertEqual(result["all_experts"]["ratings"], 12)  # the backup's ratings are reported too
        self.assertEqual(result["peers_only"]["ratings"], 4)
        self.assertEqual(result["not_returned"], [])
        late = ev.rubric_by_rule(self.rows(["zaba", "zaba2", "friend1"]), self.GROUPS)
        self.assertEqual((late["primary_raters"], late["not_returned"], late["all_experts"]),
                         (["zaba", "zaba2"], ["hasnoor"], None))
        with self.assertRaises(SystemExit):
            ev.rubric_by_rule(self.rows(["friend1"]), self.GROUPS)


class PilotSheetTests(HarnessCase):
    def test_pilot_gives_both_raters_the_same_passages_and_refuses_test(self):
        self.generate()
        with self.assertRaises(SystemExit):
            ev.make_sheets(self.tmp / "runs" / "test", pilot=1)
        self.gold.joinpath("validation.jsonl").write_text("".join(
            json.dumps(gold_row(a, i, words(90))) + "\n" for a in ("V1", "V2") for i in (1, 2, 3)), encoding="utf-8")
        self.generate("validation", conditions=("C1", "C2"))
        run_dir = self.tmp / "runs" / "validation"
        result = ev.make_sheets(run_dir, raters=("ana", "ben"), pilot=2)
        self.assertEqual(result["items_per_rater"], {"ana": 4, "ben": 4})
        record = json.loads((run_dir / "rating_key.json").read_text(encoding="utf-8"))
        self.assertEqual((record["raters"], record["pilot"]), (["ana", "ben"], True))
        self.assertEqual(len({v["passage_id"] for v in record["items"].values()}), 2)


class PassageSelectionTests(TempDirTestCase):
    # The 35 test passages by article (mock run of 6 Dec 2026).
    COUNTS = {"1950_11_009": 8, "1950_11_013": 2, "1950_12_003": 7, "1950_12_007": 4, "1950_12_010": 12,
              "1950_12_014": 2}

    def passages(self):
        return {f"{a}_p{i:02d}": a for a, n in self.COUNTS.items() for i in range(1, n + 1)}

    def test_fifteen_of_thirty_five_by_largest_remainder(self):
        chosen = ev.select_rubric_passages(self.passages(), 15)
        self.assertEqual(len(chosen), 15)
        per_article = {a: sum(p.startswith(a) for p in chosen) for a in self.COUNTS}
        # exact shares 3.43, 0.86, 3.0, 1.71, 5.14, 0.86: floors 3,0,3,1,5,0, then +1 for 013, 014, 007
        self.assertEqual(per_article, {"1950_11_009": 3, "1950_11_013": 1, "1950_12_003": 3, "1950_12_007": 2,
                                       "1950_12_010": 5, "1950_12_014": 1})
        self.assertEqual(chosen, ev.select_rubric_passages(self.passages(), 15))  # fixed seed
        self.assertNotEqual(chosen, ev.select_rubric_passages(self.passages(), 15, seed=7))

    def test_all_passages_when_n_covers_them_and_n_must_be_positive(self):
        self.assertEqual(ev.select_rubric_passages(self.passages(), 40), sorted(self.passages()))
        with self.assertRaises(SystemExit):
            ev.select_rubric_passages(self.passages(), 0)


class ChosenPassageSheetTests(HarnessCase):
    def test_make_sheets_rates_only_the_chosen_passages(self):
        self.gold.joinpath("validation.jsonl").write_text("".join(
            json.dumps(gold_row(a, i, words(90))) + "\n" for a in ("V1", "V2") for i in (1, 2, 3, 4)),
            encoding="utf-8")
        self.generate("validation", conditions=("C1", "C2"))
        run_dir = self.tmp / "runs" / "validation"
        result = ev.make_sheets(run_dir, n_passages=4)
        self.assertEqual((result["passages"], result["items"]), (4, 8))
        self.assertEqual(result["passages_per_article"], {"V1": 2, "V2": 2})
        record = json.loads((run_dir / "rating_key.json").read_text(encoding="utf-8"))
        self.assertEqual(sorted({v["passage_id"] for v in record["items"].values()}), record["passages"])


class PilotOptionTests(TempDirTestCase):
    def run_sheets(self, *extra):
        with mock.patch.object(ev, "make_sheets", return_value={}) as made, \
                mock.patch("builtins.print"):
            ev.main(["sheets", "--run-dir", str(self.tmp), *extra])
        return made.call_args.kwargs

    def test_pilot_alone_means_one_passage(self):
        self.assertEqual(self.run_sheets("--pilot")["pilot"], 1)
        self.assertEqual(self.run_sheets("--pilot", "6")["pilot"], 6)
        self.assertIsNone(self.run_sheets()["pilot"])
        self.assertEqual(self.run_sheets()["n_passages"], 4)


class RubricReportTests(TempDirTestCase):
    def rows(self):
        def row(item, passage, condition, rater, adequacy, fluency, name=""):
            return {"item_id": item, "passage_id": passage, "condition": condition, "rater": rater,
                    "adequacy": str(adequacy), "fluency": str(fluency), "OMIT": "", "ADD": "0",
                    "NAME": name, "MEAN": "", "OLD": ""}
        return [
            row("T1", "p1", "C1", "zaba", 5, 5), row("T1", "p1", "C1", "hasnoor", 4, 5, "1"),
            row("T2", "p1", "C2", "zaba", 3, 4), row("T2", "p1", "C2", "hasnoor", 3, 2),
            row("T3", "p2", "C1", "zaba", 4, 4),
            row("T4", "p2", "C2", "zaba", 2, 3, "y"),
        ]

    def test_item_means_tags_agreement_and_paired_difference(self):
        report = sm.rubric_report(self.rows())
        c1 = report["conditions"]["C1"]
        self.assertEqual(c1["items"], 2)
        self.assertEqual(c1["adequacy"]["mean"], 4.25)  # items 4.5 and 4
        self.assertEqual(c1["share_adequacy_4_plus"], 1.0)
        self.assertEqual(c1["tag_rates"]["NAME"], 0.25)  # item T1 has 1 of 2 raters, T3 none
        agreement = report["agreement"]
        self.assertEqual(agreement["shared_items"], 2)
        self.assertEqual(agreement["adequacy"]["exact"], 0.5)
        self.assertEqual(agreement["adequacy"]["within_1"], 1.0)
        self.assertEqual(agreement["fluency"]["within_1"], 0.5)
        self.assertEqual(agreement["NAME"]["agreement"], 0.5)
        diff = report["c2_minus_c1"]
        self.assertEqual(diff["passages"], 2)
        self.assertEqual(diff["adequacy"]["mean"], -1.75)  # (3 - 4.5) and (2 - 4)

    def test_rejects_bad_ratings_and_tags(self):
        rows = self.rows()
        rows[0]["adequacy"] = "0"
        with self.assertRaises(ValueError):
            sm.rubric_report(rows)
        rows = self.rows()
        rows[0]["NAME"] = "maybe"
        with self.assertRaises(ValueError):
            sm.rubric_report(rows)

    def test_binary_kappa(self):
        self.assertEqual(sm.cohen_kappa_binary([1, 0, 1, 0], [1, 0, 1, 0]), 1.0)
        self.assertEqual(sm.cohen_kappa_binary([1, 1, 0, 0], [1, 0, 1, 0]), 0.0)
        self.assertIsNone(sm.cohen_kappa_binary([0, 0], [0, 0]))

    def test_rubric_cli_uses_the_report_when_conditions_are_present(self):
        path = self.tmp / "rubric.csv"
        with open(path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(self.rows()[0]))
            writer.writeheader()
            writer.writerows(self.rows())
        with mock.patch("builtins.print") as printed:
            self.assertEqual(sm.main(["rubric", str(path)]), 0)
        self.assertIn("c2_minus_c1", json.loads(printed.call_args[0][0]))


class BootstrapAndEntityTests(TempDirTestCase):
    def test_bootstrap_is_deterministic_and_needs_two_units(self):
        from statistics import mean
        self.assertIsNone(sm.bootstrap_ci([3], mean))
        self.assertEqual(sm.bootstrap_ci([2, 2, 2], mean), [2, 2])
        a = sm.bootstrap_ci([1, 2, 3, 4, 5], mean, resamples=500)
        self.assertEqual(a, sm.bootstrap_ci([1, 2, 3, 4, 5], mean, resamples=500))
        self.assertTrue(a[0] < 3 < a[1])

    def test_normalisation_rules(self):
        n = sm.normalise_entity
        self.assertEqual(n("Tuan Haji Abdul-Rahman"), "abdulrahman")
        self.assertEqual(n("Che' Gu Mat"), "gu mat")
        self.assertEqual(n("Chik Shamsuddin"), "cik syamsuddin")
        self.assertEqual(n("Dzulkifli"), "zulkifli")
        self.assertEqual(n("Raja Muda"), "raja muda")  # royal titles stay
        self.assertEqual(n("Haji"), "haji")  # a bare title keeps its word
        self.assertEqual(n("tahun 1950", "dates"), "1950")
        self.assertEqual(n("tahun 1950"), "tahun 1950")  # only for dates

    def test_normalised_match_and_empty_gold_false_positives(self):
        preds = [{"people": ["Haji Chik"], "places": [], "dates": ["1951"], "organizations": []}]
        golds = [{"people": ["Cik"], "places": ["Mesir"], "dates": [], "organizations": []}]
        strict = sm.entity_f1(preds, golds)
        normalised = sm.entity_f1(preds, golds, normalised=True)
        self.assertEqual(strict["micro"]["overall"]["f1"], 0.0)
        self.assertEqual(normalised["micro"]["overall"]["recall"], 0.5)  # Cik found, Mesir missed
        self.assertEqual(normalised["micro"]["overall"]["precision"], 1.0)  # the date is n/a here
        with_fp = normalised["micro_empty_gold_fp"]["overall"]
        self.assertEqual((with_fp["precision"], with_fp["empty_gold_predictions"]), (0.5, 1))  # counted now
        self.assertEqual(normalised["micro_empty_gold_fp"]["per_field"]["dates"]["precision"], 0.0)

    def test_preservation(self):
        kept = ev.preservation("Pada tahun 1950 Tuan Haji Chik pergi ke Kuala Lumpur.",
                               "Pada tahun 1950, Tuan Haji Cik pergi ke Kuala Lumpur.")
        self.assertEqual((kept["numbers"], kept["numbers_kept"]), (1, 1))
        self.assertEqual(kept["names"], kept["names_kept"])
        lost = ev.preservation("Ia tiba 1950 di Kuala Lumpur.", "Ia tiba 1951 di sana.")
        self.assertEqual((lost["numbers_kept"], lost["names_kept"]), (0, 0))


# The summary report scores ROUGE with rouge-score (in requirements.txt). Without it the two
# report tests that score summaries are skipped with that reason instead of failing.
HAS_ROUGE = importlib.util.find_spec("rouge_score") is not None


class ReportTests(HarnessCase):
    def write_reference(self, article, summary, **entities):
        folder = self.tmp / sm.REFERENCES_DIR
        folder.mkdir(parents=True, exist_ok=True)
        data = {"article_id": article, "summary": summary,
                **{f: entities.get(f, []) for f in ("people", "places", "dates", "organizations")}}
        path = folder / f"{article}.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def lock(self, paths):
        hash_file = self.tmp / sm.REFERENCES_HASH_FILE
        hash_file.parent.mkdir(parents=True, exist_ok=True)
        hash_file.write_text("".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(self.tmp).as_posix()}\n" for p in paths),
            encoding="utf-8")

    @unittest.skipUnless(HAS_ROUGE, "rouge-score not installed (pip install -r requirements.txt); summary scoring needs it")
    def test_report_scores_locked_references_and_targets(self):
        self.generate()
        run_dir = self.tmp / "runs" / "test"
        refs = [self.write_reference("T1", "Ringkasan tentang rumah di Kuala Lumpur.", places=["Kuala Lumpur"]),
                self.write_reference("T2", "Ringkasan tentang orang.")]
        self.lock(refs)
        result = ev.report([run_dir], root=self.tmp)
        self.assertEqual(result["references_used"], ["T1", "T2"])
        block = result["by_split"]["test"]
        self.assertEqual(set(block["summary"]), {"C1", "C2", "C3"})
        self.assertIn("lead3", block["summary"]["C1"])
        self.assertIn("primary_strict_micro_f1_empty_gold_fp", block["entities"]["C1"])
        self.assertEqual(block["rubric"], "not rated yet (run merge after both raters finish)")
        self.assertIn("propagation_chrf_c2_vs_c1", block["translation_checks"])
        self.assertEqual(result["pre_registered_targets"]["judged_on"], "test")
        self.assertIn("entities_c1_strict_micro_f1", result["pre_registered_targets"])
        self.assertNotIn("all_runs", result)

    @unittest.skipUnless(HAS_ROUGE, "rouge-score not installed (pip install -r requirements.txt); summary scoring needs it")
    def test_report_keeps_splits_apart_and_judges_targets_on_test(self):
        self.generate()
        self.generate("train", conditions=("C1", "C2"), passages=False)
        refs = [self.write_reference(a, "Ringkasan tentang orang.") for a in ("T1", "T2", "R1")]
        self.lock(refs)
        result = ev.report([self.tmp / "runs" / "train", self.tmp / "runs" / "test"], root=self.tmp)
        self.assertEqual(result["by_split"]["train"]["summary"]["C1"]["articles"], 1)
        self.assertEqual(result["by_split"]["test"]["summary"]["C1"]["articles"], 2)
        self.assertEqual(result["all_runs"]["summary"]["C1"]["articles"], 3)
        self.assertEqual(result["by_split"]["train"]["rubric"], "no rubric passages")
        self.assertEqual(result["pre_registered_targets"]["judged_on"], "test")

    def test_report_refuses_changed_references(self):
        self.generate()
        ref = self.write_reference("T1", "Asal.")
        self.lock([ref])
        ref.write_text(json.dumps({"article_id": "T1", "summary": "Diubah."}), encoding="utf-8")
        with self.assertRaises(sm.ReferenceHashError):
            ev.report([self.tmp / "runs" / "test"], root=self.tmp)


class ResponseModelTests(TempDirTestCase):
    def test_runtime_records_the_model_that_answered(self):
        import os
        os.environ.update(LIVE)  # restored by EnvTestCase
        runtime = LLMTextRuntime(provider="auto")
        reply = SimpleNamespace(content="Teks.", response_metadata={"model_name": "google/gemini-3.8-flash-preview",
                                                                   "finish_reason": "stop"})
        chat = SimpleNamespace(invoke=lambda *a, **k: reply)
        with mock.patch.object(runtime, "_chat_model", return_value=chat):
            self.assertEqual(runtime.generate_text(system_prompt="s", user_prompt="u"), "Teks.")
        self.assertEqual(runtime.response_models, {"google/gemini-3.8-flash-preview"})


# ── Fail loud (7 Dec 2026): preflight model check and no saved fallbacks ──────────

from llm_config import DEFAULT_MODEL  # noqa: E402
from tests.support import FakeNeural, FakeResponse, fake_openrouter  # noqa: E402


class ModelResponse(FakeResponse):
    """An OpenRouter response that names the model that answered."""

    def __init__(self, text, model, status_code=200):
        super().__init__(text, status_code)
        self.model = model

    def json(self):
        return {**super().json(), "model": self.model}


def agent_of(request_json):
    """Which call this is, told apart the way fake_openrouter does it."""
    first = request_json["messages"][0]
    if first["role"] != "system":
        return "preflight"
    if "translator" in first["content"]:
        return "translation"
    return "summary" if "summarise" in first["content"] else "knowledge"


def answering_as(model, fail=None):
    """fake_openrouter, answering as `model`; `fail` maps an agent name to the response it gets instead."""
    def responder(url, **kwargs):
        agent = agent_of(kwargs["json"])
        if agent in (fail or {}):
            return fail[agent]
        if agent == "preflight":
            return ModelResponse("OK", model)
        return ModelResponse(fake_openrouter(url, **kwargs).text, model)
    return responder


class LiveHarnessCase(HarnessCase):
    """Faked OpenRouter, no backoff wait, and a clean checkout, for live-runtime runs."""

    def setUp(self):
        super().setUp()
        self.patch("fault_handler._sleep", lambda _seconds: None)  # retries without the backoff wait
        # A live test run needs a clean checkout; the working tree under test is not one.
        self.patch("llm_config.git_commit", lambda: {"git_commit": "0" * 40, "git_dirty": False})

    def live_runtime(self):
        import os
        os.environ.update(LIVE)
        return LLMTextRuntime(provider="auto")

    def generate_live(self, runtime, split="validation", **kwargs):
        kwargs.setdefault("out_dir", self.tmp / "runs" / split)
        return ev.generate(split, runtime, gold_dir=self.gold, ocr_predictions=self.ocr,
                           dictionary=make_dictionary(), neural=FakeNeural(),
                           conditions=kwargs.pop("conditions", ("C1", "C2")), **kwargs)

    def abort_log(self):
        path = self.tmp / "runs" / ev.ABORT_LOG
        return ev.read_jsonl(path) if path.exists() else []


class FailLoudTests(LiveHarnessCase):
    def test_live_run_checks_the_model_first_and_records_it(self):
        self.answer_with(answering_as(DEFAULT_MODEL))
        result = self.generate_live(self.live_runtime())
        out = self.tmp / "runs" / "validation"
        provenance = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
        self.assertEqual(provenance["preflight_response_model"], DEFAULT_MODEL)
        self.assertEqual(provenance["response_models"], [DEFAULT_MODEL])
        self.assertEqual(result["preflight_response_model"], DEFAULT_MODEL)
        preflight = self.post.call_args_list[0].kwargs["json"]
        self.assertEqual(preflight["messages"], [{"role": "user", "content": "Reply with the word OK."}])
        self.assertEqual(preflight["model"], DEFAULT_MODEL)
        ev.verify_manifest(out)

    def test_preflight_mismatch_stops_before_anything_is_generated(self):
        self.answer_with(answering_as("google/gemini-3.8-flash-preview"))
        with self.assertRaises(ev.ModelCheckError) as caught:
            self.generate_live(self.live_runtime(), split="test", conditions=("C1",))
        self.assertIn("google/gemini-3.8-flash-preview", str(caught.exception.code))
        self.assertEqual(self.post.call_count, 1)  # the preflight request only
        self.assertFalse((self.tmp / "runs" / "test").exists())

    def test_preflight_error_stops_the_run(self):
        self.answer_with(lambda url, **kw: ModelResponse("gone", DEFAULT_MODEL, status_code=404))
        with self.assertRaises(ev.ModelCheckError) as caught:
            self.generate_live(self.live_runtime())
        self.assertIn("404", str(caught.exception.code))
        self.assertFalse((self.tmp / "runs" / "validation").exists())

    def test_only_the_pinned_model_may_run_an_evaluation(self):
        import os
        os.environ["OPENROUTER_MODEL"] = "anthropic/claude-sonnet-4.6"
        runtime = self.live_runtime()
        with self.assertRaises(ev.ModelCheckError):
            self.generate_live(runtime)
        self.assertEqual(self.post.call_count, 0)  # refused before any request

    def test_a_failed_passage_translation_stops_and_leaves_no_run_folder(self):
        self.answer_with(answering_as(DEFAULT_MODEL, fail={"translation": ModelResponse("", DEFAULT_MODEL)}))
        with self.assertRaises(ev.IncompleteStageError) as caught:
            self.generate_live(self.live_runtime(), split="test", conditions=("C1", "C2"))
        error = caught.exception
        self.assertEqual(error.stage, "translation")
        self.assertEqual(error.where, "passage T1_p01, condition C1")
        self.assertIn("passage T1_p01", str(error.code))
        self.assertFalse((self.tmp / "runs" / "test").exists())
        log = self.abort_log()
        self.assertEqual([(e["split"], e["stage"], e["where"]) for e in log],
                         [("test", "translation", "passage T1_p01, condition C1")])
        # Stopped at the first failure: the preflight plus three translation attempts (two retries).
        self.assertEqual(self.post.call_count, 1 + 3)

    def test_a_failed_summary_stops_the_article_run(self):
        self.answer_with(answering_as(DEFAULT_MODEL, fail={"summary": ModelResponse("down", DEFAULT_MODEL, 500)}))
        with self.assertRaises(ev.IncompleteStageError) as caught:
            self.generate_live(self.live_runtime(), split="test", conditions=("C1",), passages=False)
        self.assertEqual((caught.exception.stage, caught.exception.where), ("summary", "article T1, condition C1"))
        self.assertFalse((self.tmp / "runs" / "test").exists())

    def test_a_failed_knowledge_stage_stops_the_jawi_pipeline(self):
        self.answer_with(answering_as(DEFAULT_MODEL, fail={"knowledge": ModelResponse("not json", DEFAULT_MODEL)}))
        with self.assertRaises(ev.IncompleteStageError) as caught:
            self.generate_live(self.live_runtime(), split="test", conditions=("C2",), passages=False)
        self.assertEqual((caught.exception.stage, caught.exception.where), ("knowledge", "article T1, condition C2"))
        self.assertFalse((self.tmp / "runs" / "test").exists())

    def test_a_failed_method_b_never_passes_jawi_to_translation(self):
        class Broken:
            def romanise(self, _text):
                raise FileNotFoundError("lookup table missing")

        with self.assertRaises(ev.IncompleteStageError) as caught:
            ev.generate("test", self.runtime, out_dir=self.tmp / "runs" / "test", gold_dir=self.gold,
                        ocr_predictions=self.ocr, dictionary=Broken(), conditions=("C1", "C2"))
        self.assertEqual(caught.exception.stage, "romanisation_method_b")
        self.assertEqual(caught.exception.where, "passage T1_p01, condition C2")
        self.assertFalse((self.tmp / "runs" / "test").exists())

    def test_a_failed_method_a_stops_the_jawi_pipeline(self):
        class BrokenNeural:
            def romanise(self, _text):
                raise RuntimeError("model not loaded")

        with self.assertRaises(ev.IncompleteStageError) as caught:
            ev.generate("test", self.runtime, out_dir=self.tmp / "runs" / "test", gold_dir=self.gold,
                        ocr_predictions=self.ocr, dictionary=make_dictionary(), neural=BrokenNeural(),
                        conditions=("C2",), passages=False)
        self.assertEqual(caught.exception.stage, "romanisation_method_a")
        self.assertFalse((self.tmp / "runs" / "test").exists())

    def test_a_crash_while_writing_deletes_the_partial_folder(self):
        real = ev.write_jsonl
        calls = []

        def write_then_fail(path, rows):
            calls.append(path.name)
            if len(calls) == 2:
                raise OSError("disk full")
            real(path, rows)

        with mock.patch.object(ev, "write_jsonl", write_then_fail):
            with self.assertRaises(OSError):
                self.generate()
        self.assertEqual(calls, ["passages.jsonl", "translations.jsonl"])  # one file was written, then the crash
        self.assertFalse((self.tmp / "runs" / "test").exists())
        self.assertEqual(self.abort_log(), [])  # only stopped stages are logged

    def test_a_stopped_overwrite_keeps_the_earlier_validation_run(self):
        self.generate("validation", conditions=("C1", "C2"))
        out = self.tmp / "runs" / "validation"
        before = (out / "manifest.sha256").read_text(encoding="utf-8")
        with mock.patch("translation_agent._mock_translation", return_value=""):
            with self.assertRaises(ev.IncompleteStageError):
                self.generate("validation", conditions=("C1", "C2"), overwrite=True)
        self.assertEqual((out / "manifest.sha256").read_text(encoding="utf-8"), before)
        ev.verify_manifest(out)

    def test_a_call_answered_by_another_model_is_not_saved(self):
        self.answer_with(answering_as(DEFAULT_MODEL))
        runtime = self.live_runtime()
        real = ev.run_article_c1

        def drifting(rumi, rt, where):
            result = real(rumi, rt, where)
            rt.response_models.add("google/gemini-3.8-flash-preview")
            return result

        with mock.patch.object(ev, "run_article_c1", drifting):
            with self.assertRaises(ev.ModelCheckError):
                self.generate_live(runtime, conditions=("C1",), passages=False)
        self.assertFalse((self.tmp / "runs" / "validation").exists())

    def test_cli_exits_with_the_stage_and_passage(self):
        with mock.patch.object(ev, "generate", side_effect=ev.IncompleteStageError(
                "translation", "passage T1_p01, condition C1", "failed_exception (boom)")):
            with self.assertRaises(SystemExit) as caught:
                ev.main(["generate", "--split", "test", "--provider", "mock"])
        self.assertIn("Stage 'translation' did not complete for passage T1_p01, condition C1", caught.exception.code)


class CheckModelTests(TempDirTestCase):
    def test_check_model_reads_the_answering_model_and_ignores_the_text(self):
        import os
        os.environ.update(LIVE)
        runtime = LLMTextRuntime(provider="auto")
        reply = SimpleNamespace(content="", response_metadata={"model_name": DEFAULT_MODEL, "finish_reason": "length"})
        chat = SimpleNamespace(invoke=lambda *a, **k: reply)
        with mock.patch.object(runtime, "_chat_model", return_value=chat):
            self.assertEqual(runtime.check_model(), DEFAULT_MODEL)
        self.assertEqual(runtime.response_models, set())  # generation calls only

    def test_mock_runtime_has_no_model_to_check(self):
        with self.assertRaises(RuntimeError):
            LLMTextRuntime(provider="mock").check_model()

    def test_default_model_is_versioned_not_an_alias(self):
        self.assertEqual(DEFAULT_MODEL, "google/gemini-3.8-flash")
        self.assertNotIn("latest", DEFAULT_MODEL)
        self.assertFalse(DEFAULT_MODEL.startswith("~"))


# ── Method B on test, measured once (QATD amendment of 10 Dec 2026) ──────────


class MethodBTestScoreTests(LiveHarnessCase):
    """Row-level Method B scores written with C2, compared with the locked v2 result on test."""

    def rows(self):
        # make_dictionary() turns "ايبو ڤد" into "ibu pada" (8 characters after normalisation).
        return [gold_row("T1", 1, "Ibu pada."), gold_row("T1", 2, "ibu pad"),
                gold_row("T2", 1, "ibu padi")]

    def locked_file(self, per_row, cer=0.1506):
        path = self.tmp / "locked_test_metrics.json"
        path.write_text(json.dumps({"created_at": "2026-12-04T00:00:00+00:00",
                                    "method_b": {"cer": cer}, "per_row": per_row}), encoding="utf-8")
        return path

    def test_scores_match_eval_romanisation_exactly(self):
        er = load_script("eval_romanisation")
        rows = self.rows()
        ours = ev.method_b_row_scores(rows, make_dictionary(), "validation")
        theirs = er.evaluate("validation", rows, FakeNeural(), make_dictionary())
        for key in ("cer", "bleu", "chrf"):
            self.assertEqual(ours["method_b"][key], theirs["method_b"][key])
        self.assertEqual([r["cer_b"] for r in ours["per_row"]], [r["cer_b"] for r in theirs["per_row"]])
        self.assertEqual(ours["per_article"]["T1"]["cer"], theirs["per_article"]["T1"]["method_b"]["cer"])
        # "ibu pada" against "ibu pada", "ibu pad" and "ibu padi": 0 + 1 + 1 edits over 8 + 7 + 8 characters.
        self.assertEqual(ours["method_b"]["cer"], round(2 / 23, 4))
        self.assertNotIn("locked_comparison", ours)  # only the test split is compared with the locked run

    def test_no_text_is_saved(self):
        report = ev.method_b_row_scores(self.rows(), make_dictionary(), "validation")
        self.assertEqual(set(report["per_row"][0]), {"id", "article_id", "ref_chars", "cer_b", "method_b_coverage"})
        self.assertNotIn("ibu", json.dumps(report))

    def test_locked_comparison_uses_the_rows_both_runs_share(self):
        locked = self.locked_file([
            {"id": "T1_r001", "ref_chars": 8, "cer_b": 0.5},     # 4 edits
            {"id": "T1_r002", "ref_chars": 7, "cer_b": 0.1429},  # 1 edit
            {"id": "T2_r001", "ref_chars": 8, "cer_b": 0.25},    # 2 edits
            {"id": "SEP_r020", "ref_chars": 4, "cer_b": 1.0},    # dropped from the gold set since
        ])
        report = ev.method_b_row_scores(self.rows(), make_dictionary(), "test", locked_path=locked)
        comparison = report["locked_comparison"]
        self.assertTrue(comparison["available"])
        self.assertEqual(comparison["locked_method_b_cer"], 0.1506)
        self.assertEqual((comparison["locked_rows"], comparison["shared_rows"]), (4, 3))
        self.assertEqual(comparison["rows_only_in_locked"], ["SEP_r020"])
        self.assertEqual(comparison["rows_only_in_this_run"], [])
        self.assertEqual(comparison["locked_method_b_cer_on_shared_rows"], round(7 / 23, 4))
        self.assertEqual(comparison["new_method_b_cer_on_shared_rows"], round(2 / 23, 4))
        self.assertEqual(comparison["new_method_b_cer"], report["method_b"]["cer"])
        self.assertIn("official", comparison["status"])

    def test_missing_locked_file_is_reported_not_guessed(self):
        report = ev.method_b_row_scores(self.rows(), make_dictionary(), "test", locked_path=self.tmp / "none.json")
        self.assertEqual(report["locked_comparison"]["available"], False)

    def test_a_row_method_b_cannot_romanise_stops_the_run(self):
        class Broken:
            def romanise(self, _text):
                raise FileNotFoundError("lookup table missing")

        with self.assertRaises(ev.IncompleteStageError) as caught:
            ev.method_b_row_scores(self.rows(), Broken(), "test")
        self.assertEqual((caught.exception.stage, caught.exception.where), ("romanisation_method_b", "row T1_r001"))

    def test_mock_test_run_writes_the_scores_in_the_manifest_and_does_not_copy(self):
        copy = self.tmp / "results" / "test_method_b_metrics.json"
        with mock.patch.object(ev, "ROMANISATION_TEST_COPY", copy):
            result = self.generate()
        out = self.tmp / "runs" / "test"
        scores = json.loads((out / ev.ROMANISATION_FILE).read_text(encoding="utf-8"))
        self.assertEqual(scores["split"], "test")
        self.assertEqual(scores["rows"], 7)
        self.assertIn("locked_comparison", scores)
        self.assertEqual(result["method_b_row_cer"], scores["method_b"]["cer"])
        self.assertIn(ev.ROMANISATION_FILE, (out / "manifest.sha256").read_text(encoding="utf-8"))
        ev.verify_manifest(out)
        with open(out / ev.ROMANISATION_FILE, "a", encoding="utf-8") as handle:
            handle.write(" ")
        with self.assertRaises(SystemExit):
            ev.verify_manifest(out)
        self.assertFalse(copy.exists())  # only a live test run is copied for the thesis record

    def test_no_c2_means_no_scores(self):
        result = self.generate("test", conditions=("C1",), passages=False)
        self.assertNotIn("method_b_row_cer", result)
        self.assertFalse((self.tmp / "runs" / "test" / ev.ROMANISATION_FILE).exists())

    def test_live_test_run_copies_the_scores_once_and_never_overwrites(self):
        self.answer_with(answering_as(DEFAULT_MODEL))
        copy = self.tmp / "results" / "v4" / "test_method_b_metrics.json"
        with mock.patch.object(ev, "ROMANISATION_TEST_COPY", copy):
            result = self.generate_live(self.live_runtime(), split="test", conditions=("C2",), passages=False)
        out = self.tmp / "runs" / "test"
        self.assertEqual(result["method_b_copy"], str(copy))
        self.assertEqual(copy.read_bytes(), (out / ev.ROMANISATION_FILE).read_bytes())
        copy.write_text("{}", encoding="utf-8")
        self.assertTrue(ev._copy_test_romanisation(out, copy).startswith("not copied"))
        self.assertEqual(copy.read_text(encoding="utf-8"), "{}")
