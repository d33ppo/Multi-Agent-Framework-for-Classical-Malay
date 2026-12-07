"""
Tests for the Method B English-word filter (word classes and the Malay rescue).
Small hand-made tables only: no lookup file, no wordfreq, no network.
"""

import json
import tempfile
import unittest
from pathlib import Path

from jawi_dictionary import (
    JawiRumiDictionary,
    _within_one_edit,
    classify_candidates,
    load_malay_vocab,
)

# Shapes of the real errors found on the validation C2 inputs on 7 Dec 2026.
ENTRIES = {
    "سوات": {"suit": 13, "swat": 4},  # Qalam spelling of suatu, no final waw
    "سواتو": {"suatu": 252},
    "سڤرت": {"sparte": 2},  # reached from Qalam سفرت (seperti) only by the fa-to-pa rewrite
    "سڤرتي": {"seperti": 2325},
    "اند": {"and": 1387},  # only reachable through the skeleton of انديا
    "اينديا": {"india": 488},
    "سبتلي": {"subtly": 2},  # skeleton guess with no Malay word nearby
    "ترومن": {"truman": 1},  # proper noun, exact match
    "رياض": {"riyadh": 12},  # proper noun that the word classes call English
    "ايبو": {"ibu": 500},
}
MALAY = {"suatu", "seperti", "india", "ibu"}
ENGLISH = {"suit", "and", "subtly", "riyadh"}


def classed() -> JawiRumiDictionary:
    return JawiRumiDictionary(ENTRIES, malay=MALAY, english=ENGLISH)


class OneEditTests(unittest.TestCase):
    def test_insert_delete_substitute_and_more(self):
        self.assertTrue(_within_one_edit("سوات", "سواتو"))
        self.assertTrue(_within_one_edit("سواتو", "سوات"))
        self.assertTrue(_within_one_edit("سفرت", "سڤرت"))
        self.assertTrue(_within_one_edit("ايبو", "ايبو"))
        self.assertFalse(_within_one_edit("سفرت", "سڤرتي"))
        self.assertFalse(_within_one_edit("اب", "ابجد"))


class TempDir(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)


class WordClassTests(TempDir):
    def test_classify_uses_vocab_then_frequency(self):
        freq = {("suit", "en"): 4.7, ("suit", "ms"): 4.0, ("radio", "en"): 5.0, ("radio", "ms"): 5.04,
                ("sebotol", "ms"): 3.8, ("rare", "en"): 2.0, ("type", "en"): 5.3, ("type", "ms"): 4.8}
        entries = {"a": {"suit": 1, "radio": 1}, "b": {"sebotol": 1, "rare": 1, "type": 1, "qalam": 1}}
        classes = classify_candidates(entries, {"qalam", "type"}, zipf=lambda w, lang: freq.get((w, lang), 0.0))
        self.assertEqual(classes["malay"], ["qalam", "radio", "sebotol", "type"])  # vocab beats frequency
        self.assertEqual(classes["english"], ["suit"])  # rare: too uncommon in English to count

    def test_vocab_reads_train_and_refuses_evaluation_splits(self):
        train = self.tmp / "train.jsonl"
        train.write_text(json.dumps({"rumi_sentence": "Ibu-bapa pergi, ke Qalam."}) + "\n", encoding="utf-8")
        self.assertEqual(load_malay_vocab(train), {"ibu-bapa", "ibu", "bapa", "pergi", "ke", "qalam"})
        for name in ("validation.jsonl", "test.jsonl"):
            path = self.tmp / name
            path.write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_malay_vocab(path)


class EnglishFilterLookupTests(TempDir):
    def test_english_exact_match_gives_way_to_malay_one_letter_away(self):
        result = classed().lookup_word("سوات")
        self.assertEqual((result.rumi, result.status, result.rule), ("suatu", "ambiguous", "malay_rescue"))

    def test_old_spelling_only_foreign_word_gives_way_to_malay(self):
        self.assertEqual(classed().lookup_word("سفرت").rumi, "seperti")

    def test_skeleton_english_guess_gives_way_to_malay(self):
        self.assertEqual(classed().lookup_word("انديا").rumi, "india")

    def test_skeleton_english_guess_without_malay_alternative_is_unknown(self):
        output = classed().romanise("سبوتل ايبو")
        self.assertEqual(output.text, "⟦سبوتل⟧ ibu")
        self.assertEqual(output.unknown_words[0].jawi, "سبوتل")

    def test_proper_nouns_from_exact_matches_are_kept(self):
        self.assertEqual(classed().lookup_word("ترومن").rumi, "truman")  # neither class
        self.assertEqual(classed().lookup_word("رياض").rumi, "riyadh")  # English, but no Malay alternative

    def test_without_word_classes_lookup_is_unchanged(self):
        plain = JawiRumiDictionary(ENTRIES)
        self.assertEqual(plain.lookup_word("سوات").rumi, "suit")
        self.assertEqual(plain.lookup_word("سبوتل").rumi, "subtly")

    def test_load_reads_word_classes_and_accepts_old_files(self):
        path = self.tmp / "lookup.json"
        path.write_text(json.dumps({"entries": ENTRIES, "word_classes": {
            "malay": sorted(MALAY), "english": sorted(ENGLISH)}}, ensure_ascii=False), encoding="utf-8")
        self.assertEqual(JawiRumiDictionary.load(path).lookup_word("سوات").rumi, "suatu")
        path.write_text(json.dumps({"entries": ENTRIES}, ensure_ascii=False), encoding="utf-8")
        with self.assertLogs("jawi_dictionary", level="WARNING"):
            self.assertEqual(JawiRumiDictionary.load(path).lookup_word("سوات").rumi, "suit")


if __name__ == "__main__":
    unittest.main()
