"""
Tests for the Jawi check before the paid AI stages (input_check.py) and the default page limit.

Upload tests reuse test_upload_jobs.py: fixture OCR, fake OpenRouter (any request to it is counted),
and a tiny dictionary that knows "ايبو" (ibu) and "ڤد" (pada).
"""

import os
import unittest

from input_check import NOT_JAWI_ERROR, check_jawi_text
from tests.support import EnvTestCase, make_pdf
from tests.test_upload_jobs import PAGE_1, PAGE_2, UploadTestCase

ENGLISH = "The quick brown fox jumps over the lazy dog. Annual report of the library, 1999."
# Jawi letters that form no Malay word, as the Jawi-trained TrOCR may write for an English page.
JAWI_NOISE = "ثخذ ضظغ ثصذ ظضخ غثذ صضظ خذث ضغص ذظث"


class CheckTests(EnvTestCase):
    def test_real_jawi_passes(self):
        result = check_jawi_text(f"{PAGE_1} {PAGE_2}", coverage=lambda text: 1.0)
        self.assertTrue(result["passed"])
        self.assertEqual(result["dictionary_coverage"], 1.0)
        self.assertGreaterEqual(result["jawi_letter_share"], 0.99)

    def test_latin_text_fails_on_the_share_of_jawi_letters(self):
        result = check_jawi_text(f"{ENGLISH} {PAGE_1}", coverage=lambda text: 1.0)
        self.assertFalse(result["passed"])
        self.assertIn("letters read are Jawi", result["reason"])

    def test_a_few_stray_letters_fail(self):
        result = check_jawi_text("ا ب ت", coverage=lambda text: 1.0)
        self.assertFalse(result["passed"])
        self.assertIn("only 3 Jawi letters", result["reason"])

    def test_jawi_letters_that_form_no_words_fail_on_coverage(self):
        result = check_jawi_text(JAWI_NOISE, coverage=lambda text: 0.1)
        self.assertFalse(result["passed"])
        self.assertEqual(result["dictionary_coverage"], 0.1)
        self.assertIn("known Malay words", result["reason"])

    def test_a_missing_dictionary_does_not_stop_the_run(self):
        def broken(_text):
            raise FileNotFoundError("lookup missing")

        result = check_jawi_text(JAWI_NOISE, coverage=broken)
        self.assertTrue(result["passed"])
        self.assertIsNone(result["dictionary_coverage"])

    def test_limits_come_from_env_and_zero_turns_a_check_off(self):
        os.environ.update(MIN_JAWI_LETTERS="0", MIN_JAWI_LETTER_SHARE="0", MIN_DICTIONARY_COVERAGE="0")
        result = check_jawi_text("ا", coverage=lambda text: 0.0)
        self.assertTrue(result["passed"])
        os.environ.update(MIN_DICTIONARY_COVERAGE="0.95", MIN_JAWI_LETTER_SHARE="not a number")
        result = check_jawi_text(JAWI_NOISE, coverage=lambda text: 0.9)
        self.assertEqual(result["min_jawi_letter_share"], 0.5)  # a bad value falls back to the default
        self.assertFalse(result["passed"])


class UploadTests(UploadTestCase):
    def test_english_page_spends_no_openrouter_credit(self):
        self.write_fixture("article.txt", ENGLISH)
        run = self.finished_run(self.upload(make_pdf(pages=1)))
        self.assertEqual(run["status"], "failed")
        self.assertTrue(run["error"].startswith(NOT_JAWI_ERROR), run["error"])
        self.assertEqual(self.post.call_count, 0)  # no request reached OpenRouter
        for stage in ("romanisation", "agreement_gate", "translation", "summary", "knowledge"):
            self.assertEqual(run["stages"][stage]["status"], "skipped", stage)
        check = run["stages"]["ocr"]["jawi_check"]
        self.assertEqual((check["passed"], check["jawi_letters"]), (False, 0))
        self.assertEqual(run["outputs"]["ocr_text"], ENGLISH)  # the OCR output is still kept

    def test_jawi_noise_that_forms_no_words_spends_no_credit(self):
        self.write_fixture("article.txt", JAWI_NOISE)
        run = self.finished_run(self.upload(make_pdf(pages=1)))
        self.assertEqual(run["status"], "failed")
        self.assertIn("known Malay words", run["error"])
        self.assertEqual(run["stages"]["ocr"]["jawi_check"]["dictionary_coverage"], 0.0)
        self.assertEqual(self.post.call_count, 0)

    def test_real_jawi_article_runs_the_ai_stages(self):
        self.write_fixture("article_1.txt", PAGE_1)
        self.write_fixture("article_2.txt", PAGE_2)
        run = self.finished_run(self.upload(make_pdf(pages=2)))
        self.assertEqual(run["status"], "completed")
        self.assertTrue(run["stages"]["ocr"]["jawi_check"]["passed"])
        self.assertGreater(self.post.call_count, 0)

    def test_more_than_five_pages_is_refused_by_default(self):
        response = self.upload(make_pdf(pages=6))
        self.assertEqual(response.status_code, 413)
        self.assertIn("The limit is 5", response.json()["detail"])
        self.assertEqual(self.stored_files(), [])
        self.assertEqual(self.upload(make_pdf(pages=5)).status_code, 202)


if __name__ == "__main__":
    unittest.main()
