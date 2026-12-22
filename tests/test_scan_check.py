"""
Tests for the scan check (UAT bug of 19 Dec 2026): a low-resolution scan, or a page whose OCR text
is (nearly) empty, must end "needs_review" with the reason recorded, never "completed" ("Selesai").

Upload tests reuse test_upload_jobs.py: fixture OCR, fake OpenRouter and a tiny dictionary. The
fixture provider never looks at the image, so the upload tests that check resolution switch its
`reads_image` on, as for TrOCR.
"""

import os
from unittest import mock

import pymupdf

from input_check import check_scan_quality
from ocr_providers import FixtureOCRProvider, OCRLine
from pdf_render import scan_resolution
from tests.support import EnvTestCase, make_image, make_pdf
from tests.test_upload_jobs import PAGE_1, PAGE_2, UploadTestCase

PAGE_WIDTH_PT, PAGE_HEIGHT_PT = 200, 100  # the size make_pdf uses


def make_scanned_pdf(dpi, pages=1, cover=1.0):
    """A PDF whose pages are a scanned image at `dpi`, covering `cover` of the page width and height."""
    document = pymupdf.open()
    for _ in range(pages):
        page = document.new_page(width=PAGE_WIDTH_PT, height=PAGE_HEIGHT_PT)
        width_pt, height_pt = PAGE_WIDTH_PT * cover, PAGE_HEIGHT_PT * cover
        pixmap = pymupdf.Pixmap(pymupdf.csGRAY, pymupdf.IRect(0, 0, round(width_pt / 72 * dpi), round(height_pt / 72 * dpi)), False)
        pixmap.clear_with(255)
        page.insert_image(pymupdf.Rect(0, 0, width_pt, height_pt), pixmap=pixmap)
    return document.tobytes()


def make_sized_image(width, height):
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, width, height), False)
    pixmap.clear_with(255)
    return pixmap.tobytes("png")


def ocr_page(number, text, status="completed", confidence=None):
    return {"page": number, "status": status, "mean_confidence": confidence,
            "lines": [{"text": text}] if text else []}


class ConfidentPerPageProvider:
    """Stands in for TrOCR: Jawi words on every page, with one confidence per page."""

    name = "trocr"
    jawi_confidence_check = True
    reads_image = False  # the test pages are far smaller than a real scan

    def __init__(self, *confidences):
        self.confidences = confidences

    def recognise_page(self, page):
        confidence = self.confidences[page.page_number - 1]
        text = PAGE_1 if page.page_number % 2 else PAGE_2
        return [OCRLine(text=text, confidence=confidence, order=1)]


class ScanResolutionTests(EnvTestCase):
    def test_pdf_page_gets_the_dpi_of_its_scanned_image_not_the_render_dpi(self):
        for dpi in (100, 300):
            with self.subTest(dpi=dpi):
                [page] = scan_resolution(make_scanned_pdf(dpi), "pdf")
                self.assertEqual((page["page"], page["source"]), (1, "pdf"))
                self.assertAlmostEqual(page["dpi"], dpi, delta=2)

    def test_born_digital_pdf_and_small_pictures_have_no_scan_dpi(self):
        self.assertEqual([page["dpi"] for page in scan_resolution(make_pdf(pages=2), "pdf")], [None, None])
        [page] = scan_resolution(make_scanned_pdf(50, cover=0.3), "pdf")  # a small picture, not the page scan
        self.assertIsNone(page["dpi"])

    def test_image_upload_gets_its_long_side_in_pixels(self):
        [page] = scan_resolution(make_sized_image(400, 900), "png")
        self.assertEqual((page["source"], page["dpi"], page["long_side_px"]), ("image", None, 900))


class ScanQualityCheckTests(EnvTestCase):
    def test_a_scan_below_200_dpi_is_flagged(self):
        result = check_scan_quality([{"page": 1, "dpi": 150.0}, {"page": 2, "dpi": 300.0}], [])
        self.assertFalse(result["passed"])
        self.assertEqual([(flag["code"], flag["page"]) for flag in result["flags"]], [("low_resolution", 1)])
        self.assertEqual(result["min_scan_dpi"], 200)

    def test_a_small_image_is_flagged_by_its_long_side(self):
        result = check_scan_quality([{"page": 1, "dpi": None, "long_side_px": 1200}], [])
        self.assertEqual(result["flags"][0]["code"], "low_resolution")
        self.assertEqual(result["min_long_side_px"], 1654)  # 200 DPI on an A5 page
        self.assertTrue(check_scan_quality([{"page": 1, "dpi": None, "long_side_px": 3300}], [])["passed"])

    def test_a_born_digital_page_is_not_judged_on_resolution(self):
        self.assertTrue(check_scan_quality([{"page": 1, "dpi": None, "long_side_px": None}], [])["passed"])

    def test_a_near_empty_page_is_flagged_even_when_others_are_full(self):
        pages = [ocr_page(1, PAGE_1), ocr_page(2, "ايبو"), ocr_page(3, ""), ocr_page(4, "", status="incomplete")]
        result = check_scan_quality([], pages)
        self.assertEqual([(flag["code"], flag["page"]) for flag in result["flags"]],
                         [("little_text", 2), ("little_text", 3)])  # a failed page is already marked incomplete

    def check_pages(self, *confidences, text=PAGE_1, **kwargs):
        pages = [ocr_page(n, text, confidence=c) for n, c in enumerate(confidences, start=1)]
        result = check_scan_quality([], pages, **{"check_confidence": True, **kwargs})
        return [(flag["code"], flag["page"]) for flag in result["flags"]]

    def test_an_unsure_page_beside_a_well_read_one_is_flagged(self):
        self.assertEqual(self.check_pages(0.99, 0.63, 0.99, 0.70), [("unsure_page", 2), ("unsure_page", 4)])
        # Page means of the real Qalam scans 1950_07_003 and 1950_07_004.
        self.assertEqual(self.check_pages(0.9929, 0.9959, 0.9949, 0.9947, 0.9918), [])
        self.assertEqual(self.check_pages(0.85, 0.99), [])  # the limit itself passes

    def test_unsure_pages_are_not_flagged_when_they_cannot_be_judged(self):
        self.assertEqual(self.check_pages(0.99, None), [])  # no confidence for the page
        self.assertEqual(self.check_pages(0.99, 0.63, check_confidence=False), [])  # Tesseract, the fixture
        self.assertEqual(self.check_pages(0.63, 0.70), [])  # every page: check_jawi_text stops the upload
        self.assertEqual(self.check_pages(0.99, 0.63, text="ايبو"), [("little_text", 1), ("little_text", 2)])
        os.environ["MIN_OCR_MEAN_CONFIDENCE"] = "0"
        self.assertEqual(self.check_pages(0.99, 0.63), [])

    def test_resolution_is_not_checked_for_a_provider_that_ignores_the_image(self):
        result = check_scan_quality([{"page": 1, "dpi": 50.0}], [ocr_page(1, PAGE_1)], check_resolution=False)
        self.assertTrue(result["passed"])
        self.assertFalse(result["resolution_checked"])

    def test_limits_come_from_env_and_zero_turns_them_off(self):
        os.environ.update(MIN_SCAN_DPI="0", MIN_JAWI_LETTERS="0")
        self.assertTrue(check_scan_quality([{"page": 1, "dpi": 10.0}], [ocr_page(1, "")])["passed"])
        os.environ.update(MIN_SCAN_DPI="300", MIN_JAWI_LETTERS="10")
        self.assertFalse(check_scan_quality([{"page": 1, "dpi": 250.0}], [])["passed"])


class ScanCheckUploadTests(UploadTestCase):
    def setUp(self):
        super().setUp()
        self.write_fixture("article.txt", f"{PAGE_1} {PAGE_2}")

    def upload_as_trocr_would_see_it(self, data, name="article.pdf"):
        with mock.patch.object(FixtureOCRProvider, "reads_image", True):
            return self.finished_run(self.upload(data, name=name))

    def test_low_resolution_scan_ends_needs_review_never_completed(self):
        run = self.upload_as_trocr_would_see_it(make_scanned_pdf(100))
        self.assertEqual(run["status"], "needs_review")
        self.assertTrue(run["needs_human_review"])
        check = run["stages"]["ocr"]["scan_check"]
        self.assertEqual([(flag["code"], flag["page"]) for flag in check["flags"]], [("low_resolution", 1)])
        self.assertAlmostEqual(run["stages"]["render"]["scan_resolution"][0]["dpi"], 100, delta=2)
        self.assertTrue(run["outputs"]["translation"])  # the flag never stops the run or drops its outputs
        self.assertGreater(self.post.call_count, 0)

        events = self.stream(f"/api/runs/{run['run_id']}/events")
        types = [event["type"] for event in events]
        self.assertLess(types.index("scan_check_done"), types.index("pipeline_done"))
        self.assertEqual(events[-1]["status"], "needs_review")

    def test_scan_at_a_usable_resolution_still_completes(self):
        run = self.upload_as_trocr_would_see_it(make_scanned_pdf(300))
        self.assertEqual(run["status"], "completed")
        self.assertTrue(run["stages"]["ocr"]["scan_check"]["passed"])

    def test_small_image_upload_ends_needs_review(self):
        self.write_fixture("scan.txt", f"{PAGE_1} {PAGE_2}")
        run = self.upload_as_trocr_would_see_it(make_image("png"), name="scan.png")  # 40 x 20 px
        self.assertEqual(run["status"], "needs_review")
        self.assertEqual(run["stages"]["ocr"]["scan_check"]["flags"][0]["code"], "low_resolution")

    def test_near_empty_page_ends_needs_review(self):
        self.write_fixture("article_1.txt", f"{PAGE_1} {PAGE_2}")
        self.write_fixture("article_2.txt", "ايبو")
        run = self.finished_run(self.upload(make_pdf(pages=2)))
        self.assertEqual(run["status"], "needs_review")
        self.assertEqual([(flag["code"], flag["page"]) for flag in run["stages"]["ocr"]["scan_check"]["flags"]],
                         [("little_text", 2)])

    def test_unsure_page_beside_a_good_one_ends_needs_review(self):
        # An English page behind Qalam pages: the mean over all lines (0.90) passes the whole-upload check.
        provider = ConfidentPerPageProvider(0.99, 0.99, 0.99, 0.63)
        self.patch("backend.main.build_ocr_provider", lambda: provider)
        run = self.finished_run(self.upload(make_pdf(pages=4)))
        ocr = run["stages"]["ocr"]
        self.assertTrue(ocr["jawi_check"]["passed"])
        self.assertEqual(run["status"], "needs_review")
        self.assertEqual([(flag["code"], flag["page"]) for flag in ocr["scan_check"]["flags"]], [("unsure_page", 4)])
        self.assertTrue(run["outputs"]["translation"])  # flagged only: no output is dropped or changed

    def test_well_read_pages_still_complete(self):
        self.patch("backend.main.build_ocr_provider", lambda: ConfidentPerPageProvider(0.99, 0.99))
        run = self.finished_run(self.upload(make_pdf(pages=2)))
        self.assertEqual(run["status"], "completed")
        self.assertTrue(run["stages"]["ocr"]["scan_check"]["confidence_checked"])

    def test_fixture_runs_are_not_judged_on_resolution(self):
        run = self.finished_run(self.upload(make_scanned_pdf(100)))
        self.assertEqual(run["status"], "completed")
        self.assertFalse(run["stages"]["ocr"]["scan_check"]["resolution_checked"])


if __name__ == "__main__":
    import unittest

    unittest.main()
