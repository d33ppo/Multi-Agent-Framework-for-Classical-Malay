"""
Tests for exporting a run as .txt and .docx (run_export.py and GET /api/runs/{run_id}/export).

Unit tests build exports from hand-made run records. API tests reuse the upload test setup from
test_upload_jobs.py: fixture OCR, a fake OpenRouter and a temporary storage folder, so nothing
touches the network.
"""

import io
import json
import unittest

from docx import Document

from job_runner import run_key
from run_export import ExportNotReadyError, build_docx, build_txt, export_filename, plain_text
from tests.support import FAKE_SUMMARY, FAKE_TRANSLATION, make_image, make_pdf
from tests.test_upload_jobs import PAGE_1, PAGE_2, UploadTestCase


def sample_record(**changes):
    record = {
        "run_id": "ab12cd34" + "0" * 24,
        "file_name": "1950_07 002 (scan).pdf",
        "status": "needs_review",
        "created_at": "2026-12-10T05:00:00+00:00",
        "finished_at": "2026-12-10T05:01:00+00:00",
        "model": "google/gemini-3.8-flash",
        "outputs": {
            "ocr_text": "ايبو ڤد\nبريت",
            "romanisation": {"text": "ibu pada ⟦بريت⟧", "method_b": {}},
            "translation": "**Gambar Kulit:** Ibu pada masa *dahulu*.",
            "summary": "Ibu baik.",
            "knowledge": {"people": ["Za'ba"], "places": ["Singapura"], "dates": [], "themes": [{"name": "keluarga"}]},
        },
    }
    record.update(changes)
    return record


def docx_text(data: bytes) -> str:
    document = Document(io.BytesIO(data))
    cells = [cell.text for table in document.tables for row in table.rows for cell in row.cells]
    return "\n".join(cells + [paragraph.text for paragraph in document.paragraphs])


class PlainTextTests(unittest.TestCase):
    def test_markdown_marks_are_removed(self):
        self.assertEqual(plain_text("## Tajuk\n**Gambar Kulit:** masa *dahulu*"), "Tajuk\nGambar Kulit: masa dahulu")

    def test_lone_asterisks_and_lists_are_kept(self):
        self.assertEqual(plain_text("2 * 3 = 6\n* perkara"), "2 * 3 = 6\n* perkara")


class TxtExportTests(unittest.TestCase):
    def test_txt_has_every_section_in_reading_order(self):
        text = build_txt(sample_record()).decode("utf-8")
        headings = ["1. Teks Jawi", "2. Teks Rumi", "3. Terjemahan", "4. Ringkasan", "5. Maklumat penting"]
        positions = [text.index(heading) for heading in headings]
        self.assertEqual(positions, sorted(positions))
        self.assertIn("ايبو ڤد\nبريت", text)  # OCR text exactly as stored
        self.assertIn("Gambar Kulit: Ibu pada masa dahulu.", text)
        self.assertNotIn("**", text)
        self.assertIn("Status: Perlu disemak", text)
        self.assertIn("bantuan AI", text)
        self.assertIn("Tokoh: Za'ba", text)
        self.assertIn("Tarikh: Tiada", text)
        self.assertIn("Tema: keluarga", text)

    def test_empty_stage_says_so_instead_of_disappearing(self):
        record = sample_record(status="failed", outputs={"ocr_text": "ايبو"})
        text = build_txt(record).decode("utf-8")
        self.assertEqual(text.count("(Tiada hasil untuk peringkat ini.)"), 3)
        self.assertIn("Status: Gagal", text)

    def test_plain_romanisation_text_and_missing_knowledge_are_accepted(self):
        record = sample_record(outputs={"ocr_text": "ايبو", "romanisation": "ibu", "knowledge": None})
        text = build_txt(record).decode("utf-8")
        self.assertIn("ibu", text)
        self.assertIn("Tokoh: Tiada", text)

    def test_unfinished_run_cannot_be_exported(self):
        for status in ("pending", "running"):
            with self.subTest(status=status), self.assertRaises(ExportNotReadyError):
                build_txt(sample_record(status=status))

    def test_export_does_not_change_the_record(self):
        record = sample_record()
        before = json.dumps(record, sort_keys=True)
        build_txt(record)
        build_docx(record)
        self.assertEqual(json.dumps(record, sort_keys=True), before)


class DocxExportTests(unittest.TestCase):
    def test_docx_opens_and_has_every_section(self):
        text = docx_text(build_docx(sample_record()))
        for expected in ("Hasil Pemprosesan Majalah Qalam", "1. Teks Jawi", "ايبو ڤد", "ibu pada ⟦بريت⟧",
                         "Gambar Kulit: Ibu pada masa dahulu.", "Perlu disemak", "Singapura"):
            self.assertIn(expected, text)
        self.assertNotIn("**", text)

    def test_markdown_becomes_bold_and_jawi_is_right_to_left(self):
        document = Document(io.BytesIO(build_docx(sample_record())))
        bold = [run.text for paragraph in document.paragraphs for run in paragraph.runs if run.bold]
        self.assertIn("Gambar Kulit:", bold)
        jawi = next(paragraph for paragraph in document.paragraphs if paragraph.text == "ايبو ڤد")
        self.assertIsNotNone(jawi._p.pPr.find("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}bidi"))

    def test_word_file_has_a_plain_report_look(self):
        data = build_docx(sample_record())
        document = Document(io.BytesIO(data))
        self.assertEqual(document.styles["Normal"].font.name, "Arial")
        for table in document.tables:
            self.assertEqual(table.style.name, "Table Grid")  # no coloured theme table
        self.assertEqual(round(document.sections[0].page_width.cm, 1), 21.0)
        footer = document.sections[0].footer.paragraphs[0]._p.xml
        self.assertIn("PAGE", footer)
        self.assertIn("NUMPAGES", footer)
        knowledge = document.tables[-1]
        self.assertEqual([cell.text for cell in knowledge.rows[0].cells], ["Jenis", "Butiran"])
        self.assertEqual([cell.text for cell in knowledge.rows[2].cells], ["Tempat", "Singapura"])
        self.assertIn("10 Disember 2026, 13:01", docx_text(data))  # Malaysian time, not raw UTC

    def test_text_word_cannot_hold_is_cleaned_in_the_file_only(self):
        # A correction pasted from another program can carry a vertical tab or form feed.
        record = sample_record(reviews=[{"number": 1, "decision": "corrected", "reviewer": "P1", "note": "",
                                         "created_at": "2026-12-10T05:05:00+00:00",
                                         "corrections": {"translation": "baris satu\x0bbaris dua\x00"}}])
        before = json.dumps(record, sort_keys=True)
        text = docx_text(build_docx(record))
        self.assertIn("baris satu", text)
        self.assertIn("baris dua", text)
        self.assertEqual(json.dumps(record, sort_keys=True), before)  # the record keeps its text

    def test_a_knowledge_field_given_as_one_string_is_one_entry(self):
        record = sample_record()
        record["outputs"]["knowledge"] = {"places": "Taiping", "people": [None, {"name": None}]}
        text = build_txt(record).decode("utf-8")
        self.assertIn("Tempat: Taiping", text)
        self.assertIn("Tokoh: Tiada", text)
        self.assertIn("Taiping", docx_text(build_docx(record)))

    def test_unknown_words_are_highlighted(self):
        document = Document(io.BytesIO(build_docx(sample_record())))
        highlighted = [run.text for paragraph in document.paragraphs for run in paragraph.runs
                       if run.font.highlight_color is not None]
        self.assertEqual(highlighted, ["⟦بريت⟧"])


class FilenameTests(unittest.TestCase):
    def test_filename_is_ascii_and_has_the_run_id(self):
        self.assertEqual(export_filename(sample_record(), "docx"), "qalam_1950_07_002_scan_ab12cd34.docx")
        self.assertEqual(export_filename(sample_record(file_name='"; rm -rf /.pdf'), "txt"), "qalam_rm_-rf_ab12cd34.txt")
        self.assertEqual(export_filename(sample_record(file_name=""), "txt"), "qalam_dokumen_ab12cd34.txt")


class ExportRouteTests(UploadTestCase):
    def finished_upload(self):
        self.write_fixture("article_1.txt", PAGE_1)
        self.write_fixture("article_2.txt", PAGE_2)
        return self.finished_run(self.upload(make_pdf(2)))

    def test_docx_and_txt_downloads(self):
        run = self.finished_upload()
        response = self.client.get(f"/api/runs/{run['run_id']}/export?format=docx")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("wordprocessingml", response.headers["content-type"])
        self.assertIn(f'filename="qalam_article_{run["run_id"][:8]}.docx"', response.headers["content-disposition"])
        text = docx_text(response.content)
        self.assertIn(FAKE_TRANSLATION, text)
        self.assertIn(PAGE_1, text)

        response = self.client.get(f"/api/runs/{run['run_id']}/export?format=txt")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers["content-type"].startswith("text/plain"))
        self.assertIn(FAKE_SUMMARY, response.content.decode("utf-8"))

    def test_default_format_is_docx(self):
        run = self.finished_upload()
        response = self.client.get(f"/api/runs/{run['run_id']}/export")
        self.assertIn("wordprocessingml", response.headers["content-type"])

    def test_export_leaves_the_stored_run_unchanged(self):
        run = self.finished_upload()
        before = self.storage.load(run_key(run["run_id"]))
        self.client.get(f"/api/runs/{run['run_id']}/export?format=docx")
        self.assertEqual(self.storage.load(run_key(run["run_id"])), before)

    def test_unknown_format_is_400(self):
        run = self.finished_upload()
        for fmt in ("pdf", "html", "../x"):
            with self.subTest(fmt=fmt):
                self.assertEqual(self.client.get(f"/api/runs/{run['run_id']}/export?format={fmt}").status_code, 400)

    def test_unknown_run_is_404(self):
        for run_id in ("0" * 32, "not-a-run-id"):
            with self.subTest(run_id=run_id):
                self.assertEqual(self.client.get(f"/api/runs/{run_id}/export").status_code, 404)

    def test_run_that_is_still_going_is_409(self):
        self.write_fixture("scan.txt", PAGE_1)
        run = self.finished_run(self.upload(make_image("png"), name="scan.png"))
        self.runner.get(run["run_id"]).update(status="running")
        self.assertEqual(self.client.get(f"/api/runs/{run['run_id']}/export").status_code, 409)

    def test_failed_run_can_still_be_exported(self):
        self.write_fixture("scan.txt", "")
        run = self.finished_run(self.upload(make_image("png"), name="scan.png"))
        self.assertEqual(run["status"], "failed")
        response = self.client.get(f"/api/runs/{run['run_id']}/export?format=txt")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Status: Gagal", response.content.decode("utf-8"))


class FrontendExportTests(UploadTestCase):
    def test_page_has_download_links_and_a_print_button(self):
        html = self.client.get("/").text
        self.assertIn('id="card-export"', html)
        self.assertIn("/export?format=${format}", html)
        self.assertIn("window.print()", html)
        self.assertIn('onclick="savePrint()"', html)  # asks for a review decision first, then prints
        self.assertIn("@media print", html)


if __name__ == "__main__":
    unittest.main()
