"""
Export one finished upload run as a file a librarian can keep: plain text (.txt) or Word (.docx).

The export is built from the saved run record only. It never changes the record, never calls an
LLM and never re-runs a stage, so what is downloaded is exactly what the page showed.

Labels are in Malay because the readers are librarians. The AI-assisted sections carry the same
warning as the reader view.
"""

from __future__ import annotations

import io
import re
from typing import Any

EXPORT_FORMATS = {
    "txt": "text/plain; charset=utf-8",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}

STATUS_MS = {
    "completed": "Selesai",
    "needs_review": "Perlu disemak",
    "failed": "Gagal",
    "running": "Sedang diproses",
    "pending": "Menunggu",
}

KNOWLEDGE_MS = (
    ("people", "Tokoh"),
    ("places", "Tempat"),
    ("dates", "Tarikh"),
    ("organizations", "Organisasi"),
    ("themes", "Tema"),
    ("key_claims", "Perkara utama"),
)

AI_NOTE = (
    "Terjemahan, ringkasan dan maklumat penting dihasilkan dengan bantuan AI. "
    "Semak nama, tempat dan tarikh dengan imej halaman asal sebelum dipetik."
)
UNKNOWN_WORD_NOTE = (
    "Perkataan di antara tanda ⟦ ⟧ tidak dijumpai dalam kamus, jadi dikekalkan dalam tulisan Jawi."
)

_BOLD = re.compile(r"\*\*(.+?)\*\*", re.S)
_ITALIC = re.compile(r"(?<![\*\w])\*(?!\s)(.+?)(?<!\s)\*(?![\*\w])", re.S)
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+", re.M)
_SAFE_NAME = re.compile(r"[^A-Za-z0-9_-]+")


REVIEW_MS = {"approved": "Disahkan", "corrected": "Diperbetulkan", "rejected": "Ditolak"}
CORRECTED_SUFFIX = " (diperbetulkan oleh pustakawan)"


class ExportNotReadyError(Exception):
    """The run has not finished, so there is nothing final to export."""


def plain_text(text: str | None) -> str:
    """Drop the Markdown marks the LLM sometimes writes (**bold**, *italic*, # heading)."""
    text = _HEADING.sub("", text or "")
    text = _BOLD.sub(r"\1", text)
    return _ITALIC.sub(r"\1", text)


def _item_text(item: Any) -> str:
    if isinstance(item, dict):
        return "; ".join(str(value) for value in item.values() if value not in (None, ""))
    return plain_text(str(item))


def export_filename(record: dict[str, Any], fmt: str) -> str:
    """ASCII file name from the uploaded file name and the run id, for example qalam_1950_07_002_ab12cd34.docx."""
    stem = (record.get("file_name") or "dokumen").rsplit(".", 1)[0]
    stem = _SAFE_NAME.sub("_", stem).strip("_")[:60] or "dokumen"
    return f"qalam_{stem}_{record['run_id'][:8]}.{fmt}"


def _sections(record: dict[str, Any]) -> dict[str, Any]:
    """The texts to export, in reading order. Empty stages are kept with a note, never dropped silently."""
    outputs = record.get("outputs") or {}
    romanisation = outputs.get("romanisation") or ""
    if isinstance(romanisation, dict):  # an upload run stores the whole romanisation result
        romanisation = romanisation.get("text") or ""
    knowledge = outputs.get("knowledge")
    review = latest_review(record)
    corrections = (review or {}).get("corrections") or {}
    parts = {
        "ocr": str(outputs.get("ocr_text") or ""),
        "romanisation": str(romanisation),
        "translation": str(outputs.get("translation") or ""),
        "summary": str(outputs.get("summary") or ""),
        "knowledge": knowledge if isinstance(knowledge, dict) else {},
    }
    # The latest librarian correction replaces the AI text in the file; the stored AI text is unchanged.
    parts.update({key: str(value) for key, value in corrections.items() if key in parts})
    parts["corrected"] = set(corrections)
    return parts


def latest_review(record: dict[str, Any]) -> dict[str, Any] | None:
    reviews = record.get("reviews") or []
    return reviews[-1] if reviews else None


def review_line(record: dict[str, Any]) -> str:
    """One Malay line for the latest human review, for example 'Disahkan oleh Aminah (2026-12-14...)'."""
    review = latest_review(record)
    if not review:
        return "Belum disemak oleh pustakawan"
    line = f"{REVIEW_MS.get(review['decision'], review['decision'])} oleh {review['reviewer']} ({review['created_at']})"
    return f"{line}. Catatan: {review['note']}" if review.get("note") else line


def _header_lines(record: dict[str, Any]) -> list[tuple[str, str]]:
    status = record.get("status") or ""
    return [
        ("Fail asal", record.get("file_name") or "-"),
        ("ID larian", record.get("run_id") or "-"),
        ("Tarikh diproses", record.get("finished_at") or record.get("created_at") or "-"),
        ("Status", STATUS_MS.get(status, status or "-")),
        ("Semakan pustakawan", review_line(record)),
        ("Model bahasa", record.get("model") or "-"),
    ]


def _check_ready(record: dict[str, Any]) -> None:
    if record.get("status") not in ("completed", "needs_review", "failed"):
        raise ExportNotReadyError("The run has not finished yet.")


# ── Plain text ──────────────────────────────────────────────────────────


def build_txt(record: dict[str, Any]) -> bytes:
    _check_ready(record)
    parts = _sections(record)
    out: list[str] = ["HASIL PEMPROSESAN MAJALAH QALAM", "=" * 32, ""]
    out += [f"{label}: {value}" for label, value in _header_lines(record)]
    out += ["", AI_NOTE, ""]

    def section(title: str, body: str, note: str | None = None) -> None:
        out.extend([title, "-" * len(title)])
        if note:
            out.append(f"({note})")
        out.extend([body.strip() or "(Tiada hasil untuk peringkat ini.)", ""])

    section("1. Teks Jawi (hasil OCR, tidak diubah)", parts["ocr"])
    def heading(title: str, key: str) -> str:
        return title + (CORRECTED_SUFFIX if key in parts["corrected"] else "")

    section(heading("2. Teks Rumi", "romanisation"), parts["romanisation"], UNKNOWN_WORD_NOTE)
    section(heading("3. Terjemahan Bahasa Melayu moden (bantuan AI)", "translation"), plain_text(parts["translation"]))
    section(heading("4. Ringkasan (bantuan AI)", "summary"), plain_text(parts["summary"]))

    title = "5. Maklumat penting (bantuan AI)"
    out.extend([title, "-" * len(title)])
    for key, label in KNOWLEDGE_MS:
        items = [_item_text(item) for item in (parts["knowledge"].get(key) or [])]
        out.append(f"{label}: {'; '.join(items) if items else 'Tiada'}")
    out.append("")
    return "\n".join(out).encode("utf-8")


# ── Word ────────────────────────────────────────────────────────────────


def _add_markdown_runs(paragraph, text: str) -> None:
    """Add text to a Word paragraph, turning **bold** and *italic* into real formatting."""
    text = _HEADING.sub("", text)
    position = 0
    for match in _BOLD.finditer(text):
        _add_italic_runs(paragraph, text[position:match.start()])
        paragraph.add_run(match.group(1)).bold = True
        position = match.end()
    _add_italic_runs(paragraph, text[position:])


def _add_italic_runs(paragraph, text: str) -> None:
    position = 0
    for match in _ITALIC.finditer(text):
        paragraph.add_run(text[position:match.start()])
        paragraph.add_run(match.group(1)).italic = True
        position = match.end()
    paragraph.add_run(text[position:])


def _set_rtl(paragraph) -> None:
    """Right-to-left paragraph for Jawi, so Word shapes and orders the Arabic letters correctly."""
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    paragraph._p.get_or_add_pPr().append(OxmlElement("w:bidi"))
    for run in paragraph.runs:
        run.font.rtl = True
        fonts = run._r.get_or_add_rPr().get_or_add_rFonts()
        fonts.set(qn("w:cs"), "Arial")


def _add_romanisation(document, text: str) -> None:
    """Rumi text; words kept in Jawi (between ⟦ ⟧) are highlighted, as in the reader view."""
    from docx.enum.text import WD_COLOR_INDEX

    for line in (text.strip() or "(Tiada hasil untuk peringkat ini.)").split("\n"):
        paragraph = document.add_paragraph()
        position = 0
        for match in re.finditer(r"⟦([^⟧]*)⟧", line):
            paragraph.add_run(line[position:match.start()])
            run = paragraph.add_run(f"⟦{match.group(1)}⟧")
            run.font.highlight_color = WD_COLOR_INDEX.YELLOW
            position = match.end()
        paragraph.add_run(line[position:])


def build_docx(record: dict[str, Any]) -> bytes:
    from docx import Document
    from docx.shared import Pt

    _check_ready(record)
    parts = _sections(record)
    document = Document()
    document.add_heading("Hasil Pemprosesan Majalah Qalam", level=1)

    table = document.add_table(rows=0, cols=2)
    table.style = "Light Grid Accent 1"
    for label, value in _header_lines(record):
        cells = table.add_row().cells
        cells[0].text, cells[1].text = label, str(value)

    note = document.add_paragraph()
    note.add_run(AI_NOTE).italic = True

    document.add_heading("1. Teks Jawi (hasil OCR, tidak diubah)", level=2)
    for line in (parts["ocr"].strip() or "(Tiada hasil untuk peringkat ini.)").split("\n"):
        paragraph = document.add_paragraph()
        run = paragraph.add_run(line)
        run.font.size = Pt(14)
        _set_rtl(paragraph)

    def heading(title: str, key: str) -> str:
        return title + (CORRECTED_SUFFIX if key in parts["corrected"] else "")

    document.add_heading(heading("2. Teks Rumi", "romanisation"), level=2)
    document.add_paragraph().add_run(UNKNOWN_WORD_NOTE).italic = True
    _add_romanisation(document, parts["romanisation"])

    for title, key in (
        ("3. Terjemahan Bahasa Melayu moden (bantuan AI)", "translation"),
        ("4. Ringkasan (bantuan AI)", "summary"),
    ):
        document.add_heading(heading(title, key), level=2)
        body = parts[key].strip() or "(Tiada hasil untuk peringkat ini.)"
        for line in body.split("\n"):
            _add_markdown_runs(document.add_paragraph(), line)

    document.add_heading("5. Maklumat penting (bantuan AI)", level=2)
    for key, label in KNOWLEDGE_MS:
        items = [_item_text(item) for item in (parts["knowledge"].get(key) or [])]
        paragraph = document.add_paragraph()
        paragraph.add_run(f"{label}: ").bold = True
        paragraph.add_run("; ".join(items) if items else "Tiada")

    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


BUILDERS = {"txt": build_txt, "docx": build_docx}


def build_export(record: dict[str, Any], fmt: str) -> bytes:
    if fmt not in BUILDERS:
        raise ValueError(f"Unsupported export format: {fmt}")
    return BUILDERS[fmt](record)
