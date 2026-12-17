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
from datetime import datetime, timedelta, timezone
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


MONTHS_MS = ("Januari", "Februari", "Mac", "April", "Mei", "Jun", "Julai", "Ogos", "September",
             "Oktober", "November", "Disember")
MALAYSIA_TIME = timezone(timedelta(hours=8))  # no daylight saving


def local_time(value: str | None) -> str:
    """A stored UTC time as Malaysian time for people, for example '17 Disember 2026, 13:02'."""
    if not value:
        return "-"
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return value
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    moment = moment.astimezone(MALAYSIA_TIME)
    return f"{moment.day} {MONTHS_MS[moment.month - 1]} {moment.year}, {moment:%H:%M}"


REVIEW_MS = {"approved": "Disahkan", "corrected": "Diperbetulkan", "rejected": "Ditolak"}
CORRECTED_SUFFIX = " (diperbetulkan oleh pustakawan)"


class ExportNotReadyError(Exception):
    """The run has not finished, so there is nothing final to export."""


def plain_text(text: str | None) -> str:
    """Drop the Markdown marks the LLM sometimes writes (**bold**, *italic*, # heading)."""
    text = _HEADING.sub("", text or "")
    text = _BOLD.sub(r"\1", text)
    return _ITALIC.sub(r"\1", text)


def _knowledge_items(knowledge: dict[str, Any], key: str) -> list[str]:
    """The entries of one knowledge field as text. A single string is one entry, not one per letter."""
    items = knowledge.get(key)
    if items in (None, "", []):
        return []
    if isinstance(items, (str, dict)) or not isinstance(items, (list, tuple)):
        items = [items]
    return [text for text in (_item_text(item) for item in items if item is not None) if text]


# Characters XML 1.0 (and so Word) cannot hold. Vertical tab and form feed, which a correction
# pasted from another program can carry, become line breaks; the rest are dropped. Only the
# exported copy is cleaned: the stored run and review keep their text exactly.
_XML_LINE_BREAKS = re.compile(r"[\x0b\x0c]")
_XML_INVALID = re.compile(r"[\x00-\x08\x0e-\x1f\ufffe\uffff\ud800-\udfff]")


def _xml_safe(value: Any) -> Any:
    if isinstance(value, str):
        return _XML_INVALID.sub("", _XML_LINE_BREAKS.sub("\n", value))
    if isinstance(value, dict):
        return {key: _xml_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_xml_safe(item) for item in value]
    return value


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
    """One Malay line for the latest human review, for example 'Disahkan oleh Aminah (14 Disember 2026, 13:05)'."""
    review = latest_review(record)
    if not review:
        return "Belum disemak oleh pustakawan"
    line = f"{REVIEW_MS.get(review['decision'], review['decision'])} oleh {review['reviewer']} ({local_time(review.get('created_at'))})"
    return f"{line}. Catatan: {review['note']}" if review.get("note") else line


def _header_lines(record: dict[str, Any]) -> list[tuple[str, str]]:
    status = record.get("status") or ""
    return [
        ("Fail asal", record.get("file_name") or "-"),
        ("ID larian", record.get("run_id") or "-"),
        ("Tarikh diproses", local_time(record.get("finished_at") or record.get("created_at"))),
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
        items = _knowledge_items(parts["knowledge"], key)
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


# Plain document look (17 Dec 2026), the same as the reader page: Arial, black text, thin grey
# rules, A4 with 2.5 cm margins, page numbers in the footer. No theme colours or coloured tables.
BODY_FONT = "Arial"
BODY_PT = 11
JAWI_PT = 14
RULE_COLOUR = "A6A6A6"
LABEL_SHADE = "F2F2F2"
EMPTY = "(Tiada hasil untuk peringkat ini.)"


def _set_fonts(style_or_run, name: str) -> None:
    """One font for Latin and Arabic script, replacing the theme fonts Word would otherwise use."""
    from docx.oxml.ns import qn

    fonts = style_or_run.element.get_or_add_rPr().get_or_add_rFonts()
    for attribute in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        fonts.attrib.pop(qn(attribute), None)
    for attribute in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        fonts.set(qn(attribute), name)


def _style_document(document) -> None:
    from docx.enum.section import WD_ORIENT
    from docx.shared import Cm, Pt, RGBColor

    section = document.sections[0]
    section.orientation = WD_ORIENT.PORTRAIT
    section.page_width, section.page_height = Cm(21.0), Cm(29.7)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(section, side, Cm(2.5))

    normal = document.styles["Normal"]
    _set_fonts(normal, BODY_FONT)
    normal.font.size = Pt(BODY_PT)
    normal.font.color.rgb = RGBColor(0x1A, 0x1A, 0x1A)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.15

    for name, size, before in (("Title", 16, 0), ("Heading 1", 13, 18), ("Heading 2", 12, 14)):
        style = document.styles[name]
        _set_fonts(style, BODY_FONT)
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.italic = False
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(6)
        style.paragraph_format.keep_with_next = True
    # The Title style of the default template has a blue rule under it; a plain one instead.
    _bottom_rule(document.styles["Title"].element.get_or_add_pPr(), size=8, colour="000000")


def _bottom_rule(ppr, size: int = 4, colour: str = RULE_COLOUR) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    for old in ppr.findall(qn("w:pBdr")):
        ppr.remove(old)
    border = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    for key, value in (("w:val", "single"), ("w:sz", str(size)), ("w:space", "4"), ("w:color", colour)):
        bottom.set(qn(key), value)
    border.append(bottom)
    ppr.append(border)


def _shade(cell, fill: str) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    shading = OxmlElement("w:shd")
    shading.set(qn("w:val"), "clear")
    shading.set(qn("w:color"), "auto")
    shading.set(qn("w:fill"), fill)
    cell._tc.get_or_add_tcPr().append(shading)


def _plain_table(document, rows: list[tuple[str, str]], label_width_cm: float, header: tuple[str, str] | None = None):
    """Two columns with thin grey borders: a shaded bold label, then its value."""
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt

    table = document.add_table(rows=0, cols=2)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    table.autofit = False
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        line = OxmlElement(f"w:{edge}")
        for key, value in (("w:val", "single"), ("w:sz", "4"), ("w:space", "0"), ("w:color", RULE_COLOUR)):
            line.set(qn(key), value)
        borders.append(line)
    table._tbl.tblPr.append(borders)
    widths = (Cm(label_width_cm), Cm(16.0 - label_width_cm))
    for column, width in zip(table._tbl.tblGrid.findall(qn("w:gridCol")), widths):
        column.set(qn("w:w"), str(width.twips))

    def add(label: str, value: str, bold_value: bool = False) -> None:
        cells = table.add_row().cells
        for cell, text, width in zip(cells, (label, value), widths):
            cell.width = width
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_after = Pt(2)
            run = paragraph.add_run(text)
            run.bold = cell is cells[0] or bold_value
        _shade(cells[0], LABEL_SHADE)

    if header:
        add(*header, bold_value=True)
        _shade(table.rows[0].cells[1], LABEL_SHADE)
        table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    for label, value in rows:
        add(label, value)
    # Short tables stay on one page: every row but the last keeps with the next.
    for row in table.rows[:-1]:
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.keep_with_next = True
    document.add_paragraph().paragraph_format.space_after = Pt(0)
    return table


def _footer(document, file_name: str) -> None:
    """Footer: 'Pembaca Majalah Qalam · <file>' on the left and 'Halaman X daripada Y' on the right."""
    from docx.enum.text import WD_TAB_ALIGNMENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Inches, Pt

    style = document.styles["Footer"]
    _set_fonts(style, BODY_FONT)
    style.font.size = Pt(9)
    paragraph = document.sections[0].footer.paragraphs[0]
    stops = paragraph.paragraph_format.tab_stops
    for inherited in (Inches(3.25), Inches(6.5)):  # the template's centre and right stops
        stops.add_tab_stop(inherited, WD_TAB_ALIGNMENT.CLEAR)
    stops.add_tab_stop(Cm(16.0), WD_TAB_ALIGNMENT.RIGHT)

    def text(value: str) -> None:
        run = paragraph.add_run(value)
        run.font.size = Pt(9)

    def field(code: str) -> None:
        run = paragraph.add_run()
        run.font.size = Pt(9)
        for kind, instruction in (("begin", None), (None, code), ("separate", None), (None, None), ("end", None)):
            if kind:
                element = OxmlElement("w:fldChar")
                element.set(qn("w:fldCharType"), kind)
            elif instruction:
                element = OxmlElement("w:instrText")
                element.set(qn("xml:space"), "preserve")
                element.text = f" {instruction} "
            else:
                element = OxmlElement("w:t")
                element.text = "1"
            run._r.append(element)

    text(f"Pembaca Majalah Qalam · {file_name}\tHalaman ")
    field("PAGE")
    text(" daripada ")
    field("NUMPAGES")


def _set_rtl(paragraph) -> None:
    """
    Right-to-left paragraph for Jawi, so Word shapes and orders the Arabic letters correctly. No
    explicit alignment: a right-to-left paragraph starts at the right margin by itself, while
    "right" in one means its end, the left margin (LibreOffice and Word both read it that way).
    """
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    paragraph._p.get_or_add_pPr().append(OxmlElement("w:bidi"))
    for run in paragraph.runs:
        run.font.rtl = True
        rpr = run._r.get_or_add_rPr()
        fonts = rpr.get_or_add_rFonts()
        fonts.set(qn("w:cs"), BODY_FONT)
        size = OxmlElement("w:szCs")  # Arabic script uses the complex-script size
        size.set(qn("w:val"), str(JAWI_PT * 2))
        rpr.append(size)


def _note(document, label: str, text: str) -> None:
    """A short note in a thin grey box, for the AI-assistance and unknown-word notes."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt

    paragraph = document.add_paragraph()
    paragraph.paragraph_format.space_after = Pt(8)
    paragraph.add_run(f"{label} ").bold = True
    paragraph.add_run(text)
    for item in paragraph.runs:
        item.font.size = Pt(10)
    ppr = paragraph._p.get_or_add_pPr()
    border = OxmlElement("w:pBdr")
    for edge in ("top", "left", "bottom", "right"):
        line = OxmlElement(f"w:{edge}")
        for key, value in (("w:val", "single"), ("w:sz", "4"), ("w:space", "4"), ("w:color", RULE_COLOUR)):
            line.set(qn(key), value)
        border.append(line)
    ppr.append(border)


def _add_romanisation(document, text: str) -> None:
    """Rumi text; words kept in Jawi (between ⟦ ⟧) are highlighted, as in the reader view."""
    from docx.enum.text import WD_COLOR_INDEX
    from docx.shared import Pt

    for line in (text.strip() or EMPTY).split("\n"):
        paragraph = document.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(0)  # one line per OCR line, as on the page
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
    record = _xml_safe(record)
    parts = _sections(record)
    document = Document()
    _style_document(document)
    file_name = record.get("file_name") or "-"

    kicker = document.add_paragraph()
    kicker.paragraph_format.space_after = Pt(2)
    run = kicker.add_run("PEMBACA MAJALAH QALAM")
    run.font.size = Pt(9)
    run.bold = True
    document.add_heading("Hasil Pemprosesan Majalah Qalam", level=0)
    _plain_table(document, _header_lines(record), label_width_cm=4.5)
    _note(document, "Nota:", AI_NOTE)

    def heading(title: str, key: str) -> None:
        document.add_heading(title + (CORRECTED_SUFFIX if key in parts["corrected"] else ""), level=1)

    heading("1. Teks Jawi (hasil OCR, tidak diubah)", "ocr")
    for line in (parts["ocr"].strip() or EMPTY).split("\n"):
        paragraph = document.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.paragraph_format.line_spacing = 1.3
        paragraph.add_run(line).font.size = Pt(JAWI_PT)
        _set_rtl(paragraph)

    heading("2. Teks Rumi", "romanisation")
    _note(document, "Nota:", UNKNOWN_WORD_NOTE)
    _add_romanisation(document, parts["romanisation"])

    for title, key in (
        ("3. Terjemahan Bahasa Melayu moden (bantuan AI)", "translation"),
        ("4. Ringkasan (bantuan AI)", "summary"),
    ):
        heading(title, key)
        # Paragraph spacing already separates paragraphs, so the model's blank lines are skipped.
        for line in [line for line in (parts[key].strip() or EMPTY).split("\n") if line.strip()]:
            _add_markdown_runs(document.add_paragraph(), line)

    heading("5. Maklumat penting (bantuan AI)", "knowledge")
    rows = []
    for key, label in KNOWLEDGE_MS:
        items = _knowledge_items(parts["knowledge"], key)
        rows.append((label, "; ".join(items) if items else "Tiada"))
    _plain_table(document, rows, label_width_cm=4.0, header=("Jenis", "Butiran"))

    _footer(document, file_name)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


BUILDERS = {"txt": build_txt, "docx": build_docx}


def build_export(record: dict[str, Any], fmt: str) -> bytes:
    if fmt not in BUILDERS:
        raise ValueError(f"Unsupported export format: {fmt}")
    return BUILDERS[fmt](record)
