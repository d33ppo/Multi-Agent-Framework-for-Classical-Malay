"""
Upload type detection and page rendering.

The file type is decided by the first bytes of the content, never by the file
name or the Content-Type header. A PDF is rendered to one PNG per page with
PyMuPDF. A PNG or JPEG upload is treated as a one-page document.
"""

from __future__ import annotations

import io
from typing import Iterator

import pymupdf
from PIL import Image

from llm_text_runtime import _get_int_env

DEFAULT_RENDER_DPI = 300
# The TrOCR model and the YOLO line detector were trained on pages rendered at 400 DPI.
TROCR_RENDER_DPI = 400

# The page image shown to a reader is a smaller JPEG copy: a 400 DPI PNG of a scanned page is
# several megabytes, which is slow through the UAT tunnel. 1600 px wide keeps Jawi print readable.
PREVIEW_MAX_WIDTH = 1600
PREVIEW_JPEG_QUALITY = 82

# Leading bytes that identify each accepted type.
MAGIC_BYTES = {
    "pdf": b"%PDF-",
    "png": b"\x89PNG\r\n\x1a\n",
    "jpg": b"\xff\xd8\xff",
}


class UnreadableDocumentError(ValueError):
    """The upload has an accepted type but cannot be opened or has no pages."""


def detect_file_type(data: bytes) -> str | None:
    """Return "pdf", "png" or "jpg" from the content, or None for anything else."""
    for file_type, magic in MAGIC_BYTES.items():
        if data.startswith(magic):
            return file_type
    return None


def render_dpi(ocr_provider: str | None = None) -> int:
    """PDF_RENDER_DPI when set; otherwise the DPI the chosen OCR provider expects."""
    default = TROCR_RENDER_DPI if ocr_provider == "trocr" else DEFAULT_RENDER_DPI
    return _get_int_env("PDF_RENDER_DPI") or default


def _open_pdf(data: bytes) -> pymupdf.Document:
    try:
        document = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # noqa: BLE001 - PyMuPDF raises several error types for bad files
        raise UnreadableDocumentError(f"The PDF could not be opened: {exc}") from exc
    if document.needs_pass:
        raise UnreadableDocumentError("The PDF is password protected.")
    if document.page_count == 0:
        raise UnreadableDocumentError("The PDF has no pages.")
    return document


def _open_image(data: bytes) -> pymupdf.Pixmap:
    try:
        pixmap = pymupdf.Pixmap(data)
    except Exception as exc:  # noqa: BLE001
        raise UnreadableDocumentError(f"The image could not be read: {exc}") from exc
    if pixmap.colorspace is None or pixmap.colorspace.n > 3:  # for example CMYK JPEG
        pixmap = pymupdf.Pixmap(pymupdf.csRGB, pixmap)
    return pixmap


def count_pages(data: bytes, file_type: str) -> int:
    """Open the upload to check it is readable and return its page count."""
    if file_type == "pdf":
        with _open_pdf(data) as document:
            return document.page_count
    _open_image(data)
    return 1


def iter_page_pngs(data: bytes, file_type: str, dpi: int | None = None) -> Iterator[bytes]:
    """Yield one PNG per page, in page order. Pages are produced one at a time to limit memory use."""
    if file_type != "pdf":
        yield _open_image(data).tobytes("png")
        return

    dpi = dpi or render_dpi()
    with _open_pdf(data) as document:
        for page in document:
            yield page.get_pixmap(dpi=dpi, alpha=False).tobytes("png")


def scan_resolution(data: bytes, file_type: str) -> list[dict]:
    """
    How much detail each page of the upload really has, before it is rendered.

    A PDF page is rendered at 400 DPI for TrOCR whatever its source, so a 100 DPI scan inside a PDF
    becomes a 400 DPI image with no more detail in it. The real resolution is that of the scanned
    image on the page: its pixels over the space it fills, in dots per inch. Only an image covering
    at least half the page counts as the scan; a page without one (a born-digital PDF) gets None.
    The area is used, not the width, so a scan placed sideways gives the same number.

    A PNG or JPEG has no reliable page size (phone photos say 72 DPI whatever their size), so it
    gets dpi None and the length of its long side in pixels instead.
    """
    if file_type != "pdf":
        pixmap = _open_image(data)
        return [{"page": 1, "source": "image", "dpi": None, "long_side_px": max(pixmap.width, pixmap.height)}]

    pages = []
    with _open_pdf(data) as document:
        for number, page in enumerate(document, start=1):
            page_area = page.rect.width * page.rect.height
            best_area, dpi = 0.0, None
            for info in page.get_image_info():
                x0, y0, x1, y1 = info["bbox"]
                area = (x1 - x0) * (y1 - y0)  # in points, 72 to the inch
                if area <= best_area or info.get("width", 0) <= 0 or info.get("height", 0) <= 0:
                    continue
                best_area = area
                dpi = ((info["width"] * info["height"]) / area) ** 0.5 * 72
            if page_area <= 0 or best_area < 0.5 * page_area:
                dpi = None
            pages.append({"page": number, "source": "pdf", "dpi": round(dpi, 1) if dpi else None, "long_side_px": None})
    return pages


def render_page_png(data: bytes, file_type: str, page_number: int, dpi: int | None = None) -> bytes:
    """
    One page as a PNG, numbered from 1, exactly as iter_page_pngs renders it for OCR. Used to show
    the full-size page again without keeping every rendered PNG. IndexError for a page out of range.
    """
    if file_type != "pdf":
        if page_number != 1:
            raise IndexError(page_number)
        return _open_image(data).tobytes("png")
    dpi = dpi or render_dpi()
    with _open_pdf(data) as document:
        if not 1 <= page_number <= document.page_count:
            raise IndexError(page_number)
        return document[page_number - 1].get_pixmap(dpi=dpi, alpha=False).tobytes("png")


def page_preview_jpeg(png: bytes, max_width: int = PREVIEW_MAX_WIDTH) -> bytes:
    """A smaller JPEG copy of a rendered page for the screen. The stored PNG (what OCR read) is unchanged."""
    with Image.open(io.BytesIO(png)) as image:
        image = image.convert("L" if image.mode in ("1", "L", "LA", "I", "I;16") else "RGB")
        if image.width > max_width:
            height = max(1, round(image.height * max_width / image.width))
            image = image.resize((max_width, height), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        image.save(out, "JPEG", quality=PREVIEW_JPEG_QUALITY, optimize=True, progressive=True)
        return out.getvalue()
