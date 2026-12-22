"""
Is the OCR text of an upload Jawi at all? Checked before the paid AI stages (OpenRouter) run.

An upload that is not a Majalah Qalam page (an English PDF, a photo, a blank page) still goes
through OCR, which runs locally and costs nothing. Its text is then checked here, and when it
does not look like Jawi the translation, summary and knowledge stages are skipped, so no
OpenRouter credit is spent on it. The run ends as failed with a message the page shows in Malay.

Four checks, each with its own setting (0 turns a check off):

    MIN_JAWI_LETTERS          at least this many Arabic-script letters (default 10): a blank page,
                              a photo or a page with a few stray marks has fewer
    MIN_JAWI_LETTER_SHARE     at least this share of all letters is Arabic script (default 0.5):
                              an English or Rumi page read by a Latin OCR is mostly Latin letters
    MIN_OCR_MEAN_CONFIDENCE   the TrOCR model's mean line confidence is at least this (default 0.85).
                              TrOCR only knows Jawi: on an English page it does not write English but
                              Jawi words it learned from Qalam, which pass the letter and dictionary
                              checks (an English business poster on 21 Dec 2026: 1,230 Jawi letters,
                              99.8% Jawi, 85% dictionary coverage). It is unsure while doing so: mean
                              confidence 0.63 there, against 0.994 on the real Qalam pages 1950_07_003
                              (2 pages) and 1950_07_004 (3 pages). Only checked for an OCR provider
                              whose confidence was measured this way (TrOCR, `jawi_confidence_check`);
                              Tesseract and the test fixture are not judged on it
    MIN_DICTIONARY_COVERAGE   at least this share of words is found by the Method B dictionary
                              (default 0.3): catches Jawi letters that form no words. It does NOT
                              catch TrOCR's invented Qalam words (see the confidence check above)

The defaults are cautious, chosen to never stop a real Qalam page rather than to catch every bad
upload; the numbers of each run are kept in stages.ocr.jawi_check so they can be tuned from real
uploads. If the dictionary cannot be loaded, the coverage check is skipped (the romanisation
stage reports that problem itself).
"""

from __future__ import annotations

import logging
import unicodedata
from typing import Any, Callable

from llm_text_runtime import env_value

logger = logging.getLogger(__name__)

DEFAULT_MIN_JAWI_LETTERS = 10
DEFAULT_MIN_JAWI_LETTER_SHARE = 0.5
DEFAULT_MIN_DICTIONARY_COVERAGE = 0.3
DEFAULT_MIN_OCR_MEAN_CONFIDENCE = 0.85

NOT_JAWI_ERROR = "The page does not look like Jawi text, so the AI stages were skipped to save cost."
# The confidence check also stops real Jawi that TrOCR cannot read: a Qalam page scanned at 150 DPI
# with 23 letters read (1950_07_001, 0.72), a modern Jawi PDF (0.63). "Not Jawi" would be untrue there.
UNSURE_OCR_ERROR = ("The OCR model could not read this page with confidence, so the AI stages were skipped "
                    "to save cost.")


def _setting(name: str, default: float) -> float:
    raw = env_value(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("%s=%r is not a number; using %s.", name, raw, default)
        return default


def is_arabic_letter(ch: str) -> bool:
    return unicodedata.category(ch).startswith("L") and unicodedata.name(ch, "").startswith("ARABIC")


def check_jawi_text(text: str, coverage: Callable[[str], float] | None = None,
                    mean_confidence: float | None = None) -> dict[str, Any]:
    """
    The checks on OCR text. Returns the measured values, the limits used, whether the text passed
    and, when it did not, the reason. `coverage` gives the Method B dictionary coverage;
    `mean_confidence` is the OCR model's mean line confidence, None when it is not to be judged.
    """
    letters = [ch for ch in text if unicodedata.category(ch).startswith("L")]
    jawi = sum(1 for ch in letters if is_arabic_letter(ch))
    share = jawi / len(letters) if letters else 0.0
    limits = {
        "min_jawi_letters": _setting("MIN_JAWI_LETTERS", DEFAULT_MIN_JAWI_LETTERS),
        "min_jawi_letter_share": _setting("MIN_JAWI_LETTER_SHARE", DEFAULT_MIN_JAWI_LETTER_SHARE),
        "min_dictionary_coverage": _setting("MIN_DICTIONARY_COVERAGE", DEFAULT_MIN_DICTIONARY_COVERAGE),
        "min_ocr_mean_confidence": _setting("MIN_OCR_MEAN_CONFIDENCE", DEFAULT_MIN_OCR_MEAN_CONFIDENCE),
    }
    result: dict[str, Any] = {
        "passed": True,
        "reason": None,
        "jawi_letters": jawi,
        "jawi_letter_share": round(share, 4),
        "dictionary_coverage": None,
        "ocr_mean_confidence": None if mean_confidence is None else round(float(mean_confidence), 4),
        **limits,
    }
    if jawi < limits["min_jawi_letters"]:
        result.update(passed=False, reason=f"only {jawi} Jawi letters were read")
        return result
    if share < limits["min_jawi_letter_share"]:
        result.update(passed=False, reason=f"only {share:.0%} of the letters read are Jawi")
        return result
    if mean_confidence is not None and mean_confidence < limits["min_ocr_mean_confidence"]:
        result.update(passed=False, check="ocr_confidence", reason=(
            f"the OCR model was unsure of what it read (mean confidence {mean_confidence:.2f}, "
            f"at least {limits['min_ocr_mean_confidence']:.2f} needed)"))
        return result
    if coverage is not None and limits["min_dictionary_coverage"] > 0:
        try:
            covered = float(coverage(text))
        except Exception:  # noqa: BLE001 - a missing dictionary must not stop the run here
            logger.exception("Dictionary coverage check skipped.")
            return result
        result["dictionary_coverage"] = round(covered, 4)
        if covered < limits["min_dictionary_coverage"]:
            result.update(passed=False, reason=f"only {covered:.0%} of the words are known Malay words")
    return result


# ── Scan quality: flags a run for review, never stops it ─────────────────────────────────────
#
# The TrOCR model and the YOLO line detector were trained on Qalam pages rendered at 400 DPI
# (pdf_render.TROCR_RENDER_DPI). Below half of that, each line has under half the pixel height the
# models learned from, and words are dropped or misread while the text can still look like Jawi
# and pass the checks above. Such a run must not end "completed" (shown as "Selesai"): it ends
# "needs_review", with the reason shown in Malay. The output is kept, as for the agreement gate.
#
#     MIN_SCAN_DPI    a scan below this resolution is flagged (default 200, half the training DPI).
#                     For a PDF this is the DPI of the scanned image on the page (pdf_render.scan_resolution).
#                     A PNG or JPEG has no reliable page size, so its long side must be at least
#                     MIN_SCAN_DPI x 8.27 in (A5, smaller than a Qalam page), 1654 px at the default:
#                     any Qalam page scanned at MIN_SCAN_DPI or more passes.
#     a page whose OCR text has fewer than MIN_JAWI_LETTERS Jawi letters (10, the floor above for a
#                     whole upload) is flagged as near empty, so one blank or unreadable page in a
#                     longer upload is not hidden by the others.
#     a page TrOCR was unsure of, below MIN_OCR_MEAN_CONFIDENCE (0.85, the floor above for a whole
#                     upload), is flagged when another page was read well. The check above uses the mean
#                     over every line of the upload, so good Qalam pages hide an English page beside them,
#                     and the Jawi words TrOCR invents for it reach the translation and the summary.
#
# 0 turns MIN_SCAN_DPI off; MIN_JAWI_LETTERS=0 and MIN_OCR_MEAN_CONFIDENCE=0 turn their page check off
# with the whole-upload one.

DEFAULT_MIN_SCAN_DPI = 200
# The long side of an A5 page in inches. A Qalam page is larger, so this never flags a real page at the minimum DPI.
SMALLEST_PAGE_LONG_SIDE_IN = 8.27


def check_scan_quality(resolution: list[dict], ocr_pages: list[dict], *, check_resolution: bool = True,
                       check_confidence: bool = False) -> dict[str, Any]:
    """
    Flags for a low-resolution page, a page whose OCR text is (nearly) empty, and a page the OCR
    model was unsure of.

    `resolution` comes from pdf_render.scan_resolution, `ocr_pages` from the OCR stage (pages that
    failed are skipped: they already mark the stage incomplete). `check_resolution` is False for an
    OCR provider that never looks at the image (the test fixture). `check_confidence` is True only for
    a provider whose confidence was measured this way (TrOCR, `jawi_confidence_check`).
    """
    min_dpi = _setting("MIN_SCAN_DPI", DEFAULT_MIN_SCAN_DPI)
    min_letters = _setting("MIN_JAWI_LETTERS", DEFAULT_MIN_JAWI_LETTERS)
    min_confidence = _setting("MIN_OCR_MEAN_CONFIDENCE", DEFAULT_MIN_OCR_MEAN_CONFIDENCE)
    min_long_side = round(min_dpi * SMALLEST_PAGE_LONG_SIDE_IN)
    flags: list[dict[str, Any]] = []

    if check_resolution and min_dpi > 0:
        for entry in resolution:
            dpi, long_side = entry.get("dpi"), entry.get("long_side_px")
            if dpi is not None and dpi < min_dpi:
                flags.append({"code": "low_resolution", "page": entry["page"], "dpi": dpi,
                              "message": f"page {entry['page']} was scanned at about {dpi:.0f} DPI (at least {min_dpi:.0f} needed)"})
            elif dpi is None and long_side is not None and long_side < min_long_side:
                flags.append({"code": "low_resolution", "page": entry["page"], "long_side_px": long_side,
                              "message": f"page {entry['page']} is {long_side} px on its long side (at least {min_long_side} needed)"})

    if min_letters > 0:
        for page in ocr_pages:
            if page.get("status") != "completed":
                continue
            text = " ".join(line.get("text") or "" for line in page.get("lines") or [])
            letters = sum(1 for ch in text if is_arabic_letter(ch))
            if letters < min_letters:
                flags.append({"code": "little_text", "page": page["page"], "jawi_letters": letters,
                              "message": f"only {letters} Jawi letters were read from page {page['page']}"})

    if check_confidence and min_confidence > 0:
        near_empty = {flag["page"] for flag in flags if flag["code"] == "little_text"}
        judged = [page for page in ocr_pages
                  if page.get("status") == "completed" and page.get("mean_confidence") is not None]
        unsure = [page for page in judged if page["mean_confidence"] < min_confidence]
        # When every page is unsure the whole upload is stopped by check_jawi_text, with its own message.
        if len(unsure) < len(judged):
            for page in unsure:
                if page["page"] in near_empty:
                    continue  # already flagged, for a clearer reason
                confidence = page["mean_confidence"]
                flags.append({"code": "unsure_page", "page": page["page"], "mean_confidence": confidence,
                              "message": f"the OCR model was unsure of page {page['page']} (mean confidence "
                                         f"{confidence:.2f}, at least {min_confidence:.2f} needed)"})

    return {
        "passed": not flags,
        "flags": flags,
        "pages": resolution,
        "resolution_checked": bool(check_resolution and min_dpi > 0),
        "min_scan_dpi": min_dpi,
        "min_long_side_px": min_long_side,
        "min_jawi_letters_per_page": min_letters,
        "confidence_checked": bool(check_confidence and min_confidence > 0),
        "min_page_confidence": min_confidence,
    }


def skip_error(jawi_check: dict[str, Any]) -> str:
    """The run's error when the check failed: why the AI stages were skipped, with the measured reason."""
    message = UNSURE_OCR_ERROR if jawi_check.get("check") == "ocr_confidence" else NOT_JAWI_ERROR
    return f"{message} Reason: {jawi_check['reason']}."


def dictionary_coverage(text: str) -> float:
    """Method B dictionary coverage of the text (the same lookup the romanisation stage uses)."""
    import romanisation_agent

    return romanisation_agent.default_dictionary().romanise(text).coverage
