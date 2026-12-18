"""
Is the OCR text of an upload Jawi at all? Checked before the paid AI stages (OpenRouter) run.

An upload that is not a Majalah Qalam page (an English PDF, a photo, a blank page) still goes
through OCR, which runs locally and costs nothing. Its text is then checked here, and when it
does not look like Jawi the translation, summary and knowledge stages are skipped, so no
OpenRouter credit is spent on it. The run ends as failed with a message the page shows in Malay.

Three checks, each with its own setting (0 turns a check off):

    MIN_JAWI_LETTERS          at least this many Arabic-script letters (default 10): a blank page,
                              a photo or a page with a few stray marks has fewer
    MIN_JAWI_LETTER_SHARE     at least this share of all letters is Arabic script (default 0.5):
                              an English or Rumi page read by a Latin OCR is mostly Latin letters
    MIN_DICTIONARY_COVERAGE   at least this share of words is found by the Method B dictionary
                              (default 0.3): the Jawi-trained TrOCR writes Jawi-looking letters even
                              for an English page, but they rarely form Malay words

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

NOT_JAWI_ERROR = "The page does not look like Jawi text, so the AI stages were skipped to save cost."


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


def check_jawi_text(text: str, coverage: Callable[[str], float] | None = None) -> dict[str, Any]:
    """
    The three checks on OCR text. Returns the measured values, the limits used, whether the text
    passed and, when it did not, the reason. `coverage` gives the Method B dictionary coverage.
    """
    letters = [ch for ch in text if unicodedata.category(ch).startswith("L")]
    jawi = sum(1 for ch in letters if is_arabic_letter(ch))
    share = jawi / len(letters) if letters else 0.0
    limits = {
        "min_jawi_letters": _setting("MIN_JAWI_LETTERS", DEFAULT_MIN_JAWI_LETTERS),
        "min_jawi_letter_share": _setting("MIN_JAWI_LETTER_SHARE", DEFAULT_MIN_JAWI_LETTER_SHARE),
        "min_dictionary_coverage": _setting("MIN_DICTIONARY_COVERAGE", DEFAULT_MIN_DICTIONARY_COVERAGE),
    }
    result: dict[str, Any] = {
        "passed": True,
        "reason": None,
        "jawi_letters": jawi,
        "jawi_letter_share": round(share, 4),
        "dictionary_coverage": None,
        **limits,
    }
    if jawi < limits["min_jawi_letters"]:
        result.update(passed=False, reason=f"only {jawi} Jawi letters were read")
        return result
    if share < limits["min_jawi_letter_share"]:
        result.update(passed=False, reason=f"only {share:.0%} of the letters read are Jawi")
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


def dictionary_coverage(text: str) -> float:
    """Method B dictionary coverage of the text (the same lookup the romanisation stage uses)."""
    import romanisation_agent

    return romanisation_agent.default_dictionary().romanise(text).coverage
