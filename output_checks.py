"""
Output checks on the translation and summary (runtime, flags only).

They never stop the pipeline and never change an output. Each check that fails
adds a flag to its stage, and any flag sets needs_review so a person looks at
the result. This is separate from the Inter-Method Agreement Gate (romanisation),
the Runtime Fault Handler (exceptions, timeouts, empty output) and the offline
Stage Evaluation Metrics.

Checks:
  FR06 translation
    - language:      the output reads as Malay (share of common Malay function words,
                     more Malay than English function words, little Arabic script left)
    - length_ratio:  translation length / source length is between 0.5 and 2.0
  FR07 summary
    - sentence_count: 3 to 5 sentences
    - length_ratio:   summary length is at most 40% of the translation
  Grounding (summary)
    - every number and every capitalised name in the summary appears in the translation
  Entity sources (advisory, never counted)
    - people, places and organisations whose names are not close to any word of the
      romanised source are listed for the reviewer

Lengths are characters after collapsing whitespace.
"""

from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

TRANSLATION_LENGTH_RATIO = (0.5, 2.0)
SUMMARY_SENTENCES = (3, 5)
SUMMARY_MAX_LENGTH_RATIO = 0.40
MIN_MALAY_WORD_SHARE = 0.10   # share of words that are common Malay function words
MAX_ARABIC_SCRIPT_SHARE = 0.20  # share of letters still in Arabic script (untranslated Jawi)

# Common Malay function words. Modern Malay prose is usually 20-35% these words.
MALAY_WORDS = frozenset("""
yang dan di ke dari daripada ini itu dengan untuk pada dalam tidak ada akan oleh adalah ialah
kepada telah sudah juga atau kerana karena bagi saya kami kita mereka ia dia beliau sebagai tetapi
lebih boleh seperti maka pun lagi bahawa bahwa satu para orang tersebut iaitu yaitu antara setelah
jika apabila hanya masih belum semua serta supaya agar namun sangat tentang hingga sehingga
manakala kini dahulu nya mana apa siapa bila bagaimana mengapa amat harus perlu dapat
""".split())

ENGLISH_WORDS = frozenset("""
the and of to is in that for with was are be this it on as by from at an have has not were which
""".split())

# Capitalised words that start sentences without being names.
SENTENCE_STARTERS = MALAY_WORDS | frozenset("""
artikel teks penulis rencana tulisan ringkasan karangan petikan menurut selain walau secara
keseluruhannya akhirnya kesimpulannya oleh sebab justeru selepas sebelum semasa ketika
""".split())

NAME_CONNECTORS = frozenset({"bin", "binti", "bte", "al", "van", "de"})

# A capitalised first word that is this common in Malay (wordfreq Zipf scale) is taken as an
# ordinary word in sentence position ("Walaupun", "Pertemuan"), unless the summary also
# capitalises it in the middle of a sentence, which marks it as a name.
COMMON_WORD_MIN_ZIPF = 4.0


def _is_common_malay_word(word: str) -> bool:
    try:
        from wordfreq import zipf_frequency
    except ImportError:  # pragma: no cover - wordfreq is in requirements.txt
        return False
    return zipf_frequency(word.lower(), "ms") >= COMMON_WORD_MIN_ZIPF

_WORD = re.compile(r"[^\W\d_](?:[\w'’-]*\w)?")
_NUMBER = re.compile(r"\d+(?:[.,:/]\d+)*")
_ARABIC = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿﭐ-﷿ﹰ-﻿]")
# Abbreviations whose full stop does not end a sentence.
_ABBREVIATIONS = frozenset({"dr", "tn", "hj", "hjh", "en", "pn", "prof", "sdn", "bhd", "no", "dll", "dsb", "spt", "mr", "mrs", "st"})


def _collapse(text: str) -> str:
    return " ".join((text or "").split())


def _ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def _flag(code: str, message: str, **details: Any) -> dict[str, Any]:
    return {"code": code, "message": message, **details}


# ── FR06 translation ─────────────────────────────────────────────────


def language_profile(text: str) -> dict[str, Any]:
    words = [word.lower() for word in _WORD.findall(text or "")]
    letters = [char for char in text or "" if char.isalpha()]
    arabic = sum(1 for char in letters if _ARABIC.match(char))
    malay = sum(1 for word in words if word in MALAY_WORDS)
    english = sum(1 for word in words if word in ENGLISH_WORDS)
    return {
        "words": len(words),
        "malay_word_share": _ratio(malay, len(words)) or 0.0,
        "english_word_share": _ratio(english, len(words)) or 0.0,
        "arabic_script_share": _ratio(arabic, len(letters)) or 0.0,
    }


def is_malay(profile: dict[str, Any]) -> bool:
    return (
        profile["words"] > 0
        and profile["malay_word_share"] >= MIN_MALAY_WORD_SHARE
        and profile["malay_word_share"] > profile["english_word_share"]
        and profile["arabic_script_share"] <= MAX_ARABIC_SCRIPT_SHARE
    )


def check_translation(translation: str, source: str) -> dict[str, Any]:
    """FR06: the translation is Malay and its length is 0.5 to 2.0 times the source."""
    text, src = _collapse(translation), _collapse(source)
    profile = language_profile(text)
    ratio = _ratio(len(text), len(src))
    low, high = TRANSLATION_LENGTH_RATIO
    flags = []
    if not text:
        flags.append(_flag("empty", "The translation is empty."))
    elif not is_malay(profile):
        flags.append(_flag(
            "language", "The translation does not read as Malay.",
            malay_word_share=profile["malay_word_share"], english_word_share=profile["english_word_share"],
            arabic_script_share=profile["arabic_script_share"],
        ))
    if text and (ratio is None or not low <= ratio <= high):
        flags.append(_flag(
            "length_ratio", f"Translation/source length ratio {ratio} is outside {low}-{high}.",
            ratio=ratio, allowed=[low, high],
        ))
    return {
        "status": "flagged" if flags else "passed",
        "flags": flags,
        "metrics": {**profile, "length_ratio": ratio, "chars": len(text), "source_chars": len(src)},
    }


# ── FR07 summary ─────────────────────────────────────────────────────


def split_sentences(text: str) -> list[str]:
    """Split on . ! ? followed by a space or the end, keeping abbreviations and initials together."""
    text = _collapse(text)
    sentences, start = [], 0
    for match in re.finditer(r"[.!?]+(?=\s|$)", text):
        before = text[start:match.start()].split()
        last = before[-1].lower().strip("'\"(") if before else ""
        if match.group() == "." and (last in _ABBREVIATIONS or (len(last) == 1 and last.isalpha())):
            continue
        sentence = text[start:match.end()].strip()
        if sentence:
            sentences.append(sentence)
        start = match.end()
    rest = text[start:].strip()
    if rest:
        sentences.append(rest)
    return sentences


def check_summary(summary: str, translation: str) -> dict[str, Any]:
    """FR07: 3 to 5 sentences and at most 40% of the translation's length."""
    text, source = _collapse(summary), _collapse(translation)
    count = len(split_sentences(text))
    ratio = _ratio(len(text), len(source))
    low, high = SUMMARY_SENTENCES
    flags = []
    if not text:
        flags.append(_flag("empty", "The summary is empty."))
    else:
        if not low <= count <= high:
            flags.append(_flag("sentence_count", f"The summary has {count} sentence(s); {low}-{high} expected.",
                               sentences=count, allowed=[low, high]))
        if ratio is None or ratio > SUMMARY_MAX_LENGTH_RATIO:
            flags.append(_flag(
                "length_ratio",
                f"Summary/translation length ratio {ratio} is above {SUMMARY_MAX_LENGTH_RATIO}.",
                ratio=ratio, max_ratio=SUMMARY_MAX_LENGTH_RATIO,
            ))
    return {
        "status": "flagged" if flags else "passed",
        "flags": flags,
        "metrics": {"sentences": count, "length_ratio": ratio, "chars": len(text)},
    }


# ── Grounding ────────────────────────────────────────────────────────


def summary_numbers(summary: str) -> list[str]:
    return list(dict.fromkeys(match.group().rstrip(".,:/") for match in _NUMBER.finditer(summary or "")))


def summary_names(summary: str) -> list[str]:
    """
    Capitalised names in the summary: runs of capitalised words, joined by connectors
    such as "bin". A sentence-initial word is dropped from its run when only its position
    capitalises it: a listed starter ("Artikel", "Menurut"), or a common Malay word
    ("Walaupun") that the summary never capitalises in the middle of a sentence.
    """
    sentences = split_sentences(summary)
    mid_sentence_capitals = {
        match.group().lower()
        for sentence in sentences
        for index, match in enumerate(_WORD.finditer(sentence))
        if index and match.group()[0].isupper()
    }

    def positional(token: str) -> bool:
        word = token.lower()
        if word in SENTENCE_STARTERS:
            return True
        return word not in mid_sentence_capitals and _is_common_malay_word(word)

    names = []
    for sentence in sentences:
        matches = list(_WORD.finditer(sentence))
        run: list[str] = []
        previous_abbreviation = False
        for index, match in enumerate(matches):
            token = match.group()
            gap = sentence[matches[index - 1].end():match.start()].strip() if index else ""
            # Punctuation between two words (a comma, a bracket) ends a name; the full stop
            # after a title or an initial ("Dr.", "A.") does not.
            if run and gap and not (previous_abbreviation and gap == "."):
                names.append(" ".join(run))
                run = []
            following_text = sentence[match.end():match.end() + 1]
            previous_abbreviation = following_text == "." and (
                token.lower() in _ABBREVIATIONS or (len(token) == 1 and token.isupper())
            )
            if previous_abbreviation:
                continue  # titles and initials are left out of the name
            following = matches[index + 1].group() if index + 1 < len(matches) else ""
            if token[0].isupper():
                starts_clause = index == 0 or gap.endswith(":")  # a capital after a colon is positional too
                if not (starts_clause and positional(token)):
                    run.append(token)
            elif run and token.lower() in NAME_CONNECTORS and following[:1].isupper():
                run.append(token)
            elif run:
                names.append(" ".join(run))
                run = []
        if run:
            names.append(" ".join(run))
    return list(dict.fromkeys(names))


def _appears(phrase: str, text: str) -> bool:
    """Whole-word, case-insensitive match after collapsing whitespace."""
    pattern = r"(?<!\w)" + r"\s+".join(re.escape(part) for part in phrase.split()) + r"(?!\w)"
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


def check_grounding(summary: str, translation: str) -> dict[str, Any]:
    """List every number and capitalised name in the summary that the translation does not contain."""
    numbers, names = summary_numbers(summary), summary_names(summary)
    source = _collapse(translation)
    missing_numbers = [number for number in numbers if not re.search(rf"(?<!\d){re.escape(number)}(?!\d)", source)]
    missing_names = [name for name in names if not _appears(name, source)]
    flags = []
    if missing_numbers:
        flags.append(_flag("ungrounded_numbers", "Numbers in the summary that are not in the translation.",
                           items=missing_numbers))
    if missing_names:
        flags.append(_flag("ungrounded_names", "Capitalised names in the summary that are not in the translation.",
                           items=missing_names))
    return {
        "status": "flagged" if flags else "passed",
        "flags": flags,
        "metrics": {"numbers_checked": len(numbers), "names_checked": len(names)},
    }


# ── Entity sources (advisory) ────────────────────────────────────────

ENTITY_KINDS = ("people", "places", "organizations")
ENTITY_MATCH_MIN_RATIO = 0.70  # difflib similarity of a name word to its closest source word


def _source_words(texts: list[str]) -> set[str]:
    words = set()
    for text in texts:
        for token in _WORD.findall(text or ""):
            token = token.lower()
            words.add(token)
            words.update(part for part in re.split(r"[-'’]", token) if part)
    return words


def _closest(word: str, candidates: set[str]) -> float:
    from difflib import SequenceMatcher

    return max((SequenceMatcher(None, word, other).ratio() for other in candidates), default=0.0)


def check_entity_sources(knowledge: Any, sources: list[str]) -> dict[str, Any]:
    """
    Advisory: people, places and organisations whose name words are not close to any word of the
    romanised source (Method B and Method A together). The translation and knowledge agents can
    fill in a name the OCR garbled, which the summary grounding check cannot see.

    Common Malay words ("Pulau", "Presiden") are skipped, since the agents modernise them.
    On the 5 validation articles (C2, 8 Dec 2026) this listed 4 of 95 entities, all correct
    foreign names that neither romanisation renders, so it is shown to the reviewer and never
    counted as a flag or used for needs_review.
    """
    if not isinstance(knowledge, dict) or not any(_collapse(text) for text in sources):
        return _skipped("No knowledge output or no romanised source.")
    candidates = _source_words(sources)
    checked, unverified = 0, []
    for kind in ENTITY_KINDS:
        for entity in knowledge.get(kind) or []:
            if not isinstance(entity, str):
                continue
            parts = (part for token in _WORD.findall(entity.lower()) for part in re.split(r"[-'’]", token))
            words = [
                word for word in parts
                if len(word) > 2 and word not in NAME_CONNECTORS and not _is_common_malay_word(word)
            ]
            if not words:
                continue
            checked += 1
            if any(_closest(word, candidates) < ENTITY_MATCH_MIN_RATIO for word in words):
                unverified.append(entity)
    unverified = list(dict.fromkeys(unverified))
    advisories = []
    if unverified:
        advisories.append(_flag(
            "unverified_entities",
            "Names not found in the romanised source. Check them against the scan.",
            items=unverified,
        ))
    return {
        "status": "advisory" if advisories else "passed",
        "flags": [],  # never counted: see the docstring
        "advisories": advisories,
        "metrics": {"entities_checked": checked, "unverified": len(unverified)},
    }


# ── All checks ───────────────────────────────────────────────────────


def _skipped(reason: str) -> dict[str, Any]:
    return {"status": "skipped", "flags": [], "reason": reason}


def run_output_checks(
    *,
    source: str,
    translation: str,
    summary: str,
    summary_skipped: bool = False,
    knowledge: Any = None,
    other_sources: tuple[str, ...] = (),
) -> dict[str, Any]:
    """
    Run every check. `source` is the text the translation agent received (the romanised text);
    `other_sources` are further romanisations of the same Jawi (Method A) for the advisory
    entity check, which runs only when `knowledge` is given.
    Returns {"translation", "summary", "grounding", ["entity_sources"], "flag_count", "needs_review"}.
    flag_count and needs_review count the first three only.
    """
    checks = {"translation": check_translation(translation, source)}
    if summary_skipped:
        reason = "Summary skipped for short text."
        checks["summary"], checks["grounding"] = _skipped(reason), _skipped(reason)
    else:
        checks["summary"] = check_summary(summary, translation)
        checks["grounding"] = check_grounding(summary, translation) if _collapse(summary) else _skipped("No summary.")
    flag_count = sum(len(stage["flags"]) for stage in checks.values())
    if knowledge is not None:
        checks["entity_sources"] = check_entity_sources(knowledge, [source, *other_sources])
    return {**checks, "flag_count": flag_count, "needs_review": flag_count > 0}


def safe_output_checks(**kwargs: Any) -> dict[str, Any]:
    """run_output_checks that never raises: a crash in a check becomes a review flag."""
    try:
        return run_output_checks(**kwargs)
    except Exception as exc:  # noqa: BLE001 - the checks must never stop the pipeline
        logger.exception("Output checks failed.")
        return {"error": f"{type(exc).__name__}: {exc}", "flag_count": 1, "needs_review": True}


def flagged_stages(checks: dict[str, Any]) -> list[str]:
    return [name for name, stage in checks.items() if isinstance(stage, dict) and stage.get("flags")]
