"""
Method B romanisation: rule-based Jawi -> Rumi reverse-lookup dictionary.

Source data (mesolitica/jawi-ms-en on HuggingFace, gathered by the notebooks in
github.com/huseinzol05/malay-dataset/tree/master/normalization/rumi-jawi):
  - wikipedia-1word.json : [[rumi, jawi], ...] single-word pairs
  - rumi-set.json / jawi-set.json : index-aligned 1-6 word phrase windows
    ({"train": [...], "test": [...]}); only "train" is used here.
No license is declared on the HuggingFace dataset card; the gathering repo is
Apache-2.0 and the text is derived from Wikipedia. Record this in the thesis.

The source pairs are Rumi -> Jawi. This module inverts them into a
Jawi -> {Rumi: count} table. Because Jawi does not write short vowels, one Jawi
spelling can map to several Rumi words; lookups return the most frequent
candidate and flag the word as ambiguous when a runner-up is common enough.
Words not in the table are flagged as unknown and kept visible in the output.

Malay Wikipedia contains English text (titles, quotes, page furniture), so some
Jawi spellings map to English words (سوات -> suit, انديا -> and). The build therefore
also stores two word classes for the Rumi candidates (see classify_candidates):
  - malay: words in the Za'ba train-split Rumi vocabulary, or more frequent in Malay
    than in English according to wordfreq (frozen 2021 data, offline);
  - english: common English words (wordfreq) clearly more frequent in English than in
    Malay and absent from the train vocabulary.
At lookup time an English candidate loses to any other candidate, and a guess that is
not a Malay word (an English word, or a rare foreign name reached only through an
old-spelling rewrite) is replaced by a Malay word whose Jawi spelling is at most one
letter away, when one exists (rule "malay_rescue", always flagged ambiguous). Exact
matches that are not English, such as most proper nouns, are left alone. Only the
train split is ever read for the vocabulary; validation and test Rumi are refused.

Build the table (one-off):
    python jawi_dictionary.py build
Measure coverage on local ground-truth Jawi text:
    python jawi_dictionary.py coverage data/ground_truth/*.txt
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from jawi_normalise import (
    consonant_skeleton,
    normalise_jawi,
    normalise_separator,
    spelling_variants,
    tokenise_jawi,
)

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent / "data" / "method_b"
DEFAULT_LOOKUP_PATH = DATA_DIR / "jawi_rumi_lookup.json"

# A runner-up candidate with at least this share of the counts makes a word ambiguous.
AMBIGUITY_MIN_SHARE = 0.2

# Qalam writes the prefixes di- and ke- as detached single letters (د اندونيسيا).
# The dictionary has no reliable entry for a lone letter, so these are fixed.
CLITIC_OVERRIDES = {"د": "di", "ك": "ke"}

# Qalam also often joins these words to the next one (يڠتركنل = yang terkenal).
JOINED_PREFIXES = (("يڠ", "yang"), ("د", "di"), ("ك", "ke"))

# Word classes for Rumi candidates (wordfreq Zipf scale: 3.0 = once per million words).
DEFAULT_MALAY_VOCAB_PATH = Path(__file__).resolve().parent / "data" / "gold" / "romanisation" / "train.jsonl"
ENGLISH_MIN_ZIPF = 3.0  # common enough in English to be a real English word
ENGLISH_MARGIN = 0.5  # and at least ~3x more frequent in English than in Malay
MALAY_MIN_ZIPF = 2.0  # a Malay word by frequency: at least this common in Malay, and more than in English

UNKNOWN_OPEN, UNKNOWN_CLOSE = "⟦", "⟧"  # ⟦ ⟧ wrap unknown Jawi words in output

_RUMI_WORD_RE = re.compile(r"^[a-z]+(?:-[a-z]+)*$")
_JAWI_WORD_RE = re.compile("^[ء-غف-يٱ-ۓ]+(?:-[ء-غف-يٱ-ۓ]+)*$")
_QUOTES = "'\""
_EDGE_PUNCT = ".,;:!?()[]{}" + "،؛؟"


# ── Building the lookup table ────────────────────────────────────────────────


def clean_pair(rumi: str, jawi: str) -> tuple[str, str] | str:
    """
    Clean one Rumi/Jawi word pair.

    Returns (rumi, jawi) on success, or a rejection reason string.
    Wiki markup quotes ('' / ''') were transliterated into hamza (ء) on the
    Jawi side, so when quotes are stripped from Rumi they are stripped from
    the Jawi edges too.
    """
    rumi, jawi = rumi.strip(), jawi.strip()
    unquoted = rumi.strip(_QUOTES)
    if unquoted != rumi:
        rumi = unquoted
        jawi = jawi.strip(_QUOTES + "ء")
    rumi = rumi.strip(_EDGE_PUNCT).lower()
    jawi = normalise_jawi(jawi).strip(_EDGE_PUNCT)

    if not rumi or not jawi:
        return "empty"
    if not _RUMI_WORD_RE.match(rumi):
        return "rumi_not_alphabetic"
    if not _JAWI_WORD_RE.match(jawi):
        return "jawi_not_letters"
    if rumi.count("-") != jawi.count("-"):
        return "hyphen_mismatch"
    return rumi, jawi


def build_lookup(
    word_pairs: list[list[str]],
    phrase_pairs: list[tuple[str, str]] = (),
) -> tuple[dict[str, dict[str, int]], dict]:
    """Invert Rumi->Jawi pairs into a Jawi->{Rumi: count} table plus a build report."""
    table: dict[str, Counter] = defaultdict(Counter)
    report = {
        "word_pairs_read": len(word_pairs),
        "word_pairs_kept": 0,
        "phrase_pairs_read": len(phrase_pairs),
        "phrase_pairs_aligned": 0,
        "phrase_tokens_kept": 0,
        "rejected": Counter(),
    }

    for pair in word_pairs:
        if len(pair) != 2:
            report["rejected"]["malformed_row"] += 1
            continue
        cleaned = clean_pair(pair[0], pair[1])
        if isinstance(cleaned, str):
            report["rejected"][cleaned] += 1
            continue
        table[cleaned[1]][cleaned[0]] += 1
        report["word_pairs_kept"] += 1

    for rumi_phrase, jawi_phrase in phrase_pairs:
        rumi_words, jawi_words = rumi_phrase.split(), jawi_phrase.split()
        if len(rumi_words) != len(jawi_words):
            report["rejected"]["phrase_token_count_mismatch"] += 1
            continue
        report["phrase_pairs_aligned"] += 1
        for rumi, jawi in zip(rumi_words, jawi_words):
            cleaned = clean_pair(rumi, jawi)
            if isinstance(cleaned, str):
                report["rejected"][f"phrase_{cleaned}"] += 1
                continue
            table[cleaned[1]][cleaned[0]] += 1
            report["phrase_tokens_kept"] += 1

    entries = {jawi: dict(counts.most_common()) for jawi, counts in sorted(table.items())}
    report["rejected"] = dict(report["rejected"].most_common())
    report["jawi_entries"] = len(entries)
    report["ambiguous_entries"] = sum(1 for c in entries.values() if _is_ambiguous(list(c.items())))
    return entries, report


def load_malay_vocab(path: str | Path) -> set[str]:
    """
    Rumi words of the Za'ba gold train split, used as a Malay allow signal.

    Only the train split may be used: the validation and test Rumi are evaluation
    references, so a file whose name is not train.jsonl is refused.
    """
    from jawi_normalise import normalise_rumi_for_comparison

    path = Path(path)
    if path.name != "train.jsonl":
        raise ValueError(f"Only the train split may be used as the Malay vocabulary, not {path.name}")
    vocab: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            for word in normalise_rumi_for_comparison(json.loads(line)["rumi_sentence"]).split():
                vocab.update(word.split("-"))
                vocab.add(word)
    return vocab


def _wordfreq_zipf(word: str, lang: str) -> float:
    try:
        from wordfreq import zipf_frequency
    except ImportError as exc:  # build-time only dependency
        raise ImportError("Building the Method B word classes needs wordfreq: pip install wordfreq") from exc
    return zipf_frequency(word, lang)


def classify_candidates(
    entries: dict[str, dict[str, int]],
    malay_vocab: set[str] = frozenset(),
    zipf=_wordfreq_zipf,
) -> dict[str, list[str]]:
    """Split the table's Rumi candidates into Malay words and English-only words (others: neither)."""
    candidates = sorted({rumi for counts in entries.values() for rumi in counts})
    malay, english = [], []
    for rumi in candidates:
        if rumi in malay_vocab:
            malay.append(rumi)
            continue
        en, ms = zipf(rumi, "en"), zipf(rumi, "ms")
        if ms >= MALAY_MIN_ZIPF and ms > en:
            malay.append(rumi)
        elif en >= ENGLISH_MIN_ZIPF and en - ms >= ENGLISH_MARGIN:
            english.append(rumi)
    return {"malay": malay, "english": english}


def build_from_files(data_dir: Path = DATA_DIR, include_phrases: bool = True) -> tuple[dict, dict]:
    word_pairs = json.loads((data_dir / "wikipedia-1word.json").read_text(encoding="utf-8"))
    phrase_pairs: list[tuple[str, str]] = []
    if include_phrases:
        rumi_set = json.loads((data_dir / "rumi-set.json").read_text(encoding="utf-8"))
        jawi_set = json.loads((data_dir / "jawi-set.json").read_text(encoding="utf-8"))
        if len(rumi_set["train"]) != len(jawi_set["train"]):
            raise ValueError("rumi-set.json and jawi-set.json train splits are not index-aligned")
        phrase_pairs = list(zip(rumi_set["train"], jawi_set["train"]))
    return build_lookup(word_pairs, phrase_pairs)


# ── Looking words up ─────────────────────────────────────────────────────────


def _is_ambiguous(candidates: list[tuple[str, int]]) -> bool:
    if len(candidates) < 2:
        return False
    total = sum(count for _, count in candidates)
    return candidates[1][1] / total >= AMBIGUITY_MIN_SHARE


@dataclass
class WordLookup:
    """Lookup outcome for one Jawi word."""

    jawi: str
    rumi: str | None
    status: str  # "known" | "ambiguous" | "unknown"
    rule: str = "exact"  # which spelling variant matched, or "clitic_override"
    candidates: list[tuple[str, int]] = field(default_factory=list)


@dataclass
class DictionaryRomanisation:
    """Method B output: romanised text plus per-word evidence."""

    text: str
    words: list[WordLookup]

    @property
    def word_count(self) -> int:
        return len(self.words)

    @property
    def unknown_words(self) -> list[WordLookup]:
        return [w for w in self.words if w.status == "unknown"]

    @property
    def ambiguous_words(self) -> list[WordLookup]:
        return [w for w in self.words if w.status == "ambiguous"]

    @property
    def coverage(self) -> float:
        """Share of words the dictionary could romanise (known or ambiguous)."""
        if not self.words:
            return 0.0
        return 1 - len(self.unknown_words) / len(self.words)

    def case_log(self) -> list[dict]:
        """Ambiguous and unknown words, for the thesis limitations discussion."""
        return [asdict(w) for w in self.words if w.status != "known"]

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "word_count": self.word_count,
            "coverage": round(self.coverage, 4),
            "unknown_count": len(self.unknown_words),
            "ambiguous_count": len(self.ambiguous_words),
            "cases": self.case_log(),
        }


def _within_one_edit(a: str, b: str) -> bool:
    """True when a and b differ by at most one inserted, deleted or substituted letter."""
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) > len(b):
        a, b = b, a
    i = j = edits = 0
    while i < len(a) and j < len(b):
        if a[i] != b[j]:
            edits += 1
            if edits > 1:
                return False
            if len(a) == len(b):
                i += 1
            j += 1
        else:
            i += 1
            j += 1
    return edits + (len(b) - j) <= 1


class JawiRumiDictionary:
    def __init__(
        self,
        entries: dict[str, dict[str, int]],
        malay: set[str] | None = None,
        english: set[str] | None = None,
    ):
        self.entries = entries
        # Without word classes (old lookup files, small test tables) lookups behave as before.
        self.malay = set(malay) if malay is not None else None
        self.english = set(english or ())
        self._skeletons: dict[str, Counter] | None = None
        self._skeleton_keys: dict[str, list[str]] | None = None

    @classmethod
    def load(cls, path: str | Path = DEFAULT_LOOKUP_PATH) -> "JawiRumiDictionary":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"Method B lookup table not found at {path}. Build it with: python jawi_dictionary.py build"
            )
        data = json.loads(path.read_text(encoding="utf-8"))
        classes = data.get("word_classes")
        if not classes:
            logger.warning("Method B lookup %s has no word classes; rebuild it to filter English words.", path)
            return cls(data["entries"])
        return cls(data["entries"], malay=classes["malay"], english=classes["english"])

    def lookup_word(self, jawi_word: str) -> WordLookup:
        """
        Look up one word, trying in order:
        1. the word and its old-spelling variants (counts pooled, so a rare noisy
           exact entry cannot beat a common modern spelling),
        2. a detached-prefix split (يڠ / د / ك joined to the next word),
        3. the consonant skeleton (always flagged ambiguous).
        """
        if jawi_word in CLITIC_OVERRIDES:
            return WordLookup(jawi_word, CLITIC_OVERRIDES[jawi_word], "known", "clitic_override")

        exact = self._lookup_variants(jawi_word)
        if exact:
            return exact

        for prefix, prefix_rumi in JOINED_PREFIXES:
            rest = jawi_word[len(prefix) :]
            if jawi_word.startswith(prefix) and len(rest) >= 3:
                rest_result = self._lookup_variants(rest)
                if rest_result:
                    return WordLookup(
                        jawi_word,
                        f"{prefix_rumi} {rest_result.rumi}",
                        rest_result.status,
                        f"prefix_split+{rest_result.rule}",
                        rest_result.candidates,
                    )

        skeleton_counts = self._skeleton_index().get(consonant_skeleton(jawi_word))
        if skeleton_counts:
            candidates = skeleton_counts.most_common(5)
            guess = self._prefer_malay(
                WordLookup(jawi_word, candidates[0][0], "ambiguous", "consonant_skeleton", candidates)
            )
            if guess:
                return guess

        return WordLookup(jawi_word, None, "unknown")

    def _lookup_variants(self, jawi_word: str) -> WordLookup | None:
        pooled: Counter = Counter()
        rule_for: dict[str, str] = {}
        for variant, rule in spelling_variants(jawi_word):
            for rumi, count in self.entries.get(variant, {}).items():
                pooled[rumi] += count
                rule_for.setdefault(rumi, rule)
        if not pooled:
            return None
        candidates = pooled.most_common(5)
        status = "ambiguous" if _is_ambiguous(pooled.most_common()) else "known"
        return self._prefer_malay(
            WordLookup(jawi_word, candidates[0][0], status, rule_for[candidates[0][0]], candidates)
        )

    def _prefer_malay(self, result: WordLookup) -> WordLookup | None:
        """
        Replace a guess that is not a Malay word with a Malay word one letter away, when
        there is one. Applies to English words and to anything reached only through an
        old-spelling rewrite or the consonant skeleton; an exact match that is not English
        (most proper nouns) is kept. An English word reached only through a rewrite or the
        skeleton, with no Malay alternative, is dropped (None): on the Za'ba train and
        validation rows such guesses were wrong 476 times out of 479.
        """
        if self.malay is None or result.rumi in self.malay:
            return result
        if result.rule == "exact" and result.rumi not in self.english:
            return result
        rescued = self._malay_rescue(result.jawi)
        if rescued:
            return rescued
        if result.rumi in self.english and result.rule != "exact":
            return None
        return result

    def _malay_rescue(self, jawi_word: str) -> WordLookup | None:
        """
        A Malay word whose Jawi spelling shares the consonant skeleton and is at most one
        letter from the word (or one of its old-spelling variants): Qalam often omits a
        vowel letter, so سوات is سواتو suatu and سفرت is سڤرتي seperti. Closest spelling
        first, then the most frequent. Always flagged ambiguous.
        """
        variants = [variant for variant, _ in spelling_variants(jawi_word)]
        best: dict[str, tuple[int, int]] = {}  # rumi -> (distance, count)
        for jawi in self._skeleton_index_keys().get(consonant_skeleton(jawi_word), ()):
            if jawi in variants:
                distance = 0
            elif any(_within_one_edit(jawi, variant) for variant in variants):
                distance = 1
            else:
                continue
            for rumi, count in self.entries[jawi].items():
                if rumi not in self.malay:
                    continue
                old = best.get(rumi)
                if old is None or distance < old[0]:
                    best[rumi] = (distance, count)
                elif distance == old[0]:
                    best[rumi] = (distance, old[1] + count)
        if not best:
            return None
        ranked = sorted(best.items(), key=lambda item: (item[1][0], -item[1][1], item[0]))
        candidates = [(rumi, count) for rumi, (_, count) in ranked[:5]]
        return WordLookup(jawi_word, candidates[0][0], "ambiguous", "malay_rescue", candidates)

    def _skeleton_index_keys(self) -> dict[str, list[str]]:
        """Consonant-skeleton -> Jawi spellings in the table, built on first use."""
        if self._skeleton_keys is None:
            self._skeleton_keys = defaultdict(list)
            for jawi in self.entries:
                self._skeleton_keys[consonant_skeleton(jawi)].append(jawi)
        return self._skeleton_keys

    def _skeleton_index(self) -> dict[str, Counter]:
        """Consonant-skeleton -> {Rumi: count}, built on first use."""
        if self._skeletons is None:
            self._skeletons = defaultdict(Counter)
            for jawi, counts in self.entries.items():
                self._skeletons[consonant_skeleton(jawi)].update(counts)
        return self._skeletons

    def romanise(self, jawi_text: str) -> DictionaryRomanisation:
        """Romanise Jawi text word by word. Never raises on unknown words."""
        parts: list[str] = []
        words: list[WordLookup] = []

        for token in tokenise_jawi(normalise_jawi(jawi_text)):
            if not token.is_word:
                parts.append(normalise_separator(token.text))
                continue

            result = self.lookup_word(token.text)
            if result.status == "unknown" and "-" in token.text:
                result = self._lookup_hyphenated(token.text)
            words.append(result)

            if result.rumi is None:
                parts.append(f"{UNKNOWN_OPEN}{token.text}{UNKNOWN_CLOSE}")
            elif token.reduplicated:
                parts.append(f"{result.rumi}-{result.rumi}")
            else:
                parts.append(result.rumi)

        output = DictionaryRomanisation(text="".join(parts), words=words)
        for case in output.case_log():
            logger.debug("Method B %s word: %s", case["status"], case["jawi"])
        return output

    def _lookup_hyphenated(self, jawi_word: str) -> WordLookup:
        """Look up each half of a hyphenated word that is missing as a whole."""
        halves = [self.lookup_word(part) for part in jawi_word.split("-")]
        if any(h.rumi is None for h in halves):
            return WordLookup(jawi_word, None, "unknown")
        status = "ambiguous" if any(h.status == "ambiguous" for h in halves) else "known"
        return WordLookup(jawi_word, "-".join(h.rumi for h in halves), status, "hyphen_split")


# ── CLI ──────────────────────────────────────────────────────────────────────


def _cmd_build(args: argparse.Namespace) -> None:
    import hashlib
    from importlib.metadata import version

    entries, report = build_from_files(Path(args.data_dir), include_phrases=not args.words_only)
    payload: dict = {"meta": report, "entries": entries}
    if not args.no_word_classes:
        vocab_path = Path(args.malay_vocab)
        vocab = load_malay_vocab(vocab_path) if vocab_path.exists() else set()
        if not vocab:
            logger.warning("No Malay vocabulary at %s: word classes use wordfreq only.", vocab_path)
        classes = classify_candidates(entries, vocab)
        payload["word_classes"] = classes
        report["word_classes"] = {
            "malay_candidates": len(classes["malay"]),
            "english_candidates": len(classes["english"]),
            "malay_vocab_file": vocab_path.name if vocab else None,
            "malay_vocab_sha256": hashlib.sha256(vocab_path.read_bytes()).hexdigest() if vocab else None,
            "malay_vocab_words": len(vocab),
            "wordfreq_version": version("wordfreq"),
            "english_min_zipf": ENGLISH_MIN_ZIPF,
            "english_margin": ENGLISH_MARGIN,
            "malay_min_zipf": MALAY_MIN_ZIPF,
        }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Lookup table written to {output}")


def _cmd_coverage(args: argparse.Namespace) -> None:
    dictionary = JawiRumiDictionary.load(args.lookup)
    words, cases = [], []
    for name in args.files:
        result = dictionary.romanise(Path(name).read_text(encoding="utf-8"))
        words.extend(result.words)
        cases.extend({"file": name, **case} for case in result.case_log())

    rules = Counter(w.rule for w in words if w.status != "unknown")
    summary = {
        "files": len(args.files),
        "words": len(words),
        "known": sum(w.status == "known" for w in words),
        "ambiguous": sum(w.status == "ambiguous" for w in words),
        "unknown": sum(w.status == "unknown" for w in words),
        "matched_by_rule": dict(rules.most_common()),
    }
    summary["coverage"] = round(1 - summary["unknown"] / max(1, len(words)), 4)
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if args.cases_out:
        Path(args.cases_out).write_text(
            "\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + "\n", encoding="utf-8"
        )
        print(f"Ambiguous/unknown cases written to {args.cases_out}")


def main() -> None:
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Method B Jawi->Rumi reverse-lookup dictionary.")
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="Build the lookup table from the downloaded source files.")
    build.add_argument("--data-dir", default=str(DATA_DIR))
    build.add_argument("--output", default=str(DEFAULT_LOOKUP_PATH))
    build.add_argument("--words-only", action="store_true", help="Skip the rumi-set/jawi-set phrase windows.")
    build.add_argument("--malay-vocab", default=str(DEFAULT_MALAY_VOCAB_PATH),
                       help="Za'ba gold train.jsonl whose Rumi words count as Malay (train split only).")
    build.add_argument("--no-word-classes", action="store_true",
                       help="Skip the Malay/English word classes (reproduces the pre-7 Dec 2026 lookup).")
    build.set_defaults(func=_cmd_build)

    coverage = sub.add_parser("coverage", help="Report dictionary coverage on Jawi text files.")
    coverage.add_argument("files", nargs="+")
    coverage.add_argument("--lookup", default=str(DEFAULT_LOOKUP_PATH))
    coverage.add_argument("--cases-out", default=None, help="Write ambiguous/unknown cases as JSONL.")
    coverage.set_defaults(func=_cmd_coverage)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
