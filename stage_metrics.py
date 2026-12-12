"""
Stage Evaluation Metrics (offline, for thesis reporting — NOT a runtime gate).

| Stage                | Method                                             |
|----------------------|----------------------------------------------------|
| OCR (page level)     | Matched-line CER and page CER vs jawi_corrected    |
| Romanisation         | BLEU + chrF vs Majalah Qalam romanised gold text   |
| Translation          | Human rubric (adequacy, and fluency where rated, 1-5) |
| Summarisation        | ROUGE-1/2/L vs human-written reference summaries   |
| Knowledge extraction | Precision/recall/F1 vs manually tagged gold entities |

LLM-as-a-judge is deliberately not used anywhere (rejected by panel/supervisor).

The pre-registered downstream evaluation (scripts/eval_downstream.py) also uses
rubric_report (rubric with error tags, agreement, bootstrap intervals, C2 minus C1),
summary_article_scores (ROUGE plus chrF), entity_f1(normalised=True) and its
micro_empty_gold_fp result, and bootstrap_ci.

Inputs:
  romanisation : JSONL, one {"id", "hypothesis", "reference"} per line
  summary      : JSONL, one {"id", "hypothesis", "reference"?} per line
  knowledge    : JSONL, one {"id", "prediction": {...}, "gold"?: {...}} per line
  rubric       : CSV with columns item_id, rater, adequacy and, where rated, fluency
                 (the sheets of 12 Dec 2026 rate adequacy and the NAME tag only)
  OCR page metrics : run scripts/eval_page_cer.py, which calls the functions below

For summary and knowledge, a row without "reference"/"gold" is scored against the
locked reference data/gold/references/<id>.json. Summary and knowledge scoring
first checks every locked reference against ocr_training/results/references_sha256.txt
and refuses to score if any file is missing, changed or unlisted. The references are
only ever read.

Knowledge gold items may list variants separated by "|"; a prediction matches an item
when it equals any variant (case-insensitive, whitespace collapsed), and each gold item
is matched once. A field with an empty gold list is "n/a" for that article.

Usage:
    python stage_metrics.py verify-references
    python stage_metrics.py romanisation eval/romanisation.jsonl
    python stage_metrics.py summary eval/summaries.jsonl
    python stage_metrics.py knowledge eval/knowledge.jsonl
    python stage_metrics.py rubric eval/translation_rubric.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path
from statistics import mean, stdev

# Themes and claims are free text, so exact-match F1 is only meaningful for named entities.
ENTITY_FIELDS = ("people", "places", "dates", "organizations")
RUBRIC_SCALE = (1, 5)
NOT_APPLICABLE = "n/a"

PROJECT_DIR = Path(__file__).resolve().parent
REFERENCES_DIR = Path("data/gold/references")  # locked, gitignored, read-only
REFERENCES_HASH_FILE = Path("ocr_training/results/references_sha256.txt")


def romanisation_scores(hypotheses: list[str], references: list[str]) -> dict:
    """Corpus BLEU and chrF (sacrebleu defaults) against gold Rumi text."""
    import sacrebleu

    _check_aligned(hypotheses, references)
    return {
        "items": len(hypotheses),
        "bleu": round(sacrebleu.corpus_bleu(hypotheses, [references]).score, 2),
        "chrf": round(sacrebleu.corpus_chrf(hypotheses, [references]).score, 2),
    }


def cer(hypotheses: list[str], references: list[str]) -> float:
    """Corpus character error rate: total edit distance / total reference characters."""
    import Levenshtein

    _check_aligned(hypotheses, references)
    total = sum(len(ref) for ref in references)
    edits = sum(Levenshtein.distance(hyp, ref) for hyp, ref in zip(hypotheses, references))
    return round(edits / total, 4) if total else 0.0


def summary_scores(hypotheses: list[str], references: list[str]) -> dict:
    """Mean ROUGE-1/2/L F-measure. No stemming: the Porter stemmer is English-only."""
    from rouge_score import rouge_scorer

    _check_aligned(hypotheses, references)
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    scores = [scorer.score(ref, hyp) for hyp, ref in zip(hypotheses, references)]
    return {
        "items": len(scores),
        **{name: round(mean(s[name].fmeasure for s in scores), 4) for name in ("rouge1", "rouge2", "rougeL")},
    }


def _norm_entity(value: object) -> str:
    """Case-insensitive, whitespace collapsed."""
    return " ".join(str(value).lower().split())


# Normalised entity match (secondary result, rules fixed in the pre-registered design of 5 Dec 2026).
ENTITY_PUNCTUATION = re.compile(r"[.,'\u2019\u2018-]")
PERSONAL_TITLES = frozenset(
    "tuan encik enche inche che haji hajah hj dato datuk dr prof ustaz sir mr mrs".split()
)  # royal and hereditary titles (sultan, raja, tengku, tunku, syed, tun) are part of the name
DATE_PREFIXES = frozenset({"tahun", "pada"})


def normalise_entity(value: object, field: str | None = None) -> str:
    """
    The normalised match: lowercase; delete . , ' and hyphens; strip leading personal titles
    (and, for dates, a leading "tahun" or "pada"); then Za'ba to modern spelling (ch -> c,
    sh -> sy, word-initial dz -> z). Titles are stripped before the spelling change so that
    "Che'" is still recognised. A value that is only a title keeps its words.
    """
    words = ENTITY_PUNCTUATION.sub("", str(value).lower()).split()
    strip = PERSONAL_TITLES | (DATE_PREFIXES if field == "dates" else frozenset())
    start = 0
    while start < len(words) - 1 and words[start] in strip:
        start += 1
    text = " ".join(words[start:])
    return re.sub(r"\bdz", "z", text.replace("ch", "c").replace("sh", "sy"))


def gold_variants(item: object, norm=_norm_entity) -> set[str]:
    """A gold item may list accepted variants separated by "|"."""
    return {norm(part) for part in str(item).split("|") if norm(part)}


def _max_matching(preds: list[str], golds: list[set[str]]) -> dict[int, int]:
    """One-to-one matching of predictions to gold items (augmenting paths). Returns {gold index: pred index}."""
    options = [[g for g, variants in enumerate(golds) if pred in variants] for pred in preds]
    owner: dict[int, int] = {}

    def assign(p: int, seen: set[int]) -> bool:
        for g in options[p]:
            if g in seen:
                continue
            seen.add(g)
            if g not in owner or assign(owner[g], seen):
                owner[g] = p
                return True
        return False

    for p in range(len(preds)):
        assign(p, set())
    return owner


def match_field(predicted: list, gold: list, norm=_norm_entity) -> dict:
    """
    Match one field of one article. A prediction matches a gold item when it equals any
    of the item's variants; each gold item can be matched once. Repeated predictions
    (after normalising) count once. `norm` is the comparison form (strict by default).
    """
    shown: dict[str, str] = {}
    for value in predicted or []:
        key = norm(value)
        if key:
            shown.setdefault(key, str(value).strip())
    preds = list(shown)
    gold_items = [str(item).strip() for item in gold or [] if gold_variants(item, norm)]
    owner = _max_matching(preds, [gold_variants(item, norm) for item in gold_items])
    matched_preds = set(owner.values())
    return {
        "tp": len(owner),
        "fp": len(preds) - len(owner),
        "fn": len(gold_items) - len(owner),
        "matched": [[shown[preds[p]], gold_items[g]] for g, p in sorted(owner.items())],
        "unmatched_predictions": [shown[p] for i, p in enumerate(preds) if i not in matched_preds],
        "missed_gold": [item for g, item in enumerate(gold_items) if g not in owner],
    }


def _prf_raw(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def _rounded(precision: float, recall: float, f1: float) -> dict:
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def prf(tp: int, fp: int, fn: int) -> dict:
    return _rounded(*_prf_raw(tp, fp, fn))


def _macro(scores: list[tuple[float, float, float]]) -> dict | str:
    if not scores:
        return NOT_APPLICABLE
    return _rounded(*(mean(s[i] for s in scores) for i in range(3)))


def entity_f1(
    predictions: list[dict],
    golds: list[dict],
    fields: tuple[str, ...] = ENTITY_FIELDS,
    ids: list[str] | None = None,
    normalised: bool = False,
) -> dict:
    """
    Exact-match entity precision/recall/F1 with "|" gold variants and one-to-one matching.

    A field whose gold list is empty for an article is reported as "n/a" for that article:
    it is left out of every average, and its predictions are listed under
    "na_field_predictions" instead of being counted as false positives.
    "micro_empty_gold_fp" is the micro average with those predictions counted as false
    positives instead, for references annotated exhaustively (an empty list means "none in
    the text"). It is the primary entity result of the pre-registered design.

    normalised=True compares with normalise_entity instead of the strict form.

    Returns per-article scores, micro averages (pooled counts) and macro averages
    (mean of the per-article scores), each overall and per field.
    """
    _check_aligned(predictions, golds)
    ids = [str(i) for i in ids] if ids is not None else [str(i) for i in range(len(golds))]
    if len(ids) != len(golds):
        raise ValueError("ids and golds differ in length.")

    def norm_for(field: str):
        return (lambda value: normalise_entity(value, field)) if normalised else _norm_entity

    per_article: dict[str, dict] = {}
    na_predictions: dict[str, dict[str, list[str]]] = {}
    na_counts = {f: 0 for f in fields}  # distinct predictions in fields whose gold list is empty
    field_totals = {f: [0, 0, 0] for f in fields}
    field_article_scores: dict[str, list] = {f: [] for f in fields}
    article_scores = []

    for article, pred, gold in zip(ids, predictions, golds):
        per_field: dict[str, object] = {}
        counts = [0, 0, 0]
        article_na = 0
        for f in fields:
            norm = norm_for(f)
            gold_list = [item for item in gold.get(f) or [] if gold_variants(item, norm)]
            if not gold_list:
                per_field[f] = NOT_APPLICABLE
                extra = [str(v).strip() for v in pred.get(f) or [] if norm(v)]
                if extra:
                    na_predictions.setdefault(article, {})[f] = list(dict.fromkeys(extra))
                    na_counts[f] += len({norm(v) for v in extra})
                    article_na += len({norm(v) for v in extra})
                continue
            result = match_field(pred.get(f) or [], gold_list, norm)
            tp, fp, fn = result["tp"], result["fp"], result["fn"]
            raw = _prf_raw(tp, fp, fn)
            per_field[f] = {**_rounded(*raw), **result}
            field_article_scores[f].append(raw)
            for i, n in enumerate((tp, fp, fn)):
                counts[i] += n
                field_totals[f][i] += n
        scored = any(per_field[f] != NOT_APPLICABLE for f in fields)
        if scored:
            raw = _prf_raw(*counts)
            article_scores.append(raw)
            overall = {**_rounded(*raw), "tp": counts[0], "fp": counts[1], "fn": counts[2]}
        else:
            overall = NOT_APPLICABLE
        per_article[article] = {"overall": overall, "per_field": per_field, "empty_gold_predictions": article_na}

    pooled = [sum(field_totals[f][i] for f in fields) for i in range(3)]
    scored_fields = [f for f in fields if field_article_scores[f]]
    with_fp = {f: (field_totals[f][0], field_totals[f][1] + na_counts[f], field_totals[f][2]) for f in fields}
    return {
        "items": len(golds),
        "fields": list(fields),
        "match": "normalised" if normalised else "strict",
        "micro": {
            "overall": prf(*pooled) if scored_fields else NOT_APPLICABLE,
            "per_field": {f: prf(*field_totals[f]) if field_article_scores[f] else NOT_APPLICABLE for f in fields},
        },
        "micro_empty_gold_fp": {
            "overall": {**prf(*(sum(with_fp[f][i] for f in fields) for i in range(3))),
                        "empty_gold_predictions": sum(na_counts.values())},
            "per_field": {f: prf(*with_fp[f]) for f in fields},
        },
        "macro": {
            "overall": _macro(article_scores),
            "per_field": {f: _macro(field_article_scores[f]) for f in fields},
        },
        "per_article": per_article,
        "na_field_predictions": na_predictions,
    }


def quadratic_weighted_kappa(a: list[int], b: list[int], scale: tuple[int, int] = RUBRIC_SCALE) -> float | None:
    """
    Cohen's kappa with quadratic weights for two raters on an ordinal scale:
    1 - sum(w * observed) / sum(w * expected), w = (i - j)^2 / (k - 1)^2.
    None when it is undefined (no pairs, or expected disagreement is zero).
    """
    if len(a) != len(b):
        raise ValueError("Both raters need the same number of ratings.")
    low, high = scale
    k = high - low + 1
    n = len(a)
    if n == 0 or k < 2:
        return None
    observed = [[0] * k for _ in range(k)]
    for x, y in zip(a, b):
        if not (low <= x <= high and low <= y <= high):
            raise ValueError(f"Ratings outside {low}-{high}: {x}, {y}")
        observed[x - low][y - low] += 1
    rows = [sum(observed[i]) for i in range(k)]
    cols = [sum(observed[i][j] for i in range(k)) for j in range(k)]
    weight = [[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)]
    disagreement = sum(weight[i][j] * observed[i][j] for i in range(k) for j in range(k))
    expected = sum(weight[i][j] * rows[i] * cols[j] / n for i in range(k) for j in range(k))
    if expected == 0:
        return None
    return round(1 - disagreement / expected, 4)


def _mean_stdev(values: list[int]) -> dict:
    return {
        "mean": round(mean(values), 3) if values else None,
        "stdev": round(stdev(values), 3) if len(values) > 1 else None,
    }


RUBRIC_CRITERIA = ("adequacy", "fluency")


def rated_criteria(rows: list[dict]) -> tuple[str, ...]:
    """
    The criteria the rows carry: adequacy always, fluency only where it was rated (the
    sheets of the amendment of 12 Dec 2026 rate adequacy alone).
    """
    present = tuple(c for c in RUBRIC_CRITERIA if rows and c in rows[0])
    if "adequacy" not in present:
        raise ValueError("Rubric rows need an adequacy column.")
    return present


def rated_tags(rows: list[dict]) -> tuple[str, ...]:
    """The error tags the rows carry (all five before 12 Dec 2026, NAME alone after)."""
    return tuple(t for t in RUBRIC_TAGS if rows and t in rows[0])


def rubric_summary(rows: list[dict], criteria: tuple[str, ...] | None = None) -> dict:
    """
    Aggregate human adequacy/fluency ratings (1-5) for the translation stage: mean and
    sample stdev overall and per rater, and quadratic weighted Cohen's kappa when there
    are exactly two raters (computed on the items both rated). Only the criteria the
    rows carry are aggregated.
    """
    low, high = RUBRIC_SCALE
    criteria = criteria or rated_criteria(rows)
    raters = sorted({r["rater"] for r in rows})
    result = {"ratings": len(rows), "items": len({r["item_id"] for r in rows}), "raters": raters}
    for criterion in criteria:
        values = [int(r[criterion]) for r in rows]
        bad = [v for v in values if not low <= v <= high]
        if bad:
            raise ValueError(f"{criterion} ratings outside {low}-{high}: {bad}")
        summary = _mean_stdev(values)
        summary["per_rater"] = {
            rater: _mean_stdev([int(r[criterion]) for r in rows if r["rater"] == rater]) for rater in raters
        }
        if len(raters) == 2:
            by_rater = [{r["item_id"]: int(r[criterion]) for r in rows if r["rater"] == rater} for rater in raters]
            shared = sorted(set(by_rater[0]) & set(by_rater[1]))
            summary["kappa_quadratic"] = quadratic_weighted_kappa(
                [by_rater[0][i] for i in shared], [by_rater[1][i] for i in shared]
            )
            summary["kappa_items"] = len(shared)
        else:
            summary["kappa_quadratic"] = None
            summary["kappa_note"] = f"Kappa needs exactly 2 raters; found {len(raters)}."
        result[criterion] = summary
    return result


BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 42
RUBRIC_TAGS = ("OMIT", "ADD", "NAME", "MEAN", "OLD")
TAG_TRUE = frozenset({"1", "x", "y", "yes", "true"})
TAG_FALSE = frozenset({"", "0", "n", "no", "false"})


def bootstrap_ci(units: list, statistic, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED,
                 level: float = 0.95) -> list[float] | None:
    """
    Percentile bootstrap interval of statistic(sample of units), resampling the units with
    replacement (passages for rubric scores, articles for summary and entity scores).
    None with fewer than 2 units.
    """
    import random

    if len(units) < 2:
        return None
    rng = random.Random(seed)
    values = sorted(statistic([units[rng.randrange(len(units))] for _ in units]) for _ in range(resamples))
    tail = (1 - level) / 2
    low = values[int(tail * resamples)]
    high = values[min(resamples - 1, int((1 - tail) * resamples))]
    return [round(low, 4), round(high, 4)]


def micro_f1_from_counts(counts: list[tuple[int, int, int]]) -> float:
    """Micro F1 of pooled (tp, fp, fn) counts, for resampling articles."""
    return _prf_raw(*(sum(c[i] for c in counts) for i in range(3)))[2]


def summary_article_scores(hypothesis: str, reference: str) -> dict:
    """ROUGE-1/2/L F-measure (no stemming) and sentence chrF of one summary against its reference."""
    import sacrebleu
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    scores = scorer.score(reference, hypothesis)
    return {
        **{name: round(scores[name].fmeasure, 4) for name in ("rouge1", "rouge2", "rougeL")},
        "chrf": round(sacrebleu.sentence_chrf(hypothesis, [reference]).score, 2),
        "words": len(hypothesis.split()),
    }


def parse_tag(value: object) -> int:
    text = str(value or "").strip().lower()
    if text in TAG_TRUE:
        return 1
    if text in TAG_FALSE:
        return 0
    raise ValueError(f"Tag value must be blank/0/1 (or y/n, x): {value!r}")


def cohen_kappa_binary(a: list[int], b: list[int]) -> float | None:
    """Unweighted Cohen's kappa for two raters' yes/no tags. None when undefined."""
    n = len(a)
    if n == 0 or n != len(b):
        return None
    observed = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    if expected == 1:
        return None
    return round((observed - expected) / (1 - expected), 4)


def _item_level(rows: list[dict], tags: tuple[str, ...],
                criteria: tuple[str, ...] = RUBRIC_CRITERIA) -> dict[str, dict]:
    """Per item: the mean of the raters' scores and tags, plus the passage and condition."""
    items: dict[str, dict] = {}
    for r in rows:
        item = items.setdefault(r["item_id"], {"passage_id": r.get("passage_id"), "condition": r.get("condition"),
                                               **{c: [] for c in criteria}, **{t: [] for t in tags}})
        for c in criteria:
            item[c].append(int(r[c]))
        for t in tags:
            item[t].append(parse_tag(r.get(t)))
    return {k: {**v, **{c: mean(v[c]) for c in (*criteria, *tags)}} for k, v in items.items()}


def _agreement(rows: list[dict], tags: tuple[str, ...], criteria: tuple[str, ...] = RUBRIC_CRITERIA) -> dict:
    """Agreement between exactly two raters on the items both rated."""
    raters = sorted({r["rater"] for r in rows})
    if len(raters) != 2:
        return {"note": f"Agreement needs exactly 2 raters; found {len(raters)}."}
    by_rater = [{r["item_id"]: r for r in rows if r["rater"] == rater} for rater in raters]
    shared = sorted(set(by_rater[0]) & set(by_rater[1]))
    out: dict = {"raters": raters, "shared_items": len(shared)}
    for criterion in criteria:
        a = [int(by_rater[0][i][criterion]) for i in shared]
        b = [int(by_rater[1][i][criterion]) for i in shared]
        out[criterion] = {
            "kappa_quadratic": quadratic_weighted_kappa(a, b) if shared else None,
            "exact": round(sum(x == y for x, y in zip(a, b)) / len(shared), 4) if shared else None,
            "within_1": round(sum(abs(x - y) <= 1 for x, y in zip(a, b)) / len(shared), 4) if shared else None,
            "mean_difference": round(mean(a) - mean(b), 3) if shared else None,  # first rater minus second
        }
    for t in tags:
        a = [parse_tag(by_rater[0][i].get(t)) for i in shared]
        b = [parse_tag(by_rater[1][i].get(t)) for i in shared]
        out[t] = {
            "agreement": round(sum(x == y for x, y in zip(a, b)) / len(shared), 4) if shared else None,
            "kappa": cohen_kappa_binary(a, b),
        }
    return out


def rubric_report(rows: list[dict], tags: tuple[str, ...] | None = None,
                  criteria: tuple[str, ...] | None = None) -> dict:
    """
    The pre-registered translation rubric result. Rows carry item_id, passage_id, condition,
    rater, adequacy, fluency and the error tags (blank/0/1). By default only the criteria and
    tags the rows carry are reported: the sheets of 12 Dec 2026 rate adequacy and NAME only, so
    fluency and the other tags are then absent from the report, not zero.

    An item's score is the mean of the raters who rated it; a tag's value on an item is the
    share of its raters who ticked it, and a tag rate is the mean over items. Per condition:
    item-level means with 95% bootstrap intervals over passages, the share of items with
    adequacy 4 or more, tag rates, and rubric_summary (per-rater means and kappa). Agreement
    is reported on all shared items, and C2 minus C1 is a paired difference by passage.
    """
    low, high = RUBRIC_SCALE
    criteria = criteria or rated_criteria(rows)
    tags = rated_tags(rows) if tags is None else tags
    for r in rows:
        for criterion in criteria:
            if not low <= int(r[criterion]) <= high:
                raise ValueError(f"{criterion} rating outside {low}-{high} for item {r['item_id']}: {r[criterion]}")
    items = _item_level(rows, tags, criteria)
    conditions = sorted({i["condition"] for i in items.values()})
    report: dict = {"ratings": len(rows), "items": len(items), "criteria": list(criteria), "tags": list(tags),
                    "conditions": {}, "agreement": _agreement(rows, tags, criteria)}
    for condition in conditions:
        chosen = [i for i in items.values() if i["condition"] == condition]
        block: dict = {"items": len(chosen)}
        for criterion in criteria:
            values = [i[criterion] for i in chosen]
            block[criterion] = {"mean": round(mean(values), 3), "ci95": bootstrap_ci(values, mean)}
        block["share_adequacy_4_plus"] = round(sum(i["adequacy"] >= 4 for i in chosen) / len(chosen), 4)
        block["tag_rates"] = {t: round(mean(i[t] for i in chosen), 4) for t in tags}
        block["per_rater"] = rubric_summary([r for r in rows if r.get("condition") == condition], criteria)
        report["conditions"][condition] = block
    if {"C1", "C2"} <= set(conditions):
        by_passage = {c: {i["passage_id"]: i for i in items.values() if i["condition"] == c} for c in ("C1", "C2")}
        paired = sorted(set(by_passage["C1"]) & set(by_passage["C2"]))
        report["c2_minus_c1"] = {"passages": len(paired)}
        for criterion in criteria:
            diffs = [by_passage["C2"][p][criterion] - by_passage["C1"][p][criterion] for p in paired]
            report["c2_minus_c1"][criterion] = {
                "mean": round(mean(diffs), 3) if diffs else None, "ci95": bootstrap_ci(diffs, mean)}
    return report


def _box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_lines(pred_boxes: list, gold_boxes: list, threshold: float = 0.5) -> list[tuple[int, int]]:
    """
    Greedy one-to-one matching at IoU >= threshold, most confident prediction first
    (the rule of yolo_prefill.match_stats). Boxes are (x1, y1, x2, y2[, conf]).
    Returns (pred_index, gold_index) pairs.
    """
    order = sorted(range(len(pred_boxes)), key=lambda i: -(pred_boxes[i][4] if len(pred_boxes[i]) > 4 else 1))
    used, pairs = set(), []
    for i in order:
        best, best_j = 0.0, None
        for j, gold in enumerate(gold_boxes):
            if j in used:
                continue
            value = _box_iou(pred_boxes[i], gold)
            if value > best:
                best, best_j = value, j
        if best >= threshold:
            used.add(best_j)
            pairs.append((i, best_j))
    return pairs


def _ratio(numerator: float, denominator: float) -> float | None:
    return round(numerator / denominator, 6) if denominator else None


def matched_line_cer(pred_lines: list[tuple], gold_lines: list[tuple], threshold: float = 0.5) -> dict:
    """
    Page-level OCR error that does not depend on reading order. Lines are (box, text).
    Matched pairs are scored by edit distance, a missed gold line counts as deleting
    all its characters and an extra predicted line as inserting all of its own.
    CER = edits / gold characters, so it can go above 1 on a page full of false lines.
    Also returns detector precision and recall at the same IoU threshold.
    """
    from Levenshtein import distance

    pairs = match_lines([box for box, _ in pred_lines], [box for box, _ in gold_lines], threshold)
    matched_pred = {i for i, _ in pairs}
    matched_gold = {j for _, j in pairs}
    matched_edits = sum(distance(gold_lines[j][1], pred_lines[i][1]) for i, j in pairs)
    missed_chars = sum(len(text) for j, (_, text) in enumerate(gold_lines) if j not in matched_gold)
    extra_chars = sum(len(text) for i, (_, text) in enumerate(pred_lines) if i not in matched_pred)
    gold_chars = sum(len(text) for _, text in gold_lines)
    edits = matched_edits + missed_chars + extra_chars
    return {
        "edits": edits,
        "matched_edits": matched_edits,
        "missed_chars": missed_chars,
        "extra_chars": extra_chars,
        "gold_chars": gold_chars,
        "cer": _ratio(edits, gold_chars),
        "gold_lines": len(gold_lines),
        "pred_lines": len(pred_lines),
        "matched_lines": len(pairs),
        "precision": _ratio(len(pairs), len(pred_lines)),
        "recall": _ratio(len(pairs), len(gold_lines)),
    }


LENGTH_MISMATCH_FRAC = 0.15  # a prediction this much longer or shorter than gold
MIN_REPEAT_RUN = 5  # this many identical characters in a row
_REPEAT_RUN_RE = re.compile(r"(.)\1{%d,}" % (MIN_REPEAT_RUN - 1), re.DOTALL)


def _intersects(a, b) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _new_repeat_run(pred: str, gold: str) -> bool:
    """True when pred has a run of MIN_REPEAT_RUN+ identical characters that gold does not contain."""
    return any(match.group(0) not in gold for match in _REPEAT_RUN_RE.finditer(pred))


def line_error_breakdown(pred_lines: list[tuple], gold_lines: list[tuple], threshold: float = 0.5) -> dict:
    """
    Where the matched-line CER edits come from. Lines are (box, text); matching is
    match_lines at the same threshold. The categories overlap (a line can be both
    too long and repeating), so they do not add up to the total.

    - recognition: matched pairs only, edits / gold characters of the matched lines
    - length_mismatch: matched pairs whose prediction is more than 15% longer or shorter than gold
    - repeated_run: predicted lines with a 5+ identical-character run that their gold line
      does not contain (an extra line is compared with empty gold)
    - extra: unmatched predictions that touch a gold box vs touch none
    - missed: unmatched gold lines that a prediction partly covers vs that no prediction touches
    """
    from Levenshtein import distance

    pred_boxes = [box for box, _ in pred_lines]
    gold_boxes = [box for box, _ in gold_lines]
    pairs = match_lines(pred_boxes, gold_boxes, threshold)
    matched_pred = {i for i, _ in pairs}
    matched_gold = {j for _, j in pairs}

    def bucket() -> dict:
        return {"lines": 0, "edits": 0}

    result = {
        "recognition": {"lines": 0, "edits": 0, "gold_chars": 0},
        "length_mismatch": {"longer": bucket(), "shorter": bucket()},
        "repeated_run": bucket(),
        "extra": {"overlaps_gold": bucket(), "no_gold_overlap": bucket()},
        "missed": {"partly_covered": bucket(), "not_detected": bucket()},
    }

    def add(target: dict, edits: int) -> None:
        target["lines"] += 1
        target["edits"] += edits

    for i, j in pairs:
        pred, gold = pred_lines[i][1], gold_lines[j][1]
        edits = distance(gold, pred)
        add(result["recognition"], edits)
        result["recognition"]["gold_chars"] += len(gold)
        if len(pred) > (1 + LENGTH_MISMATCH_FRAC) * len(gold):
            add(result["length_mismatch"]["longer"], edits)
        elif len(pred) < (1 - LENGTH_MISMATCH_FRAC) * len(gold):
            add(result["length_mismatch"]["shorter"], edits)
        if _new_repeat_run(pred, gold):
            add(result["repeated_run"], edits)

    for i, (box, text) in enumerate(pred_lines):
        if i in matched_pred:
            continue
        touches = any(_intersects(box, gold) for gold in gold_boxes)
        add(result["extra"]["overlaps_gold" if touches else "no_gold_overlap"], len(text))
        if _new_repeat_run(text, ""):
            add(result["repeated_run"], len(text))

    for j, (box, text) in enumerate(gold_lines):
        if j in matched_gold:
            continue
        covered = any(_intersects(box, pred) for pred in pred_boxes)
        add(result["missed"]["partly_covered" if covered else "not_detected"], len(text))

    result["recognition"]["cer"] = _ratio(result["recognition"]["edits"], result["recognition"]["gold_chars"])
    return result


def sum_error_breakdowns(breakdowns: list[dict]) -> dict:
    """Add up per-page line_error_breakdown results and recompute the recognition CER."""
    def add(total: dict, part: dict) -> None:
        for key, value in part.items():
            if isinstance(value, dict):
                add(total.setdefault(key, {}), value)
            elif key != "cer":
                total[key] = total.get(key, 0) + value

    total: dict = {}
    for breakdown in breakdowns:
        add(total, breakdown)
    if "recognition" in total:
        total["recognition"]["cer"] = _ratio(total["recognition"]["edits"], total["recognition"]["gold_chars"])
    return total


def page_cer(pred_text: str, gold_text: str) -> dict:
    """CER of the whole page text. Sensitive to reading order as well as recognition."""
    from Levenshtein import distance

    edits = distance(gold_text, pred_text)
    return {"edits": edits, "gold_chars": len(gold_text), "cer": _ratio(edits, len(gold_text))}


def kendall_tau(ranks: list) -> dict:
    """
    Kendall tau of a sequence of distinct ranks against ascending order:
    (concordant - discordant) / pairs. 1 is the same order, -1 the reverse.
    None with fewer than two items.
    """
    concordant = sum(1 for i in range(len(ranks)) for j in range(i + 1, len(ranks)) if ranks[i] < ranks[j])
    pairs = len(ranks) * (len(ranks) - 1) // 2
    discordant = pairs - concordant
    return {"concordant": concordant, "discordant": discordant,
            "kendall_tau": _ratio(concordant - discordant, pairs)}


def reading_order_agreement(pred_lines: list[tuple], gold_lines: list[tuple], gold_order: list[int] | None = None,
                            threshold: float = 0.5) -> dict:
    """
    How well the predicted reading order follows the gold one, on matched lines only.
    Lines are (box, text); pred_lines are in predicted reading order. gold_order lists
    gold indices in true reading order (default: the order of gold_lines). Missed and
    extra lines do not count here, they are already in the matched-line CER.
    """
    order = list(range(len(gold_lines))) if gold_order is None else gold_order
    rank = {gold_index: position for position, gold_index in enumerate(order)}
    pairs = match_lines([box for box, _ in pred_lines], [box for box, _ in gold_lines], threshold)
    result = kendall_tau([rank[j] for _, j in sorted(pairs)])
    return {"matched_lines": len(pairs), **result}


def _check_aligned(a: list, b: list) -> None:
    if len(a) != len(b):
        raise ValueError(f"Hypotheses ({len(a)}) and references ({len(b)}) differ in length.")
    if not a:
        raise ValueError("No items to evaluate.")


def _read_jsonl(path: str) -> list[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


class ReferenceHashError(RuntimeError):
    """The locked references do not match their recorded SHA-256 hashes."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_hash_file(hash_file: Path) -> dict[str, str]:
    """Parse sha256sum output ("<hash>  <path>" or "<hash> *<path>") into {path: hash}."""
    expected = {}
    for line in hash_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, _, name = line.strip().partition(" ")
        expected[name.strip().lstrip("*").replace("\\", "/")] = digest.lower()
    return expected


def verify_references(root: Path = PROJECT_DIR, hash_file: Path | None = None) -> dict:
    """
    Check every data/gold/references/*.json against the recorded hashes. Reads only;
    never writes to the references. ok is False when a file is missing, changed, or
    present but not listed.
    """
    root = Path(root)
    hash_file = Path(hash_file) if hash_file else root / REFERENCES_HASH_FILE
    if not hash_file.exists():
        return {"ok": False, "checked": 0, "matched": [], "mismatched": [], "missing": [], "unlisted": [],
                "error": f"Hash file not found: {hash_file}"}
    expected = read_hash_file(hash_file)
    present = {path.relative_to(root).as_posix() for path in (root / REFERENCES_DIR).glob("*.json")}
    matched, mismatched, missing = [], [], []
    for name, digest in sorted(expected.items()):
        path = root / name
        if not path.is_file():
            missing.append(name)
        elif _sha256(path) == digest:
            matched.append(name)
        else:
            mismatched.append(name)
    unlisted = sorted(present - set(expected))
    return {
        "ok": bool(expected) and not (mismatched or missing or unlisted),
        "checked": len(expected),
        "matched": matched,
        "mismatched": mismatched,
        "missing": missing,
        "unlisted": unlisted,
    }


def require_verified_references(root: Path = PROJECT_DIR, hash_file: Path | None = None) -> dict:
    report = verify_references(root, hash_file)
    if not report["ok"]:
        problems = {key: report[key] for key in ("mismatched", "missing", "unlisted", "error") if report.get(key)}
        raise ReferenceHashError(f"Locked references failed verification, refusing to score: {problems}")
    return report


def load_reference(article_id: str, root: Path = PROJECT_DIR) -> dict:
    return json.loads((Path(root) / REFERENCES_DIR / f"{article_id}.json").read_text(encoding="utf-8"))


def _row_id(row: dict, index: int) -> str:
    return str(row.get("id") or row.get("article_id") or index)


def score_knowledge_rows(rows: list[dict], root: Path = PROJECT_DIR) -> dict:
    """Rows are {"id", "prediction", "gold"?}; a row without "gold" is scored against its locked reference."""
    ids = [_row_id(row, i) for i, row in enumerate(rows)]
    golds = [row["gold"] if "gold" in row else load_reference(i, root) for i, row in zip(ids, rows)]
    return entity_f1([row["prediction"] for row in rows], golds, ids=ids)


def score_summary_rows(rows: list[dict], root: Path = PROJECT_DIR) -> dict:
    """Rows are {"id", "hypothesis", "reference"?}; a missing reference comes from the locked reference file."""
    ids = [_row_id(row, i) for i, row in enumerate(rows)]
    references = [row["reference"] if "reference" in row else load_reference(i, root)["summary"]
                  for i, row in zip(ids, rows)]
    return summary_scores([row["hypothesis"] for row in rows], references)


def main(argv: list[str] | None = None) -> int:
    if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Offline stage evaluation metrics (no LLM judge).")
    parser.add_argument("stage", choices=["romanisation", "summary", "knowledge", "rubric", "verify-references"])
    parser.add_argument("path", nargs="?", help="Input file (not needed for verify-references)")
    parser.add_argument("--root", default=str(PROJECT_DIR), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    root = Path(args.root)

    if args.stage == "verify-references":
        report = verify_references(root)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report["ok"] else 1
    if not args.path:
        parser.error(f"{args.stage} needs an input path")

    if args.stage in ("summary", "knowledge"):
        try:
            require_verified_references(root)
        except ReferenceHashError as exc:
            print(str(exc), file=sys.stderr)
            return 2

    if args.stage == "rubric":
        with open(args.path, encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        result = rubric_report(rows) if rows and "condition" in rows[0] else rubric_summary(rows)
    elif args.stage == "knowledge":
        result = score_knowledge_rows(_read_jsonl(args.path), root)
    elif args.stage == "summary":
        result = score_summary_rows(_read_jsonl(args.path), root)
    else:
        rows = _read_jsonl(args.path)
        result = romanisation_scores([r["hypothesis"] for r in rows], [r["reference"] for r in rows])

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
