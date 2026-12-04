"""
Evaluate romanisation against the Za'ba Rumi gold set and calibrate the
Inter-Method Agreement Gate (offline Stage Evaluation Metrics, not a runtime change).

For every gold row, Method A (neural, jawi-nanot5-small, used as-is) and Method B
(reverse-lookup dictionary) romanise jawi_sentence. Both outputs and the gold
rumi_sentence are compared after normalise_rumi_for_comparison (lowercase, no
punctuation, whitespace collapsed), the same normalisation the gate uses.

Reported per split:
  - CER, BLEU and chrF (sacrebleu defaults, as stage_metrics.romanisation_scores) of each
    method against rumi_sentence (corpus level)
  - inter-method agreement (agreement_gate.character_agreement): mean, median,
    share at or above the current 85% threshold

Gate calibration, on the "calibration" split = train + validation rows. Neither method
learned from Qalam (Method A is used as-is, Method B is built from Wikipedia), so train
rows are as unseen as validation rows. The validation split also gets a sweep, reported
only to show whether the threshold is stable on the smaller set:
  - thresholds 0.70 to 0.95 in steps of 0.05; a row is flagged when agreement < threshold
  - per threshold: rows flagged, CER of the primary output (Method B, the text passed to
    Translation) for flagged and unflagged rows, and how well flagging finds "bad" rows
    (primary row CER > 10%): recall, precision, Youden J
  - the threshold is chosen on the calibration split by the highest Youden J (ties: the
    lower threshold, which flags fewer rows)

Test is run once with the calibration threshold: it needs the calibration result file and
refuses to overwrite an existing test result.

Metrics only (ids and numbers, no source text) are written to
ocr_training/results/romanisation_eval/.

Usage:
    python scripts/eval_romanisation.py --split calibration
    python scripts/eval_romanisation.py --split validation
    python scripts/eval_romanisation.py --split test
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.append(str(PROJECT_DIR))

from agreement_gate import AGREEMENT_THRESHOLD, character_agreement  # noqa: E402
from jawi_normalise import normalise_rumi_for_comparison  # noqa: E402
from stage_metrics import cer, romanisation_scores  # noqa: E402

GOLD_DIR = PROJECT_DIR / "data" / "gold" / "romanisation"
RESULTS_DIR = PROJECT_DIR / "ocr_training" / "results" / "romanisation_eval"
THRESHOLDS = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
SPLIT_FILES = {"calibration": ("train", "validation"), "validation": ("validation",), "test": ("test",)}
SWEEP_SPLITS = {"calibration", "validation"}
BAD_ROW_CER = 0.10  # a row whose primary-output CER is above this should be flagged
PRIMARY = "b"  # Method B is passed to Translation (romanisation_agent.py)


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def romanise_rows(rows: list[dict], neural, dictionary) -> list[dict]:
    """Method A and Method B output per row, collapsed to one line (the gold Rumi is one line)."""
    out = []
    for row in rows:
        jawi = row["jawi_sentence"]
        method_b = dictionary.romanise(jawi)
        out.append({
            "id": row["id"],
            "article_id": row["article_id"],
            "method_a": " ".join(neural.romanise(jawi).split()),
            "method_b": " ".join(method_b.text.split()),
            "method_b_coverage": getattr(method_b, "coverage", None),
            "reference": row["rumi_sentence"],
        })
    return out


def score_rows(outputs: list[dict]) -> list[dict]:
    """Per-row CER of each method and agreement. No text in the result."""
    scored = []
    for item in outputs:
        ref = normalise_rumi_for_comparison(item["reference"])
        a = normalise_rumi_for_comparison(item["method_a"])
        b = normalise_rumi_for_comparison(item["method_b"])
        scored.append({
            "id": item["id"],
            "article_id": item["article_id"],
            "ref_chars": len(ref),
            "cer_a": cer([a], [ref]),
            "cer_b": cer([b], [ref]),
            "agreement": round(character_agreement(item["method_a"], item["method_b"]), 4),
            "method_b_coverage": item["method_b_coverage"],
            "_a": a, "_b": b, "_ref": ref,  # dropped before saving
        })
    return scored


def method_scores(scored: list[dict]) -> dict:
    refs = [row["_ref"] for row in scored]
    result = {}
    for method, key in (("method_a", "_a"), ("method_b", "_b")):
        hyps = [row[key] for row in scored]
        scores = romanisation_scores(hyps, refs)
        result[method] = {"cer": cer(hyps, refs), "bleu": scores["bleu"], "chrf": scores["chrf"]}
    agreements = [row["agreement"] for row in scored]
    result["agreement"] = {
        "mean": round(statistics.mean(agreements), 4),
        "median": round(statistics.median(agreements), 4),
        "share_at_or_above_current_threshold": round(
            sum(a >= AGREEMENT_THRESHOLD for a in agreements) / len(agreements), 4),
        "current_threshold": AGREEMENT_THRESHOLD,
    }
    return result


def _group_cer(rows: list[dict]) -> float | None:
    return cer([row[f"_{PRIMARY}"] for row in rows], [row["_ref"] for row in rows]) if rows else None


def threshold_report(scored: list[dict], threshold: float) -> dict:
    """Flag rows with agreement below the threshold and compare primary-output CER of the two groups."""
    flagged = [row for row in scored if row["agreement"] < threshold]
    unflagged = [row for row in scored if row["agreement"] >= threshold]
    bad = {row["id"] for row in scored if row[f"cer_{PRIMARY}"] > BAD_ROW_CER}
    flagged_ids = {row["id"] for row in flagged}
    true_pos = len(bad & flagged_ids)
    recall = true_pos / len(bad) if bad else None
    good = len(scored) - len(bad)
    false_pos = len(flagged_ids - bad)
    specificity = (good - false_pos) / good if good else None
    return {
        "threshold": threshold,
        "rows": len(scored),
        "flagged": len(flagged),
        "flagged_share": round(len(flagged) / len(scored), 4),
        "cer_primary_flagged": _group_cer(flagged),
        "cer_primary_unflagged": _group_cer(unflagged),
        "bad_rows": len(bad),
        "bad_recall": round(recall, 4) if recall is not None else None,
        "bad_precision": round(true_pos / len(flagged), 4) if flagged else None,
        "youden_j": round(recall + specificity - 1, 4) if recall is not None and specificity is not None else None,
    }


def choose_threshold(sweep: list[dict]) -> float:
    """Highest Youden J; ties go to the lower threshold (fewer rows flagged)."""
    scored = [row for row in sweep if row["youden_j"] is not None]
    if not scored:
        return AGREEMENT_THRESHOLD
    best = max(row["youden_j"] for row in scored)
    return min(row["threshold"] for row in scored if row["youden_j"] == best)


def public_rows(scored: list[dict]) -> list[dict]:
    return [{key: value for key, value in row.items() if not key.startswith("_")} for row in scored]


def evaluate(split: str, rows: list[dict], neural, dictionary, threshold: float | None = None) -> dict:
    scored = score_rows(romanise_rows(rows, neural, dictionary))
    report = {
        "split": split,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rows": len(scored),
        "articles": sorted({row["article_id"] for row in scored}),
        "normalisation": "normalise_rumi_for_comparison (lowercase, punctuation removed, whitespace collapsed)",
        "bad_row_cer": BAD_ROW_CER,
        "primary_method": f"method_{PRIMARY}",
        **method_scores(scored),
        "per_article": {
            article: method_scores([row for row in scored if row["article_id"] == article])
            for article in sorted({row["article_id"] for row in scored})
        },
    }
    if split in SWEEP_SPLITS:
        sweep = [threshold_report(scored, t) for t in THRESHOLDS]
        report["calibration"] = {"sweep": sweep, "chosen_threshold": choose_threshold(sweep),
                                 "rule": "highest Youden J for flagging rows with primary (Method B) CER > 10%; "
                                         "ties go to the lower threshold"}
    else:
        report["gate"] = threshold_report(scored, threshold)
    report["per_row"] = public_rows(scored)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=list(SPLIT_FILES), required=True)
    parser.add_argument("--gold-dir", default=str(GOLD_DIR))
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    args = parser.parse_args(argv)

    results = Path(args.results_dir)
    out_path = results / f"{args.split}_metrics.json"
    threshold = None
    if args.split == "test":
        calibration = results / "calibration_metrics.json"
        if not calibration.exists():
            parser.error("Run the calibration split first: the test threshold comes from calibration.")
        if out_path.exists():
            parser.error(f"{out_path} exists. The test split is run once; delete the file only if the "
                         "test run was invalid, and say so in the report.")
        threshold = json.loads(calibration.read_text(encoding="utf-8"))["calibration"]["chosen_threshold"]

    from romanisation_agent import default_dictionary, default_neural_romaniser

    rows = [row for name in SPLIT_FILES[args.split] for row in load_rows(Path(args.gold_dir) / f"{name}.jsonl")]
    report = evaluate(args.split, rows, default_neural_romaniser(), default_dictionary(), threshold)
    results.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    summary = {key: report[key] for key in ("split", "rows", "method_a", "method_b", "agreement")}
    summary["calibration_or_gate"] = report.get("calibration", report.get("gate"))
    print(json.dumps(summary, indent=1))
    print("Wrote", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
