"""
Downstream evaluation harness: Translation, Summarisation and Knowledge Extraction.

Implements the pre-registered design of 5 Dec 2026 (Claude Doc "Downstream evaluation
design (translation, summary, entities): pre-registration"). Nothing here uses an LLM
as a judge: the LLM only produces the outputs that people and fixed metrics score.

Conditions (what Translation receives):
  C1  gold Za'ba Rumi rows                        the agents alone (upper bound)
  C2  Method B romanisation of the gold Jawi rows romanisation damage
  C3  the deployed pipeline on the saved full-system OCR output of the test pages
      (ocr_training/results/page_eval_v2_e200/predictions_greedy.jsonl); OCR is not run again

Steps:
  generate  For one split: builds the rubric passages (runs of consecutive gold rows of
            80 to 150 words), translates each passage once per rubric condition (C1, C2),
            and runs the whole-article chain (Translation, then Summary and Knowledge
            Extraction) once per article and condition. Writes passages.jsonl,
            translations.jsonl, articles.jsonl, provenance.json and manifest.sha256 under
            data/downstream_eval/<split>/ (gitignored: the files hold Qalam text). It never
            overwrites a test run. A live test run needs a clean git checkout.
            Fail loud (7 Dec 2026): a live run must use llm_config.DEFAULT_MODEL, and before
            anything is generated one tiny request (no manuscript text) checks that OpenRouter
            answers with exactly that model id; the id is printed and kept in provenance.json.
            If any stage does not complete (exception, timeout, empty output, or a fallback
            passed through, romanisation included), the run stops at once, the partial run
            folder is deleted, the stop is logged (no text) in aborted_runs.jsonl next to the
            run folder, and the command exits with an error naming the stage and the passage
            or article. A generation call answered by another model id also stops the run.
            An evaluation run never saves a fallback.
            Method B on test (amendment of 10 Dec 2026): when C2 is generated, Method B is also
            scored row by row against the gold Rumi, exactly as scripts/eval_romanisation.py
            scores it (same rows, same normalisation, corpus CER, BLEU and chrF), into
            romanisation_method_b.json (ids and numbers only, in the manifest). On the test split
            it is set next to the locked v2 result (15.1%), also on the rows both share. A live
            test run copies it to ocr_training/results/romanisation_eval/v4/test_method_b_metrics.json
            and never overwrites that copy. The locked 15.1% stays the official result.
  sheets    Blind rating sheets (.xlsx, Malay headers, 1-5 dropdowns, TRUE/FALSE tag cells)
            from translations.jsonl: random item ids, a fixed-seed shuffle, the condition
            hidden, the C1 and C2 outputs of a passage in different halves and never next to
            each other. One sheet per rater with, per item, the gold Rumi source, the
            translation, one meaning score (adequacy 1-5) and one NAME tick (amendment of
            12 Dec 2026; about 10 minutes). Every rater, none of them the developer, rates every
            item: both outputs of 4 passages (--passages) chosen by article in proportion to
            each article's passage count. Two primary raters (--raters, default zaba,hasnoor),
            backup experts (--backup) and peers (--peers); add-raters adds backups or peers
            later. --replace-unrated swaps sheets nobody has rated for this layout.
            rating_key.json (next to, not inside, the sheets folder) maps items to passages
            and conditions: raters must not open it.
  merge     Joins the returned sheets with rating_key.json into rubric.csv, refusing partly
            filled or out-of-range sheets and listing the ones not returned. The primary pair
            follows the pre-registered rule of 12 Dec 2026 (primary_raters).
  report    Scores everything into report.json: the rubric (stage_metrics.rubric_report),
            the automatic translation checks, summary ROUGE and chrF against the locked
            references with a lead-3 baseline, entity F1 (strict and normalised; empty gold
            fields as n/a and as false positives), 95% bootstrap intervals, and the
            pre-registered targets. Summary and entity scoring refuse to run unless every
            locked reference passes its SHA-256 check.

Usage (from the repo root):
    python scripts/eval_downstream.py generate --split validation --overwrite
    python scripts/eval_downstream.py generate --split test
    python scripts/eval_downstream.py generate --split train --articles 1950_11_002,... --conditions C1,C2 --no-passages
    python scripts/eval_downstream.py sheets --run-dir data/downstream_eval/validation --pilot   # layout check only
    python scripts/eval_downstream.py sheets --run-dir data/downstream_eval/test --raters zaba,hasnoor --backup zaba2
    python scripts/eval_downstream.py add-raters --run-dir data/downstream_eval/test --names friend1 --group peer
    python scripts/eval_downstream.py merge --run-dir data/downstream_eval/test
    python scripts/eval_downstream.py report --run-dir data/downstream_eval/test [--run-dir data/downstream_eval/train]

Amendment of 6 Dec 2026 (made before any output was generated; also in docs/QATD.md):
  The design of 5 Dec named the raters "deep" (the developer) and "supervisor", with the
  supervisor rating a random half. On 27 Nov 2026 the supervisor said the second rater should
  be someone other than himself and suggested Dr Hasnoor. Separately, the developer is removed
  as a rater to avoid self-rating bias.
  The raters are now two people who are not the developer (--raters): hasnoor (Dr Hasnoor,
  suggested by the supervisor) and zaba (one staff member of the UM Za'ba library, the same
  person for the pilot and every test item; "zaba" names the slot, not the library), and
  kappa and the pre-registered targets use them. 35 test passages x 2 outputs x 2 passes x
  2 minutes = 280 minutes per rater is too much, so both raters rate the same 15 passages
  (30 items, about 2 to 2.5 hours each, which can be split across days), stratified by
  article, so kappa rests on all 30 items. The other test passages are not rated by people.
  The pilot (--pilot) is 4 validation passages. Sheets are .xlsx with Malay headers, 1-5
  dropdowns and TRUE/FALSE tag cells.

Amendment of 10 Dec 2026 (made before any test output was generated; also in docs/QATD.md):
  The supervisor, Dr Shahreeza, set a limit of 15 minutes per rater. Both raters now rate the
  same 4 test passages (8 items: C1 and C2 of each), stratified by article as before, in one
  sheet per rater instead of two passes: about 1.5 minutes per item, 12 minutes in all.
  Fluency comes before the source in each row so it can be scored first. There is no rater
  pilot: the worked example in the rater guide takes its place, and --pilot is kept only for
  the developer to check the sheet layout on validation outputs. Prompts, model, conditions
  and targets are unchanged; kappa on 8 items is reported as indicative only.

Amendment of 12 Dec 2026 (made after the test outputs and the sheets of 10 Dec were generated,
before anyone rated; also in docs/QATD.md):
  The supervisor asked for a simpler task. Each item now asks one meaning score (adequacy 1-5)
  and one NAME tick; fluency and the other four tags are dropped, so the fluency target is not
  judged. Same 4 passages and 8 items, same order. The unrated sheets of 10 Dec are kept under
  superseded_sheets/, not deleted. Raters: two primary raters, backup experts who replace a
  primary rater who has not returned a sheet when merge is run, and peers who are reported
  apart and never decide a target. Every returned sheet is reported.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import stage_metrics as sm  # noqa: E402
from fault_handler import run_stage  # noqa: E402
from llm_config import DEFAULT_MODEL, run_provenance  # noqa: E402
from output_checks import check_translation, safe_output_checks, split_sentences, summary_names, summary_numbers  # noqa: E402

GOLD_DIR = PROJECT_DIR / "data" / "gold" / "romanisation"
RUNS_DIR = PROJECT_DIR / "data" / "downstream_eval"
OCR_PREDICTIONS = PROJECT_DIR / "ocr_training" / "results" / "page_eval_v2_e200" / "predictions_greedy.jsonl"
SPLIT_FILES = {"train": "train.jsonl", "validation": "validation.jsonl", "test": "test.jsonl"}

PASSAGE_MIN_WORDS = 80
PASSAGE_MAX_WORDS = 150
RUBRIC_CONDITIONS = ("C1", "C2")
ALL_CONDITIONS = ("C1", "C2", "C3")
SEED = 42
# The two primary raters: hasnoor (Dr Hasnoor) and zaba (one staff member of the UM Za'ba
# library, the same person throughout). Neither is the developer (to avoid self-rating bias;
# amendment of 6 Dec 2026). Backup experts and peers are named with --backup and --peers
# (amendment of 12 Dec 2026). Override with --raters.
RATERS = ("zaba", "hasnoor")
# Passages each rater scores on a non-pilot run: both raters rate both outputs (C1, C2) of
# the same passages, chosen by article in proportion to its passage count (amendment of
# 6 Dec 2026). 4 passages = 8 items per rater, about 10 minutes with one score and one tick
# per item, inside the supervisor's limit of 15 minutes per rater (amendments of 10 and
# 12 Dec 2026; was 15 passages, 30 items).
RUBRIC_PASSAGES = 4
PILOT_PASSAGES = 1  # --pilot with no number: a layout check by the developer; raters do no pilot
MINUTES_PER_ITEM = 1.2  # planning estimate only (one score and one tick per item, 12 Dec 2026)
LEAD_SENTENCES = 3

OUTPUT_FILES = ("passages.jsonl", "translations.jsonl", "articles.jsonl", "provenance.json")
# Row-level Method B scores (ids and numbers only), written when C2 is generated. On the test
# split this is the one measurement of the filtered Method B allowed by the QATD amendment of
# 10 Dec 2026; the locked romanisation test result stays LOCKED_ROMANISATION_TEST.
ROMANISATION_FILE = "romanisation_method_b.json"
RUN_FILES = (*OUTPUT_FILES, ROMANISATION_FILE)
ROMANISATION_RESULTS = PROJECT_DIR / "ocr_training" / "results" / "romanisation_eval"
LOCKED_ROMANISATION_TEST = ROMANISATION_RESULTS / "v2" / "test_metrics.json"
# Where a live test run copies ROMANISATION_FILE so the numbers can be committed (no text in it).
ROMANISATION_TEST_COPY = ROMANISATION_RESULTS / "v4" / "test_method_b_metrics.json"

# Pre-registered targets (design section "Statistics and decision criteria").
TARGETS = {
    "translation_c1_mean_adequacy": 4.0,
    "translation_c1_mean_fluency": 4.0,
    "translation_c1_share_adequacy_4_plus": 0.80,
    "translation_c1_name_tag_rate_max": 0.10,
    "rubric_kappa_min": 0.60,
    "propagation_adequacy_drop_reported_above": 0.5,
    "entities_c1_strict_micro_f1": 0.70,
    "summary_beats_lead3_min_articles": 4,
}


LLM_STAGES = ("translation", "summary", "knowledge")
ABORT_LOG = "aborted_runs.jsonl"  # next to the run folders: one line per stopped run, no text


class EvalAbort(SystemExit):
    """An evaluation run stopped before saving anything. Exits with the message (status 1)."""


class IncompleteStageError(EvalAbort):
    """A stage failed or passed a fallback through. An evaluation run never saves a fallback."""

    def __init__(self, stage: str, where: str, error: str):
        self.stage, self.where, self.error = stage, where, error
        super().__init__(f"Stage '{stage}' did not complete for {where}: {error}. "
                         "The run was stopped and nothing was saved.")


class ModelCheckError(EvalAbort):
    """The preflight request failed, or OpenRouter answered with another model than the one configured."""


# ── Inputs ────────────────────────────────────────────────────────────


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_gold_rows(split: str, gold_dir: Path = GOLD_DIR, articles: list[str] | None = None) -> list[dict]:
    """Gold rows of one split in sheet order (rows with both Jawi and Rumi, separators dropped by the builder)."""
    rows = read_jsonl(Path(gold_dir) / SPLIT_FILES[split])
    if articles:
        missing = sorted(set(articles) - {r["article_id"] for r in rows})
        if missing:
            raise ValueError(f"Articles not in the {split} gold set: {', '.join(missing)}")
        rows = [r for r in rows if r["article_id"] in set(articles)]
    return rows


def _by_article(rows: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["article_id"], []).append(row)
    return grouped


def build_passages(rows: list[dict], min_words: int = PASSAGE_MIN_WORDS, max_words: int = PASSAGE_MAX_WORDS) -> list[dict]:
    """
    Runs of consecutive rows of one article. A passage closes before a row that would push it
    past max_words, unless it still has fewer than min_words, in which case that row is added
    and the passage closes after it. A single long row is its own passage; an article's last
    passage may be short.
    """
    passages = []
    for article, article_rows in _by_article(rows).items():
        current: list[dict] = []
        words = 0

        def close():
            if current:
                passages.append({
                    "passage_id": f"{article}_p{sum(p['article_id'] == article for p in passages) + 1:02d}",
                    "article_id": article,
                    "row_ids": [r["id"] for r in current],
                    "rumi": "\n\n".join(r["rumi_sentence"] for r in current),
                    "jawi": "\n".join(r["jawi_sentence"] for r in current),
                    "words": sum(len(r["rumi_sentence"].split()) for r in current),
                })

        for row in article_rows:
            n = len(row["rumi_sentence"].split())
            if current and words + n > max_words and words >= min_words:
                close()
                current, words = [], 0
            current.append(row)
            words += n
            if words >= max_words:
                close()
                current, words = [], 0
        close()
    return passages


def article_texts(rows: list[dict]) -> dict[str, dict[str, str]]:
    """Whole-article C1 (Rumi) and C2 (Jawi) inputs from the same gold rows."""
    return {
        article: {
            "rumi": "\n\n".join(r["rumi_sentence"] for r in article_rows),
            "jawi": "\n".join(r["jawi_sentence"] for r in article_rows),
        }
        for article, article_rows in _by_article(rows).items()
    }


def load_ocr_articles(path: Path, articles: list[str]) -> dict[str, str]:
    """The saved full-system OCR text per article: pages in order, lines in predicted reading order."""
    pages = [p for p in read_jsonl(path) if p["article_id"] in set(articles)]
    missing = sorted(set(articles) - {p["article_id"] for p in pages})
    if missing:
        raise ValueError(f"No saved OCR predictions for: {', '.join(missing)}")
    text: dict[str, list[str]] = {}
    for page in sorted(pages, key=lambda p: (p["article_id"], p["page_index"])):
        lines = sorted(page["pred"], key=lambda line: line["order"])
        text.setdefault(page["article_id"], []).extend(line["text"] for line in lines if line["text"].strip())
    return {article: "\n".join(lines) for article, lines in text.items()}


# ── Generation ────────────────────────────────────────────────────────


def method_b(dictionary, jawi: str) -> tuple[str, str | None]:
    """Method B text, the primary romanisation. On failure the Jawi passes through, as in the pipeline."""
    try:
        return dictionary.romanise(jawi).text, None
    except Exception as exc:  # noqa: BLE001 - recorded, like the Runtime Fault Handler does
        return jawi, f"{type(exc).__name__}: {exc}"


def method_b_row_scores(rows: list[dict], dictionary, split: str,
                        locked_path: Path | None = None) -> dict:
    """
    Method B on each gold row, scored as scripts/eval_romanisation.py scores it: the output
    collapsed to one line, both sides through normalise_rumi_for_comparison, corpus CER, BLEU
    and chrF. Rows, not passages or articles, so the number compares with the locked ROM-08
    result. Ids and numbers only. A row Method B cannot romanise stops the run.

    On the test split the locked v2 result is set beside it: its official CER, and its CER
    recomputed on the rows both runs share (the v2 run predates the separator-row filter).
    """
    from jawi_normalise import normalise_rumi_for_comparison

    per_row, hyps, refs = [], [], []
    for row in rows:
        try:
            result = dictionary.romanise(row["jawi_sentence"])
        except Exception as exc:  # noqa: BLE001 - an evaluation run never scores a fallback
            raise IncompleteStageError("romanisation_method_b", f"row {row['id']}",
                                       f"{type(exc).__name__}: {exc}") from exc
        hyp = normalise_rumi_for_comparison(" ".join(result.text.split()))
        ref = normalise_rumi_for_comparison(row["rumi_sentence"])
        hyps.append(hyp)
        refs.append(ref)
        per_row.append({"id": row["id"], "article_id": row["article_id"], "ref_chars": len(ref),
                        "cer_b": sm.cer([hyp], [ref]), "method_b_coverage": getattr(result, "coverage", None)})

    def scores(indices: list[int]) -> dict:
        h, r = [hyps[i] for i in indices], [refs[i] for i in indices]
        extra = sm.romanisation_scores(h, r)
        return {"rows": len(indices), "cer": sm.cer(h, r), "bleu": extra["bleu"], "chrf": extra["chrf"]}

    articles = sorted({row["article_id"] for row in rows})
    report = {
        "split": split,
        "rows": len(rows),
        "articles": articles,
        "method": "Method B (jawi_dictionary reverse lookup), row by row on the gold Jawi, as ROM-08",
        "normalisation": "normalise_rumi_for_comparison (lowercase, punctuation removed, whitespace collapsed)",
        "method_b": scores(list(range(len(rows)))),
        "per_article": {a: scores([i for i, row in enumerate(rows) if row["article_id"] == a]) for a in articles},
        "per_row": per_row,
    }
    if split == "test":
        report["locked_comparison"] = locked_comparison(per_row, report["method_b"]["cer"], locked_path)
    return report


def locked_comparison(per_row: list[dict], new_cer: float, locked_path: Path | None) -> dict:
    """The locked v2 test result next to the new one, overall and on the rows both share."""
    locked_path = Path(locked_path or LOCKED_ROMANISATION_TEST)
    if not locked_path.exists():
        return {"locked_file": str(locked_path), "available": False}
    locked = json.loads(locked_path.read_text(encoding="utf-8"))
    old_rows = {row["id"]: row for row in locked["per_row"]}
    new_rows = {row["id"]: row for row in per_row}
    shared = [i for i in new_rows if i in old_rows]

    def corpus(rows: list[dict]) -> float | None:
        # Per-row CER is saved to 4 decimals, so round(cer * chars) recovers each row's edit count.
        chars = sum(row["ref_chars"] for row in rows)
        return round(sum(round(row["cer_b"] * row["ref_chars"]) for row in rows) / chars, 4) if chars else None

    try:
        locked_file = str(locked_path.resolve().relative_to(PROJECT_DIR))
    except ValueError:
        locked_file = str(locked_path)
    return {
        "available": True,
        "locked_file": locked_file,
        "locked_created_at": locked.get("created_at"),
        "locked_method_b_cer": locked["method_b"]["cer"],
        "locked_rows": len(old_rows),
        "shared_rows": len(shared),
        "rows_only_in_locked": sorted(set(old_rows) - set(new_rows)),
        "rows_only_in_this_run": sorted(set(new_rows) - set(old_rows)),
        "locked_method_b_cer_on_shared_rows": corpus([old_rows[i] for i in shared]),
        "new_method_b_cer_on_shared_rows": corpus([new_rows[i] for i in shared]),
        "new_method_b_cer": new_cer,
        "status": "The locked v2 result stays the official romanisation test result (QATD amendment of "
                  "10 Dec 2026); this run measures the filtered Method B once, for reporting beside it.",
    }


def require_complete(outcome, where: str) -> None:
    """Stop the run when a stage did not complete; its output would be the fallback."""
    if outcome.incomplete:
        raise IncompleteStageError(outcome.stage, where, f"{outcome.status} ({outcome.error})")


def translate_passage(text: str, runtime, where: str = "passage") -> dict:
    """One Translation call under the Runtime Fault Handler, with the pipeline's retries. Stops the run on failure."""
    from pipeline_runner import LLM_STAGE_RETRY
    from translation_agent import run_translation_agent

    outcome = run_stage("translation", run_translation_agent, text, runtime, fallback=text, **LLM_STAGE_RETRY)
    require_complete(outcome, where)
    return {"output": outcome.output.strip(), "status": outcome.to_dict()}


def run_article_c1(rumi: str, runtime, where: str = "article") -> dict:
    """
    The deployed chain on gold Rumi: Translation, then Summary and Knowledge Extraction, then
    the output checks. The chain is streamed so a failed stage stops the run as soon as it
    finishes: a failed translation stops it before Summary and Knowledge Extraction start.
    """
    from pipeline_runner import build_llm_chain

    stages = {}
    for chunk in build_llm_chain(runtime).stream({"romanised": rumi}):
        for name, outcome in chunk.items():
            if name in LLM_STAGES:
                require_complete(outcome, where)
                stages[name] = outcome
    missing = [name for name in LLM_STAGES if name not in stages]
    if missing:
        raise IncompleteStageError(missing[0], where, "the stage returned no result")
    translation = stages["translation"].output.strip()
    summary = stages["summary"].output.strip()
    return {
        "input": rumi,
        "translation": translation,
        "summary": summary,
        "knowledge": stages["knowledge"].output,
        "output_checks": safe_output_checks(source=rumi, translation=translation, summary=summary),
        "incomplete_stages": [name for name, outcome in stages.items() if outcome.incomplete],
        "stage_status": {name: outcome.to_dict() for name, outcome in stages.items()},
    }


def run_article_pipeline(jawi: str, runtime, neural=None, dictionary=None, where: str = "article") -> dict:
    """
    The deployed pipeline from Jawi (C2 on gold Jawi, C3 on OCR text). Stops the run at the
    first stage that does not complete: a failed Method B would pass Method A's text or the
    Jawi itself to Translation, and a failed Method A leaves the gate unscored.
    """
    from pipeline_runner import iter_agent_pipeline

    final = {}
    for event in iter_agent_pipeline(jawi, runtime, neural=neural, dictionary=dictionary):
        if event["type"] == "agent_done" and event["agent"] == "romanisation":
            if event["incomplete"]:
                raise IncompleteStageError("romanisation_method_b", where,
                                           "Method B failed (the fault handler log has the error)")
            if event["method_a_text"] is None:
                raise IncompleteStageError("romanisation_method_a", where,
                                           "Method A failed (the fault handler log has the error)")
        elif event["type"] == "agent_done" and event["incomplete"]:
            raise IncompleteStageError(event["agent"], where, event.get("error") or "incomplete")
        elif event["type"] == "pipeline_result":
            final = event
    if not final or final["incomplete_stages"]:
        stage = final["incomplete_stages"][0] if final else "pipeline"
        raise IncompleteStageError(stage, where, "the stage did not complete")
    return {
        "input": jawi,
        "romanised": final["romanisation"]["text"],
        "agreement_gate": final["romanisation"]["agreement_gate"],
        "translation": final["translation"],
        "summary": final["summary"],
        "knowledge": final["knowledge"],
        "output_checks": final["output_checks"],
        "incomplete_stages": final["incomplete_stages"],
        "stage_status": final["stage_status"],
    }


def _check_out_dir(out_dir: Path, split: str, overwrite: bool) -> None:
    existing = [name for name in OUTPUT_FILES if (out_dir / name).exists()]
    if not existing:
        return
    if split == "test":
        raise SystemExit(f"{out_dir} already holds a test run ({', '.join(existing)}). The test split is "
                         "generated once and never overwritten.")
    if not overwrite:
        raise SystemExit(f"{out_dir} already holds outputs ({', '.join(existing)}). Pass --overwrite "
                         "(not allowed for the test split).")


def generate(
    split: str,
    runtime,
    *,
    out_dir: Path,
    conditions: tuple[str, ...] = ALL_CONDITIONS,
    passages: bool = True,
    articles: list[str] | None = None,
    gold_dir: Path = GOLD_DIR,
    ocr_predictions: Path = OCR_PREDICTIONS,
    dictionary=None,
    neural=None,
    overwrite: bool = False,
) -> dict:
    out_dir = Path(out_dir)
    _check_out_dir(out_dir, split, overwrite)
    if "C3" in conditions and split != "test":
        raise SystemExit("C3 needs the saved OCR test predictions; OCR was trained or validated on other splits.")
    provenance = run_provenance(runtime)
    if split == "test" and not runtime.is_mock and provenance.get("git_dirty") is not False:
        raise SystemExit("A live test run must come from a clean git checkout (git_dirty is "
                         f"{provenance.get('git_dirty')!r}). Commit or stash first.")
    preflight_model = None if runtime.is_mock else preflight(runtime)

    created = not out_dir.exists()
    writing = False
    try:
        record = _generate(split, runtime, conditions=conditions, passages=passages,
                           articles=articles, gold_dir=gold_dir, ocr_predictions=ocr_predictions,
                           dictionary=dictionary, neural=neural, provenance=provenance,
                           preflight_model=preflight_model)
        writing = True
        _write_run(out_dir, record)
    except BaseException as exc:
        _discard_partial_run(out_dir, created, writing)
        if isinstance(exc, EvalAbort):
            _log_abort(out_dir, split, runtime, exc)
        raise
    summary = {"out_dir": str(out_dir), "passages": len(record["passage_rows"]),
               "translations": len(record["translations"]), "articles": len(record["article_rows"]),
               "preflight_response_model": preflight_model,
               "response_models": record["provenance"]["response_models"]}
    romanisation = record.get("romanisation")
    if romanisation:
        summary["method_b_row_cer"] = romanisation["method_b"]["cer"]
        if split == "test" and not runtime.is_mock:
            summary["method_b_copy"] = _copy_test_romanisation(out_dir)
    return summary


def _copy_test_romanisation(out_dir: Path, target: Path | None = None) -> str:
    """Copy the one test measurement of Method B to the committed results folder; never overwrite it."""
    target = Path(target or ROMANISATION_TEST_COPY)
    if target.exists():
        print(f"{target} already exists and was not overwritten.", file=sys.stderr, flush=True)
        return f"not copied: {target} exists"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out_dir / ROMANISATION_FILE, target)
    return str(target)


def preflight(runtime) -> str:
    """
    Before anything live is generated: the model must be the pinned DEFAULT_MODEL, and one
    tiny request (no manuscript text) must come back from exactly that model id.
    """
    if runtime.model != DEFAULT_MODEL:
        raise ModelCheckError(f"An evaluation run uses the pinned model {DEFAULT_MODEL!r} (llm_config.py), "
                              f"not {runtime.model!r}. Unset OPENROUTER_MODEL or drop --model. Nothing was generated.")
    try:
        answered = runtime.check_model()
    except Exception as exc:  # noqa: BLE001 - any failure stops the run before it starts
        raise ModelCheckError(f"Preflight request for {runtime.model!r} failed: {type(exc).__name__}: {exc}. "
                              "Nothing was generated.") from exc
    print(f"Preflight: configured model {runtime.model}, OpenRouter answered with {answered}.",
          file=sys.stderr, flush=True)
    if answered != runtime.model:
        raise ModelCheckError(f"Preflight: configured model {runtime.model!r} but OpenRouter answered with "
                              f"{answered!r}. Nothing was generated.")
    return answered


def _discard_partial_run(out_dir: Path, created: bool, writing: bool) -> None:
    """Delete what a stopped run left: the whole folder if this run made it, else the files it began writing."""
    if created:
        shutil.rmtree(out_dir, ignore_errors=True)
    elif writing:
        for name in (*RUN_FILES, "manifest.sha256"):
            (out_dir / name).unlink(missing_ok=True)


def _log_abort(out_dir: Path, split: str, runtime, exc: EvalAbort) -> None:
    """One line per stopped run, next to the run folder: when, where and why, never any text."""
    entry = {
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": split,
        "run_dir": out_dir.name,
        "model": getattr(runtime, "model", None),
        "stage": getattr(exc, "stage", None),
        "where": getattr(exc, "where", None),
        "error": str(getattr(exc, "error", exc.code))[:300],
    }
    try:
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        with open(out_dir.parent / ABORT_LOG, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass  # the error message still reaches the user; the log is a record, not a guard


def _generate(split, runtime, *, conditions, passages, articles, gold_dir, ocr_predictions,
              dictionary, neural, provenance, preflight_model) -> dict:
    """Runs every stage in memory. Raises IncompleteStageError at the first stage that does not complete."""
    lookup_path = None
    if dictionary is None:
        from jawi_dictionary import DEFAULT_LOOKUP_PATH, JawiRumiDictionary
        lookup_path = Path(DEFAULT_LOOKUP_PATH)
        dictionary = JawiRumiDictionary.load(lookup_path)
    if neural is None and runtime.is_mock:
        from romanisation_agent import MockNeuralRomaniser
        neural = MockNeuralRomaniser()

    rows = load_gold_rows(split, gold_dir, articles)
    texts = article_texts(rows)
    ocr = load_ocr_articles(ocr_predictions, sorted(texts)) if "C3" in conditions else {}

    passage_rows = build_passages(rows) if passages else []
    translations = []
    for passage in passage_rows:
        for condition in [c for c in RUBRIC_CONDITIONS if c in conditions]:
            where = f"passage {passage['passage_id']}, condition {condition}"
            if condition == "C1":
                source, b_error = passage["rumi"], None
            else:
                source, b_error = method_b(dictionary, passage["jawi"])
                if b_error:
                    raise IncompleteStageError("romanisation_method_b", where, b_error)
            result = translate_passage(source, runtime, where)
            translations.append({"passage_id": passage["passage_id"], "article_id": passage["article_id"],
                                 "condition": condition, "input": source, "method_b_error": b_error, **result})

    article_rows = []
    for article in sorted(texts):
        for condition in conditions:
            where = f"article {article}, condition {condition}"
            if condition == "C1":
                result = run_article_c1(texts[article]["rumi"], runtime, where)
            elif condition == "C2":
                result = run_article_pipeline(texts[article]["jawi"], runtime, neural, dictionary, where)
            else:
                result = run_article_pipeline(ocr[article], runtime, neural, dictionary, where)
            article_rows.append({"article_id": article, "condition": condition, **result})

    # Last, so a failed stage above is reported where it happened. Same dictionary as C2.
    romanisation = method_b_row_scores(rows, dictionary, split) if "C2" in conditions else None

    response_models = sorted(getattr(runtime, "response_models", set()))
    others = sorted(set(response_models) - {runtime.model})
    if not runtime.is_mock and others:
        raise ModelCheckError(f"Some generation calls were answered by {others}, not by {runtime.model!r}. "
                              "Nothing was saved.")
    record = {
        "split": split,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "conditions": list(conditions),
        "articles": sorted(texts),
        "passages": len(passage_rows),
        "passage_words": [PASSAGE_MIN_WORDS, PASSAGE_MAX_WORDS],
        **provenance,
        "preflight_response_model": preflight_model,
        "response_models": response_models,
        "gold_file_sha256": sha256_file(Path(gold_dir) / SPLIT_FILES[split]),
        "ocr_predictions_sha256": sha256_file(ocr_predictions) if "C3" in conditions else None,
        "method_b_lookup_sha256": sha256_file(lookup_path) if lookup_path else None,
        "python": sys.version.split()[0],
    }
    return {"passage_rows": passage_rows, "translations": translations, "article_rows": article_rows,
            "provenance": record, "romanisation": romanisation}


def _write_run(out_dir: Path, record: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "passages.jsonl", record["passage_rows"])
    write_jsonl(out_dir / "translations.jsonl", record["translations"])
    write_jsonl(out_dir / "articles.jsonl", record["article_rows"])
    (out_dir / "provenance.json").write_text(json.dumps(record["provenance"], indent=1, ensure_ascii=False),
                                             encoding="utf-8")
    names = list(OUTPUT_FILES)
    if record.get("romanisation"):
        (out_dir / ROMANISATION_FILE).write_text(json.dumps(record["romanisation"], indent=1, ensure_ascii=False),
                                                 encoding="utf-8")
        names.append(ROMANISATION_FILE)
    else:
        (out_dir / ROMANISATION_FILE).unlink(missing_ok=True)  # a C1-only overwrite leaves no stale scores
    manifest = "".join(f"{sha256_file(out_dir / name)}  {name}\n" for name in names)
    (out_dir / "manifest.sha256").write_text(manifest, encoding="utf-8")


def verify_manifest(run_dir: Path) -> None:
    """Refuse to rate or score outputs that changed after generation."""
    run_dir = Path(run_dir)
    for line in (run_dir / "manifest.sha256").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if sha256_file(run_dir / name) != digest:
            raise SystemExit(f"{run_dir / name} changed after generation (SHA-256 mismatch). Refusing to continue.")


# ── Rating sheets ─────────────────────────────────────────────────────

# Sheet design of the amendment of 12 Dec 2026: the supervisor asked for a simpler task, so
# each item asks one meaning score (adequacy 1-5) and one tick (NAME: a name, number or date
# wrong, missing or replaced). Source first, then the translation. Fluency and the other four
# tags are no longer rated. Sheets made on 10 Dec 2026 (LEGACY_DESIGN) can still be merged.
SHEET_DESIGN = "adequacy_name_v3"
RATING_COLUMNS = ("item_id", "source_rumi", "translation", "adequacy", "NAME", "comment")
DESIGNS = {
    SHEET_DESIGN: {"criteria": ("adequacy",), "tags": ("NAME",)},
    "two_scores_five_tags_v2": {"criteria": ("adequacy", "fluency"), "tags": sm.RUBRIC_TAGS},
}
LEGACY_DESIGN = "two_scores_five_tags_v2"  # a rating_key.json without "design"
# Rater roles (pre-registered in the amendment of 12 Dec 2026): the two primary raters give the
# primary result; a backup expert replaces a primary rater who has not returned a sheet when
# merge is run after the deadline; peers (other eligible readers) are only reported apart.
RATER_GROUPS = ("primary", "backup", "peer")
EXPERT_GROUPS = ("primary", "backup")
RATER_NAME = re.compile(r"[a-z][a-z0-9_]{0,31}")
# Malay column headers shown to the raters; the code in brackets keeps each column unambiguous.
HEADERS_MS = {
    "item_id": "ID Item",
    "translation": "Terjemahan",
    "source_rumi": "Teks Sumber (Rumi)",
    "fluency": "Kelancaran (1-5)",
    "adequacy": "Ketepatan Makna (1-5)",
    "OMIT": "Tertinggal (OMIT)",
    "ADD": "Tambahan (ADD)",
    "NAME": "Nama/Nombor/Tarikh Salah (NAME)",
    "MEAN": "Salah Makna (MEAN)",
    "OLD": "Ejaan Lama Kekal (OLD)",
    "comment": "Catatan",
}
# Headers of earlier sheets (and one edited by hand on 12 Dec 2026), read as the same columns.
HEADER_ALIASES = {
    "Teks Sumber (Rumi Za'ba)": "source_rumi",
    "Teks Sumber (Rumi Ground Truth)": "source_rumi",
    "Nama/Nombor/Tarikh Berubah (NAME)": "NAME",
}
COLUMN_WIDTHS = {"item_id": 9, "translation": 60, "source_rumi": 60, "comment": 30}
SCORE_COLUMNS = ("fluency", "adequacy")


def _write_xlsx(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    """
    One rating sheet. Score cells get a 1-5 dropdown. Tag cells hold FALSE with a TRUE/FALSE
    dropdown; in Excel 365, selecting a tag column and choosing Insert > Checkbox turns those
    cells into checkboxes (openpyxl cannot write Excel checkboxes itself).
    """
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ws = wb.active
    ws.title = "Penilaian"
    ws.append([HEADERS_MS[c] for c in columns])
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    for row in rows:
        ws.append([False if c in sm.RUBRIC_TAGS else row.get(c, "") for c in columns])
    last = len(rows) + 1
    scores = DataValidation(type="list", formula1='"1,2,3,4,5"', allow_blank=True,
                            errorTitle="Skor tidak sah", error="Pilih skor 1 hingga 5.")
    tags = DataValidation(type="list", formula1='"TRUE,FALSE"', allow_blank=False)
    ws.add_data_validation(scores)
    ws.add_data_validation(tags)
    for index, column in enumerate(columns, start=1):
        letter = get_column_letter(index)
        ws.column_dimensions[letter].width = COLUMN_WIDTHS.get(column, 16)
        if last > 1 and column in SCORE_COLUMNS:
            scores.add(f"{letter}2:{letter}{last}")
        if last > 1 and column in sm.RUBRIC_TAGS:
            tags.add(f"{letter}2:{letter}{last}")
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "B2"
    wb.save(path)


def _sheet_columns(path: Path) -> tuple[object, list[str]]:
    """Open a sheet (read only) and map its header to internal column names."""
    from openpyxl import load_workbook

    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        header = next(wb.active.iter_rows(values_only=True))
    except BaseException:
        wb.close()
        raise
    by_header = {**{v: k for k, v in HEADERS_MS.items()}, **HEADER_ALIASES}
    unknown = [h for h in header if h not in by_header]
    if unknown:
        wb.close()
        raise SystemExit(f"{path.name}: unexpected column headers {unknown}")
    return wb, [by_header[h] for h in header]


def _read_xlsx(path: Path) -> list[dict]:
    """A filled rating sheet, keyed by the internal column names."""
    # read_only keeps the file open until close(); on Windows an open file cannot be
    # moved or deleted, so close it on every path, the refusal included.
    wb, names = _sheet_columns(path)
    try:
        rows = wb.active.iter_rows(values_only=True)
        next(rows)
        out = []
        for values in rows:
            if all(v is None for v in values):
                continue
            out.append({name: "" if v is None else str(v) for name, v in zip(names, values)})
    finally:
        wb.close()
    return out


def sheet_is_unrated(path: Path) -> bool:
    """True when no score, tag or comment has been filled in (tags still FALSE or blank)."""
    for row in _read_xlsx(path):
        for column, value in row.items():
            value = value.strip()
            if column in SCORE_COLUMNS or column == "comment":
                if value:
                    return False
            elif column in sm.RUBRIC_TAGS and value.lower() not in sm.TAG_FALSE:
                return False
    return True


def rating_sheet_name(rater: str) -> str:
    return f"{rater}_rating.xlsx"


def _check_rater_names(names: list[str], taken: set[str] = frozenset()) -> None:
    bad = [n for n in names if not RATER_NAME.fullmatch(n)]
    if bad:
        raise SystemExit(f"Rater names are lower-case letters, digits and _ (e.g. zaba1): {bad}")
    clash = sorted({n for n in names if names.count(n) > 1} | (set(names) & set(taken)))
    if clash:
        raise SystemExit(f"Each rater needs a name of their own; repeated or already used: {clash}")


def _sheet_rows(run_dir: Path, items: dict[str, dict]) -> list[dict]:
    """The rows every rater sees, in item order, rebuilt from the run files and the key."""
    passages = {p["passage_id"]: p for p in read_jsonl(run_dir / "passages.jsonl")}
    outputs = {(t["passage_id"], t["condition"]): t for t in read_jsonl(run_dir / "translations.jsonl")}
    return [{"item_id": item_id, "translation": outputs[(v["passage_id"], v["condition"])]["output"],
             "source_rumi": passages[v["passage_id"]]["rumi"]} for item_id, v in sorted(items.items())]


def _item_key(run_dir: Path, seed: int, pilot: int | None, n_passages: int) -> tuple[dict, dict]:
    """
    Which passages are rated and in what order: item id -> passage and condition. The C1 and
    C2 outputs of a passage go to different halves and are never next to each other.
    """
    passages = {p["passage_id"]: p for p in read_jsonl(run_dir / "passages.jsonl")}
    outputs = [t for t in read_jsonl(run_dir / "translations.jsonl") if t["condition"] in RUBRIC_CONDITIONS]
    by_passage: dict[str, dict[str, dict]] = {}
    for t in outputs:
        by_passage.setdefault(t["passage_id"], {})[t["condition"]] = t
    if not by_passage:
        raise SystemExit("No rubric translations in this run.")
    if pilot is not None:
        chosen = set(random.Random(seed).sample(sorted(by_passage), min(pilot, len(by_passage))))
    else:
        chosen = set(select_rubric_passages(
            {p: passages[p]["article_id"] for p in by_passage}, n_passages, seed))
    by_passage = {p: v for p, v in by_passage.items() if p in chosen}

    rng = random.Random(seed)
    halves: tuple[list, list] = ([], [])
    for passage_id in sorted(by_passage):
        conds = sorted(by_passage[passage_id])
        rng.shuffle(conds)
        for half, condition in zip(halves, conds):  # the two outputs of a passage go to different halves
            half.append(by_passage[passage_id][condition])
    for half in halves:
        rng.shuffle(half)
    if len(halves[1]) > 1 and halves[0][-1]["passage_id"] == halves[1][0]["passage_id"]:
        halves[1].append(halves[1].pop(0))  # the two outputs of a passage are never next to each other
    items = {f"T{n:03d}": {"passage_id": t["passage_id"], "condition": t["condition"]}
             for n, t in enumerate(halves[0] + halves[1], start=1)}
    per_article: dict[str, int] = {}
    for passage_id in by_passage:
        article = passages[passage_id]["article_id"]
        per_article[article] = per_article.get(article, 0) + 1
    return items, dict(sorted(per_article.items()))


def _retire_unrated_sheets(run_dir: Path, new_items: dict) -> str:
    """
    Moves the old key and sheets into superseded_sheets/<time>/ when nobody has rated them and
    the new sheets ask about exactly the same items. Refuses otherwise; nothing is deleted.
    """
    key_path, sheet_dir = run_dir / "rating_key.json", run_dir / "sheets"
    old = json.loads(key_path.read_text(encoding="utf-8"))
    if old["items"] != new_items:
        raise SystemExit("The new sheets would rate other items than the old ones (another --passages or "
                         "--pilot?). Replacing is only for a new layout of the same items.")
    rated = [p.name for p in sorted(sheet_dir.glob("*.xlsx")) if not sheet_is_unrated(p)] if sheet_dir.exists() else []
    if rated:
        raise SystemExit(f"These sheets already hold ratings, so they cannot be replaced: {rated}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    archive = run_dir / "superseded_sheets" / stamp
    archive.mkdir(parents=True)
    shutil.move(str(key_path), str(archive / "rating_key.json"))
    if sheet_dir.exists():
        shutil.move(str(sheet_dir), str(archive / "sheets"))
    return str(archive)


def make_sheets(run_dir: Path, seed: int = SEED, raters: tuple[str, ...] = RATERS, pilot: int | None = None,
                n_passages: int = RUBRIC_PASSAGES, backups: tuple[str, ...] = (), peers: tuple[str, ...] = (),
                replace_unrated: bool = False) -> dict:
    """
    Every rater gets the same sheet: both outputs (C1, C2) of n_passages passages chosen by
    select_rubric_passages, in the same order (amendment of 12 Dec 2026: one adequacy score and
    a NAME tick per item). raters are the two primary raters, backups the backup experts in the
    order they step in, peers the peer group. More backups or peers can be added later with
    add_raters.
    pilot=N makes a layout check instead: N random passages. Not allowed on the test split.
    replace_unrated=True swaps an earlier set of sheets for this layout, only while nobody
    has rated them and only for the same items; the old files are kept, not deleted.
    """
    raters, backups, peers = tuple(raters), tuple(backups), tuple(peers)
    names = [*raters, *backups, *peers]
    _check_rater_names(names)
    if len(raters) != 2:
        raise SystemExit(f"The rubric needs exactly two primary raters (agreement); got {list(raters)}. "
                         "Name others with --backup or --peers.")
    run_dir = Path(run_dir)
    verify_manifest(run_dir)
    split = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))["split"]
    if pilot is not None and split == "test":
        raise SystemExit("The pilot uses validation passages, never the test split.")
    key_path = run_dir / "rating_key.json"
    items, per_article = _item_key(run_dir, seed, pilot, n_passages)
    archived = None
    if key_path.exists():
        if not replace_unrated:
            raise SystemExit(f"{key_path} exists: the sheets are made once, before anyone rates "
                             "(--replace-unrated swaps unrated sheets for a new layout of the same items).")
        archived = _retire_unrated_sheets(run_dir, items)

    rows = _sheet_rows(run_dir, items)
    sheet_dir = run_dir / "sheets"
    sheet_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    groups = {**{r: "primary" for r in raters}, **{b: "backup" for b in backups}, **{p: "peer" for p in peers}}
    for name in names:  # every rater gets every item, in the same order
        _write_xlsx(sheet_dir / rating_sheet_name(name), RATING_COLUMNS, rows)
    key_path.write_text(json.dumps({
        "design": SHEET_DESIGN, "raters": names, "groups": groups, "added": {n: now for n in names},
        "pilot": pilot is not None, "passages": sorted({v["passage_id"] for v in items.values()}),
        "passages_per_article": per_article, "items": items, "replaced_unrated_sheets": archived,
    }, indent=1), encoding="utf-8")
    return {"sheet_dir": str(sheet_dir), "key": str(key_path), "passages": len(items) // 2,
            "items": len(items), "items_per_rater": {n: len(items) for n in names}, "groups": groups,
            "passages_per_article": per_article, "minutes_per_rater": round(len(items) * MINUTES_PER_ITEM, 1),
            "pilot": pilot is not None, "replaced_unrated_sheets": archived}


def add_raters(run_dir: Path, names: tuple[str, ...], group: str) -> dict:
    """
    Adds backup or peer raters to existing sheets: the same items in the same order, recorded
    with the time. The two primary raters are fixed when the sheets are made.
    """
    if group not in ("backup", "peer"):
        raise SystemExit(f"Added raters are 'backup' or 'peer'; got {group!r}.")
    run_dir = Path(run_dir)
    key_path = run_dir / "rating_key.json"
    if not key_path.exists():
        raise SystemExit("Make the sheets first (sheets --run-dir ...).")
    key = json.loads(key_path.read_text(encoding="utf-8"))
    if key.get("design") != SHEET_DESIGN:
        raise SystemExit("These sheets use an earlier layout; replace them first with sheets --replace-unrated.")
    names = list(names)
    _check_rater_names(names, set(key["raters"]))
    rows = _sheet_rows(run_dir, key["items"])
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for name in names:
        _write_xlsx(run_dir / "sheets" / rating_sheet_name(name), RATING_COLUMNS, rows)
        key["raters"].append(name)
        key["groups"][name] = group
        key["added"][name] = now
    key_path.write_text(json.dumps(key, indent=1), encoding="utf-8")
    return {"added": names, "group": group, "raters": key["groups"]}


def select_rubric_passages(passage_articles: dict[str, str], n: int, seed: int = SEED) -> list[str]:
    """
    Picks n passages stratified by article: each article gets a share proportional to its
    passage count (largest remainder, ties broken by article id), then its passages are
    drawn with random.Random(seed) from the sorted ids. All passages when n covers them.
    """
    if n <= 0:
        raise SystemExit(f"--passages must be positive; got {n}.")
    if n >= len(passage_articles):
        return sorted(passage_articles)
    groups: dict[str, list[str]] = {}
    for passage_id, article in sorted(passage_articles.items()):
        groups.setdefault(article, []).append(passage_id)
    total = len(passage_articles)
    exact = {a: n * len(ids) / total for a, ids in groups.items()}
    quota = {a: int(q) for a, q in exact.items()}
    by_remainder = sorted(groups, key=lambda a: (-(exact[a] - quota[a]), a))
    for article in by_remainder[: n - sum(quota.values())]:
        quota[article] += 1
    rng = random.Random(seed)
    chosen = []
    for article in sorted(groups):
        chosen.extend(rng.sample(groups[article], quota[article]))
    return sorted(chosen)




def _read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def merge_ratings(run_dir: Path) -> dict:
    """
    Joins the returned sheets of the raters named in rating_key.json into rubric.csv. A sheet
    that is missing or still blank counts as not returned and is listed; a sheet that is only
    partly filled, or holds an out-of-range score, stops the merge.
    """
    run_dir = Path(run_dir)
    sheet_dir = run_dir / "sheets"
    record = json.loads((run_dir / "rating_key.json").read_text(encoding="utf-8"))
    raters, key = record["raters"], record["items"]
    design = DESIGNS[record.get("design", LEGACY_DESIGN)]
    groups = record.get("groups") or {r: "primary" for r in raters}
    low, high = sm.RUBRIC_SCALE
    merged, problems, returned, not_returned = [], [], [], []
    for rater in raters:
        path = sheet_dir / rating_sheet_name(rater)
        if not path.exists():
            if not (sheet_dir / f"{rater}_pass1_fluency.xlsx").exists():
                not_returned.append(rater)
                continue
            path = None  # two-pass sheets of before 10 Dec 2026
        if path is not None and sheet_is_unrated(path):
            not_returned.append(rater)
            continue
        if path is None:
            fluency = {r["item_id"]: r for r in _read_xlsx(sheet_dir / f"{rater}_pass1_fluency.xlsx")}
            sheet = {r["item_id"]: {**r, **fluency.get(r["item_id"], {})}
                     for r in _read_xlsx(sheet_dir / f"{rater}_pass2_adequacy.xlsx")}
        else:
            sheet = {r["item_id"]: r for r in _read_xlsx(path)}
        if set(sheet) != set(key):
            problems.append(f"{rater}: the sheet does not list exactly the items in rating_key.json")
        returned.append(rater)
        for item_id in sorted(set(sheet) & set(key)):
            row = {"item_id": item_id, **key[item_id], "rater": rater, "group": groups[rater]}
            for criterion in design["criteria"]:
                value = sheet[item_id].get(criterion, "").strip()
                if re.fullmatch(r"\d+\.0+", value):  # Excel may store a picked 4 as 4.0
                    value = value.split(".")[0]
                if not value.isdigit() or not low <= int(value) <= high:
                    problems.append(f"{rater} {item_id}: {criterion} must be {low}-{high}, got {value!r}")
                row[criterion] = value
            for tag in design["tags"]:
                try:
                    row[tag] = sm.parse_tag(sheet[item_id].get(tag))
                except ValueError as exc:
                    problems.append(f"{rater} {item_id}: {exc}")
            merged.append(row)
    if problems:
        raise SystemExit("Fix the sheets first:\n  " + "\n  ".join(problems))
    if not returned:
        raise SystemExit(f"No sheet has been filled in yet ({', '.join(not_returned)}).")
    out = run_dir / "rubric.csv"
    columns = ("item_id", "passage_id", "condition", "rater", "group", *design["criteria"], *design["tags"])
    with open(out, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(merged)
    return {"rubric_csv": str(out), "ratings": len(merged), "returned": returned, "not_returned": not_returned}


def primary_raters(returned: list[str], groups: dict[str, str]) -> list[str]:
    """
    The pre-registered rule of 12 Dec 2026: the primary pair is the two primary raters; a
    primary rater who has not returned a sheet is replaced by the first backup expert who has.
    Peers never enter the pair. Fewer than two returned experts give a smaller primary set.
    """
    ordered = list(groups)  # the order the raters were named in
    chosen = [r for r in ordered if groups[r] == "primary" and r in returned]
    for backup in [r for r in ordered if groups[r] == "backup" and r in returned]:
        if len(chosen) < 2:
            chosen.append(backup)
    return chosen


def rubric_by_rule(rows: list[dict], groups: dict[str, str] | None = None) -> dict:
    """
    Every returned sheet is reported. The primary result (the one the targets are judged on)
    uses the pair from primary_raters; every returned expert (backup included) and the peers
    are also reported, each on their own.
    """
    returned = sorted({r["rater"] for r in rows})
    groups = groups or {r: "primary" for r in returned}
    chosen = primary_raters(returned, groups)
    if not chosen:
        raise SystemExit("No primary or backup rater has returned a sheet; peers alone do not give the result.")
    result = sm.rubric_report([r for r in rows if r["rater"] in chosen])
    experts = [r for r in returned if groups.get(r) in EXPERT_GROUPS]
    peers = [r for r in returned if groups.get(r) == "peer"]
    result["primary_raters"] = chosen
    result["returned"] = {r: groups.get(r) for r in returned}
    result["not_returned"] = sorted(set(groups) - set(returned))
    result["all_experts"] = (sm.rubric_report([r for r in rows if r["rater"] in experts])
                             if set(experts) != set(chosen) else None)
    result["peers_only"] = sm.rubric_report([r for r in rows if r["rater"] in peers]) if peers else None
    return result


# ── Scoring ───────────────────────────────────────────────────────────


def _norm_text(text: str) -> str:
    """The entity normalisation applied to running text, for containment checks."""
    return " " + sm.normalise_entity(text) + " "


def preservation(source: str, output: str) -> dict:
    """Numbers and capitalised names of the gold Rumi that appear in the output (normalised)."""
    numbers = summary_numbers(source)
    names = summary_names(source)
    haystack = _norm_text(output)
    kept_numbers = [n for n in numbers if re.search(rf"(?<!\d){re.escape(n)}(?!\d)", output)]
    kept_names = [n for n in names if f" {sm.normalise_entity(n)} " in haystack]
    return {"numbers": len(numbers), "numbers_kept": len(kept_numbers),
            "names": len(names), "names_kept": len(kept_names)}


def translation_checks(translations: list[dict], passages: dict[str, dict]) -> dict:
    """Automatic, reference-free translation checks per condition, plus C2 against C1 chrF."""
    import sacrebleu

    report: dict = {}
    for condition in sorted({t["condition"] for t in translations}):
        chosen = [t for t in translations if t["condition"] == condition]
        fr06 = [not check_translation(t["output"], t["input"])["flags"] for t in chosen]
        kept = [preservation(passages[t["passage_id"]]["rumi"], t["output"]) for t in chosen]
        totals = {k: sum(x[k] for x in kept) for k in ("numbers", "numbers_kept", "names", "names_kept")}
        report[condition] = {
            "items": len(chosen),
            "fr06_pass_rate": round(mean(fr06), 4),
            "incomplete": sum(t["status"]["status"] != "completed" for t in chosen),
            "number_preservation": sm._ratio(totals["numbers_kept"], totals["numbers"]),
            "name_preservation": sm._ratio(totals["names_kept"], totals["names"]),
            "length_ratio_mean": round(mean(len(t["output"]) / max(1, len(t["input"])) for t in chosen), 4),
        }
    c1 = {t["passage_id"]: t["output"] for t in translations if t["condition"] == "C1"}
    c2 = {t["passage_id"]: t["output"] for t in translations if t["condition"] == "C2"}
    shared = sorted(set(c1) & set(c2))
    if shared:
        values = [sacrebleu.sentence_chrf(c2[p], [c1[p]]).score for p in shared]
        report["propagation_chrf_c2_vs_c1"] = {"mean": round(mean(values), 2),
                                               "ci95": sm.bootstrap_ci(values, mean)}
    return report


def lead_sentences(text: str, n: int = LEAD_SENTENCES) -> str:
    return " ".join(split_sentences(text)[:n])


def summary_report(articles: list[dict], references: dict[str, dict]) -> dict:
    report: dict = {}
    for condition in sorted({a["condition"] for a in articles}):
        chosen = [a for a in articles if a["condition"] == condition and a["article_id"] in references]
        if not chosen:
            continue
        per_article = {}
        for a in chosen:
            ref = references[a["article_id"]]["summary"]
            per_article[a["article_id"]] = {
                "agent": sm.summary_article_scores(a["summary"], ref),
                "lead3": sm.summary_article_scores(lead_sentences(a["translation"]), ref),
                "fr07_flagged": bool(a["output_checks"].get("summary", {}).get("flags")),
                "ungrounded": bool(a["output_checks"].get("grounding", {}).get("flags")),
            }
        block: dict = {"articles": len(per_article), "per_article": per_article}
        for system in ("agent", "lead3"):
            block[system] = {}
            for metric in ("rouge1", "rouge2", "rougeL", "chrf", "words"):
                values = [v[system][metric] for v in per_article.values()]
                block[system][metric] = {"mean": round(mean(values), 4), "ci95": sm.bootstrap_ci(values, mean)}
        wins = [v["agent"]["rougeL"] > v["lead3"]["rougeL"] and v["agent"]["chrf"] > v["lead3"]["chrf"]
                for v in per_article.values()]
        block["articles_agent_beats_lead3_on_rougeL_and_chrf"] = sum(wins)
        block["fr07_flag_rate"] = round(mean(v["fr07_flagged"] for v in per_article.values()), 4)
        block["ungrounded_rate"] = round(mean(v["ungrounded"] for v in per_article.values()), 4)
        report[condition] = block
    return report


def entity_report(articles: list[dict], references: dict[str, dict]) -> dict:
    report: dict = {}
    for condition in sorted({a["condition"] for a in articles}):
        chosen = [a for a in articles if a["condition"] == condition and a["article_id"] in references]
        if not chosen:
            continue
        ids = [a["article_id"] for a in chosen]
        preds = [a["knowledge"] or {} for a in chosen]
        golds = [references[i] for i in ids]
        strict = sm.entity_f1(preds, golds, ids=ids)
        normalised = sm.entity_f1(preds, golds, ids=ids, normalised=True)

        def counts_with_fp(result: dict, article: str) -> tuple[int, int, int]:
            scores = result["per_article"][article]
            overall = scores["overall"]
            tp, fp, fn = (0, 0, 0) if overall == sm.NOT_APPLICABLE else (overall["tp"], overall["fp"], overall["fn"])
            return tp, fp + scores["empty_gold_predictions"], fn

        units = [counts_with_fp(strict, i) for i in ids]
        report[condition] = {
            "articles": len(ids),
            "primary_strict_micro_f1_empty_gold_fp": {
                **strict["micro_empty_gold_fp"]["overall"], "ci95": sm.bootstrap_ci(units, sm.micro_f1_from_counts)},
            "strict": strict,
            "normalised": normalised,
        }
    return report


def _passes(value, target, higher_is_better=True):
    if value is None:
        return None
    return value >= target if higher_is_better else value <= target


def targets_report(rubric: dict | None, summary: dict, entities: dict) -> dict:
    out: dict = {"targets": TARGETS}
    if rubric and "C1" in rubric.get("conditions", {}):
        c1 = rubric["conditions"]["C1"]
        out["translation_c1_mean_adequacy"] = _passes(c1["adequacy"]["mean"], TARGETS["translation_c1_mean_adequacy"])
        # Fluency is not rated on the sheets of 12 Dec 2026: that target is then not judged (None).
        out["translation_c1_mean_fluency"] = (
            _passes(c1["fluency"]["mean"], TARGETS["translation_c1_mean_fluency"]) if "fluency" in c1 else None)
        out["translation_c1_share_adequacy_4_plus"] = _passes(
            c1["share_adequacy_4_plus"], TARGETS["translation_c1_share_adequacy_4_plus"])
        out["translation_c1_name_tag_rate"] = _passes(
            c1["tag_rates"]["NAME"], TARGETS["translation_c1_name_tag_rate_max"], higher_is_better=False)
        agreement = rubric.get("agreement", {})
        kappas = [agreement.get(c, {}).get("kappa_quadratic") for c in rubric.get("criteria", ("adequacy", "fluency"))]
        out["rubric_kappa"] = None if None in kappas else all(k >= TARGETS["rubric_kappa_min"] for k in kappas)
        drop = rubric.get("c2_minus_c1", {}).get("adequacy", {}).get("mean")
        out["propagation_adequacy_drop_above_0_5"] = None if drop is None else -drop > 0.5
    if "C1" in entities:
        out["entities_c1_strict_micro_f1"] = _passes(
            entities["C1"]["primary_strict_micro_f1_empty_gold_fp"]["f1"], TARGETS["entities_c1_strict_micro_f1"])
    for condition, block in summary.items():
        means = (block["agent"]["rougeL"]["mean"] > block["lead3"]["rougeL"]["mean"]
                 and block["agent"]["chrf"]["mean"] > block["lead3"]["chrf"]["mean"])
        out[f"summary_{condition}_beats_lead3"] = means and (
            block["articles_agent_beats_lead3_on_rougeL_and_chrf"] >= TARGETS["summary_beats_lead3_min_articles"])
    return out


def report(run_dirs: list[Path], root: Path = PROJECT_DIR) -> dict:
    """
    Scores each run on its own (keyed by split) and, with more than one run, all runs together.
    The pre-registered targets are judged on the test run (the first run when none is a test run).
    """
    sm.require_verified_references(root)
    runs = []
    for run_dir in map(Path, run_dirs):
        verify_manifest(run_dir)
        split = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))["split"]
        runs.append({
            "dir": run_dir, "split": split,
            "translations": read_jsonl(run_dir / "translations.jsonl"),
            "passages": {p["passage_id"]: p for p in read_jsonl(run_dir / "passages.jsonl")},
            "articles": read_jsonl(run_dir / "articles.jsonl"),
        })
    references = {}
    for article in sorted({a["article_id"] for run in runs for a in run["articles"]}):
        try:
            references[article] = sm.load_reference(article, root)
        except FileNotFoundError:
            continue

    out: dict = {"run_dirs": [str(r["dir"]) for r in runs], "references_used": sorted(references), "by_split": {}}
    for run in runs:
        rubric_csv = run["dir"] / "rubric.csv"
        rubric = None
        if rubric_csv.exists():
            key_path = run["dir"] / "rating_key.json"
            groups = json.loads(key_path.read_text(encoding="utf-8")).get("groups") if key_path.exists() else None
            rubric = rubric_by_rule(_read_csv(rubric_csv), groups)
        out["by_split"][run["split"]] = {
            "translation_checks": translation_checks(run["translations"], run["passages"]),
            "rubric": rubric if rubric else (
                "not rated yet (run merge after both raters finish)" if run["translations"] else "no rubric passages"),
            "summary": summary_report(run["articles"], references),
            "entities": entity_report(run["articles"], references),
        }
    if len(runs) > 1:
        articles = [a for run in runs for a in run["articles"]]
        out["all_runs"] = {"summary": summary_report(articles, references),
                           "entities": entity_report(articles, references)}
    headline = next((r["split"] for r in runs if r["split"] == "test"), runs[0]["split"])
    block = out["by_split"][headline]
    rubric = block["rubric"] if isinstance(block["rubric"], dict) else None
    out["pre_registered_targets"] = {"judged_on": headline,
                                     **targets_report(rubric, block["summary"], block["entities"])}
    return out


# ── CLI ───────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Downstream evaluation (translation rubric, ROUGE, entity F1).")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="Generate the agent outputs for one split, once.")
    gen.add_argument("--split", required=True, choices=sorted(SPLIT_FILES))
    gen.add_argument("--conditions", default=None, help="Comma list of C1,C2,C3 (default: C1,C2,C3 for test, else C1,C2)")
    gen.add_argument("--articles", default=None, help="Comma list of article ids (default: the whole split)")
    gen.add_argument("--no-passages", action="store_true", help="Skip the rubric passages (summary and entity runs only)")
    gen.add_argument("--out-dir", default=None)
    gen.add_argument("--gold-dir", default=str(GOLD_DIR))
    gen.add_argument("--ocr-predictions", default=str(OCR_PREDICTIONS))
    gen.add_argument("--provider", default="auto", help="'mock' for an offline dry run")
    gen.add_argument("--model", default=None)
    gen.add_argument("--overwrite", action="store_true", help="Replace an earlier run (never for the test split)")

    for name in ("sheets", "add-raters", "merge", "report"):
        p = sub.add_parser(name)
        p.add_argument("--run-dir", action="append", required=True)
        if name == "sheets":
            p.add_argument("--pilot", type=int, nargs="?", const=PILOT_PASSAGES, default=None,
                           help=f"Layout check on the validation split, not a rater pilot: N random passages "
                                f"(--pilot alone: {PILOT_PASSAGES})")
            p.add_argument("--raters", default=",".join(RATERS),
                           help=f"The two primary raters, comma separated (default: {','.join(RATERS)})")
            p.add_argument("--backup", default="", help="Backup experts, comma separated, in the order they step in")
            p.add_argument("--peers", default="", help="Peer raters (reported apart), comma separated")
            p.add_argument("--passages", type=int, default=RUBRIC_PASSAGES,
                           help=f"Passages every rater rates, stratified by article (default: {RUBRIC_PASSAGES})")
            p.add_argument("--replace-unrated", action="store_true",
                           help="Swap earlier sheets nobody has rated for this layout (same items; old files kept)")
        if name == "add-raters":
            p.add_argument("--names", required=True, help="New raters, comma separated")
            p.add_argument("--group", required=True, choices=("backup", "peer"))

    args = parser.parse_args(argv)
    if args.command == "generate":
        from llm_text_runtime import LLMTextRuntime, live_config_problem

        if args.provider != "mock":
            problem = live_config_problem()
            if problem:
                raise SystemExit(f"Live LLM access is not configured: {problem}")
        runtime = LLMTextRuntime(provider=args.provider, model=args.model)
        default_conditions = "C1,C2,C3" if args.split == "test" else "C1,C2"
        conditions = tuple(c.strip() for c in (args.conditions or default_conditions).split(",") if c.strip())
        unknown = sorted(set(conditions) - set(ALL_CONDITIONS))
        if unknown:
            parser.error(f"Unknown conditions: {unknown}")
        out_dir = Path(args.out_dir) if args.out_dir else RUNS_DIR / (
            f"mock_{args.split}" if runtime.is_mock else args.split)
        result = generate(
            args.split, runtime, out_dir=out_dir, conditions=conditions, passages=not args.no_passages,
            articles=[a.strip() for a in args.articles.split(",")] if args.articles else None,
            gold_dir=Path(args.gold_dir), ocr_predictions=Path(args.ocr_predictions), overwrite=args.overwrite,
        )
    elif args.command == "sheets":
        names = lambda text: tuple(r.strip() for r in text.split(",") if r.strip())  # noqa: E731
        result = make_sheets(Path(args.run_dir[0]), raters=names(args.raters), pilot=args.pilot,
                             n_passages=args.passages, backups=names(args.backup), peers=names(args.peers),
                             replace_unrated=args.replace_unrated)
    elif args.command == "add-raters":
        result = add_raters(Path(args.run_dir[0]), tuple(r.strip() for r in args.names.split(",") if r.strip()),
                            args.group)
    elif args.command == "merge":
        result = merge_ratings(Path(args.run_dir[0]))
    else:
        try:
            result = report([Path(d) for d in args.run_dir])
        except sm.ReferenceHashError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        out = Path(args.run_dir[0]) / "report.json"
        out.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
        result = {"report": str(out), "pre_registered_targets": result["pre_registered_targets"]}
    print(json.dumps(result, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
