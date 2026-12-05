"""
Build the romanisation gold set from the Za'ba Rumi transcription sheets.

Input: a folder of CSV exports of the human-corrected article sheets
("<article_id>_DONE" Google Sheets, downloaded as CSV). Each sheet row pairs a
Za'ba Rumi cell with its Jawi cells. Headers differ between sheets (some have an
unnamed jawi_corrected column), so columns are found by content:
  - Jawi: the column headed "jawi_corrected" when its cells are mostly Arabic script
    (some sheets have Latin text pasted into jawi_autotransliterated); otherwise the
    LAST mostly-Arabic column, and then the sheet must have two such columns
    (jawi_autotransliterated, then an unnamed corrected column). A sheet with neither is
    refused, so machine-transliterated Jawi is never used as gold.
  - Rumi: the "rumi_sentence" column, or else the first mostly-Latin column that
    is not the file name.

Output (gitignored, under data/):
  data/gold/romanisation/train.jsonl       {id, article_id, jawi_sentence, rumi_sentence}
  data/gold/romanisation/validation.jsonl
  data/gold/romanisation/test.jsonl
  data/gold/rumi_articles/<article_id>.txt  full Za'ba Rumi text, one paragraph per sheet row,
                                            in sheet (reading) order

Separator rows are dropped: a row whose Jawi cell has no letters and holds a run of five or
more hyphens is the decorative "----✳----" line of the Rumi edition. Its Jawi was transliterated
from that line, not read from the scan, so it is not Qalam text. Rows of digits or punctuation
only (list numbers such as "٢." / "2") are printed text and stay. Dropped IDs are listed per split
in the summary.

Jawi is normalised with trocr_dataset.normalise_text (NFC, the same LABEL_MAP as
the OCR labels, whitespace collapsed) line by line, keeping the printed line breaks
because the romanisers work per line. Rumi is whitespace-collapsed to one line.

Splits: the 6 locked test articles (ocr_training/splits/test_articles.json), and the
train and validation articles of the training rule (trocr_dataset.split_articles over
the Label Studio export), saved to ocr_training/splits/{train,validation}_articles.json.
Neither romanisation method learned from Qalam, so train rows are as unseen as validation
rows and are used for gate calibration. A refused train sheet is skipped and listed in
the summary; a refused validation or test sheet stops the build.

Usage:
    python scripts/build_romanisation_gold.py --sheets-dir <folder of DONE CSVs> \\
        --export exports/project-2-at-2026-11-15-23-25-3ec274c6.json
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
TRAINING_DIR = PROJECT_DIR / "ocr_training"
for folder in (PROJECT_DIR, TRAINING_DIR):
    if str(folder) not in sys.path:
        sys.path.append(str(folder))

import trocr_dataset as td  # noqa: E402

TEST_ARTICLES = TRAINING_DIR / "splits" / "test_articles.json"
VALIDATION_ARTICLES = TRAINING_DIR / "splits" / "validation_articles.json"
TRAIN_ARTICLES = TRAINING_DIR / "splits" / "train_articles.json"
SKIPPABLE_SPLITS = {"train"}
GOLD_DIR = PROJECT_DIR / "data" / "gold" / "romanisation"
RUMI_ARTICLES_DIR = PROJECT_DIR / "data" / "gold" / "rumi_articles"
TASK_OVERRIDES = {1: ("1950_11_002", 0)}  # task 1 has no metadata in the export (as in train_yolo.py)

ARTICLE_ID = re.compile(r"\d{4}_\d{2}_\d{3}")
_ARABIC = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿﭐ-﷿ﹰ-﻿]")
SAMPLE_ROWS = 12
SEPARATOR_RUN = re.compile(r"-{5,}")


def arabic_fraction(text: str) -> float:
    letters = [char for char in text or "" if char.isalpha()]
    return sum(1 for char in letters if _ARABIC.match(char)) / len(letters) if letters else 0.0


def _column_profile(rows: list[list[str]], col: int) -> list[float]:
    return [arabic_fraction(row[col]) for row in rows[:SAMPLE_ROWS] if col < len(row) and row[col].strip()]


def find_columns(header: list[str], rows: list[list[str]]) -> tuple[int, int]:
    """Return (rumi column, corrected Jawi column) by content. Raises ValueError when unclear."""
    width = max([len(header)] + [len(row) for row in rows[:SAMPLE_ROWS]])
    jawi, latin = [], []
    for col in range(width):
        profile = _column_profile(rows, col)
        if len(profile) < max(2, min(len(rows), SAMPLE_ROWS) // 2):
            continue
        share = sum(profile) / len(profile)
        values = [row[col].strip().lower() for row in rows[:SAMPLE_ROWS] if col < len(row) and row[col].strip()]
        if share > 0.5:
            jawi.append(col)
        elif not all(value.endswith((".pdf", ".png", ".jpg")) for value in values):
            latin.append(col)
    names = [name.strip().lower() for name in header]
    named = names.index("jawi_corrected") if "jawi_corrected" in names else None
    if named is not None and named in jawi:
        corrected = named
    elif len(jawi) >= 2:
        corrected = jawi[-1]
    else:
        raise ValueError(
            f"Found {len(jawi)} Jawi column(s); a corrected sheet has jawi_autotransliterated and "
            f"jawi_corrected. Is this the _DONE sheet? Header: {header}"
        )
    rumi = names.index("rumi_sentence") if "rumi_sentence" in names else (latin[0] if latin else None)
    if rumi is None:
        raise ValueError(f"No Rumi column found. Header: {header}")
    return rumi, corrected


def collapse(text: str) -> str:
    return " ".join((text or "").split())


def normalise_jawi(cell: str) -> str:
    """trocr_dataset.normalise_text per printed line. Line breaks are kept: the romanisers work
    line by line, as they do on OCR output."""
    lines = (td.normalise_text(line) for line in (cell or "").splitlines())
    return "\n".join(line for line in lines if line)


def read_sheet(path: Path, article_id: str) -> list[dict]:
    """Rows of one sheet as {id, article_id, jawi_sentence, rumi_sentence, row}; empty cells keep ''."""
    with open(path, encoding="utf-8-sig", newline="") as handle:
        table = list(csv.reader(handle))
    if not table:
        return []
    header, body = table[0], [row for row in table[1:] if any(cell.strip() for cell in row)]
    rumi_col, jawi_col = find_columns(header, body)
    records = []
    for index, row in enumerate(body, start=1):
        rumi = collapse(row[rumi_col]) if rumi_col < len(row) else ""
        jawi = normalise_jawi(row[jawi_col]) if jawi_col < len(row) else ""
        records.append({"id": f"{article_id}_r{index:03d}", "article_id": article_id,
                        "jawi_sentence": jawi, "rumi_sentence": rumi, "row": index})
    return records


def find_sheets(sheets_dir: Path, articles: list[str]) -> dict[str, Path]:
    """Map each article to its CSV. Prefers a file named DONE when several match; refuses ambiguity."""
    found: dict[str, list[Path]] = {}
    for path in sorted(sheets_dir.glob("*.csv")):
        match = ARTICLE_ID.search(path.name)
        if match:
            found.setdefault(match.group(), []).append(path)
    sheets, missing = {}, []
    for article in articles:
        candidates = found.get(article, [])
        done = [path for path in candidates if "done" in path.name.lower()]
        chosen = done or candidates
        if not chosen:
            missing.append(article)
        elif len(chosen) > 1:
            raise ValueError(f"Several sheets match {article}: {[p.name for p in chosen]}")
        else:
            sheets[article] = chosen[0]
    if missing:
        raise FileNotFoundError(f"No sheet CSV for: {missing} in {sheets_dir}")
    return sheets


def training_splits(export: Path | None, test_articles: list[str]) -> dict[str, list[str]]:
    """Train and validation articles of the training rule. Uses the saved lists when no export is given."""
    if export is None:
        return {name: json.loads(path.read_text(encoding="utf-8"))
                for name, path in (("train", TRAIN_ARTICLES), ("validation", VALIDATION_ARTICLES))}
    import yolo_prefill as yp

    pages, _ = yp.load_pages(str(export), TASK_OVERRIDES)
    split = td.split_articles({page["article_id"] for page in pages}, test_articles)
    return {"train": sorted(a for a, name in split.items() if name == "train"),
            "validation": sorted(a for a, name in split.items() if name == "val")}


def validation_articles(export: Path | None, test_articles: list[str]) -> list[str]:
    return training_splits(export, test_articles)["validation"]


def is_separator_row(jawi: str) -> bool:
    """The Rumi edition's "----✳----" line, carried into the Jawi column: no letters, a long dash run."""
    return bool(SEPARATOR_RUN.search(jawi)) and not any(char.isalpha() for char in jawi)


def gold_rows(records: list[dict]) -> list[dict]:
    """Rows usable for scoring: both sides non-empty and not a separator row. The row number stays
    out of the gold file."""
    keys = ("id", "article_id", "jawi_sentence", "rumi_sentence")
    return [{key: record[key] for key in keys} for record in records
            if record["jawi_sentence"] and record["rumi_sentence"] and not is_separator_row(record["jawi_sentence"])]


def rumi_article_text(records: list[dict]) -> str:
    """One paragraph per non-empty Rumi cell, in sheet order."""
    return "\n\n".join(record["rumi_sentence"] for record in records if record["rumi_sentence"]) + "\n"


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def build(sheets_dir: Path, splits: dict[str, list[str]], gold_dir: Path = GOLD_DIR,
          rumi_dir: Path = RUMI_ARTICLES_DIR) -> dict:
    """Write the gold JSONL per split and one Rumi text per article. Returns a summary without text."""
    td.LABEL_FIX_COUNTS.clear()
    all_articles = [article for articles in splits.values() for article in articles]
    sheets = find_sheets(sheets_dir, all_articles)
    summary = {"splits": {}, "label_fixes": {}, "sheets": {a: p.name for a, p in sheets.items()}, "refused": {}}
    for split, articles in splits.items():
        rows, per_article, separators = [], {}, []
        for article in articles:
            try:
                records = read_sheet(sheets[article], article)
            except ValueError as error:
                if split not in SKIPPABLE_SPLITS:
                    raise
                summary["refused"][article] = str(error).split(" Header:")[0]
                continue
            usable = gold_rows(records)
            separators += [r["id"] for r in records if r["rumi_sentence"] and is_separator_row(r["jawi_sentence"])]
            rows.extend(usable)
            per_article[article] = {"sheet_rows": len(records), "gold_rows": len(usable)}
            rumi_dir.mkdir(parents=True, exist_ok=True)
            (rumi_dir / f"{article}.txt").write_text(rumi_article_text(records), encoding="utf-8")
        write_jsonl(gold_dir / f"{split}.jsonl", rows)
        summary["splits"][split] = {"articles": sorted(per_article), "rows": len(rows), "per_article": per_article,
                                    "separator_rows": separators}
    summary["label_fixes"] = dict(td.LABEL_FIX_COUNTS)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sheets-dir", required=True, help="Folder of CSV exports of the corrected (_DONE) sheets")
    parser.add_argument("--export", help="Label Studio export, to derive the validation articles "
                                         "(default: ocr_training/splits/validation_articles.json)")
    parser.add_argument("--gold-dir", default=str(GOLD_DIR))
    parser.add_argument("--rumi-dir", default=str(RUMI_ARTICLES_DIR))
    args = parser.parse_args(argv)

    sheets_dir = Path(args.sheets_dir)
    if not sheets_dir.is_dir():
        parser.error(f"Sheets folder not found: {sheets_dir}")
    test = json.loads(TEST_ARTICLES.read_text(encoding="utf-8"))
    splits = training_splits(Path(args.export) if args.export else None, test)
    if (set(splits["train"]) | set(splits["validation"])) & set(test) or set(splits["train"]) & set(splits["validation"]):
        parser.error("Train, validation and test articles overlap.")
    if args.export:
        VALIDATION_ARTICLES.write_text(json.dumps(splits["validation"], indent=1) + "\n", encoding="utf-8")
        TRAIN_ARTICLES.write_text(json.dumps(splits["train"], indent=1) + "\n", encoding="utf-8")

    summary = build(sheets_dir, {**splits, "test": test}, Path(args.gold_dir), Path(args.rumi_dir))
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
