"""
Before/after report for the Method B English-word filter (7 Dec 2026), on the Za'ba
gold train and validation splits only. The test split is refused: its romanisation
result was recorded once on 4 Dec 2026 and is not rerun.

"Before" is the same lookup table without its word classes, which is exactly the
lookup used before the filter (the table entries did not change, only the classes
were added), so no second lookup file is needed.

Reported per split and for both together (metrics only, no source text):
  - Method B CER, BLEU and chrF against rumi_sentence (same normalisation as
    scripts/eval_romanisation.py)
  - English-word outputs: output words in the lookup's English class. The same list
    is used before and after, and it is the list the filter acts on, so the count
    shows the filter doing what it was built to do, not that no English is left
  - unknown words, words changed by the filter, and words picked by the Malay rescue

Usage:
    python scripts/compare_method_b_english.py
    python scripts/compare_method_b_english.py --out ocr_training/results/romanisation_eval/v4/method_b_english.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.append(str(PROJECT_DIR))

from jawi_dictionary import DEFAULT_LOOKUP_PATH, JawiRumiDictionary  # noqa: E402
from jawi_normalise import normalise_rumi_for_comparison  # noqa: E402
from stage_metrics import cer, romanisation_scores  # noqa: E402

GOLD_DIR = PROJECT_DIR / "data" / "gold" / "romanisation"
SPLITS = ("train", "validation")


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def split_report(rows: list[dict], before: JawiRumiDictionary, after: JawiRumiDictionary) -> dict:
    refs = [normalise_rumi_for_comparison(row["rumi_sentence"]) for row in rows]
    report: dict = {"rows": len(rows)}
    outputs = {}
    for name, dictionary in (("before", before), ("after", after)):
        results = [dictionary.romanise(row["jawi_sentence"]) for row in rows]
        hyps = [normalise_rumi_for_comparison(" ".join(r.text.split())) for r in results]
        scores = romanisation_scores(hyps, refs)
        outputs[name] = results
        report[name] = {
            "cer": cer(hyps, refs),
            "bleu": scores["bleu"],
            "chrf": scores["chrf"],
            "words": sum(r.word_count for r in results),
            "english_words": sum(word in after.english for hyp in hyps for word in hyp.split()),
            "unknown_words": sum(len(r.unknown_words) for r in results),
        }
    changed = Counter()
    for old, new in zip(outputs["before"], outputs["after"]):
        for old_word, new_word in zip(old.words, new.words):
            if old_word.rumi != new_word.rumi:
                changed["changed"] += 1
                changed[f"changed_by_{'malay_rescue' if new_word.rule == 'malay_rescue' else 'other'}"] += 1
                changed["now_unknown"] += new_word.rumi is None
    report["after"]["malay_rescue_words"] = sum(
        w.rule == "malay_rescue" for r in outputs["after"] for w in r.words)
    report["word_changes"] = dict(changed)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gold-dir", default=str(GOLD_DIR))
    parser.add_argument("--lookup", default=str(DEFAULT_LOOKUP_PATH))
    parser.add_argument("--out", default=None, help="Write the report as JSON (metrics only).")
    args = parser.parse_args(argv)

    after = JawiRumiDictionary.load(args.lookup)
    if after.malay is None:
        parser.error("The lookup has no word classes. Rebuild it: python jawi_dictionary.py build")
    before = JawiRumiDictionary(after.entries)

    rows = {split: load_rows(Path(args.gold_dir) / f"{split}.jsonl") for split in SPLITS}
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "splits": list(SPLITS),
        "note": "train and validation only; the test split is never run here",
        **{split: split_report(split_rows, before, after) for split, split_rows in rows.items()},
        "train_and_validation": split_report([r for s in SPLITS for r in rows[s]], before, after),
    }
    text = json.dumps(report, indent=1)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print("Wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
