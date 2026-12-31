# Quality Assurance Test Document

## Test Plan

**Project title:** Multi-Agent Framework for Classical Malay Understanding and Knowledge Extraction

The QA plan verifies the FYP prototype from upload to OCR, agent processing, storage, human validation, and final structured output. Testing focuses on correctness, reliability, and clear failure handling instead of production-scale load testing.

## Test Scope

### In Scope

- Document upload validation.
- OCR extraction and benchmarking.
- OCR confidence and CER calculation.
- Agent output format and sequence.
- Romanisation, translation, summarisation, and knowledge extraction quality checks.
- Supabase storage for files, OCR results, agent runs, outputs, reviews, and logs.
- API endpoint validation.
- Failure and retry behaviour.
- Basic usability for FYP demo.

### Out of Scope

- Full production load testing.
- Handwritten manuscript OCR.
- Evaluation across all Jawi archives.
- Translation to languages other than modern Malay.

## Test Environment

| Area | Environment |
| --- | --- |
| Frontend | Static page `frontend/index.html` served by the FastAPI app (not a React app yet). Browser checks with Playwright (Chromium) where stated. |
| Backend | FastAPI local server. |
| Database | Supabase project for prototype testing. |
| OCR training | Google Colab with PyTorch where GPU is required. |
| OCR preprocessing | Python, OpenCV, PyMuPDF. |
| Agents | LangChain (`ChatOpenAI` and a runnable chain). Automated tests run the real LangChain code and fake only the HTTP request to OpenRouter. Selected manual tests use the configured LLM API. |
| Test runner | Pytest. The suite runs with no network: `conftest.py` makes any socket connection to a non-loopback address fail the test and puts the Hugging Face libraries in offline mode, and OpenRouter is faked in `tests/support.py`. |

## Test Data Strategy

- Use selected scanned Majalah Qalam image/PDF excerpts.
- Prepare manual gold-standard references for OCR text, romanisation, translation, summary, and knowledge extraction.
- Keep small samples for quick local testing.
- Avoid uploading manuscript data to external services unless explicitly configured.

## Test Sample Size Proposal

| Stage | Sample Size | Purpose |
| --- | --- | --- |
| Early pilot | 10-15 samples | Verify upload, OCR, agent flow, and review workflow. |
| Final prototype evaluation | 30-50 manuscript excerpts | Evaluate OCR and agent metrics for FYP reporting. |
| Final confirmed count | To be confirmed | Supervisor or library collaborator approval required. |

## OCR Test Cases

| ID | Test Case | Steps | Expected Result | Pass/Fail |
| --- | --- | --- | --- | --- |
| OCR-01 | Clear scanned Jawi page | Upload clear sample and run fine-tuned OCR. | OCR text is produced with a confidence per line and stored in the run record (`stages.ocr`, locally and in the Supabase `stage_results` copy). Corrected 18 Dec 2026: the `ocr_results` table of the first plan was never built (`docs/DATABASE_SCHEMA.md`). |  |
| OCR-02 | Blurry scanned Jawi page | Upload blurry sample and run OCR. | OCR either produces low-confidence result or marks `needs_review`. |  |
| OCR-03 | Low OCR confidence | Use sample expected to produce weak OCR. | System preserves OCR text and warns that downstream output may be unreliable. |  |
| OCR-04 | Missing text region | Upload page with cropped/missing text. | System logs issue and marks result for review. |  |
| OCR-05 | Failed OCR extraction | Use unreadable image. | System returns clear failure and does not create false completed output. |  |
| OCR-06 | Benchmark with gold standard | Run OCR where manual transcription exists. | Accuracy and CER are calculated. |  |
| OCR-07 | Compare OCR providers | Run fine-tuned OCR, Tesseract, and VLM OCR where configured. | Benchmark table is generated with comparable metrics. |  |
| OCR-08 | Render a multi-page PDF | Upload or render a PDF with N pages. | N page images are produced in page order; the DPI setting controls their pixel size. |  |
| OCR-09 | OCR provider output | Run the fixture provider, and the Tesseract provider with Tesseract mocked. | Each page returns lines of `{box, text, confidence}`. Fixture lines have no box or confidence. |  |
| OCR-10 | Original OCR output is preserved | Finish a run, then try to write its stored OCR text again. | The stored text equals the provider output and the second write is refused. |  |
| OCR-11 | One page fails OCR | Run a two-page article where page 2 has no OCR result. | Page 1 text is used, the OCR stage is marked incomplete, and the run ends as `needs_review`. |  |
| OCR-12 | TrOCR provider output | Run the `trocr` provider with a fake detector and a fake recogniser. | Lines come back in reading order with `order`, box, text, confidence and `low_confidence`. A page with no detected box returns no lines and the recogniser is not called. |  |
| OCR-13 | Training preprocessing is reused | Check reading order on synthetic layouts (two columns, a headline band, pieces of one printed line, adverts below the text, a photo opposite a section break, a heading across the gutter between two blocks, a page number under the columns, a tall masthead above one column, a heading with text above it), the crop margin, and the colour order. | Columns are read right to left, headlines first. A short box below every other box (page number) is read last. A tall or gutter-spanning box in the top third with no text above it is read before the columns; one with column text above it stays in place. A band cut needs a box spanning the column gutter next to the gap: a heading splits the page into bands, a photo opposite a section break does not split the other column, and adverts below the text are read at the foot of their own column. Each crop has a margin of 0.12 x box height, cut from the full page, in RGB; the detector gets BGR with conf 0.35 and `LINE_DETECTOR_IMGSZ`. |  |
| OCR-14 | TrOCR decoding and confidence | Run real `generate()` on a tiny random model built in memory, greedy and beam. | One text and one confidence between 0 and 1 per crop, in batches of `OCR_BATCH_SIZE`, with `use_cache` on. Greedy confidence stops at the first end token. Output gets NFC and whitespace collapse but not `LABEL_MAP`. |  |
| OCR-15 | Provider selection | Set and unset `OCR_MODEL_PATH` and `OCR_PROVIDER`; point the model or detector path at a missing file. | `trocr` is the default once `OCR_MODEL_PATH` is set, `OCR_PROVIDER` still wins, and a missing file is a configuration error (`503` on upload). |  |
| OCR-16 | Low-confidence lines | Upload a page where one TrOCR line is below the threshold. | The line has `low_confidence: true` and `stages.ocr.low_confidence_lines` is 1. The run status is not changed by the flag while the threshold is uncalibrated. |  |
| OCR-18 | Render resolution for TrOCR | Upload a PDF with the `trocr` provider, with and without `PDF_RENDER_DPI`. | Unset: pages are rendered at 400 DPI and `stages.render.dpi` and `stages.ocr.render_dpi` are 400. `PDF_RENDER_DPI` overrides it. An image upload records `null`. |  |
| OCR-17 | Page-level OCR evaluation | Run `scripts/eval_page_cer.py` on the locked test articles; unit-test the metric functions. | Matched-line CER counts missed gold lines as full deletions and extra lines as full insertions. Page CER, detector precision and recall, and seconds per page are reported per page and overall. The error breakdown counts recognition edits, length mismatches over 15%, new 5+ character runs, extra lines by gold overlap and missed lines by coverage; recognition, extra and missed edits add up to the matched-line edits. |  |
| OCR-19 | Page evaluation with gold boxes | Run `scripts/eval_page_cer.py --gold-boxes` with a fake recogniser and a detector that fails if called. | The detector is neither loaded nor run, boxes follow the gold reading order (annotation order without a reviewed order), the JSON has `"boxes": "gold"`, and the files get a `_gold_boxes` suffix. |  |
| OCR-20 | Label normalisation of the reversed comma | Normalise a label containing `⹁` (U+2E41). | It becomes the Arabic comma `،` and is counted in the label fixes; an existing `،` is unchanged. |  |
| OCR-21 | Local training scripts | Unit-test `ocr_training/train_yolo.py` and `train_trocr.py` without training: defaults, the missing-page check, CER, label padding, and test-set decoding with a fake model and a tiny random model. | Detector defaults are `yolov8s.pt`, 1280, 100 epochs, patience 20, batch 8. TrOCR batch 4 x accumulation 2 gives an effective batch of 8. Pages without a 400 DPI PNG are listed. Test-set decoding is `num_beams=1`, `do_sample=False` on any device. Without CUDA the scripts stop before building a dataset. |  |
| OCR-22 | Reading-order metric and reviewed gold order | Unit-test Kendall tau; evaluate a page whose export order is wrong, with and without a reviewed order; load a missing and an invalid `test_reading_order.json`. | Tau is 1 for the same order and -1 for the reverse, on matched lines only. With a reviewed order the page CER and tau use it and the page records `"gold_order": "reviewed"`; the matched-line CER is unchanged. A missing file means export order. An order that is not a permutation of the gold lines is refused. |  |
| OCR-23 | Reading-order review sheets | Run `scripts/make_order_sheets.py` on a synthetic test page. | One downscaled JPEG per test page with the gold boxes numbered by their 0-based index, and a template JSON with the current order, using the same gold lines as the evaluation. |  |
| OCR-24 | Detector box padding | Set `OCR_BOX_PAD_X` / `OCR_BOX_PAD_Y` (unset, valid, negative, not a number) and read a page with a fake detector, and given boxes with `read_boxes`. | Unset means no padding and the crop is unchanged. With padding the crop grows by that fraction of the box height on each side, clipped to the page, while the line keeps its detected box and confidence. Given boxes are never padded. Negative or non-numeric values are refused. |  |
| OCR-25 | Page evaluation on the validation split | Run `scripts/eval_page_cer.py --split val --pad-x 0.2 --pad-y 0.05` with fake models. | The validation articles come from `trocr_dataset.split_articles` over the export (the training rule), test articles are never evaluated, the files get a `_val` suffix, and the JSON records the split, the articles and the padding. |  |
| OCR-26 | OCR model check | Provider with weights and image size that match and do not match the reference hashes; upload through a provider whose models are not the evaluated ones, with and without `OCR_ALLOW_UNEVALUATED_MODEL`. | Matching models give `evaluated: true`. Other weights or image size give `evaluated: false` with each difference named. The upload is refused with `503` before anything is stored, unless the flag is `true`; then the run stores `evaluated: false` in `stages.ocr.model` and `provenance.ocr_model`. The committed reference names `models/trocr_v2` and `models/yolo/qalam_lines_v2_e200.pt` at 1280. |  |

## Agent Pipeline Test Cases

| ID | Test Case | Steps | Expected Result | Pass/Fail |
| --- | --- | --- | --- | --- |
| AG-01 | Run full pipeline | Run pipeline on valid OCR result. | All agents complete and outputs are stored. |  |
| AG-02 | Stop on missing OCR | Run pipeline without OCR result. | API returns validation error. |  |
| AG-03 | Low-confidence OCR pipeline | Run pipeline on low-confidence OCR. | Not implemented as written (18 Dec 2026). Low-confidence lines are counted (`low_confidence_lines`, technical view) but neither block nor flag the run, because the threshold is not calibrated. The agreement gate and the output checks flag such runs in practice. |  |
| AG-04 | Invalid agent JSON output | Mock invalid JSON from Knowledge Extraction Agent. | System makes one JSON repair call. If the output is still invalid, the stage is marked incomplete and no further LLM call is made. |  |
| AG-05 | Failed LLM/API call | Mock an LLM stage that raises. | Stage is retried up to 2 times with backoff. It completes if a later attempt succeeds; otherwise the last valid output is passed through and the stage is marked incomplete. `attempts` is recorded. |  |
| AG-07 | Retry scope | Mock empty output from an LLM stage, and a failing romanisation method. | Neither is retried: each is called once. |  |
| AG-08 | Uploaded article runs to completion | Upload a two-page PDF with the fixture OCR provider and a mocked LLM. | Run status becomes `completed`, all seven stages are `completed`, outputs are returned by `GET /api/runs/{id}`, and the event stream ends with `pipeline_done`. |  |
| AG-09 | A stage fails during an uploaded run | Mock a failing translation call. | The run still finishes. Status is `needs_review`, `incomplete_stages` lists `translation`, and summary and knowledge extraction complete. |  |
| AG-10 | No OCR text | Upload a document for which OCR returns nothing. | Agent stages are `skipped`, no LLM call is made, and the run ends as `failed` with the cause. |  |
| AG-11 | Run survives a restart | Read a finished run from a new job runner; read a run saved as `running`. | The finished run is returned unchanged. The interrupted run is reported as `failed`. |  |
| AG-12 | LangChain chain keeps the event stream | Run the pipeline in mock mode, with and without the summary. | Events arrive as: translation start and done, then knowledge and summary start, then their results in the order they finish, then the final result. The translation result arrives before the concurrent pair finishes. |  |
| AG-13 | LangChain client does not retry | Fake a `503` from OpenRouter for the translation call. | One request per attempt: 3 requests for 3 fault handler attempts. The error text names the status and body. |  |
| AG-14 | Request sent through `ChatOpenAI` | Fake the HTTP response and inspect the request. | The request goes to the OpenRouter chat completions URL with the chosen model, the agent temperature, `max_tokens`, and a system and a user message. |  |
| AG-15 | Temperature 0 and provenance | Run the live pipeline against faked OpenRouter, including a knowledge repair call. | Every request (translation, summary, knowledge, repair) has `temperature: 0`. The result has `provenance` with the model, mode, the `llm_config.AGENT_TEMPERATURES`, the git commit (`null` without git) and the SHA-256 of each prompt template; changing a prompt changes its hash. Prompt wording is unchanged. |  |
| AG-16 | FR06 translation check | Check Malay text, English text, untranslated Jawi, empty output, and length ratios 0.49, 0.5, 2.0 and 2.01. | Malay passes. English and Jawi get `language`, empty gets `empty`. 0.5 and 2.0 pass, 0.49 and 2.01 get `length_ratio`. |  |
| AG-17 | FR07 summary check | Check summaries of 1, 2, 3, 5 and 6 sentences, with abbreviations and initials, and at 40% and 41% of the translation. | 3 to 5 sentences pass; others get `sentence_count`. "Dr." and "A." do not end a sentence. 40% passes, 41% gets `length_ratio`. |  |
| AG-18 | Grounding check | Summaries with numbers and names that are and are not in the translation. | Missing numbers and names are listed in `ungrounded_numbers` / `ungrounded_names` (`195` is not found inside `1950`; names match case-insensitively; sentence starters, titles and common Malay words in first position that the summary never capitalises mid-sentence are ignored: "Walaupun" is not flagged, "Fatmawati" is). |  |
| AG-20 | Advisory entity-source check | Knowledge output with a name the agents filled in, a modernised spelling, and common words; run the pipeline. | The filled-in name is listed under `entity_sources.advisories` (`unverified_entities`), the modernised spelling (muhammadiah, Muhammadiyah) and common words are not, and `flag_count` and `needs_review` do not change. |  |
| AG-19 | Output flags route to review without stopping the run | Fake a one-sentence summary and an English translation; make the checks crash. | The pipeline finishes with the outputs untouched, `output_checks_done` precedes `pipeline_done`, `needs_human_review` is true, and an upload run ends as `needs_review` with `output_checks` and `provenance` stored. A crash in the checks becomes `{error, needs_review: true}`. A clean run stays `completed`. |  |
| AG-06 | Agent contradiction | Mock translation contradicting source meaning. | Not implemented (18 Dec 2026). No check compares the meaning of the translation with the source; the librarian review in "Status semakan" is the safeguard, and every translation is labelled AI-assisted. |  |

## Romanisation Test Cases

| ID | Test Case | Steps | Expected Result | Pass/Fail |
| --- | --- | --- | --- | --- |
| ROM-01 | Romanise valid OCR Jawi | Run Romanisation Agent. | Method A and Method B text are both produced; Method B is passed to Translation. |  |
| ROM-02 | Ambiguous Jawi word | Include a Jawi spelling with several common Rumi readings. | Most frequent candidate is used and the word is logged as `ambiguous` with candidates. |  |
| ROM-03 | Unknown Jawi word | Include a word missing from the dictionary. | Word stays visible as `⟦jawi⟧`, is logged as `unknown`, and nothing crashes. |  |
| ROM-04 | Old (pre-1986) spelling | Include ف-for-p or final ة spellings. | Dictionary resolves the modern variant and records the rule used. |  |
| ROM-05 | Methods agree | Mock A and B with matching output. | Agreement Gate passes (at least 80%). |  |
| ROM-06 | Methods disagree | Mock A and B with different output. | Gate flags the item for human review; pipeline continues. |  |
| ROM-07 | Method A fails | Mock neural model error. | Method B text is still passed through; gate is skipped; item flagged for review. |  |
| ROM-07b | Method B fails | Mock lookup table missing. | Method A text is passed through; gate is skipped; stage marked incomplete. |  |
| ROM-08 | Compare to gold standard | Run `scripts/build_romanisation_gold.py` on the article sheet CSVs, then `scripts/eval_romanisation.py --split calibration`, `--split validation` and, once, `--split test`. | CER, BLEU and chrF per method are recorded; the gate threshold comes from the calibration split; the test split refuses a second run; separator rows (no letters, dash run in the Jawi) are not in the gold set. |  |
| ROM-09 | TrOCR spelling into Method B | Romanise TrOCR-style Jawi that uses ف for /p/ and no ڤ. | Method B finds the modern ڤ entries through the `fa_to_pa` old-spelling retry and no word is unknown. |  |
| ROM-10 | Method B does not answer Malay Jawi with English | `tests/test_method_b_english.py` on a small table shaped like the 7 Dec 2026 errors (no lookup file, no `wordfreq`, no network). | سوات gives suatu (not suit), سفرت seperti (not sparte), انديا india (not and), all as `malay_rescue` and ambiguous. An English skeleton guess with no Malay word one letter away (سبوتل, subtly) is unknown. Exact proper nouns (truman, riyadh) are kept. Without word classes the old answers come back. The Malay vocabulary is read from `train.jsonl` only; `validation.jsonl` and `test.jsonl` are refused. |  |
| ROM-11 | Filtered Method B measured once on test (amendment of 10 Dec 2026) | `tests/test_downstream_eval.py` (`MethodBTestScoreTests`) with the mock runtime and a small lookup table, no network. | Whenever `generate` includes C2, `romanisation_method_b.json` holds Method B's row-level CER, BLEU and chrF, equal to what `scripts/eval_romanisation.py` gives on the same rows, plus per-article scores and per-row ids and numbers only (no text). On the test split it adds the locked v2 result: its official CER and its CER recomputed on the rows both runs share, with the rows only one of them has. The file is in the manifest. A row Method B cannot romanise stops the run. Only a live test run copies the file to `ocr_training/results/romanisation_eval/v4/test_method_b_metrics.json`, and it never overwrites that copy. Without C2 no file is written. |  |

Recorded test result (ROM-08, run once on 4 Dec 2026, 158 rows of the 6 locked test articles, threshold 0.80 from calibration): `ocr_training/results/romanisation_eval/v2/test_metrics.json` (numbers and row ids only). Method B CER 15.1%, BLEU 51.1, chrF 79.9; Method A CER 32.7%, BLEU 27.2, chrF 69.9; gate flags 64.6% of rows, recall 0.83, precision 0.68, Youden J 0.39. This run predates the separator-row filter, so it still includes row 1950_12_007_r020; without it Method B is 12.0% (sensitivity note only, the official figure stays 15.1%).

### Amendment of 7 Dec 2026: Method B English-word filter

Dated 7 Dec 2026. Made before any downstream test output was generated (`data/downstream_eval/` holds only the validation and mock-validation runs). It changes Method B, which produces condition C2 (Method B of gold Jawi) and the romanised text inside C3 (deployed pipeline on saved OCR) of the pre-registered downstream design of 5 Dec 2026. Every downstream run records `method_b_lookup_sha256` in `provenance.json`; runs made with the new lookup carry `02684df784b619ac7763929ef1a315440bc59be845d8a5ba740e3047213405dd`.

What changed. The Wikipedia-derived lookup returned English words for common Malay Jawi in Qalam spelling (found on the validation C2 inputs on 7 Dec 2026): سوات suit for suatu, تيف type for tiap, سفرت sparte for seperti, انديا and for India, سبوتل subtly for sebotol, and boatner for benar. The build now stores Malay and English word classes (`jawi_dictionary.classify_candidates`; Za'ba train-split Rumi vocabulary, 5,716 words, plus `wordfreq` 3.1.1). At lookup a guess that is not a Malay word gives way to a Malay word one Jawi letter away (`malay_rescue`, flagged ambiguous), and an English guess reached only through an old-spelling rewrite or the consonant skeleton with no such alternative becomes unknown. Exact matches that are not English, such as most proper nouns, are kept. The table entries are unchanged.

Not fixed. "boatner" stays: the Jawi there shares no consonant skeleton with benar, and boatner is a rare surname, not an English word. Five English-class words remain on train + validation: "no" twice, correct (the reference has it too); riyadh and andes, exact matches of place names that are kept by design but are wrong in those rows; and cast, from an exact match after the joined ke- prefix.

Result on train + validation only (`scripts/compare_method_b_english.py`, `ocr_training/results/romanisation_eval/v4/method_b_english.json`):

| Split | Method B CER before, after | BLEU before, after | chrF before, after | English-word outputs | Unknown words |
|---|---|---|---|---|---|
| Train (1,126 rows) | 11.94%, 11.68% | 53.70, 55.97 | 81.19, 82.07 | 435, 2 | 1,533, 1,682 |
| Validation (175 rows) | 10.53%, 10.34% | 59.23, 61.65 | 83.18, 84.00 | 44, 3 | 138, 156 |
| Both (1,301 rows) | 11.80%, 11.55% | 54.22, 56.50 | 81.38, 82.25 | 479, 5 | 1,671, 1,838 |

876 of 36,934 words changed: 695 by the Malay rescue, 167 now unknown, 14 other. The English count uses the lookup's own English class, the list the filter acts on, so it shows the filter doing what it was built to do, not that no English is left. Gate recalibration (`eval_romanisation.py --split calibration`, v4): Method A unchanged at 25.37%; threshold 0.80 unchanged; it flags 65.3% of rows, recall 0.81, precision 0.62, Youden J 0.32 (v3: 0.30). Method B still wins 41 of 43 articles; 1951_01_021 got worse (B 21.6% to 22.6%).

Limits of this result. (1) Selection bias: the errors were found on validation, and validation outputs were looked at while the rule was built (one revision followed a validation regression, modern to madrone), so the validation gain is not a clean held-out estimate. (2) The train vocabulary is the Malay allow list, so the train gain is partly in-sample. Built with `wordfreq` only (no train vocabulary), the change gives train 11.77% and validation 10.52%: on validation the CER effect is then nil, though BLEU still rises (59.23 to 61.31) and English outputs still fall. (3) CER moves little because a wrong English word often shares letters with the right Malay word, and the 167 new unknowns keep their Jawi letters in the output. (4) The locked test articles are the only clean check and are not rerun.

Test split. The romanisation test split was run once on 4 Dec 2026 with the lookup before this change (`v2/test_metrics.json`: Method B 15.1%, Method A 32.7%). It is not rerun. The thesis reports 15.1% as the locked result and this filter as a documented later change whose effect is measured on train + validation only.

Downstream. The validation downstream run and any pilot sheets made from it before this change used the old lookup; regenerate them (`generate --split validation --overwrite`, then the pilot sheets) before the rater pilot so the raters see C2 as it will be on test. The test run must be generated with the new lookup.

### Amendment of 10 Dec 2026: one test measurement of the filtered Method B

Dated 10 Dec 2026, written before the downstream test run. On 10 Dec 2026 `data/downstream_eval/` on the development laptop held only the `mock_validation` and `validation` runs, and no script in the repo had scored the filtered Method B (v4 lookup, SHA-256 starting `02684df7`) on a locked test article (`scripts/compare_method_b_english.py` covers train + validation only). Decided by the developer on 10 Dec 2026.

What changes. The amendment of 7 Dec 2026 said the filtered Method B is measured on train + validation only. It is now also measured on the locked test articles, once, during the single downstream test run (`generate --split test`). The measurement uses the C2 inputs, the gold Jawi rows of the 6 test articles, with the same lookup that produces C2. It is scored row by row exactly as ROM-08 scores it (`normalise_rumi_for_comparison`, corpus CER, BLEU and chrF), so it compares with the locked result. `generate` writes it to `romanisation_method_b.json` in the run folder (ids and numbers only, covered by the manifest) and copies it to `ocr_training/results/romanisation_eval/v4/test_method_b_metrics.json` to be committed. Method A is not remeasured: it did not change.

What does not change. The locked result of 4 Dec 2026 (`v2/test_metrics.json`: Method B CER 15.1%, BLEU 51.1, chrF 79.9) stays the official romanisation test result. `eval_romanisation.py --split test` is not rerun. The gate threshold (0.80), the lookup, the filter, prompts, conditions, passages, raters and targets are unchanged, and nothing is tuned on the new number.

Reporting. The thesis reports the new test CER next to 15.1%, whatever it is, labelled as the filtered Method B measured once on test after the change. It also reports both on the rows the two runs share: the locked run has 158 rows, including separator row 1950_12_007_r020 that the gold builder now drops, and without that row the locked Method B CER is 12.0%. The file computes both from the per-row results (`locked_comparison`). The selection-bias limits of the amendment of 7 Dec 2026 do not apply to this number, because the test articles played no part in building the filter, but it is one measurement on 6 articles from Nov and Dec 1950.

Once only. The test run folder is never overwritten and the copy in `v4/` is never overwritten. If a test `generate` stops (amendment of 7 Dec 2026), nothing is saved or printed, so the measurement has not happened and the rerun is the one measurement. If the copy already exists when a test run finishes, it is kept and the new file is not used.

## Translation Test Cases

| ID | Test Case | Steps | Expected Result | Pass/Fail |
| --- | --- | --- | --- | --- |
| TR-01 | Translate valid romanised text | Run Translation Agent. | Modern Malay translation is produced. |  |
| TR-02 | Hallucinated translation | Mock translation with unsupported added meaning. | Not implemented as written (18 Dec 2026). The FR06 check (AG-16) catches a translation in the wrong language or of the wrong length, and the grounding check (AG-18) catches names and numbers in the summary that are not in the translation; added meaning inside the translation is left to the librarian review. |  |
| TR-03 | Human rubric evaluation | Two raters who are not the developer rate a sample for adequacy and fluency (1-5); run `stage_metrics.py rubric`. | Mean and sample standard deviation per criterion, overall and per rater, and quadratic weighted Cohen's kappa between the two raters on the items both rated (`null` with another number of raters or no expected disagreement). Unit test: ratings 1 3 5 5 vs 1 4 5 4 give kappa 0.9 by hand. No LLM-as-a-judge. With `passage_id` and `condition` columns the CLI prints `rubric_report` (TR-04). |  |
| TR-04 | Rubric report | `stage_metrics.rubric_report` on ratings with conditions, raters and error tags (OMIT, ADD, NAME, MEAN, OLD), and on ratings with adequacy and NAME only (amendment of 12 Dec 2026), where fluency and the other tags are absent from the report, not zero. | Item score = mean of its raters; tag value = share of its raters who ticked it. Per condition: means with 95% bootstrap intervals over passages (10,000 resamples, seed 42), share of items with adequacy 4 or more, tag rates, per-rater summary. Agreement on shared items: quadratic kappa, exact and within-1 agreement, mean rater difference, per-tag agreement and Cohen's kappa. C2 minus C1 as a paired difference by passage. Out-of-range scores and unknown tag values are refused. |  |
| TR-05 | Downstream harness | `scripts/eval_downstream.py` with the mock runtime on synthetic gold rows and OCR predictions. | Passages close before a row that would pass 150 words unless under 80. `generate` writes passages, translations (C1, C2 per passage), articles (C1, C2, C3), provenance (prompt hashes, response model ids, gold, OCR and lookup SHA-256) and a manifest; a test run is never overwritten, other splits need `--overwrite`, C3 only on test, a live test run needs a clean checkout, and a changed output fails the manifest. `sheets` gives every rater the same items in the same order (both outputs of 4 passages by default, `--passages`, chosen by article in proportion to its passage count by largest remainder with seed 42; amendment of 10 Dec 2026), hides the condition, puts the two outputs of a passage in different halves and never in adjacent rows, writes one sheet per rater (`<rater>_rating.xlsx`) with the source, the translation, one adequacy score and one NAME tick (amendment of 12 Dec 2026), is written as .xlsx with Malay headers, a 1-5 dropdown and a TRUE/FALSE tick, needs exactly two different primary raters (`--raters`, default `zaba,hasnoor`) plus any backup experts (`--backup`) and peers (`--peers`), and runs once. `--replace-unrated` swaps earlier sheets for this layout only when no sheet holds a score, tick or comment and the items are the same, and moves the old key and sheets to `superseded_sheets/<time>/`. `add-raters` adds backups or peers later with the same items. Unit tests also cover the rater rule: the primary pair, a backup stepping in, a peer never stepping in, and every returned sheet reported. `--pilot N` is the developer's layout check, not a rater pilot: both outputs of N random passages (`--pilot` alone means 1), refused on the test split. The key (`rating_key.json`) sits next to, not inside, the sheets folder. `merge` lists a missing or blank sheet as not returned and refuses a partly filled sheet, out-of-range ratings and a sheet whose items differ from the key. `report` scores each split on its own and all splits together, and judges the pre-registered targets on the test run. |  |
| TR-06 | Evaluation runs fail loud | `tests/test_downstream_eval.py` (`FailLoudTests`, `CheckModelTests`) with faked OpenRouter responses and the mock runtime, no network. | A live `generate` with any model other than `llm_config.DEFAULT_MODEL` is refused before any request. The preflight (one request, no manuscript text) stops the run when it errors or OpenRouter answers with another model id; on a match the id is printed and stored as `preflight_response_model`. Any incomplete stage (Method A, Method B, Translation, Summarisation, Knowledge Extraction: exception, timeout, empty output, fallback) stops the run at that passage or article, leaves no run folder, logs one line without text in `aborted_runs.jsonl`, and the error names the stage and the passage or article. A crash while writing deletes the partial folder; a stopped `--overwrite` leaves the earlier validation run as it was. A generation call answered by another model id is not saved. |  |

### Amendment of 6 Dec 2026: raters and overlap

Dated 6 Dec 2026, made before any live downstream output was generated and before any rating sheet was made (the passage counts below come from an offline mock-runtime count). It changes the pre-registered design of 5 Dec 2026 (decision D4) and nothing else.

| | Design of 5 Dec 2026 | Amended 6 Dec 2026 |
|---|---|---|
| Raters | "deep" (the developer) rates all passages, "supervisor" rates a random half | Two raters who are not the developer: `hasnoor` (Dr Hasnoor, proposed by the supervisor, Dr Shahreeza) and `zaba` (one staff member of the UM Za'ba library, the project's collaborator) (`--raters`, default `zaba,hasnoor`). `zaba` names a slot, not the library: one person fills it, named in the thesis, and that same person does the pilot and all 30 test items, or kappa does not measure two raters. As of 7 Dec 2026 the library has not yet said who. |
| Passages rated | All test passages (35 in the mock count) | 15 test passages, stratified by article (largest remainder, seed 42): 3, 1, 3, 2, 5 and 1 from 1950_11_009, 1950_11_013, 1950_12_003, 1950_12_007, 1950_12_010 and 1950_12_014 |
| Overlap | Kappa on the supervisor's half | Both raters rate all 30 items (15 passages x C1, C2), so kappa uses all 30 |
| Sheets | CSV | .xlsx with Malay headers, 1-5 dropdowns and TRUE/FALSE tag cells |

Reason: On 27 Nov 2026 the supervisor said the second rater should be someone other than himself and suggested Dr Hasnoor. Separately, the developer is removed as a rater to avoid self-rating bias.

Budget: about 2 to 2.5 hours per rater, which can be split across days, estimated at 2 to 2.5 minutes per item per pass (fluency, then adequacy with tags). All 70 test items would take 280 minutes or more per rater, and even splitting them without overlap 140 minutes, so neither fits. 30 items take about 2 to 2.5 hours per rater. The other 20 test passages are not rated by people; they still feed the automatic translation checks.

Effect on targets: kappa (target at least 0.60) and the C1 rubric targets (mean adequacy and fluency at least 4.0, at least 80% of passages with adequacy 4 or more, NAME tag rate at most 10%) are computed on the 15 rated passages, with an item's score the mean of the two raters. Intervals are wider than with 35 passages. Risks: pass 2 shows the source text and may take longer per item than pass 1; the validation pilot (4 passages, 8 items, about 30 to 40 minutes) is extra rater time.

### Amendment of 7 Dec 2026: model change and fail-loud generation

Dated 7 Dec 2026, made before any downstream test output was generated (on 7 Dec 2026 `data/downstream_eval/` held only the `validation` and `mock_validation` runs). It changes the LLM that produces every downstream output, and how `generate` handles a failed stage. Prompts, temperatures (all 0), conditions, passages, raters and targets are unchanged.

| | Design of 5 Dec 2026 | Amended 7 Dec 2026 |
|---|---|---|
| Model | `google/gemini-2.5-flash` (`llm_config.DEFAULT_MODEL`) | `google/gemini-3.8-flash`, a versioned id, not a `~...-latest` alias. OpenRouter's model list on 7 Dec 2026 gave it the canonical slug `google/gemini-3.8-flash-20260902` (released 2 Sep 2026, no expiration date). A live evaluation run refuses any other model. |
| Model check | None | One preflight request (no manuscript text) before anything is generated; the run stops unless OpenRouter answers with exactly the configured id. That id is printed and stored in `provenance.json` (`preflight_response_model`), next to `response_models` from the generation calls, which must also be that id only. |
| Failed stage | The Runtime Fault Handler passed the last valid output through and the run was saved with the stage marked incomplete | The run stops at the first incomplete stage, the partial run folder is deleted, the stop is logged without text in `data/downstream_eval/aborted_runs.jsonl`, and the command exits naming the stage and the passage or article. No evaluation output is ever a fallback. |

Reason: the documented model was retired. Google shut down Gemini 2.5 Flash on 16 Oct 2026 (Google's deprecation page), it returns 404 on OpenRouter, and it is no longer in OpenRouter's model list (checked 7 Dec 2026). This means the design of 5 Dec 2026 already named a model that could not run; that was not noticed until 7 Dec. The fail-loud rule closes a gap the model change exposed: a failed call used to be saved as a pass-through (for Translation, the input text itself), which would then have been rated or scored as agent output.

Earlier outputs. The `.env` on the development laptop had been switched to `anthropic/claude-sonnet-4.6` without updating the docs, so live development runs made while it was set came from Claude Sonnet 4.6, not from either Gemini model. None of them feeds a reported number. The live validation run of 7 Dec 2026 (07:27 UTC, commit 141b779, used for the rater pilot sheets) came from `google/gemini-3.8-flash`: its `provenance.json` records that model and `response_models` `["google/gemini-3.8-flash"]`, and all 58 passage translations and 10 article runs completed. That run and its pilot sheets predate the Method B English-word filter, so the amendment above requires them to be regenerated; the regenerated run goes through the preflight and the fail-loud rule.

Test split. If a test `generate` stops, nothing was saved and no output was read, so it may be started again once the cause is fixed. Every stop is in `aborted_runs.jsonl`, and the thesis reports how many test attempts were stopped and why.

Limits. (1) Gemini 3.8 Flash is a reasoning model and the request does not set a reasoning effort, so the provider default applies; temperature 0 does not guarantee identical text. (2) The preflight compares the id OpenRouter returns, which was the plain id `google/gemini-3.8-flash` on 7 Dec 2026, not the dated slug, so it cannot detect OpenRouter pointing that id at a newer snapshot; check the canonical slug in OpenRouter's model list again on the day of the test run and record it.

### Amendment of 8 Dec 2026: grounding check and an advisory entity check

Dated 8 Dec 2026, made before any downstream test output was generated (on 8 Dec 2026 `data/downstream_eval/` held only the `validation` and `mock_validation` runs). It changes how the grounding check picks names out of a summary, which changes the pre-registered `ungrounded_rate` (SUM-05), and adds a check that is reported but never counted. Prompts, model, conditions, passages, references and targets are unchanged.

| | Before | From 8 Dec 2026 |
|---|---|---|
| Capitalised first word of a sentence | Ignored only if on a short list of starters; any other word missing from the translation was flagged as a name | Also ignored when it is a common Malay word (`wordfreq` Zipf at least 4.0) that the summary never capitalises mid-sentence |
| Entity names in the knowledge output | Not checked against the source | Listed as advisories when no word of the romanised source (Method B or A) is close to them; not part of `flag_count`, `needs_review` or any reported rate |

Reason: in the demo check of 8 Dec 2026 the grounding check flagged "Walaupun" as an ungrounded name, a false positive that would also inflate `ungrounded_rate`. The same check showed that the agents can supply a name the OCR garbled ("Fatmah" and "Fatmawati" from the same Jawi in two runs), which no existing check sees. The entity check was measured on the 5 validation articles (C2) before it was wired in: it listed 4 of 95 entities, none of them errors, so it is advisory only.

Effect on reporting: `ungrounded_rate` in the thesis is computed with the amended rule. The validation run of 8 Dec 2026 was generated before this change, so its stored `output_checks` use the old rule; it feeds no reported number. Limits: a common word used as a name ("Selangor") that appears only at the start of a sentence is no longer checked, and the entity check cannot tell a filled-in name from a correct foreign name that the romanisers cannot render.

### Amendment of 10 Dec 2026: 15 minutes per rater

Dated 10 Dec 2026, made before any downstream test output was generated and before any test rating sheet was made (on 10 Dec 2026 `data/downstream_eval/` held only the `validation` and `mock_validation` runs). It changes how much each rater rates and how the sheet is laid out, as set by the amendment of 6 Dec 2026. Prompts, model, conditions (C1, C2, C3), raters, the rubric scales, the error tags and the targets are unchanged.

| | Amended 6 Dec 2026 | Amended 10 Dec 2026 |
|---|---|---|
| Time per rater | About 2 to 2.5 hours, can be split across days | At most 15 minutes, set by the supervisor (Dr Shahreeza) on 10 Dec 2026; estimated 12 minutes |
| Passages rated | 15 test passages | 4 test passages, same rule (stratified by article, largest remainder, seed 42): 1 each from 1950_11_009, 1950_12_003, 1950_12_007 and 1950_12_010 in the mock count |
| Items per rater | 30 (15 passages x C1, C2) | 8 (4 passages x C1, C2); both raters rate all 8, so kappa uses all 8 |
| Sheets | Two passes per rater: fluency without the source, then adequacy with the source and tags | One sheet per rater (`<rater>_rating.xlsx`). Each row shows the translation and its fluency score first, then the source, the adequacy score and the tags. The two outputs of a passage are in different halves and never in adjacent rows |
| Pilot | 4 validation passages (8 items, about 30 to 40 minutes) | None. The worked example in the rater guide (a passage not among the rated ones, scored with reasons) shows how the scale is used. `--pilot` stays only as the developer's check of the sheet layout on validation outputs |

Reason: the raters give their time voluntarily, and on 10 Dec 2026 the supervisor limited it to 15 minutes per rater.

Budget: the 35 test passages average 125 words, and the validation translations are about as long as their source (1.05 times in words), so one item is about 255 words to read. At about 200 words a minute for careful reading, plus about 20 seconds for two scores and the tags, an item takes about 1.5 minutes; the second time a rater sees a source it goes faster. 8 items take about 12 minutes, which leaves about 3 minutes to open the file and look at the scale. 5 passages (10 items, about 15 minutes) would leave no margin, and 3 passages (6 items) would rest agreement and the C1 targets on 3 passages. The estimate is not measured, so each rater writes down the minutes they took, and the thesis reports it. A rater who runs over finishes the sheet rather than skip items, since `merge` refuses a blank score.

Effect on targets and reporting:

- Kappa (target at least 0.60) is computed on 8 items per criterion. With 8 items one changed rating moves kappa a lot, so the thesis reports it as indicative only, beside exact agreement, within-1 agreement and the mean rater difference (TR-04 already computes them). The target is still judged and printed; no claim rests on it.
- The C1 targets are judged on 4 passages. Mean adequacy and fluency at least 4.0 are unchanged in meaning. "At least 80% of passages with adequacy 4 or more" now needs all 4 passages (3 of 4 is 75%). "NAME tag rate at most 10%" now fails on a single tick by one rater on one C1 item (0.5 / 4 = 12.5%).
- The C2 minus C1 difference and the bootstrap intervals rest on 4 passages, so the intervals are coarse and are reported as descriptive only. The propagation rule (an adequacy drop above 0.5 is reported) is judged on the same 4 passages.
- 2 of the 6 test articles (1950_11_013 and 1950_12_014, 2 passages each) have no rated passage. The other 31 test passages are not rated by people; they still feed the automatic translation checks.
- Fluency is no longer scored on a sheet without the source, so a rater may let the meaning colour the fluency score. To limit this, the fluency column comes before the source and the rater guide asks raters to score fluency before reading the source. This is a stated limitation.

Earlier sheets: pilot sheets made from the validation run before this change (two passes) are practice material only. No rating from them is reported, and they are not regenerated.

### Amendment of 12 Dec 2026: one meaning score, and backup raters

Dated 12 Dec 2026. Made after the single test run (generated on 12 Dec 2026 from commit def9ab6) and after the sheets of the amendment of 10 Dec were made, and before anyone rated: on 12 Dec 2026 both sheets held no score, tick or comment. The test outputs are not regenerated. Only the sheets are remade, with the same 4 passages, the same 8 items and the same order, so the change cannot pick easier or harder items. It comes from the supervisor's request, not from the outputs.

| | Amended 10 Dec 2026 | Amended 12 Dec 2026 |
|---|---|---|
| Asked per item | Fluency 1-5, adequacy 1-5, five error tags | Adequacy (Ketepatan Makna) 1-5 and one NAME tick; comment optional |
| Columns | Translation, fluency, source, adequacy, tags | Source, translation, adequacy, NAME |
| Time per rater | About 12 minutes | About 10 minutes (about 1.2 minutes per item) |
| Raters | Two: `zaba`, `hasnoor` | Two primary raters, `zaba` (one Za'ba library staff member) and `hasnoor` (Dr Hasnoor); one backup expert, `zaba2` (the second Za'ba library staff member); peers, if any, named before they get a sheet (`add-raters`) |
| Sheets | Made once | The unrated sheets of 10 Dec are replaced with `sheets --replace-unrated`; the old key and sheets are kept in `superseded_sheets/` |

Reason: on 12 Dec 2026 the supervisor asked for a simpler rating form than the one of 10 Dec. Dr Hasnoor had not yet answered, so a backup expert and peers are named in advance.

Which ratings count. This rule is fixed before any sheet is returned:

1. Eligible raters read Malay fluently, including 1950s Rumi spelling. They are not the developer, did not build or test the system, have not seen its outputs, and rate alone without discussing items with anyone. Each rater's role or job, Malay-language background and relationship to the developer are recorded and reported.
2. Every complete sheet that comes back is reported. No sheet is dropped after it has been seen.
3. The primary result, on which the targets are judged, uses the primary pair `zaba` and `hasnoor`. `merge` is run once, after the deadline on the rater poster (18 Dec 2026, 23:59 Malaysia time). If a primary rater has not returned a complete sheet by then, the backup expert takes that place. If both primary raters return, the backup's ratings are still reported, as "all experts" beside the primary result, and do not change it. A sheet that arrives after the merge is reported separately and does not change the primary pair.
4. Peers never enter the primary result and never decide a target. Their ratings are reported on their own as supporting evidence, labelled with their background. If fewer than two experts return, the primary result rests on the expert who did, and agreement is not reported for it.
5. The developer records the date each sheet came back (the e-mail date).

Effect on targets and reporting:

- The fluency target (C1 mean fluency at least 4.0) is not judged and is reported as not measured. People no longer rate fluency; this is a stated limitation.
- The OMIT, ADD, MEAN and OLD tag rates are not reported. The NAME target (at most 10%) is unchanged and still fails on a single tick by one primary rater on one C1 item.
- The adequacy targets and kappa (now on adequacy only) are as in the amendment of 10 Dec 2026; kappa on 8 items stays indicative only.
- The automatic translation checks are unchanged.

### Record of 19 Dec 2026: how the rule of 12 Dec was applied

This is not a new amendment. It records how rule 3 of the amendment of 12 Dec 2026 was applied, and the dates that rule 5 asks for.

| Slot | Rater | Sheet returned | Note |
|---|---|---|---|
| `zaba` (primary) | Pn Rohaizah, Za'ba library staff member | 18 Dec 2026 | Complete, 8 of 8 items |
| `zaba2` (backup) | En Haslan, Za'ba library staff member | 18 Dec 2026 | Complete, 8 of 8 items |
| `hasnoor` (primary) | Dr Hasnoor | Not returned by the deadline | Contact went only through the supervisor: he agreed through him on 10 Dec, and the sheet was sent through him on 12 Dec. No sheet or reply had come back by 18 Dec 2026, 23:59 |

- Nobody had assigned the two librarians to the `zaba` and `zaba2` slots before the sheets came back: all five sheets were identical copies. The developer assigned them on 18 Dec 2026. Under rule 3 this assignment does not change the primary result, because with `hasnoor` not returned the primary pair is `zaba` plus `zaba2` either way.
- `merge` was run once, on 19 Dec 2026 just after midnight Malaysia time (repository commit 0b742b5), on the two returned sheets. It is not run again. A sheet from Dr Hasnoor that arrives later is reported on its own (rule 3) and does not change the primary pair.
- Each rater recorded no time taken on their sheet. The time per rater is reported as not recorded unless the raters give it later.
- Both raters work at the Za'ba library, the project's collaborator. They are not the developer and did not build or test the system. Report this tie as a limitation beside the result.

## Summarisation Test Cases

| ID | Test Case | Steps | Expected Result | Pass/Fail |
| --- | --- | --- | --- | --- |
| SUM-01 | Summarise valid translation | Run Summarisation Agent. | Summary and key points are stored. |  |
| SUM-02 | Summary stage fails | Mock summary exception or empty output. | Runtime Fault Handler marks the stage incomplete; knowledge extraction still completes. |  |
| SUM-03 | ROUGE evaluation | Run `stage_metrics.py summary` against the locked human reference summaries (8 since the amendment of 19 Dec 2026: 6 test, 2 train). | ROUGE-1/2/L are recorded. A row without `reference` uses the locked reference `data/gold/references/<id>.json`. |  |
| SUM-05 | Downstream summary report | `scripts/eval_downstream.py report` on a mock run with locked synthetic references. | Per condition and article: ROUGE-1/2/L F and chrF for the agent and for lead-3 (first 3 sentences of the translation), summary length, FR07 and grounding flag rates, means with bootstrap intervals over articles, and the count of articles where the agent beats lead-3 on both ROUGE-L and chrF. A changed reference stops the report. |  |
| SUM-04 | Locked references | Run `stage_metrics.py verify-references`; change, remove and add a reference file in a temporary copy, then score summary and knowledge. | Matching files pass (exit 0). A changed, missing or unlisted file fails (exit 1), and summary and knowledge scoring refuse to run (exit 2, nothing scored). The references are only read, never written. |  |

### Amendment of 19 Dec 2026: train references cut from 14 to 2

Dated 19 Dec 2026. The design of 5 Dec 2026 planned 20 reference summaries with gold entities: the 6 test articles plus 14 train articles drawn with seed 42. Only 2 of the 14 train references were written. The developer decided on 19 Dec 2026 to stop at 2 because of time.

1. **Locked set.** 8 references: the 6 test articles (`1950_11_009`, `1950_11_013`, `1950_12_003`, `1950_12_007`, `1950_12_010`, `1950_12_014`) and 2 train articles (`1950_11_002`, `1950_11_004`). The 2 train references were written by the developer from the Za'ba Rumi without AI on 7 Dec 2026 (their `written_on`), copied byte for byte from `data/gold/references_drafts/` to `data/gold/references/` on 19 Dec 2026 without any change, and their SHA-256 added to `ocr_training/results/references_sha256.txt`. The other 12 drawn train articles have no reference and are not scored.
2. **Order.** The 2 train references are locked before any train-split downstream output exists (no `data/downstream_eval/train` run on 19 Dec 2026). The test summaries and entities in `data/downstream_eval/test/articles.jsonl` are opened and scored only after this amendment is merged.
3. **What the results rest on.** Summary (ROUGE-1/2/L, chrF, lead-3 baseline) and knowledge extraction (entity F1) results rest on the 6 test articles. The 2 train articles, if a train run is generated, are reported apart as a descriptive aside and support no claim; with 2 items they add no statistical weight, and Method B's word list comes from train Rumi (DEVIATIONS D3, D23), which favours C2 there.
4. **Limitation.** 6 articles is a small sample: bootstrap intervals over 6 articles are wide and are reported as indicative. The references and gold entities are written by one person (the developer) and no Za'ba librarian check is recorded. Both are reported as limitations.
5. Prompts, model, conditions, passages, metrics, the test references and the targets are unchanged.

## Knowledge Extraction Test Cases

| ID | Test Case | Steps | Expected Result | Pass/Fail |
| --- | --- | --- | --- | --- |
| KE-01 | Extract entities and topics | Run Knowledge Extraction Agent. | JSON has exactly `people`, `places`, `dates`, `organizations`, `themes`, `key_claims` as lists of strings, plus an `evidence` list. Unknown keys are dropped. |  |
| KE-02 | Inconsistent extracted entity | Mock entity not supported by translation/source. | Partly implemented (18 Dec 2026): the entity is listed as advisory under `entity_sources.advisories` (AG-20) but does not route the run to review. |  |
| KE-03 | Invalid JSON extraction | Return malformed JSON, or JSON that breaks the schema. | One repair call. If the repaired output is valid it is used; otherwise the stage is marked incomplete. |  |
| KE-04 | Compare to annotation | Run `stage_metrics.py knowledge` against manually tagged gold entities. | Per-article scores and micro and macro precision/recall/F1, overall and per field. A gold item with "\|" variants matches a prediction equal to any variant (case-insensitive, whitespace collapsed), each gold item is matched once (maximum one-to-one matching), and repeated predictions count once. A field with an empty gold list is "n/a" for that article, left out of every average, and its predictions are listed under `na_field_predictions`. A row without `gold` uses the locked reference. |  |
| KE-07 | Normalised match and empty gold fields | `stage_metrics.entity_f1` with `normalised=True` and gold fields left empty. | Normalised match: lowercase, delete `. , ' -`, strip leading personal titles (royal titles stay; for dates also `tahun`/`pada`), then `ch`->`c`, `sh`->`sy`, initial `dz`->`z`. `micro_empty_gold_fp` counts distinct predictions in empty gold fields as false positives (the primary result for exhaustive references); `micro` keeps them n/a. |  |
| KE-05 | Concurrency | Run summary and knowledge extraction on the same translation. | Both start after translation and run concurrently. |  |
| KE-06 | Evidence quote check | Mock evidence items whose quotes are and are not in the input text. | Quotes found word for word are kept. Paraphrased, missing, or malformed evidence is dropped without failing the stage. |  |

### Record of 26 Dec 2026: RO3 result on the locked test run

This is not an amendment. `scripts/eval_downstream.py report` was run for the first time on 26 Dec 2026 (repository commit bc6ceb8, `rouge-score` 0.1.2, `sacrebleu` 2.6.0) on the test outputs generated once on 12 Dec 2026. The output manifest and all 8 locked references passed their SHA-256 checks. No output, prompt, reference or target was changed after the result was seen. The report file has SHA-256 `eb2f42e84b70e52ff0c74277c83060cf5a73144e99446095e47cd0a4985f5a57` and stays outside the repository because the run folder is gitignored.

Targets fixed on 5 Dec 2026, judged on C1 (gold Rumi input) unless stated:

| Target | Result | Met |
| --- | --- | --- |
| Translation, mean adequacy at least 4.0 | 4.00 (95% CI 3.63 to 4.38) | Yes |
| Translation, at least 80% of items with adequacy 4 or more | 75% (3 of 4) | No |
| Translation, NAME error rate at most 10% | 12.5% | No |
| Translation, mean fluency at least 4.0 | Not rated since the amendment of 12 Dec 2026 | Not judged |
| Rater agreement, quadratic kappa at least 0.60 | 0.65 on 8 items, indicative | Yes |
| Summary beats lead-3 on mean ROUGE-L and mean chrF, and on both in at least 4 of 6 articles | ROUGE-L 0.204 against 0.233, chrF 44.4 against 42.9, both in 2 of 6 articles | No (also not met for C2 and C3) |
| Entities, strict micro F1 at least 0.70 | 0.615 (95% CI 0.47 to 0.74) | No |

Effect of the input on the 6 test articles:

| Input | Entity F1 (strict) | People F1 | Places F1 | Summary ROUGE-L | Summary chrF | Lead-3 ROUGE-L | Lead-3 chrF |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C1, gold Rumi | 0.615 | 0.752 | 0.712 | 0.204 | 44.4 | 0.233 | 42.9 |
| C2, Method B on gold Jawi | 0.361 | 0.292 | 0.597 | 0.176 | 43.8 | 0.236 | 42.7 |
| C3, deployed pipeline on saved OCR | 0.361 | 0.265 | 0.667 | 0.189 | 43.7 | 0.217 | 42.0 |

- **Reading.** Entity F1 falls from 0.615 to 0.361 when Method B's Rumi replaces the gold Rumi, and does not fall further with OCR text. On this sample the loss therefore comes with romanisation, mostly on people's names, not with OCR.
- **By field on C1:** dates F1 0.333 and organisations F1 0.308 are far below people and places. The normalised match gives 0.631 overall, still below 0.70.
- **Summaries.** The agent's summaries average 100 words and the references 60, and the references stay close to the article's own sentences, which favours lead-3. This is a possible reason, not a tested one. ROUGE does not measure whether a summary is correct, and no human rated the summaries.
- **Limitations.** 6 articles, so the intervals are wide. One person (the developer) wrote the references and entity lists, with no recorded librarian check. Some predicted entities counted as wrong may be in the article but not in the gold list; the locked list is not edited after scoring.
- The result is final. The test outputs are not regenerated, and any later change to a prompt or to Method B is not measured on these 6 articles.

## Failure/Error Test Cases

| ID | Failure | Expected Handling | Pass/Fail |
| --- | --- | --- | --- |
| ERR-01 | Unsupported file type | Return `400` and do not store invalid file. The type is read from the file content, so a wrong file name does not matter. |  |
| ERR-02 | Unreadable manuscript image | Return `422`, log error, and request better sample/manual review. A damaged or password-protected upload is rejected with `422` and not stored. |  |
| ERR-12 | Upload over `MAX_UPLOAD_MB` or `MAX_UPLOAD_PAGES` | Return `413` and store nothing. |  |
| ERR-13 | Unknown run id | `GET /api/runs/{id}`, its event stream and its page images return `404`. A page number outside the rendered pages also returns `404`. |  |
| ERR-03 | External API unavailable | Retry up to 2 times with backoff; otherwise pass the last valid output through and mark the stage incomplete. |  |
| ERR-04 | Supabase write failure | Revised 18 Dec 2026 with Supabase as the only store (`STORAGE_BACKEND=supabase`). Every request has a 5 s connect and 30 s read limit and three attempts (timeout, lost connection, 429, 5xx). An upload or read that still fails answers `503` with the Malay message "Storan dalam talian tidak dapat dihubungi"; a failed progress save does not stop the run; a failed final save is retried every 30 s and `GET /api/health` shows `unsaved_runs` until it lands (`tests/test_supabase_store.py`). In local mode the copy is retried the same way in the background and never fails a run (`tests/test_supabase_sync.py`). |  |
| ERR-05 | Missing gold standard | Run pipeline but mark metrics unavailable. |  |
| ERR-07 | Stage timeout or empty output | Runtime Fault Handler logs, passes through last valid output, flags stage incomplete. |  |
| ERR-06 | Human reviewer correction | Store the correction as a new review record (`runs/{id}/reviews/`, copied to the Supabase `reviews` table) and keep the AI output unchanged; a later review is added, never written over (`tests/test_reviews.py`). Corrected 18 Dec 2026: the `validation_reviews` table of the first plan became `reviews`. |  |
| ERR-08 | LLM key missing, or external API not allowed | `POST /api/pipeline/run` returns `503` and no mock text. With `APP_MODE=demo_mock` it runs and reports `mode: mock`. |  |
| ERR-09 | Model not on the server allowlist | Return `400`. No LLM call is made. |  |
| ERR-10 | Input text over `MAX_TEXT_CHARS` | Return `413`. |  |
| ERR-11 | VLM OCR baseline without `ALLOW_EXTERNAL_MANUSCRIPT_API=true` | `ocr_llm.py` refuses to run and the image is not read or sent. |  |
| ERR-14 | No session password while `ACCESS_PASSWORD` is set | Every `/api/...` route answers `401` and every page (including `/docs` and `/assets/...`) redirects to `/login`; an upload is refused before anything is stored. A forged cookie, or one made with an older password, is refused. With the variable unset, everything stays open and `/api/login` answers `404` (`tests/test_access_gate.py`). |  |
| ERR-15 | Wrong session password, many times | `401` "Kata laluan salah"; after 10 wrong attempts from one visitor in 10 minutes, `429` even for the right password; other visitors behind the tunnel (`CF-Connecting-IP`) are not blocked (`tests/test_access_gate.py`). |  |
| ERR-16 | Event stream not available or broken off (Cloudflare quick tunnel, dropped Wi-Fi) | With `LIVE_EVENTS=false` the page follows the run with `GET /api/runs/{id}/events/poll`, which returns the same events as the stream; a stream that ends before `pipeline_done` is continued by polling from the last event; a dropped connection is retried up to 5 times; the run itself keeps going on the server (`tests/test_access_gate.py`, browser check of 12 Dec 2026). Since 17 Dec 2026 a dropped connection, a `502`/`503`/`504`, a Cloudflare `520` to `530` page or an answer that is not JSON is retried for about 3 minutes with a Malay "Menyambung semula" notice, and a reload of the page resumes the run the browser was following (browser check of 17 Dec 2026 with Cloudflare `530` answers injected). |  |
| ERR-17 | `run_server.py --tunnel` without a usable password | Refuses to start when `ACCESS_PASSWORD` is unset or shorter than 8 characters; otherwise no reload, `127.0.0.1` only, `LIVE_EVENTS=false` (`tests/test_access_gate.py`). |  |
| ERR-18 | Pasted text with no Jawi letters | `POST /api/pipeline/run` with English, Rumi, or only digits and punctuation returns `400` "jawi_text has no Jawi letters." and no agent or LLM call is made (`tests/test_hardening.py`). The page shows it in Malay. |  |
| ERR-19 | OpenRouter refuses the key or the account | A `401`, `402` (no credit) or `403` from OpenRouter is raised as `LLMAccountError` and not retried: one request, then the stage is incomplete and the run goes to review (`tests/test_langchain_chain.py`). A `503` is still retried 2 times. Since 17 Dec 2026 the cause reaches the reader: "Status semakan" names the stages that could not finish with the cause in Malay (no AI credit, key refused, AI busy or unreachable, time limit, empty output), stages with one cause share one sentence, and a `401`/`402`/`403` also shows the red error box, because it affects every document (`tests/test_error_messages.js`, browser check of 17 Dec 2026 with a forced `402`). |  |
| ERR-21 | Several users upload at once | Runs start in upload order. A waiting run's status, poll answer and event stream give its place and an estimated wait, shown in Malay above the progress steps; no stage event is lost or repeated (`tests/test_queue_and_recovery.py`). |  |
| ERR-22 | Queue full | With `MAX_QUEUED_RUNS` runs unfinished, an upload gets `503` with `Retry-After: 300` and the Malay "Sistem sedang sibuk" message, and nothing is stored (`tests/test_queue_and_recovery.py`). |  |
| ERR-23 | Server restarted during a run | When the server starts, every saved run left `pending` or `running` is marked `failed` with "The server restarted before this run finished.", no step stays "running", and the history shows it as "Gagal" (`tests/test_queue_and_recovery.py`). With `--tunnel` the laptop is kept awake on Windows (`Keep awake: ON`). |  |
| ERR-24 | A dependency is broken before a session (no credit, wrong weights, no GPU, gate off, tunnel down) | `python scripts/preflight.py --public-url <address>` reports each item as PASS, WARN or FAIL and exits with 1 on any FAIL, without printing a key or sending manuscript text (`tests/test_preflight.py`). Run every morning of the UAT before giving out the address. |  |
| ERR-20 | OCR page over its time limit | With `OCR_PAGE_TIMEOUT_SECONDS` set, each page gets that limit (default 600 s, not the 180 s stage default). A page over it is marked failed, the other pages still count, and the run goes to review. The OCR device is saved as `stages.ocr.device` (`tests/test_upload_jobs.py`). |  |
| ERR-25 | Download refused or broken (signed out, run not finished, server or tunnel error) | Since 18 Dec 2026 "Muat turun Word" and "Muat turun teks" download through the page: a refusal shows one Malay sentence under the buttons instead of a page of raw JSON, and the page stays open (`tests/test_upload_jobs.py`). |  |
| ERR-26 | Text Word cannot hold (a correction pasted with a vertical tab, form feed or NUL) | The Word export drops or turns into line breaks the characters XML cannot carry, in the exported copy only; the stored run and review keep their text (`tests/test_run_export.py`). A knowledge field given as one string is one entry, not one per letter. |  |
| ERR-27 | An error on a participant's own device (unsupervised UAT) | Since 18 Dec 2026 a script error, a failed promise or an error message the page showed is sent to `POST /api/client-errors` (at most 20 per page, no page text): the server console shows it and, with `UAT_LOG=true`, the task log keeps it as `client_error`, counted per participant as `errors_seen` by `scripts/uat_log_report.py` (`tests/test_uat_log.py`). The scripts avoid regular-expression look-behind, which Safari before iOS 16.4 cannot parse (`tests/test_upload_jobs.py`). |  |
| ERR-28 | Supabase unreachable during the UAT (no internet, paused free project, wrong key) | Added 18 Dec 2026. Upload, history and an old run answer `503`; the page shows "Storan dalam talian tidak dapat dihubungi sekarang. Cuba lagi dalam beberapa minit." and nothing is queued. A run already going finishes and is served from memory, and is saved when Supabase is back. `scripts/preflight.py` reports the store as `FAIL` before the session (`tests/test_supabase_store.py`, `tests/test_error_messages.js`). |  |
| ERR-30 | Low-resolution scan or near-empty page | Added 19 Dec 2026 (UAT bug: such a scan could end "Selesai"). A PDF scanned below 200 DPI, an image under 1654 px on its long side, or a page with fewer than 10 Jawi letters read makes the run end `needs_review`, never `completed`; "Status semakan" names the page and says to check it against the original or rescan at 400 DPI; outputs are still made (`tests/test_scan_check.py`). In the rehearsal, upload one real Qalam page at 400 DPI (expect no scan flag) and the same page saved at 100 DPI (expect "Perlu disemak" with the resolution sentence), and note both `stages.render.scan_resolution` values. |  |
| ERR-32 | A page the OCR was unsure of beside pages it read well | Added 22 Dec 2026 (audit: the confidence check used the mean over the whole upload, so an English page behind Qalam pages passed unseen). With TrOCR, a page whose own mean confidence is below 0.85 makes the run end `needs_review`; "Status semakan" names the page and says its text may be wrong and may affect the translation, summary and key information. The outputs are still made from all pages. When every page is unsure, the whole upload is stopped as before (`tests/test_scan_check.py`). In the rehearsal, upload a PDF of one Qalam page and one English page: expect "Perlu disemak" with page 2 named. |  |
| ERR-31 | Server stops while a run is followed | Added 19 Dec 2026 (UAT bug: the page kept saying "still processing"). While the server cannot be reached the page says so, stops the step and button spinners and does not claim the document is being processed; after about 3 minutes of retries it shows "status dokumen ini tidak diketahui", the review badge reads "Status tidak diketahui" and the Run button is free. If the server answers again within that time the run carries on. An upload with the server already off says the server cannot be reached and starts nothing (`tests/browser/server_down.js` via `tests/test_browser_server_down.py`, `tests/test_error_messages.js`). In the rehearsal, start an upload, stop `run_server.py` during OCR and watch the page. |  |
| ERR-29 | Upload that is not a Jawi page (English or Rumi PDF, photo, blank page) | Added 18 Dec 2026. OCR runs (local, free), then the Jawi check fails: no romanisation, translation, summary or knowledge stage runs and no OpenRouter request is made; the run ends `failed` and the page says "Halaman ini tidak kelihatan seperti teks Jawi..."; `stages.ocr.jawi_check` shows the measured letters, share, OCR mean confidence and dictionary coverage. A real Jawi page passes. Revised 21 Dec 2026: an English poster (PNG) passed the first version (TrOCR wrote real-looking Qalam words, 85% dictionary coverage, mean confidence 0.63), so a TrOCR mean confidence of at least 0.85 is now also required (Qalam pages 1950_07_003 and 1950_07_004: 0.994); `tests/test_ocr_trocr.py` covers the TrOCR path. In the rehearsal, upload the same poster again (expect `failed`, no OpenRouter request) and 1950_07_003 (expect it to run). Rehearsal of 21 Dec 2026: the poster (0.63), an English tutorial PDF (0.68) and a modern Jawi PDF (0.63) were stopped, 1950_07_002 passed (0.99); 1950_07_001, a real Qalam page scanned at 150 DPI from which only 23 Jawi letters were read, was stopped at 0.72. That page is real Jawi, so a confidence stop now says "Sistem tidak dapat membaca tulisan pada halaman ini dengan yakin..." (unclear scan or not a Qalam page) instead of "not Jawi". The 0.85 limit is kept: readable Qalam pages read 0.99. A PDF over 5 pages is refused with `413` before anything is stored (`tests/test_input_check.py`, `tests/test_error_messages.js`). In the rehearsal, upload one English PDF and one real Qalam page and note both `jawi_check` values. |  |

## Test Levels and System Tests

Added 17 Dec 2026. Every automated test file has one level in `tests/levels.py`, and `pytest -m unit`, `-m integration` or `-m system` runs one level. `python scripts/test_summary.py --out docs/test_results.md` runs the whole suite and writes the table per level, with the commit, the machine and whether torch is installed; it is the source of the numbers in the report.

| Level | What it covers | External services |
| --- | --- | --- |
| Unit | One module on its own: romanisers and agreement gate, Runtime Fault Handler retries, output checks, stage metrics, OCR preprocessing and decoding, evaluation scripts, Malay error messages and the Markdown renderer (Node). | None, or the module's input made in the test. |
| Integration | Real modules together: API routes with the job runner and storage, the LangChain chain, the Supabase copy, the password gate, export, review, history, queue and restart recovery, preflight and rehearsal scripts. | OpenRouter answered by a fake at the HTTP request; PostgREST faked; OCR fixtures. |
| System | The whole system through HTTP as a librarian meets it in the UAT setup (password gate on, polling mode), `tests/test_system.py`. | Same fakes; nothing else replaced. |

| ID | System test | Expected result | Pass/Fail |
| --- | --- | --- | --- |
| ST-01 | Librarian journey: refused without the password, log in, upload a 2-page PDF, follow by polling, read the run, open the page image, download Word, save a correction, see it in history and in the text export, log out | Every step answers as specified; the run is "completed"; the stored AI text and status are unchanged by the review; after logging out the API answers `401`. |  |
| ST-02 | Six librarians upload at the same moment (`JOB_WORKERS=1`) | All six accepted; while the first runs, the other five see places 2 to 6; never two runs at once; all six finish "completed" and each receives every event exactly once. |  |
| ST-03 | OpenRouter credit runs out between two uploads, then is added | The second run ends "needs_review" (not failed) with OCR text and Rumi kept, translation incomplete with the `402`, each LLM stage called once (no retry), Word export works; after the top-up a new run completes without a restart. |  |
| ST-04 | Server restarts while a run is in OCR | The run reads "failed" with "The server restarted before this run finished.", no stage left "running", history shows it failed, and a new upload on the restarted server completes. |  |
| ST-05 | Connection drops mid-run and the page is reloaded | The run carries on in the server; a new page (logged in again) continues polling from the events it had and the two parts together equal the stored events exactly. |  |
| ST-06 | Refused uploads, then a good one | A Word file named `.pdf` `400`, a damaged PDF `422`, a password-protected PDF `422`, 4 pages over a limit of 3 `413`, a file over 1 MB `413`, a second upload while the queue limit is 1 `503`; nothing is stored for any of them, and the next good uploads finish. |  |

### System tests on the real models (run 18 Dec 2026)

Added 18 Dec 2026, renumbered 26 Dec 2026 after the pasted-text test was dropped (old ST-11 to ST-18 are now ST-10 to ST-17, the numbering the AP2 report uses). ST-01 to ST-06 run with OCR fixtures and a faked OpenRouter. ST-07 to ST-17 are the same user functions run by hand on the developer's laptop with the real TrOCR v2, YOLO v2 and OpenRouter models, on 1950_07_003 (not a locked test article), through the tunnel unless stated. Each needs a screenshot, numbered as its figure in the report, and the date it passed.

| ID | System test | Expected result | Pass/Fail |
| --- | --- | --- | --- |
| ST-07 | Upload a one-page PDF | The run finishes; scan, Jawi, Rumi, translation, summary and key information all appear. | Pass, 18 Dec 2026 (`04_ST07_real_run`) |
| ST-08 | Upload a 3-page PDF | Pages are read in order; page buttons show each page image. | Pass, 18 Dec 2026 (`06_ST08_3page`) |
| ST-09 | Upload a PNG and a JPEG of a page | Both are accepted and run like a PDF page. | Pass, 18 Dec 2026, with finding F3 on low-resolution images (`07_ST09_png`, `08_ST09_jpeg`) |
| ST-10 | Read "Status semakan" for a flagged run (1950_07_003 is flagged by the gate) | The reasons are in Malay, and the run is "Perlu disemak". | Pass, 18 Dec 2026 (`04_ST07_real_run/ST10_01`) |
| ST-11 | Approve, correct, change the decision, reject | The AI text is unchanged; corrected words are marked in the tab; every review is listed in the history. | Pass, 18 Dec 2026 (`05_ST11_ST12_review_export`) |
| ST-12 | Download Word and text; print to PDF | The Word file opens in Microsoft Word with Jawi right to left; print to PDF works in Chrome and Edge. | Pass, 18 Dec 2026: Word 16 renders the Jawi right to left; print to PDF in Chrome and Edge (`05_ST11_ST12_review_export`) |
| ST-13 | Close the browser mid-run, open it again | The run carries on and opens again from "Dokumen terdahulu". | Pass, 18 Dec 2026: closed during translation (`04_ST07_real_run/ST13_*`) |
| ST-14 | Check Supabase is the only store | With `STORAGE_BACKEND=supabase`: within a minute of the end of a run, `documents`, `pipeline_runs` (with `record` filled), `stage_results` and, after a review, `reviews` have the run, and Storage > `qalam` has the original and one JPEG per page; the `storage/` folder on the laptop gets no new `documents/` or `runs/` files; after restarting the server, "Dokumen terdahulu" still lists and opens the run; `scripts/supabase_check.py` prints "Main store OK". | Pass, 26 Dec 2026, on the final version (record of 26 Dec below). On 18 Dec 2026, before Supabase became the only store, the earlier copy check passed (1 + 1 + 7 rows and 3 reviews, `19_supabase_preflight`). |
| ST-15 | Upload a .docx and a file over the size limit | Both are refused with a Malay message; nothing is stored. | Pass, 18 Dec 2026 (`02_refusals`) |
| ST-16 | On `http://127.0.0.1:8000` (the tunnel needs the internet), turn the laptop's Wi-Fi off as soon as the translation step starts, for about 1 minute | The run ends "Perlu disemak" with the OCR text and Rumi kept and a Malay cause; nothing is lost. | Pass, 18 Dec 2026, simulated: outbound traffic sent to a dead proxy instead of turning Wi-Fi off (`16_ST16_offline`) |
| ST-17 | Open "Butiran teknikal" | Model, OCR device and confidence, agreement, checks, timings and provenance are shown; closing it returns to the reader view. | Pass, 18 Dec 2026 (`04_ST07_real_run/ST17_*`) |

Run on 18 Dec 2026 at 12796eb, before Supabase became the only store (PR 52, merged that evening). Evidence (87 screenshots, downloads and a check log per step) is in `data/evidence/2026-12-18/` on the developer's laptop, with its `README.md`; it is not in git. The runs used a scratch server on `127.0.0.1` with the `--tunnel` settings (password gate, polling, no reload) and a separate `STORAGE_DIR`, driven by Chrome and Edge; the Cloudflare address itself was not used, and the tunnel path is covered by the load rehearsal of 17 Dec (`data/rehearsal/`). The page was `1950_07_003` page 1; ST-08 and ST-09 used low-resolution `1950_07_002` page images. Each paid test ran once, $0.069 of OpenRouter credit in all. The same session confirmed live, with no credit spent: ERR-01, ERR-02 (password-protected and unopenable PDF), ERR-08 (through an upload), ERR-12, ERR-14, ERR-15, ERR-19 (a real `401` from a wrong key and a `402` from a local fake: one call per stage, no retry), ERR-21, ERR-22, ERR-23, ERR-24, ERR-25, DB-01 (copy error in `/api/health` with the network cut), and a blank page ending "Gagal" with no AI call. Findings: with the server down, a new upload said the document was still being processed (F2) and low-resolution images lost most lines while the run could end "Selesai" (F3), both fixed on 20 Dec 2026 (PR 57, ERR-31, ERR-30); a truncated PDF is repaired into a blank page and accepted instead of `422` (F1) and a failed run still offers the review buttons (F5), both open. Pasting text is not a librarian function and is not part of the final system (decided by the developer on 18 Dec 2026): the paste tab is hidden in the `--tunnel` mode used for the UAT, and the system tests cover upload only. ST-07 and ST-10 to ST-14 were run on the final version on 26 Dec 2026 (record below).

Performance under load is measured on the real laptop, not in the automated suite: `scripts/load_rehearsal.py` sends six simulated users through the tunnel during the rehearsal and records each one's queue wait, processing time and total wait (`docs/UAT_TUNNEL.md`). A dependency check before each session is `scripts/preflight.py` (ERR-24).

### Record of 26 Dec 2026: automated and system tests on the final version

Run on the developer's laptop (`main` at bc6ceb8, the version frozen for round 2) with the real models and `STORAGE_BACKEND=supabase`. Test numbers are the renumbered ones (ST-07 to ST-17, without the pasted-text test).

**Automated suite.** 634 tests: 626 passed, 5 failed, 3 skipped.

| Level | Tests | Passed | Failed | Skipped |
| --- | --- | --- | --- | --- |
| Unit | 341 | 338 | 3 | 0 |
| Integration | 284 | 282 | 2 | 0 |
| System | 9 | 6 (ST-01 to ST-06) | 0 | 3 (Playwright not installed on the laptop) |

The 5 failures were faults in the tests, not in the system: 3 read the real `ACCESS_PASSWORD` from `.env`, 1 needed LF line endings in `index.html`, and 1 still expected 6 locked references (8 since 19 Dec). The tests were corrected in e53d2f4, with no system code changed, and the 5 then passed on the laptop. The whole suite was not run again there.

**System tests on the real models.** User ID `UJIAN26`, `--tunnel` settings on `127.0.0.1` (not the Cloudflare address), Chrome driven by script, $0.059 of OpenRouter credit.

| ID | Result |
| --- | --- |
| ST-07 | Pass: 1 page, 75 s |
| ST-10 | Pass, desktop and emulated phone touch, with the page changes made after round 1 |
| ST-11 | Pass with a finding: the AI text is unchanged, the corrected word is marked and all 3 reviews are stored, but the page shows only the latest decision, not the earlier ones |
| ST-12 | Pass: Word 16 (Jawi right to left), text, print to PDF in Chrome and Edge. Finding: after an approval the "Status" row of the Word file still says "Perlu disemak", while the PDF says "Disahkan pustakawan"; the decision itself is in both |
| ST-13 | Pass: 2 pages, 125 s, browser closed mid-run and the run opened again |
| ST-14 | Pass: after a server restart with an empty local folder all runs were listed and opened, no document or run file was written locally, and `scripts/supabase_check.py` printed "Main store OK" |

Not repeated on this version: ST-08, ST-09, ST-15, ST-16 and ST-17. Both findings are left as they are because the code is frozen until round 2 (31 Dec 2026).

Versions: Windows 11 (build 26300), Python 3.12.6, PyTorch 2.14.1+cu130, CUDA 13.0, RTX 4060 Laptop (driver 591.74), transformers 4.52.4, ultralytics 8.4.191, langchain 0.3.18, langchain-openai 0.3.35, fastapi 0.115.8, Chrome 159, Edge 159, Word 16. Evidence is in `data/evidence/2026-12-26/` on the developer's laptop, with its `README.md`; it is not in git.

## Usability Test Cases

| ID | Test Case | Expected Result | Pass/Fail |
| --- | --- | --- | --- |
| UX-01 | Upload document from frontend | User can upload without technical steps. |  |
| UX-02 | View pipeline status | User can see pending/running/completed/needs_review states. |  |
| UX-03 | Compare original and processed text | User can view OCR, romanisation, translation, summary, and knowledge output. |  |
| UX-04 | Submit review | User can approve or correct output. In "Status semakan", after an upload run ends: name, optional note, "Sahkan hasil", "Betulkan teks" (edit Rumi, translation, summary, then "Simpan pembetulan") and "Tolak hasil". The card then shows who decided and when, the corrected text replaces the AI text on the page and in the export, and the stored AI output and run status are unchanged (`tests/test_reviews.py`). |  |
| UX-05 | Demo flow | Supervisor/evaluator can follow the system from upload to final output. |  |
| UX-06 | Reader view and technical details | The page opens in the reader view: Malay labels, a "Status semakan" card with one Malay sentence per gate result, incomplete stage and output-check flag, names to verify, and highlighted unknown words; no flag codes, ratios or confidence values. "Butiran teknikal" shows them, and the choice is kept after a reload. A clean run shows "Selesai", a flagged one "Perlu disemak", a failed one "Gagal". |  |
| UX-07 | Original scan in the reader view | After an upload, an "Imej halaman asal" card shows the rendered page as soon as rendering finishes, with one button per page for a longer article; clicking the image opens it full size in a new tab. Pasted text shows no scan card. Since 18 Dec 2026 the other pages are fetched in the background after page 1, so switching pages is immediate, and a page still loading is dimmed with "Memuatkan halaman..." (`tests/test_browser_smoke.py`); recent pages are served from server memory, also while Supabase is unreachable (`tests/test_supabase_store.py`). |  |
| UX-08 | LLM Markdown shown safely | `**bold**`, `*italic*`, headings and bullets in the translation, summary and knowledge chips are shown as formatting, never as asterisks. Model text is never parsed as HTML: `<script>` or `<img onerror>` in an output is shown as text (`tests/test_safe_markdown.js`). The stored outputs and the prompts are unchanged. |  |
| UX-10 | Earlier uploads | "Dokumen terdahulu" lists recent uploads newest first with date, file name, Malay status and the latest librarian decision; "Buka" shows the saved run (scan, text, status, review) without running it again, also after a server restart (`tests/test_run_history.py`). |  |
| DB-01 | Supabase copy | With `SUPABASE_URL` and `SUPABASE_SECRET_KEY` set and `supabase/schema.sql` run, `scripts/supabase_check.py` prints "Connection OK"; one upload adds 1 `documents` row, 1 `pipeline_runs` row with the final status and 7 `stage_results` rows; a review adds 1 `reviews` row. With the network off, the run still finishes and `/api/health` shows the copy error (`tests/test_supabase_sync.py`; schema checked on PostgreSQL 16). |  |
| DB-02 | Supabase as the only store | Added 18 Dec 2026. With `STORAGE_BACKEND=supabase`, an upload puts the original, the page JPEGs, the OCR output per page and each review in the private bucket (write-once) and the run record in `pipeline_runs.record`/`events`; nothing is written to the local storage folder and the page PNGs OCR reads are deleted with the run's temporary folder; after a restart the run, its review, its events and the history list are read back from Supabase, and a run left `running` is marked `failed`; `?full=true` renders the page again from the original, identical to what OCR read; the secret key goes only in the `apikey` header and never in health output (`tests/test_supabase_store.py`, Supabase faked in memory). Real project to be checked by the developer in the rehearsal (ST-15). |  |
| UX-11 | Hands-on access from another device | With `python run_server.py --tunnel` and `cloudflared tunnel --url http://127.0.0.1:8000`, a phone on mobile data opens the `trycloudflare.com` address, sees the Malay password page, logs in, uploads `1950_07_003.pdf`, sees each stage tick and the result, downloads the Word file, and "Log keluar" returns to the password page. The "Tampal teks Jawi" tab is hidden. To be checked by the developer in the rehearsal before the session. |  |
| UX-09 | Save the result | After an upload run finishes, "Simpan hasil" downloads a Word (.docx) and a text (.txt) file with the Jawi OCR text, Rumi, translation, summary, knowledge, the Malay status and the AI-assisted warning, and "Cetak / Simpan PDF" prints only the results. The stored run is unchanged (`tests/test_run_export.py`). |  |
| UX-12 | Errors in Malay | Trigger each error a user can meet (wrong file type, file over the size or page limit, password-protected or damaged PDF, empty or over-long text, server unreachable, OCR or AI service unavailable, no OCR text, server restart). `tests/test_error_messages.js` covers every English `detail` the API returns. | The red box shows one Malay sentence with what to do next. The server wording is shown only in "Butiran teknikal", except for an unrecognised error, where it is shown under a general Malay sentence so nothing is hidden. |  |
| UX-13 | Text contrast and size (WCAG 2.2 AA) | Check the page source (`tests/test_upload_jobs.py`) and view a finished run. | No text uses `text-slate-400` (2.56:1 on white); secondary text is `text-slate-500` (4.76:1) or darker. Step badges use the 700 shades behind white digits (5.0:1 or more). Romanisation, translation and summary are 16 px; guidance text is 14 px. The error box has `role="alert"` and "Status semakan" is announced politely to screen readers. |  |
| UX-14 | Interface without internet | Block every request that is not to the local server and open a run (Playwright, 12 Dec 2026), and run `tests/test_frontend_assets.py`. | No request leaves the machine for the page itself; Inter and Scheherazade New load from `frontend/vendor/fonts/`; the layout is the same as with the former Tailwind CDN. Every Tailwind class the page uses is in `frontend/vendor/tailwind.css`. |  |
| UX-15 | Reader journey in a browser (automated) | `tests/test_browser_smoke.py` runs `tests/browser/ui_smoke.js` in headless Chromium against a mock server (fixture OCR, mock LLM, temporary storage, Supabase off): log in, upload a 2-page PDF, result tabs, page 2 as the JPEG copy, the meaning of the status and of the marked words, the reminder before saving (UX-17 to UX-19), Word download, a correction marked in its tab, change of decision starting from the latest correction, rejection clearing the marks, print title block, English labels, phone width without sideways scrolling, no page errors. Skipped where Node.js with Playwright is not installed. | All checks pass. The university logo file, kept out of git, must be present, otherwise its 404 fails "no page errors". |  |
| UX-16 | Open another document while one is processed | Added 23 Dec 2026 ("Buka" did nothing until the running document ended). While a run is followed, "Buka" on another document reloads the page on that document, the running one carries on in the server, and "Buka" returns to it. Reloading the page after that goes back to the reader's own unfinished upload. While the file is still being sent, "Buka" is ignored so the upload is not lost (`tests/test_browser_switch_run.py`). |  |
| UX-17 | Meaning of each status | Added 24 Dec 2026 (first UAT round: a "Perlu disemak" result was thought ready to quote). Under the badge, "Status semakan" says whether the result can be quoted and why, for all six final statuses: "Perlu disemak" and "Selesai" not yet, approved and corrected only after the quoted names, places and dates are compared with the page image (in the first round both librarians approved the result without a correction), rejected and failed no. "Maksud setiap status" lists all six. The warnings stay after a librarian's decision, under a title that says they came before it. Pasted text, which has no librarian review, is not told to record a decision (`tests/test_browser_smoke.py`). |  |
| UX-18 | Meaning of the marked words | Added 24 Dec 2026 (first UAT round: the mark was not understood, and its explanation was a hover text that a tablet cannot show). A note above the Rumi text counts the marked words, shows one and says what the mark means; it is hidden when no word is marked. A click or tap on a marked word opens and closes its meaning. The correction form explains the ⟦ ⟧ marks (`tests/test_browser_smoke.py`). |  |
| UX-19 | Decision before saving | Added 24 Dec 2026 (first UAT round: a Word file was saved before the decision, so it lacked it). While no decision is recorded, "Simpan hasil" says so, and the first Word, text or print action asks: "Rekod keputusan dahulu" goes to the review, "Simpan tanpa keputusan" saves and is not asked again for that document. After a decision made later than the last saved file, the page asks to save again. A failed run and pasted text get no reminder (`tests/test_browser_smoke.py`). |  |

## Feedback Session (14 Dec 2026, Za'ba librarians)

A demonstration over Google Meet: the developer shares the screen and runs the system while staff of Perpustakaan Peringatan Za'ba watch and ask for what they want to see. Each person then fills a short Google Form (name, role, consent, whether each function shown would help their work, and three open questions). There is no SUS and no acceptance question, because nobody uses the system themselves. The answers are reported as stakeholder feedback that shaped the system before the UAT; they are not UAT evidence and are not counted in the acceptance rule below.

## User Acceptance Test (hands-on, Za'ba librarians, date to be set)

Moved on 12 Dec 2026 from a screen-share survey to a hands-on test, so that the UAT measures whether librarians can complete the tasks, not only what they think of a demonstration. Each participant uses the system on their own device: the developer's laptop runs `python run_server.py --tunnel` and a Cloudflare quick tunnel, and participants open the `trycloudflare.com` address and enter the session password (`docs/UAT_TUNNEL.md`). The page is `1950_07_003` (`data/uat/1950_07_003.pdf`), not the demo page 1950_07_002; issue 1950_07 is outside the dataset, so no locked test article is shown. Participants receive the PDF before the session. The server uses a fresh `STORAGE_DIR`. The Malay pack (run sheet, task script, task cards, the Apps Script that builds the Form, result spreadsheet) is kept outside the repository with the report appendix.

| ID | Task (participant does it alone) | Lulus when | Covers |
| --- | --- | --- | --- |
| UAT-01 | Upload the scan and run it; say when it is done | Uploads `1950_07_003.pdf`, presses "Jalankan" and reads out the final status | UX-01, UX-02, UX-07, UX-11 |
| UAT-02 | Say what the article is about, one person and one place | Uses "Ringkasan" or "Terjemahan" and the "Tokoh" and "Tempat" cards; names match the run | UX-03, UX-08 |
| UAT-03 | Can the result be quoted as it is, and why | Reads "Status semakan" and gives a reason that matches one of its sentences | UX-06 |
| UAT-04 | Check one name to verify against the page image; explain a highlighted Rumi word | Opens the page image, says whether the name is spelt right, and says the word was not in the dictionary | UX-03, UX-06, UX-07 |
| UAT-05 | Record a review decision under their participant code | "Semakan pustakawan": a correction saved with "Simpan pembetulan", or "Sahkan hasil"; the card shows the decision and the code | UX-04 |
| UAT-06 | Save the result as Word | Downloads the .docx from "Simpan hasil"; it contains the UAT-05 decision | UX-09 |

Result per task and participant, recorded by the developer while watching: **Lulus** (done without help within 3 minutes of the participant's own actions; time spent waiting for the run is not counted), **Dibantu** (done after one hint), **Gagal** (not done, more than one hint, or given up). A task passes when more than half of the participants get Lulus. The server keeps evidence for UAT-01 and UAT-05 (the run and the review record with the participant code).

Each participant then fills the Google Form alone: consent, name, role, Jawi reading and device; the 10 items of the Malay-SUS (SKAMA, Mohamad Marzuki, Yaacob and Yaacob 2018, JMIR Human Factors 5(2):e10308; "aplikasi mudah alih" changed to "sistem"; scored 0 to 100 as in Brooke 1996); whether each of the six functions meets their needs (yes / yes with improvements / no / not sure); and one overall acceptance question (yes / yes with improvements / no) with three open questions. Names are collected to match each form with the task results and are replaced by P1 to P6 in the report.

Acceptance rule, chosen by the developer on 11 Dec 2026 and restored on 12 Dec 2026 for the hands-on session, fixed before that session: the UAT passes if **at least 5 of the 6 tasks pass** and **a majority answer yes or yes with improvements** to the overall acceptance question. SUS and the per-function answers are reported as indicative: SUS per participant with mean and range, compared with the average of 68 (Lewis and Sauro 2018), not used as a pass mark.

Limitations to report: about 5 or 6 participants and one page, so every figure is indicative; the developer is the observer, so Lulus / Dibantu / Gagal is one person's judgement against the criteria above; SKAMA was validated for mobile apps and one phrase was adapted; the acceptance rule is a judgement, not a cited standard; participants use different devices and networks, and the tunnel adds delay that a deployed system would not have.

### Amendment of 17 Dec 2026: unsupervised session, self-report plus server log

Decided by the developer on 17 Dec 2026, one week before the session and before any participant has used the system. It replaces how task results are judged above; the six tasks, the rule that a task passes when more than half of the participants get Lulus, and the overall acceptance rule (at least 5 of 6 tasks and a majority yes or yes with improvements) are unchanged.

**Why.** The hands-on UAT is set for Thursday 24 Dec 2026 as an open window (about 8 am to 2 pm Malaysia time, to be confirmed) in which Za'ba staff use the system on their own devices when they can, with no observer. Lulus / Dibantu / Gagal as written above needs someone watching each participant, which this format cannot give.

**How each task result is now decided.**

| Task | Participant's own report (Google Form) | Evidence the developer checks |
| --- | --- | --- |
| UAT-01 | Done without help / done after help / not done | Task log: an `upload` and a `run_end_seen` under the participant code |
| UAT-02 | Same, plus the person and the place they name | The names match the run's knowledge output or translation |
| UAT-03 | Same, plus their reason | The reason matches a sentence in that run's "Status semakan" |
| UAT-04 | Same, plus the name and whether it is spelt right | Task log: `page_image` for their run; the name is one of that run's names to verify |
| UAT-05 | Same | The saved review has their code as reviewer (task log `review`) |
| UAT-06 | Same | Task log: `export` in Word format carrying their latest review number |

- **Lulus:** "done without help" and the evidence is there or the answer matches.
- **Dibantu:** "done after help" (asked someone, or read the guide during the task) and the evidence is there.
- **Gagal:** "not done", or the evidence is missing, or the answer does not match the run. When the report and the log disagree, the log decides and the disagreement is reported.
- The 3-minute limit is dropped, because nobody can time a participant's own actions apart from waiting. Minutes from first login to the end of the run, the review and the Word file are reported as description only (`scripts/uat_log_report.py`).
- Each participant gets a code (P1 to P6) from the developer with the address, types it on the password page, and it becomes their reviewer name. The server runs with `UAT_LOG=true`. No name or IP address is logged; the Form asks for the code, not the name, to match the two.
- The developer answers only technical failures during the window (server down, address not working). Any other help a participant asks for counts as Dibantu for that task, and the participant is asked to say so in the Form.

**Added limitations.** Self-report tends to overstate success; colleagues may help each other in the library without saying so; the developer cannot see a participant struggle and recover; time on task is not measured; a participant who skips the code can only be matched by hand, which is reported. These make the task results weaker evidence than observation, and the report says so.

**Since 22 Dec 2026** (before the session) the login page refuses an empty ID while `UAT_LOG=true`, so a participant can no longer skip the code by accident. A mistyped code (P4 for P3) is still accepted and must be matched by hand. Task rules and evidence are unchanged.

### Amendment of 22 Dec 2026: UAT-04 uses a listed person's name

Approved by the developer on 22 Dec 2026, two days before the session of 24 Dec 2026 and before any UAT result was collected. Only UAT-04 changes; the other tasks, the Lulus / Dibantu / Gagal rules and the acceptance rule stay as they are.

**Why.** UAT-04 asked participants to check a name that the system asks them to verify. The "Nama untuk disemak" box appears only when a name in "Maklumat penting" is not close to any word in the Rumi text, and no names are flagged on the UAT page: in all 20 saved runs of `1950_07_003` with a knowledge output (9 to 18 Dec 2026) the box was empty. The task could not be done as written, whatever the participant did. All 20 runs did list at least one person, so the new wording can be done. The fault was found by checking the developer's own runs, not from participant results.

| | Before | Now |
| --- | --- | --- |
| Task on the card | "Pilih satu nama yang sistem minta disemak, dan semak ejaannya dengan imej halaman asal." | "Pilih satu nama orang yang disenaraikan oleh sistem, dan semak ejaannya dengan imej halaman asal." |
| Evidence for the name | The name is one of that run's names to verify | The name is one of the people listed in that run's knowledge output |

The second half of the task (find a marked Rumi word and explain the mark), the question whether the name is spelt right, and the `page_image` log evidence are unchanged. The Form's grid row for this task no longer mentions "nama untuk disemak".

**Added limitation.** The session no longer tests the "Nama untuk disemak" box, which is part of UX-06, because participants will most likely not see it. Automated tests cover the check behind it (`tests/test_output_checks.py`), and the report says that no participant used it.

### Amendment of 23 Dec 2026: two participants confirmed

Written on 23 Dec 2026, the evening before the session of 24 Dec 2026 and before any UAT result was collected. It records the number of participants; the tasks, the Lulus / Dibantu / Gagal rules and the acceptance rule stay as they are.

**What changed.** The plan above expected about 5 or 6 participants. Two are confirmed, both librarians from the collaborating library, with the codes P1 and P2. Codes P3 to P6 stay free: anyone else from the library who joins before the window closes at 2 pm on 24 Dec takes the next one and is counted by the same rule. The report states the number who took part.

**What the unchanged rule means with two participants.**

- A task passes when more than half of the participants get Lulus, so both must get it. One Dibantu or Gagal fails the task.
- The majority on the overall acceptance question also needs both to answer yes or yes with improvements.

The rule is not loosened to fit the smaller group.

**Added limitations.** Two participants cannot represent librarians in general, so the results are reported as counts (for example 2 of 2), not percentages, and as feedback from the collaborating library. The two SUS scores are listed one by one and compared with the average of 68 for orientation only. Both participants come from the library that collaborates on the project, so they are not independent of it. They are also the two raters of the translation evaluation (`zaba` and `zaba2`, record of 19 Dec 2026), so they had already read this system's translations, of other passages, before the session. The translation ratings and the UAT are therefore not two independent groups of people, and the report says so.

### Record of 24 Dec 2026: round 1 result, not passed

The session ran on 24 Dec 2026 from 8 am to 2 pm, unsupervised, with two librarians from the collaborating library (P1, P2) on `1950_07_003`. By the rules above, **the UAT did not pass**: 2 of 6 tasks passed on the stricter reading and 3 of 6 on the more lenient one, and at least 5 were needed.

| Task | P1 | P2 | Task passes | Why |
| --- | --- | --- | --- | --- |
| UAT-01 | Lulus | Lulus | Yes | Upload and end of run in the log for both |
| UAT-02 | Lulus | Lulus | Yes | Person and place are in each participant's own run |
| UAT-03 | Lulus | Gagal | No | P2 answered that a "Perlu disemak" result can be cited directly, with a reason that is not on the status card |
| UAT-04 | Gagal (or Lulus) | Dibantu | No | P2 needed help. P1 explained the mark as "words in Arabic"; it means the word was not found in the dictionary |
| UAT-05 | Lulus | Gagal (or Lulus) | Depends on the reading | P2 reported "not done or not tried", but the log has P2's approval |
| UAT-06 | Gagal | Lulus | No | P1's only Word download (10:27 am) came before the review (10:31 am), so the file could not contain the decision |

- **Two readings.** For P1 on UAT-04, the page image was opened and the name is on the list, but the explanation of the mark is wrong. The Form question was also ambiguous (see the wording changes below). For P2 on UAT-05, the report says not done and the log says done; "the log decides" did not say whether the log can raise a result. The result sheet uses the stricter reading. The verdict is the same either way.
- **Acceptance question:** 2 of 2 answered "Ya, dengan pembaikan". This half of the rule was met.
- **SUS:** P1 65, P2 90 (mean 77.5), for orientation only.
- **Log:** no error was recorded on either device. A P1 login at 7:02 am was the developer's own test and is not counted; `uat_log_report.py` counts minutes from the first login, so its minutes for P1 are wrong. From P1's own login they are 3.0 to the end of the run and 16.9 to the review.
- **What the participants asked for:** reading of two-column pages in the right order and more accurate Rumi (P1); an explanation of the statuses, with a glossary (P2).
- **Causes, as far as the evidence shows:** the review status and the mark on unknown words were not understood, and nothing reminds the reader to record a decision before saving the Word file. The cause of P2's answer on UAT-05 is not known.

The raw Form export and the server log (SHA-256 `25afbf68893fa361dd0fecba13688760fee3dd424feba6ee1e6e5d96efafd9e1`) are kept with the UAT pack outside the repository. This result is final: it is not re-scored, and round 2 does not replace it.

### Plan of 24 Dec 2026: round 2 with students

Written on 24 Dec 2026, after round 1 was scored and before any round 2 participant used the system. The developer decided on the second round after seeing that round 1 failed. The report says so.

**What round 2 can show.** Whether new readers can complete the same six tasks after the page fixes. It does not show that the library accepts the system: librarians are the intended users, and their result is round 1. The two rounds are reported side by side, never added together or averaged. (Changed after the results by the amendment of 31 Dec 2026 below.)

**Participants.** Students of the Academy of Islamic Studies, Universiti Malaya. The aim is 5, the minimum is 3 and the maximum is 6 (codes S1 to S6, so that they cannot be confused with P1 and P2).

- A participant is counted only if they read Jawi ("Sedikit" or "Fasih" in the Form) and had not seen or used the system before. Both are checked before a card is sent, and the Form asks again. Anyone else who takes part is listed but not counted.
- The Form also asks whether they knew the developer before being invited. This does not exclude anyone; the number is reported.
- Participants are not told the round 1 answers, what was changed on the pages, or what the tasks look for.
- Fewer than 3 counted participants gives no verdict: the results are reported as incomplete.

**Session.** Thursday 31 December 2026, 8 am to 2 pm Malaysia time (set on 24 Dec 2026). One window, unsupervised, on the participants' own devices, as in round 1, with the same page (`1950_07_003`). Nobody is added after the window closes. Everyone who logs in is reported, including anyone who does not send the Form; only participants whose Form was received are scored, as in round 1. The round 1 runs are backed up and cleared from the history list first, because the list is shared and would show the earlier decisions. A new, empty `STORAGE_DIR` is used for the log.

**Rule, unchanged.** A task passes when more than half of the counted participants get Lulus. Round 2 passes with at least 5 of 6 tasks and a majority of "Ya" or "Ya, dengan pembaikan" on overall acceptance. SUS stays indicative.

**Judging, made exact.** Round 1 showed four points where the rule could be read in two ways. They are fixed here in the stricter direction, so none of them makes round 2 easier than round 1:

| Point | Rule for round 2 |
| --- | --- |
| Report and log disagree | Lulus needs both "done without help" and the evidence. The log can lower a result, never raise it: "not done" is Gagal even if the log has the step |
| UAT-01 | Judged on the log only. The status the participant writes is reported, because the badge changes after a review |
| UAT-03 | The answer must be "Tidak", with a reason that matches a sentence in "Status semakan". "Ya", "Tidak pasti" or no reason is Gagal |
| UAT-04 | All three are needed: the page image in the log, a name from the run's list of people, and an explanation that the marked word was not found in the dictionary (or not known to the system). A wrong or missing explanation is Gagal |

**What changes from round 1.** Every difference is listed, because it limits how far the rounds can be compared.

| Item | Round 1 | Round 2 |
| --- | --- | --- |
| Participants | 2 librarians, also the translation raters | Students, new to the system |
| Pages of the system | Version of 23 Dec 2026 | The three page changes listed below (pull request 64) |
| UAT-03 on the card and in the Form | "Bolehkah hasil ini dipetik terus dalam katalog atau penulisan?" | "Sebelum anda merekod keputusan semakan, bolehkah hasil ini dipetik terus dalam katalog atau penulisan?" (the Form adds "(T5)") |
| UAT-04 on the card | "cari satu perkataan Rumi yang ditanda" | "cari satu perkataan yang ditanda dalam teks Rumi" |
| UAT-04 question in the Form | "Apakah maksud perkataan Rumi yang ditanda?" | "Apakah maksud tanda pada perkataan yang ditanda dalam teks Rumi?" |
| Role question | "Jawatan / peranan" | "Program dan tahap pengajian" |
| New questions | None | Seen or used the system before; knew the developer before |
| Function grid and first open question | "keperluan kerja anda", "untuk kerja anda" | "keperluan pengajian atau penyelidikan anda", "untuk pengajian atau penyelidikan anda" |
| Overall acceptance question | "... untuk membaca artikel Majalah Qalam di perpustakaan anda?" | "... untuk membaca artikel Majalah Qalam dalam pengajian atau penyelidikan anda?" |
| Codes, title and date on the card and Form | P1 to P6, 24 Dec 2026 | S1 to S6, "pusingan 2", 31 Dec 2026 |

The UAT-04 question changes because it was wrong: the marked words are shown in Jawi letters inside the Rumi text, and "maksud perkataan" can be read as asking what the word means. P2 wrote that the question was hard to understand. The new wording does not give the answer. The UAT-03 question changes because, after the page fixes, the status text begins with "Boleh dipetik" once an approval or a correction is saved. The Form is filled in after all six tasks, so without the time added, "Ya" could be a correct answer. The other four task texts, the self-report choices, the SUS items and the answer choices are the same as in round 1.

**Page changes between the rounds** (pull request 64, wording of 24 Dec 2026; a later change to it is recorded here before the session). No badge, tab or button was renamed, and the Word file is unchanged.

| Point that failed | What the page now says or does |
| --- | --- |
| UAT-03, review status | Under the badge, "Status semakan" says whether the result can be quoted, and why. "Perlu disemak": "Belum boleh dipetik. Sistem menemui perkara yang mungkin salah. Teks perlu dibandingkan dengan imej halaman asal dahulu." After an approval: "Boleh dipetik selepas nama, tempat dan tarikh yang dipetik dibandingkan dengan imej halaman asal", with a note that words still marked have not been changed into Rumi. A list, "Maksud setiap status", explains all six statuses |
| UAT-04, marked words | A note above the Rumi text counts the marked words, shows one and says: "Tanda ini bermaksud sistem tidak menjumpai perkataan itu dalam kamusnya, jadi perkataan itu tidak ditukar kepada Rumi dan kekal dalam tulisan Jawi." A tap on a marked word shows its meaning; before, this was a hover text that a tablet cannot show |
| UAT-06, saving before a decision | The first save without a decision asks "Rekod keputusan dahulu" or "Simpan tanpa keputusan". After a decision made later than the last saved file, the page asks to save again |

**One round only.** Round 2 is run once and reported whatever the result. A fail is reported as a fail.

**Limitations to report.** The page now states the answers to UAT-03 and UAT-04 almost directly, and it stops the reader before the mistake that failed UAT-06. A pass on these tasks shows that readers find, read and follow the explanations, not that they can judge the result by themselves or that the whole system improved. The participants, the pages and two task questions all differ from round 1, so a difference between the rounds cannot be put down to the page fixes alone. The group is small and recruited by the developer, who some of them may know. The session is unsupervised, so help between participants can go unreported, and the shared history list lets one participant open another's run.

### Record of 31 Dec 2026: round 2 result, no verdict

Three students took part (S1, S2, S3), each with one Form. **Round 2 has no verdict and is reported as incomplete**, because at most 2 of the 3 can be counted and the plan above needs at least 3. No answer was changed, and nobody was asked to repeat a step.

**Who is counted.**

| Code | Logged in (Malaysia time) | Seen or used the system before (Form) | Knew the developer (Form) | Counted |
| --- | --- | --- | --- | --- |
| S1 | 1:54 pm, finished 2:52 pm | No | No | Yes |
| S2 | 5:44 pm | **Yes** | Yes | No: the plan counts only people new to the system |
| S3 | 2:22 pm, again 3:10 pm | No | Yes | Yes on the lenient reading; the login came after the window closed at 2 pm |

S2 had been confirmed as new to the system before the session, so the Form answer contradicts that check. The Form answer stands. The plan says that nobody is added after the window closes; it does not say whether an invited participant may start late. On the strict reading only S1 is counted. No reading gives 3.

**Task results.** S2 is scored for information only.

| Task | S1 | S3 | S2 (not counted) | Why |
| --- | --- | --- | --- | --- |
| UAT-01 | Lulus | Lulus | Lulus | Upload and end of run in the log |
| UAT-02 | Lulus | Lulus | Gagal | S1 and S3 name a person and a place from their own run. S2 names no place and does not say what the article is about |
| UAT-03 | Gagal | Gagal | Gagal | "Tidak pasti" (S1), "Ya" with no reason (S3), no answer (S2). S1's reason, that it still has to be checked, was right |
| UAT-04 | Lulus | Gagal | Gagal | S1 names a listed person and explains the mark. S3 had help and gives no name and no explanation. S2 explains the mark but gives no name |
| UAT-05 | Lulus | Dibantu | Gagal | S3 had help; the Form says "Betulkan teks", the log has an approval without a correction. S2 reports done, but the log has no review |
| UAT-06 | Lulus | Gagal | Gagal | S1's Word file came after the review. S3 and S2 have no download in the log |

- **For information, not a verdict:** with S1 and S3, 2 of 6 tasks (UAT-01, UAT-02) have more than half Lulus. With all three it is the same 2 of 6 (Lulus counts 3, 2, 0, 1, 1, 1), so counting everyone would have given a fail, not a pass. S1 alone completed 5 of 6; one person is not a result.
- **Acceptance question:** S1 and S3 "Ya, dengan pembaikan"; S2 "Ya, boleh diterima seperti sekarang".
- **SUS, for orientation only:** S1 60, S3 75 (mean 67.5). S2 gave the middle answer to all ten items, which scores 50.
- **UAT-03 failed for everyone, after the page fix.** The page says "Belum boleh dipetik" for this status, and no one answered "Tidak". The evidence does not show whether the page or the wording of the question is the cause.
- **Weak evidence.** The small page images load by themselves during a run, so `page_image` in the log does not show that a participant looked at them; only S3 opened the full image. S1 is scored by the rule as written. S1 and S3 saved their reviews 21 seconds apart (2:51:59 and 2:52:20 pm), so they may have worked together; S1 reports no help.
- **Log:** no error on any device. S3 uploaded the page twice. Test logins before the session (`PREFLIGHT`, S9) are not counted.
- **What the participants asked for:** a larger dictionary (S1) and better handling of old and current Jawi spelling (S3).

The Form answers and the server log (SHA-256 `02271582393e9982f2186394c43a08eecf000e874cd40fef38fb6046f6eee236`) are kept with the UAT pack outside the repository. This result is final. The UAT acceptance criterion is therefore not met: round 1 did not pass and round 2 gives no verdict.

### Amendment of 31 Dec 2026: both sessions combined into one descriptive UAT

Decided by the developer on 31 Dec 2026, **after both results above were known**. It changes one sentence of the plan of 24 Dec 2026, that the rounds are "never added together or averaged". The report presents the two sessions as one UAT with 5 participants, collected on 24 and 31 December 2026. The two records above stay as they are: the 24 December session did not pass, and the 31 December session gives no verdict. The combined table has no pass or fail verdict and does not replace them. No answer and no task result was changed.

**How parts are counted.** All 5 participants are included, S2 too, although the plan excluded S2 from the second session.

- **Not completed:** the answer that the task asks for was left blank. It is not Lulus, and it is shown.
- **Attempted and wrong or incomplete:** stays Gagal. This includes UAT-02 and UAT-04 answers where some parts were given and others were not.
- **Cannot tell:** the Form says the step was done, but the log does not have it. It may have been attempted and failed, or never done. This is not Lulus.
- Two denominators are given: all 5 participants, and those with a result (without "not completed" and "cannot tell"). The first is the main one, because leaving out unfinished parts makes the result look better.

| Task | P1 | P2 | S1 | S2 | S3 | Lulus of all 5 | Lulus of those with a result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| UAT-01 Upload and run | Lulus | Lulus | Lulus | Lulus | Lulus | 5 of 5 | 5 of 5 |
| UAT-02 Content, person, place | Lulus | Lulus | Lulus | Gagal | Lulus | 4 of 5 | 4 of 5 |
| UAT-03 Review status | Lulus | Gagal | Gagal | Not completed | Gagal | 1 of 5 | 1 of 4 |
| UAT-04 Check against the page | Gagal (a) | Dibantu | Lulus | Gagal | Gagal | 1 of 5 | 1 of 5 |
| UAT-05 Record a decision | Lulus | Gagal (b) | Lulus | Cannot tell | Dibantu | 2 of 5 | 2 of 4 |
| UAT-06 Word file with the decision | Gagal | Lulus | Lulus | Cannot tell | Cannot tell | 2 of 5 | 2 of 3 |

(a) Lulus on the lenient reading of the first session. (b) The Form says not done, the log has the approval; Lulus on the lenient reading.

- **Differences from the records above:** S2 on UAT-03, UAT-05 and UAT-06, and S3 on UAT-06, are Gagal in the round 2 record, because its rule counts missing evidence as Gagal. Here they are shown as not completed or cannot tell.
- **Acceptance question:** 5 of 5 positive: 4 "Ya, dengan pembaikan" (P1, P2, S1, S3) and 1 "Ya, boleh diterima seperti sekarang" (S2). The wording differed: "di perpustakaan anda" for the librarians, "dalam pengajian atau penyelidikan anda" for the students.
- **SUS, all 5 complete:** 65, 90, 60, 50, 75 (P1, P2, S1, S2, S3). Mean 68.0, median 65, range 50 to 90. S2 gave the middle answer to every item. With 5 people, a mean equal to the published average of 68 is not evidence that the system is average.
- **No claim of a pass.** For reference, the original rule needs more than half Lulus on at least 5 of 6 tasks. The table gives 2 tasks out of all 5 participants and 3 among those with a result. With the lenient readings (a) and (b) it is at most 4. No way of counting reaches 5.

**Limitations to report with the combined table.**

- Combining was decided after the results were seen, and the plan had said not to.
- The two groups differ: 2 librarians, who are the intended users and also rated the translations, and 3 students invited by the developer.
- The pages were changed between the sessions (pull request 64), so the participants did not use the same version.
- The UAT-03 and UAT-04 questions were reworded, and tasks were judged more strictly in the second session. The results are not re-scored to one rule.
- UAT-03 was Lulus for 1 of 2 before the page change and for none of 3 after it. The combined count hides this, so it is stated beside the table.
- S2 reported having seen or used the system before. S2 and S3 logged in after the window closed at 2 pm.

## Acceptance Criteria

| Area | Acceptance Criteria |
| --- | --- |
| OCR | Fine-tuned OCR reaches CER of at most 10% and character accuracy of at least 90% on the held-out test split (split by article). The line-level CER uses hand-drawn boxes; the page-level matched-line CER from `scripts/eval_page_cer.py` (detected boxes) is reported next to it. |
| Romanisation gate | Method A/B agreement is reported per item; items below 80% are flagged for human review. |
| Evaluation method | Stage metrics use BLEU/chrF, human rubric, ROUGE, and F1 only. LLM-as-a-judge is not used. |
| OCR benchmark | Fine-tuned OCR, Tesseract, and VLM OCR are compared where configured and references exist. |
| Agents | All agent stages produce stored outputs with status and confidence/uncertainty where possible. |
| Gold standard | Manual references are used for OCR and agent evaluation. |
| Failure handling | Low confidence, invalid JSON, failed API calls, and unreadable scans are handled without silent data loss. |
| Review | Human reviews are stored in `reviews` separately from agent output. |
| Demo | Full local prototype demo can be completed on selected samples. |

## Pass/Fail Table

| Test ID | Result | Evidence / Notes | Reviewer |
| --- | --- | --- | --- |
| OCR-01 |  |  |  |
| OCR-02 |  |  |  |
| OCR-03 |  |  |  |
| OCR-04 |  |  |  |
| OCR-05 |  |  |  |
| AG-01 |  |  |  |
| AG-04 |  |  |  |
| AG-05 |  |  |  |
| TR-02 |  |  |  |
| KE-02 |  |  |  |
| ERR-06 |  |  |  |
