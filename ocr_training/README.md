# OCR training pipeline (RO1, RO2)

Dataset building, line detection and TrOCR fine-tuning for Majalah Qalam (1950_11, 1950_12).
These scripts were run in Google Colab from `MyDrive/jawi_dataset/`, so they use flat imports
(`import yolo_prefill`, `import generate_tasks`). Keep them in one folder.

## Files

| File | Purpose |
|---|---|
| `prepare_jawi_dataset_v2.py` | Discover articles, render PDF pages at 400 DPI |
| `ground_truth.py`, `ground_truth_gsheets.py`, `sheet_discovery_fix.py` | Load corrected Jawi lines from the Rumi/Jawi sheets |
| `segment_lines.py` | Projection-based line segmentation (first pre-fill, superseded by YOLO) |
| `generate_tasks.py` | Build Label Studio tasks (compressed page preview + boxes + text) |
| `box_review.py`, `convert_export.py` | Review boxes, convert Label Studio exports |
| `yolo_prefill.py` | YOLOv8 line detector: export to YOLO format, train, predict, XY-cut reading order, pre-fill tasks |
| `trocr_dataset.py` | Build the TrOCR line dataset from the Label Studio export (label normalisation, article-level split, crop jitter) |
| `train_yolo.py` | Local CUDA training of the line detector v2 (wraps `yolo_prefill`) |
| `train_trocr.py` | Local CUDA fine-tuning and greedy test evaluation of TrOCR v2 (wraps `trocr_dataset`) |
| `notebooks/yolo_prefill_colab.ipynb` | Detector training and 1951_01 pre-fill, as run |
| `notebooks/trocr_v1_colab.ipynb` | TrOCR v1 training and evaluation, as run (with outputs) |
| `notebooks/vlm_baseline_colab.ipynb` | Jawi-OCR-Qwen-v2 baseline on the 641 test lines, as run (with outputs) |
| `splits/test_articles.json` | Locked test articles, never used to train the detector or TrOCR |
| `results/trocr_v1/` | Metrics only (no weights, no predictions) |
| `results/page_eval_v2/`, `results/page_eval_v2_e200/` | Page-level test results of the v2 system (`scripts/eval_page_cer.py`), metrics only |
| `results/yolo_v2_e200/`, `results/yolo_e200_val/` | 200-epoch detector: training metrics and its page-level validation result |
| `results/pad_sweep_v2_val/summary.json` | Box-padding sweep on the validation split |

### How `trocr_v1_colab.ipynb` was run

The notebook is saved as it was used across several Colab sessions (the GPU quota ran out after training),
so its cells are not in run order:

1. Training session (T4): setup, sections 1 to 5. Training took about 3 h 08 min for 25 epochs.
2. Evaluation session (CPU): setup, sections 1, 2, 3, 4, the "Small Norm" cell, then section 6.
   Section 6 picks greedy decoding on CPU and beam search (4) on a GPU, so a GPU re-run reports a different number.
3. Tesseract session (fresh, to avoid running out of RAM): setup, sections 1 and 2, then the
   "memory-safe Tesseract cell". It reads `test_results_greedy.json`, so it must run after section 6.

The last cell ("7. Tesseract baseline") is the earlier version that ran out of memory. It was not used.

## Results summary (locked test set: 6 articles, 13 pages, 641 lines)

| Setup | CER |
|---|---|
| Tesseract (`ara`, `--psm 7`), on hand-cut line images | 64.3% |
| Jawi-OCR-Qwen-v2 (VLM, not trained on this project's lines), same line crops: raw / convention-normalised | 11.07% / 6.92% |
| TrOCR v2, hand-drawn boxes (recogniser alone) | 3.08% |
| Full system: TrOCR v1 + YOLO v1 (CPU prototype) | 18.9% |
| Full system: TrOCR v1 + YOLO v2 | 11.1% |
| Full system: TrOCR v2 + YOLO v2 (100 epochs) | 10.3% |
| Full system: TrOCR v2 + YOLO v2 (200 epochs), **final** | **8.68%** |

- The Tesseract row is line CER on the hand-cut test crops (`results/trocr_v1/baseline_tesseract.json`).
- The VLM row is `notebooks/vlm_baseline_colab.ipynb` (run on a Colab T4, outputs saved in the notebook): the open
  model `culturalheritagenus/Jawi-OCR-Qwen-v2` (Qwen2.5-VL-3B fine-tuned on Jawi by others), the prompt from its model
  card, greedy decoding, 16-bit, on the same 641 test crops as TrOCR and Tesseract. It ran on Colab, not through an API.
  The references follow the training `LABEL_MAP` (for example ف for /p/ as printed in 1950, Arabic ك rather than
  Persian ک), and TrOCR learned that convention from its labels. The VLM writes modern Jawi code points, so the raw
  11.07% counts those as errors; applying the same `LABEL_MAP` to its output gives 6.92%, which is the like-for-like
  comparison with TrOCR v2's 3.08%. Tesseract was not given that mapping. The predictions and `test_results.json` stay
  on Drive (`vlm_runs/jawi_ocr_qwen_v2/`).
- The other rows are matched-line CER from `scripts/eval_page_cer.py` on the 400 DPI test pages, greedy decoding:
  predicted and gold lines are matched at IoU 0.5, missed gold lines count as full deletions and extra lines as
  full insertions. The hand-drawn-box row (`--gold-boxes`) skips the detector, so it is recognition error only.
- Full system means the product path: YOLO boxes, XY-cut reading order, the eval crop, TrOCR. YOLO v1 is
  `qalam_lines_cpu25.pt` at imgsz 960; the YOLO v2 detectors are YOLOv8s at imgsz 1280.
- Sources: `results/page_eval_v1/` (18.9%), `results/page_eval_v2/` (10.3% and 3.08%),
  `results/page_eval_v2_e200/` (8.68%). The 11.1% run (`results/page_eval_v1_yolov2/`) is not committed.
- Box padding (`OCR_BOX_PAD_X`/`_Y`) did not help on the validation split (`results/pad_sweep_v2_val/summary.json`),
  so it stays off.

**How the 200-epoch detector was chosen.** It was selected on the validation split only, before the test pages
were run with it. The detector was retrained with `train_yolo.py --epochs 200 --patience 40` (it stopped at epoch
185) and kept because it beat the 100-epoch detector on the validation articles with the same TrOCR v2:
matched-line CER 8.17% against 10.22% (`results/yolo_e200_val/`, against the `padx0_pady0` row of the padding
sweep), and detector validation mAP50-95 0.760 against 0.744 (`results/yolo_v2_e200/metrics.json`). The test
result above was produced once, after that choice.

## TrOCR v1 results (test set, 641 lines, 6 held-out articles)

| System | Line CER |
|---|---|
| Tesseract (`ara`, `--psm 7`) | 64.31% |
| TrOCR v1 (`microsoft/trocr-base-stage1`, greedy decoding) | **3.78%** |

Training data: 3,173 train / 366 val / 641 test lines from 77 annotated pages.
Validation articles: 1950_11_015, 1950_12_005, 1950_12_008 (seed 42, 12%).

## Local training (v2, CUDA GPU)

Both scripts leave out the locked test articles from training and map Label Studio task 1 to 1950_11_002 page 0.
They need `pip install accelerate` on top of `requirements.txt`.

```bash
python ocr_training/train_yolo.py --export exports/<label_studio_export>.json
python ocr_training/train_trocr.py --export exports/<label_studio_export>.json
```

| Script | Defaults | Outputs |
|---|---|---|
| `train_yolo.py` | `yolov8s.pt`, imgsz 1280, 100 epochs, patience 20, batch 8 | `models/yolo/qalam_lines_v2.pt`, `results/yolo_v2/metrics.json` (validation articles) |
| `train_trocr.py` | v1 settings, with batch 4 x gradient accumulation 2 (effective batch 8, fits 8 GB) | `models/trocr_v2/`, `results/trocr_v2/` (`dataset_stats.json`, `log_history.json`, `test_results_greedy.json`) |

`train_trocr.py` crops from the 400 DPI pages in `jawi_dataset/dataset/<article>/pages/` (`--pages-base`) and stops
if any annotated page is missing, so no crop comes from a low-resolution preview. Re-running it resumes from the
last checkpoint in `models/trocr_v2/checkpoints/`. The test set is always decoded greedily (`num_beams=1`),
on GPU and CPU alike, unlike section 6 of the v1 notebook.

## Not in the repo (on Drive only)

Model weights (`best/`, `*.pt`), Label Studio exports, page images, and the prediction CSVs.
The prediction CSVs contain Qalam text, and this repository is public.
