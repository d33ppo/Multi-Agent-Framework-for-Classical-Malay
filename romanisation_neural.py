"""
Method A romanisation: pretrained neural Jawi -> Rumi transliteration model.

Model: mesolitica/jawi-nanot5-small-malaysian-cased (T5, ~358MB). Reported by
Malaya as chrF2++ 98.01 Jawi->Rumi on a 10k held-out set of modern Jawi.
The model is used as-is; this project does not fine-tune it.

The model is loaded with `transformers` directly using the same input prefix
as Malaya's `malaya.jawi.huggingface(...).generate(..., to_lang='rumi')`,
which avoids adding the full `malaya` package as a dependency.
Inference runs locally: manuscript text is not sent to any external service.
The first run downloads the model weights from HuggingFace.
"""

from __future__ import annotations

import os
import threading

DEFAULT_NEURAL_MODEL = "mesolitica/jawi-nanot5-small-malaysian-cased"
MALAYA_PREFIX = "terjemah ke Rumi: "  # matches malaya.torch_model.huggingface.Translation
MAX_NEW_TOKENS = 256
BATCH_SIZE = 16
# Output budget per batch: Rumi needs at most about twice the Jawi tokens (vowels are
# written out). Without this cap the model can repeat itself up to MAX_NEW_TOKENS on Qalam
# lines (seen on 54 of 1,303 evaluation rows). Decoding settings only; the model is unchanged.
OUTPUT_TOKEN_RATIO = 2.0
OUTPUT_TOKEN_MARGIN = 8
# On by default: Qalam (pre-1986) Jawi and the OCR labels write p as fa (ف), while the model
# was trained on modern Jawi (pa ڤ), so ف is rewritten to ڤ before Method A. This cut Method A
# CER on validation from 30.7% to 26.8%. Arabic loanwords with a real f are then read as p.
# Set JAWI_NEURAL_FA_TO_PA=0 to turn it off.
FA, PA = "\u0641", "\u06a4"


def max_new_tokens_for(input_lengths: list[int]) -> int:
    """Output token budget for one batch, from its longest input (prefix included)."""
    longest = max(input_lengths, default=0)
    return max(1, min(MAX_NEW_TOKENS, int(longest * OUTPUT_TOKEN_RATIO) + OUTPUT_TOKEN_MARGIN))


def prepare_line(line: str, fa_to_pa: bool = False) -> str:
    return line.replace(FA, PA) if fa_to_pa else line


class NeuralRomaniser:
    """Lazy wrapper around the nanot5 model. Romanises one line at a time."""

    def __init__(self, model_name: str | None = None, device: str | None = None):
        self.model_name = model_name or os.environ.get("JAWI_NEURAL_MODEL", DEFAULT_NEURAL_MODEL)
        self.device = device
        self.fa_to_pa = os.environ.get("JAWI_NEURAL_FA_TO_PA", "1") != "0"
        self._tokenizer = None
        self._model = None
        self._lock = threading.Lock()

    def _load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name).to(self.device)
            self._model.eval()

    def romanise(self, jawi_text: str) -> str:
        """Romanise Jawi text, keeping the original line breaks."""
        lines = jawi_text.splitlines()
        non_empty = [line.strip() for line in lines if line.strip()]
        if not non_empty:
            return ""

        romanised: list[str] = []
        for start in range(0, len(non_empty), BATCH_SIZE):
            romanised.extend(self._generate(non_empty[start : start + BATCH_SIZE]))
        outputs = iter(romanised)
        return "\n".join(next(outputs) if line.strip() else "" for line in lines)

    def _generate(self, lines: list[str]) -> list[str]:
        self._load()
        import torch

        inputs = self._tokenizer(
            [f"{MALAYA_PREFIX}{prepare_line(line, self.fa_to_pa)}" for line in lines],
            return_tensors="pt",
            padding=True,
        ).to(self.device)
        inputs.pop("token_type_ids", None)
        budget = max_new_tokens_for(inputs["attention_mask"].sum(dim=1).tolist())
        with torch.no_grad():
            generated = self._model.generate(**inputs, max_new_tokens=budget, num_beams=1)
        return [text.strip() for text in self._tokenizer.batch_decode(generated, skip_special_tokens=True)]
