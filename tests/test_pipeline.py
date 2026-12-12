import os
import shutil
import tempfile
import unittest
from pathlib import Path

from llm_text_runtime import (
    LLMTextRuntime,
    _extract_openai_compatible_text,
    _get_int_env,
    _load_env_file,
)
from ocr_input_adapter import load_ocr_input
from pipeline_runner import run_pipeline
from jawi_dictionary import JawiRumiDictionary
from romanisation_agent import MockNeuralRomaniser, run_romanisation_agent


ROOT = Path(__file__).resolve().parent.parent

# Small synthetic inputs in the formats the loader accepts. The real samples live under
# data/, which is gitignored, so the tests write these to a temporary folder instead and
# run on a clean clone. The text is a generic Jawi phrase, not Majalah Qalam text.
QWEN_SAMPLE = "=== Jawi LLM-OCR Result (Qwen) ===\n\nحکايت ملايو\nدان چريتا لاما\n"
TESSERACT_OUTPUT = (
    "=== Jawi OCR Result ===\n\n"
    "حکايت ملايو\n\n"
    "=== Metadata ===\n"
    "Language     : ara\n"
    "Confidence   : 41.5%\n"
)


def write_fixture(folder: Path, name: str, text: str) -> Path:
    path = folder / name
    path.write_text(text, encoding="utf-8")
    return path


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.qwen_sample = write_fixture(self.tmp, "good_qwen_sample.txt", QWEN_SAMPLE)

    def test_get_int_env_reads_first_valid_positive_value(self):
        os.environ["PIPELINE_TEST_INT_A"] = "invalid"
        os.environ["PIPELINE_TEST_INT_B"] = "3000"
        try:
            self.assertEqual(_get_int_env("PIPELINE_TEST_INT_A", "PIPELINE_TEST_INT_B"), 3000)
        finally:
            os.environ.pop("PIPELINE_TEST_INT_A", None)
            os.environ.pop("PIPELINE_TEST_INT_B", None)

    def test_extract_openai_compatible_text_from_string(self):
        data = {
            "model": "demo-model",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": "  hello world  "},
                }
            ],
        }
        self.assertEqual(_extract_openai_compatible_text(data), "hello world")

    def test_extract_openai_compatible_text_from_content_parts(self):
        data = {
            "model": "demo-model",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": [
                            {"type": "output_text", "text": "first line"},
                            {"type": "output_text", "text": "second line"},
                        ]
                    },
                }
            ],
        }
        self.assertEqual(
            _extract_openai_compatible_text(data),
            "first line\nsecond line",
        )

    def test_extract_openai_compatible_text_length_error_is_actionable(self):
        data = {
            "model": "demo-model",
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {"content": None},
                }
            ],
        }
        with self.assertRaises(RuntimeError) as ctx:
            _extract_openai_compatible_text(data)
        self.assertIn("max_tokens", str(ctx.exception))

    def test_load_env_file_fallback(self):
        env_name = "PIPELINE_TEST_ENV_FALLBACK"
        os.environ.pop(env_name, None)

        temp_dir = ROOT / "output" / "test_env_loader_temp"
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        temp_dir.mkdir(parents=True, exist_ok=True)
        try:
            env_path = temp_dir / ".env"
            env_path.write_text(f"{env_name}=fallback-ok\n", encoding="utf-8")
            _load_env_file(env_path)
        finally:
            if temp_dir.exists():
                shutil.rmtree(temp_dir)

        self.assertEqual(os.environ.get(env_name), "fallback-ok")
        os.environ.pop(env_name, None)

    def test_load_plain_text_fixture(self):
        record = load_ocr_input(str(self.qwen_sample))
        self.assertEqual(record.ocr_provider, "qwen-fixture")
        self.assertIn("حکايت", record.ocr_jawi_text)

    def test_parse_saved_ocr_output(self):
        saved = write_fixture(self.tmp, "jawi_ocr_output-4.txt", TESSERACT_OUTPUT)
        record = load_ocr_input(str(saved))
        self.assertEqual(record.ocr_provider, "tesseract")
        self.assertEqual(record.metadata["confidence"], "41.5%")
        self.assertEqual(record.ocr_jawi_text, "حکايت ملايو")

    def test_mock_romanisation(self):
        outcome = run_romanisation_agent(
            "حکايت",
            neural=MockNeuralRomaniser(),
            dictionary=JawiRumiDictionary({"حكايت": {"hikayat": 10}}),
        )
        self.assertEqual(outcome.text, "hikayat")  # Method B is the primary output
        self.assertIn("MOCK", outcome.method_a.output)

    def test_mock_pipeline_generates_artifacts(self):
        artifacts = run_pipeline(
            str(self.qwen_sample),
            provider="mock",
            output_dir=str(self.tmp / "output"),
            dictionary=JawiRumiDictionary({}),
        )
        json_path = Path(artifacts["json_path"])
        md_path = Path(artifacts["markdown_path"])
        self.assertTrue(json_path.exists())
        self.assertTrue(md_path.exists())
        self.assertTrue((json_path.parent / "02b_romanized_method_b.txt").exists())
        self.assertIn("Inter-Method Agreement Gate", md_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
