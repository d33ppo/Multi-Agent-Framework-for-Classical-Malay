"""Decoding settings of Method A. No model is loaded."""

import unittest
from unittest import mock

import romanisation_neural as rn


class OutputBudgetTests(unittest.TestCase):
    def test_budget_scales_with_the_longest_input_and_is_capped(self):
        self.assertEqual(rn.max_new_tokens_for([10, 20]), 48)  # 20 * 2 + 8
        self.assertEqual(rn.max_new_tokens_for([500]), rn.MAX_NEW_TOKENS)
        self.assertEqual(rn.max_new_tokens_for([]), 8)


class FaToPaTests(unittest.TestCase):
    def test_prepare_line_rewrites_fa_only_when_asked(self):
        line = "فد"  # فد
        self.assertEqual(rn.prepare_line(line), line)
        self.assertEqual(rn.prepare_line(line, fa_to_pa=True), "ڤد")

    def test_env_flag(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertTrue(rn.NeuralRomaniser().fa_to_pa)  # on by default
        with mock.patch.dict("os.environ", {"JAWI_NEURAL_FA_TO_PA": "0"}):
            self.assertFalse(rn.NeuralRomaniser().fa_to_pa)


if __name__ == "__main__":
    unittest.main()
