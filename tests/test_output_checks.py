"""
Tests for the output checks (FR06 translation, FR07 summary, grounding), how the
pipeline, upload runs and the streaming route report them, and the run provenance
(model, temperature 0, git commit, prompt hashes).

OpenRouter is faked (tests/support.py); nothing here touches the network.
"""

import hashlib
import json
import os
import subprocess
import unittest
from pathlib import Path
from unittest import mock

import knowledge_agent
import llm_config
import output_checks as oc
import summary_agent
import translation_agent
from llm_text_runtime import LLMTextRuntime
from pipeline_runner import iter_agent_pipeline, run_pipeline
from tests.support import (
    FAKE_SUMMARY,
    FAKE_TRANSLATION,
    LIVE,
    EnvTestCase,
    TempDirTestCase,
    FakeNeural,
    FakeResponse,
    fake_openrouter,
    make_dictionary,
    make_pdf,
)
from tests.test_upload_jobs import PAGE_1, PAGE_2, UploadTestCase

SOURCE = "ibu pada masa dahulu sangat dihormati oleh orang kampung"
MALAY = "Ibu pada masa dahulu sangat dihormati oleh semua orang di kampung itu."
ENGLISH = "The mother was respected by all the people in the village in the past."


def codes(result):
    return [flag["code"] for flag in result["flags"]]


class TranslationCheckTests(unittest.TestCase):
    def test_malay_translation_of_similar_length_passes(self):
        result = oc.check_translation(MALAY, SOURCE)
        self.assertEqual((result["status"], result["flags"]), ("passed", []))
        self.assertGreaterEqual(result["metrics"]["malay_word_share"], oc.MIN_MALAY_WORD_SHARE)

    def test_english_output_is_flagged_as_not_malay(self):
        self.assertEqual(codes(oc.check_translation(ENGLISH, SOURCE)), ["language"])

    def test_untranslated_jawi_is_flagged_as_not_malay(self):
        jawi = "ايبو ڤد ماس دهولو سڠت دحرمتي اوليه اورڠ كمڤوڠ"
        result = oc.check_translation(jawi, "ايبو ڤد ماس دهولو سڠت دحرمتي اوليه اورڠ كمڤوڠ")
        self.assertEqual(codes(result), ["language"])
        self.assertEqual(result["flags"][0]["arabic_script_share"], 1.0)

    def test_empty_translation_is_flagged(self):
        self.assertEqual(codes(oc.check_translation("  \n ", SOURCE)), ["empty"])

    def test_length_ratio_bounds_are_inclusive(self):
        source = "a" * 100
        for length, flagged in ((49, True), (50, False), (200, False), (201, True)):
            with self.subTest(length=length):
                text = ("dan " * 60)[:length]
                result = oc.check_translation(text, source)
                self.assertEqual("length_ratio" in codes(result), flagged)

    def test_length_is_counted_after_collapsing_whitespace(self):
        result = oc.check_translation("dan  yang\n\n ini", "dan yang ini")
        self.assertEqual(result["metrics"]["length_ratio"], 1.0)


class SummaryCheckTests(unittest.TestCase):
    TRANSLATION = MALAY * 4  # 284 characters, so 40% is 113.6

    def test_three_to_five_short_sentences_pass(self):
        for summary in ("Ibu dihormati. Ia baik. Ia mulia.", "Satu. Dua. Tiga. Empat. Lima."):
            with self.subTest(summary=summary):
                self.assertEqual(oc.check_summary(summary, self.TRANSLATION)["flags"], [])

    def test_too_few_or_too_many_sentences_are_flagged(self):
        for summary, count in (("Ibu dihormati.", 1), ("Satu. Dua.", 2), ("A1. B2. C3. D4. E5. F6.", 6)):
            with self.subTest(count=count):
                result = oc.check_summary(summary, self.TRANSLATION)
                self.assertEqual(codes(result), ["sentence_count"])
                self.assertEqual(result["flags"][0]["sentences"], count)

    def test_abbreviations_and_initials_do_not_end_a_sentence(self):
        sentences = oc.split_sentences("Dr. Burhanuddin tiba. A. Samad Ismail menulis! Ia penting? Ya")
        self.assertEqual(sentences, ["Dr. Burhanuddin tiba.", "A. Samad Ismail menulis!", "Ia penting?", "Ya"])
        self.assertEqual(oc.split_sentences("Harganya 1.50 ringgit. Murah."), ["Harganya 1.50 ringgit.", "Murah."])

    def test_summary_longer_than_40_percent_is_flagged(self):
        translation = "x" * 100
        self.assertEqual(oc.check_summary("Aaaa. Bbbb. " + "c" * 27 + ".", translation)["flags"], [])  # 40 chars
        result = oc.check_summary("Aaaa. Bbbb. " + "c" * 28 + ".", translation)  # 41 chars
        self.assertEqual(codes(result), ["length_ratio"])
        self.assertEqual(result["flags"][0]["ratio"], 0.41)

    def test_empty_summary_is_flagged(self):
        self.assertEqual(codes(oc.check_summary("", self.TRANSLATION)), ["empty"])


class GroundingCheckTests(unittest.TestCase):
    TRANSLATION = ("Pada tahun 1950, Dr. Burhanuddin bin Haji Ali pergi ke Kaherah, Mesir. "
                   "Beliau bertemu TUNKU ABDUL RAHMAN di Universiti Al-Azhar.")

    def test_grounded_summary_passes(self):
        summary = ("Menurut teks, Dr. Burhanuddin bin Haji Ali ke Kaherah pada 1950. "
                   "Beliau bertemu Tunku Abdul Rahman. Mereka di Universiti Al-Azhar.")
        result = oc.check_grounding(summary, self.TRANSLATION)
        self.assertEqual(result["flags"], [], result)
        self.assertEqual(result["metrics"]["numbers_checked"], 1)

    def test_numbers_missing_from_the_translation_are_listed(self):
        result = oc.check_grounding("Peristiwa pada 1951 dan 1950. Ada 195 orang.", self.TRANSLATION)
        self.assertEqual(result["flags"][0]["code"], "ungrounded_numbers")
        self.assertEqual(result["flags"][0]["items"], ["1951", "195"])  # 195 is not matched inside 1950

    def test_names_missing_from_the_translation_are_listed(self):
        result = oc.check_grounding("Burhanuddin bertemu Sukarno di Jakarta, Mesir.", self.TRANSLATION)
        self.assertEqual(result["flags"][0]["code"], "ungrounded_names")
        self.assertEqual(result["flags"][0]["items"], ["Sukarno", "Jakarta"])

    def test_name_extraction_rules(self):
        names = oc.summary_names(
            "Menurut Tunku Abdul Rahman, Mesir dan Kaherah penting. Dr. Burhanuddin bin Haji Ali datang. "
            "Artikel ini ditulis. Guru-guru di Universiti Al Azhar mengajar. Ringkasan: Teks ini lama."
        )
        # Sentence starters ("Menurut", "Artikel"), common Malay words in first position ("Guru-guru")
        # and titles ("Dr.") are dropped, commas split names, "bin" joins a name, and lowercase "di" does not.
        self.assertEqual(names, ["Tunku Abdul Rahman", "Mesir", "Kaherah", "Burhanuddin bin Haji Ali",
                                 "Universiti Al Azhar"])

    def test_common_sentence_initial_word_absent_from_the_translation_is_not_a_name(self):
        # "Walaupun" was flagged as an ungrounded name in the 8 Dec 2026 demo check.
        result = oc.check_grounding("Walaupun hidup moden, beliau bertudung. Pertemuan itu penting.",
                                    "Beliau tidak pernah menanggalkan tudung sekalipun hidup moden.")
        self.assertEqual(result["flags"], [], result)

    def test_uncommon_sentence_initial_word_absent_from_the_translation_is_a_name(self):
        result = oc.check_grounding("Fatmawati bertudung. Ia berlaku.", "Ibu Fatmah bertudung.")
        self.assertEqual(result["flags"][0]["items"], ["Fatmawati"])

    def test_common_word_capitalised_mid_sentence_is_still_a_name(self):
        # Known limitation, narrowed: a common word that starts a sentence is checked only when the
        # summary also capitalises it mid-sentence ("Selangor" here); otherwise it counts as ordinary.
        self.assertIn("Selangor", oc.summary_names("Selangor maju. Beliau ke Selangor semalam."))
        self.assertNotIn("Selangor", oc.summary_names("Selangor maju. Beliau gembira."))

    def test_sentence_initial_common_word_is_grounded_case_insensitively(self):
        result = oc.check_grounding("Pertemuan itu penting. Beliau gembira.", "pertemuan itu berlaku dan beliau gembira")
        self.assertEqual(result["flags"], [])


class EntitySourceCheckTests(unittest.TestCase):
    # Method B left one word in Jawi; Method A rendered it differently. Both count as source.
    METHOD_B = "gambar bakar nu bu bafai ⦅طمبه⦆ sukarno isteri presiden sukarno di jakarta ahli muhammadiah"
    METHOD_A = "gambar bakar nu bu bafa tambah sukarno"

    def test_a_name_the_agents_filled_in_is_listed_for_review(self):
        knowledge = {"people": ["Ibu Fatmawati Sukarno", "Presiden Sukarno"], "places": ["Jakarta", "Indonesia"],
                     "organizations": ["Muhammadiyah"], "dates": ["1950"]}
        result = oc.check_entity_sources(knowledge, [self.METHOD_B, self.METHOD_A])
        self.assertEqual(result["status"], "advisory")
        self.assertEqual(result["advisories"][0]["items"], ["Ibu Fatmawati Sukarno"])
        # Spelling modernised by the agents (muhammadiah -> Muhammadiyah) still matches; common
        # words such as "Ibu", "Presiden" and "Indonesia" are not checked.
        self.assertEqual(result["metrics"], {"entities_checked": 4, "unverified": 1})
        self.assertEqual(result["flags"], [])

    def test_advisory_never_counts_as_a_flag(self):
        checks = oc.run_output_checks(source="ibu pada ibu pada ibu pada ibu pada ibu pada",
                                      translation=FAKE_TRANSLATION, summary=FAKE_SUMMARY,
                                      knowledge={"people": ["Fatmawati"]}, other_sources=("",))
        self.assertEqual(checks["entity_sources"]["status"], "advisory")
        self.assertEqual((checks["flag_count"], checks["needs_review"]), (0, False))
        self.assertNotIn("entity_sources", oc.flagged_stages(checks))

    def test_no_knowledge_skips_the_check(self):
        self.assertEqual(oc.check_entity_sources("not json", [self.METHOD_B])["status"], "skipped")
        self.assertNotIn("entity_sources", oc.run_output_checks(source=SOURCE, translation=MALAY, summary=""))


class RunOutputChecksTests(unittest.TestCase):
    def test_clean_outputs_need_no_review(self):
        checks = oc.run_output_checks(source="ibu pada ibu pada ibu pada ibu pada ibu pada",
                                      translation=FAKE_TRANSLATION, summary=FAKE_SUMMARY)
        self.assertEqual((checks["flag_count"], checks["needs_review"]), (0, False))
        self.assertEqual({checks[s]["status"] for s in ("translation", "summary", "grounding")}, {"passed"})

    def test_any_flag_sets_needs_review_and_flags_stay_per_stage(self):
        checks = oc.run_output_checks(source=SOURCE, translation=ENGLISH, summary="Sukarno datang.")
        self.assertTrue(checks["needs_review"])
        self.assertEqual(codes(checks["translation"]), ["language"])
        self.assertIn("sentence_count", codes(checks["summary"]))
        self.assertEqual(checks["grounding"]["flags"][0]["items"], ["Sukarno"])
        self.assertEqual(oc.flagged_stages(checks), ["translation", "summary", "grounding"])
        self.assertEqual(checks["flag_count"], sum(len(checks[s]["flags"]) for s in ("translation", "summary", "grounding")))

    def test_skipped_summary_is_not_flagged(self):
        checks = oc.run_output_checks(source=SOURCE, translation=MALAY, summary="", summary_skipped=True)
        self.assertEqual((checks["summary"]["status"], checks["grounding"]["status"]), ("skipped", "skipped"))
        self.assertFalse(checks["needs_review"])

    def test_a_crash_in_the_checks_becomes_a_review_flag(self):
        with mock.patch.object(oc, "check_translation", side_effect=ValueError("boom")):
            checks = oc.safe_output_checks(source=SOURCE, translation=MALAY, summary="")
        self.assertEqual(checks, {"error": "ValueError: boom", "flag_count": 1, "needs_review": True})


class ProvenanceTests(EnvTestCase):
    def test_every_agent_temperature_is_zero(self):
        self.assertEqual(llm_config.AGENT_TEMPERATURES,
                         {"translation": 0.0, "summary": 0.0, "knowledge": 0.0, "knowledge_repair": 0.0})

    def test_prompt_hash_is_sha256_of_the_template(self):
        expected = hashlib.sha256(
            f"SYSTEM:\n{translation_agent.SYSTEM_PROMPT}\n\nUSER:\n{translation_agent.USER_PROMPT_TEMPLATE}".encode()
        ).hexdigest()
        hashes = llm_config.prompt_hashes()
        self.assertEqual(hashes["translation"], expected)
        self.assertEqual(len(set(hashes.values())), 4)
        with mock.patch.object(summary_agent, "SYSTEM_PROMPT", summary_agent.SYSTEM_PROMPT + " "):
            self.assertNotEqual(llm_config.prompt_hashes()["summary"], hashes["summary"])

    def test_prompt_wording_is_unchanged(self):
        self.assertEqual(translation_agent.USER_PROMPT_TEMPLATE.format(text="X"),
                         "Terjemahkan teks Melayu Klasik Rumi ini ke Bahasa Melayu moden:\n\nX")
        self.assertEqual(summary_agent.USER_PROMPT_TEMPLATE.format(text="X"),
                         "Ringkaskan teks Bahasa Melayu moden berikut dalam 3-5 ayat:\n\nX")
        self.assertEqual(knowledge_agent.USER_PROMPT_TEMPLATE.format(text="X"),
                         "Ekstrak pengetahuan berstruktur daripada teks ini:\n\nX")
        self.assertTrue(knowledge_agent._repair_prompt("{bad}", "p").startswith("Your previous answer could not be used.\nProblem: p"))

    def test_git_commit_is_recorded_and_missing_git_gives_none(self):
        info = llm_config.git_commit()
        self.assertRegex(info["git_commit"] or "", r"^[0-9a-f]{40}$")
        with mock.patch("subprocess.run", side_effect=OSError("no git")):
            self.assertEqual(llm_config.git_commit(), {"git_commit": None, "git_dirty": None})
        with mock.patch("subprocess.run", side_effect=subprocess.TimeoutExpired("git", 5)):
            self.assertIsNone(llm_config.git_commit()["git_commit"])


def run_final(runtime, **kwargs):
    return list(iter_agent_pipeline("ايبو ڤد", runtime, neural=FakeNeural(), dictionary=make_dictionary(), **kwargs))


class PipelineChecksTests(EnvTestCase):
    def setUp(self):
        super().setUp()
        os.environ.update(LIVE)

    def test_live_calls_send_temperature_zero_and_the_result_records_provenance(self):
        self.answer_with(fake_openrouter)
        events = run_final(LLMTextRuntime(model="vendor/model"))
        temperatures = {call.kwargs["json"]["temperature"] for call in self.post.call_args_list}
        self.assertEqual(temperatures, {0.0})

        final = events[-1]
        provenance = final["provenance"]
        self.assertEqual((provenance["model"], provenance["mode"]), ("vendor/model", "live"))
        self.assertEqual(provenance["temperature"], llm_config.AGENT_TEMPERATURES)
        self.assertEqual(provenance["prompt_sha256"], llm_config.prompt_hashes())
        self.assertIn("git_commit", provenance)

    def test_pipeline_runs_the_advisory_entity_check_on_both_romanisations(self):
        self.answer_with(fake_openrouter)
        final = run_final(LLMTextRuntime(model="vendor/model"))[-1]
        entity = final["output_checks"]["entity_sources"]
        self.assertIn(entity["status"], ("passed", "advisory", "skipped"))
        self.assertEqual(final["output_checks"]["flag_count"],
                         sum(len(final["output_checks"][s]["flags"]) for s in ("translation", "summary", "grounding")))

    def test_knowledge_repair_call_also_uses_temperature_zero(self):
        def bad_then_good(url, **kwargs):
            system = kwargs["json"]["messages"][0]["content"]
            user = kwargs["json"]["messages"][1]["content"]
            if "extract structured knowledge" in system and "could not be used" not in user:
                return FakeResponse("not json")
            return fake_openrouter(url, **kwargs)

        self.answer_with(bad_then_good)
        run_final(LLMTextRuntime())
        self.assertEqual(self.post.call_count, 4)
        self.assertEqual({call.kwargs["json"]["temperature"] for call in self.post.call_args_list}, {0.0})

    def test_flags_set_needs_human_review_without_stopping_the_pipeline(self):
        def one_sentence_summary(url, **kwargs):
            if kwargs["json"]["messages"][0]["content"].startswith("You summarise"):  # not the translator's "Do not summarise"
                return FakeResponse("Sukarno datang.")
            return fake_openrouter(url, **kwargs)

        self.answer_with(one_sentence_summary)
        events = run_final(LLMTextRuntime())
        checks_event, final = events[-2], events[-1]
        self.assertEqual(checks_event["type"], "output_checks_done")
        self.assertEqual(final["summary"], "Sukarno datang.")  # the output itself is untouched
        self.assertEqual(final["incomplete_stages"], [])
        checks = final["output_checks"]
        self.assertIn("sentence_count", codes(checks["summary"]))
        self.assertEqual(checks["grounding"]["flags"][0]["items"], ["Sukarno"])
        self.assertTrue(final["needs_human_review"])

    def test_a_crash_in_the_checks_does_not_stop_the_pipeline(self):
        self.answer_with(fake_openrouter)
        with mock.patch.object(oc, "run_output_checks", side_effect=RuntimeError("bad check")):
            final = run_final(LLMTextRuntime())[-1]
        self.assertEqual(final["output_checks"]["error"], "RuntimeError: bad check")
        self.assertTrue(final["needs_human_review"])
        self.assertEqual(final["translation"], FAKE_TRANSLATION)


class CliResultTests(TempDirTestCase):
    def test_cli_result_file_has_checks_and_provenance(self):
        source = self.tmp / "input.txt"
        source.write_text("ايبو ڤد ايبو ڤد ايبو ڤد ايبو ڤد ايبو ڤد", encoding="utf-8")
        artifacts = run_pipeline(str(source), provider="mock", output_dir=self.tmp / "out",
                                 neural=FakeNeural(), dictionary=make_dictionary())
        result = json.loads(Path(artifacts["json_path"]).read_text(encoding="utf-8"))
        self.assertTrue(result["output_checks"]["needs_review"])  # mock text is not a real translation
        self.assertTrue(result["needs_human_review"])
        self.assertEqual(result["provenance"]["model"], "mock")
        self.assertEqual(result["provenance"]["temperature"], llm_config.AGENT_TEMPERATURES)
        self.assertIn("## Output Checks", Path(artifacts["markdown_path"]).read_text(encoding="utf-8"))


class UploadRunChecksTests(UploadTestCase):
    def test_output_flags_give_needs_review_and_are_stored_on_the_run(self):
        def english_translation(url, **kwargs):
            if "translator" in kwargs["json"]["messages"][0]["content"]:
                return FakeResponse("The mother was respected by the people of the village long ago.")
            return fake_openrouter(url, **kwargs)

        self.answer_with(english_translation)
        self.write_fixture("article_1.txt", PAGE_1)
        self.write_fixture("article_2.txt", PAGE_2)
        response = self.upload(make_pdf(pages=2))
        run = self.finished_run(response)

        self.assertEqual((run["status"], run["incomplete_stages"]), ("needs_review", []))
        self.assertTrue(run["needs_human_review"])
        self.assertEqual(run["stages"]["agreement_gate"]["gate_status"], "passed")
        self.assertEqual(codes(run["output_checks"]["translation"]), ["language"])
        self.assertEqual(run["provenance"]["temperature"], llm_config.AGENT_TEMPERATURES)

        events = self.stream(response.json()["events_url"])
        types = [event["type"] for event in events]
        self.assertLess(types.index("output_checks_done"), types.index("pipeline_done"))
        done = events[-1]
        self.assertEqual((done["status"], done["output_checks"]["needs_review"]), ("needs_review", True))
        self.assertIn("prompt_sha256", done["provenance"])

    def test_clean_run_records_passed_checks(self):
        self.write_fixture("article_1.txt", PAGE_1)
        self.write_fixture("article_2.txt", PAGE_2)
        run = self.finished_run(self.upload(make_pdf(pages=2)))
        self.assertEqual(run["status"], "completed")
        self.assertEqual(run["output_checks"]["flag_count"], 0)

    def test_streaming_route_reports_checks_and_provenance(self):
        response = self.client.post("/api/pipeline/run", json={"jawi_text": f"{PAGE_1} {PAGE_2}"})
        events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
        checks = next(event for event in events if event["type"] == "output_checks_done")
        done = events[-1]
        self.assertEqual(done["type"], "pipeline_done")
        self.assertEqual(done["output_checks"], {k: v for k, v in checks.items() if k != "type"})
        self.assertFalse(done["needs_human_review"])
        self.assertEqual(done["provenance"]["model"], done["model"])


if __name__ == "__main__":
    unittest.main()
