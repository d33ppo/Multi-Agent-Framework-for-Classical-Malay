"""
One place for the LLM settings that decide what the agents produce, and the
provenance record written into every pipeline run.

- DEFAULT_MODEL is the OpenRouter model id used when OPENROUTER_MODEL is unset
  (llm_text_runtime.default_model reads the override). It is a versioned id, never
  a "~...-latest" alias, and scripts/eval_downstream.py refuses a live evaluation
  run with any other model.
- AGENT_TEMPERATURES holds the sampling temperature of every LLM call. All are 0
  so a rerun with the same model and input gives the same output as far as the
  provider allows.

run_provenance() records the model id, the temperatures, the git commit and a
SHA-256 of each agent's prompt template, so a stored result can be traced back
to the exact code and prompts that produced it.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parent

# google/gemini-2.5-flash was retired by Google (shutdown 16 Oct 2026) and returns 404 on
# OpenRouter. On 7 Dec 2026 OpenRouter's model list gave this id the canonical slug
# google/gemini-3.8-flash-20260902 (released 2 Sep 2026, no expiration date).
DEFAULT_MODEL = "google/gemini-3.8-flash"

AGENT_TEMPERATURES: dict[str, float] = {
    "translation": 0.0,
    "summary": 0.0,
    "knowledge": 0.0,
    "knowledge_repair": 0.0,  # the one repair call after invalid knowledge JSON
}

GIT_TIMEOUT_SECONDS = 5


def temperature(agent: str) -> float:
    return AGENT_TEMPERATURES[agent]


def prompt_sha256(system_prompt: str, user_prompt_template: str) -> str:
    """SHA-256 of a prompt template: the system prompt and the user prompt before the text is filled in."""
    payload = f"SYSTEM:\n{system_prompt}\n\nUSER:\n{user_prompt_template}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def prompt_hashes() -> dict[str, str]:
    """SHA-256 of each agent's prompt template, keyed like AGENT_TEMPERATURES."""
    import knowledge_agent
    import summary_agent
    import translation_agent

    return {
        "translation": prompt_sha256(translation_agent.SYSTEM_PROMPT, translation_agent.USER_PROMPT_TEMPLATE),
        "summary": prompt_sha256(summary_agent.SYSTEM_PROMPT, summary_agent.USER_PROMPT_TEMPLATE),
        "knowledge": prompt_sha256(knowledge_agent.SYSTEM_PROMPT, knowledge_agent.USER_PROMPT_TEMPLATE),
        "knowledge_repair": prompt_sha256(knowledge_agent.SYSTEM_PROMPT, knowledge_agent.REPAIR_PROMPT_TEMPLATE),
    }


def git_commit() -> dict[str, Any]:
    """The checked-out commit and whether tracked files differ from it. None when git is unavailable."""
    def git(*args: str) -> str | None:
        try:
            done = subprocess.run(
                ["git", *args], cwd=PROJECT_DIR, capture_output=True, text=True,
                timeout=GIT_TIMEOUT_SECONDS, check=True,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip()

    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=no") if commit else None
    return {"git_commit": commit, "git_dirty": bool(status) if status is not None else None}


def run_provenance(runtime) -> dict[str, Any]:
    """What produced a run: model, temperatures, code version and prompt hashes."""
    return {
        "model": getattr(runtime, "model", None),
        "mode": getattr(runtime, "mode", None),
        "temperature": dict(AGENT_TEMPERATURES),
        **git_commit(),
        "prompt_sha256": prompt_hashes(),
    }
