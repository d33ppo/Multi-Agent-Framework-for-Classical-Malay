# Archive: superseded diagrams

These two images are kept only as a record of an early design. They do not describe the system in this repository. Do not put them in the thesis, the slides or the viva.

| File | What is out of date |
|---|---|
| `data_flow.png` | Romanisation by an LLM through OpenRouter, a 0 to 100 quality score with a pass mark of 70 and a retry with an "enhanced Jawi glyph prompt", an Orchestrator Agent that routes by word count and skips the summary for short texts, and an OCR CER of about 15%. |
| `coordination_logic_error_handling.png` | The same LLM romanisation and orchestrator, a word-count router, "retry N times" policies, and a pipeline sequencer and watchdog that the code does not have. |

What the system does now: romanisation by Method A (`mesolitica/jawi-nanot5-small-malaysian-cased`, used as is) and Method B (reverse-lookup dictionary), the Inter-Method Agreement Gate at 0.80 that only flags for human review, a fixed LangChain chain (Translation, then Summarisation and Knowledge Extraction in parallel), and the Runtime Fault Handler around every stage. See `docs/SAD.md` and `docs/DEVIATIONS.md` (D5, D6, D13).

Moved here on 12 Dec 2026 from the repository root.
