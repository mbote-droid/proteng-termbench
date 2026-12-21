# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## Unreleased

### Added
- `agent_eval` records the model that actually answered each call
  (`served_models` in `summary.json`), warns when it differs from the requested
  name, and shows it in `--summarise`. Needed because the Gemini API answered
  `gemini-2.5-flash` with `gemini-3.5-flash-lite`.
- OpenAI-compatible provider (`openrouter`, `groq`, `openai-compatible`) for
  larger open models that do not fit on a laptop.
- Three stress-test tasks: `t07-crystal-lattice-contacts` (scale, skewed
  periodic cell), `t08-active-assay-campaign` (adaptive experiments with a
  budget, graded interactively) and `t09-dirty-plate-potency` (undisclosed data
  faults), each with a generator, grader, reference solution, wrong-method
  controls and Harbor files.
- `TaskPlugin.interactive` for tasks whose grader answers the submission between
  runs; the validation campaign handles them.

## 0.2.0 (2026-11-28)

DOI: [10.5281/zenodo.24634917](https://doi.org/10.5281/zenodo.24634917)

### Fixed
- CI installs the `agent` dependency group, so the t01 and t05 reference
  solutions run in the check, reproducibility and validation jobs.
- The test helper prints a crashed reference solution's stderr instead of
  failing later with `FileExistsError`.

### Added
- Contributing guide, security policy, code of conduct, issue and pull request
  templates, dev container.
- Docs site and a validation dashboard built from the recorded campaigns.
- `validation/report.py`, which refreshes the results table in the validation
  report.

### Initial content

- Six tasks (t01 model triage to t06 inhibitor mechanism) with generators,
  expert references and layered graders.
- Validation campaign, negative controls and naive baselines
  (`docs/VALIDATION_REPORT.md`).
- Agent evaluation harness for Ollama, Gemini and Anthropic models.
