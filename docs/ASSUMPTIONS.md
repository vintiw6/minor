# Assumptions & Engineering Decisions

Per the build instructions, decisions were made autonomously where the
requirements gave latitude, rather than pausing to ask. Recorded here.

## Data & features

- **Feature scale: 0/1/2 (Low/Medium/High)** for all four features, applied
  uniformly. See [FEATURE_DEFINITIONS.md](FEATURE_DEFINITIONS.md) for the
  full rationale and per-feature meaning.
- **`application` is excluded from the model's input features.** The model
  is trained only on `reversibility`, `third_party_visibility`, `stakes`,
  `ambiguity`. This is deliberate: the central research question (Section 17
  / synopsis Objective 2) is whether an app-agnostic boundary generalizes
  across apps, which would be undermined if the model could just memorize
  "if application == tasks, be more lenient." `application` is still used
  for grouping/splitting during evaluation. See
  `src/features/encoding.py` docstring.
- **50 hand-designed actions** (17 email / 17 calendar / 16 Google Tasks),
  within the 40–60 range requested. Each has a documented `reasoning`
  string justifying its feature values (`src/data/actions.py`).
- **Participant-aware train/test split** (`GroupShuffleSplit` on
  `participant_id`) is the default, per Section 14's leakage warning. A
  plain row-level split is used only as a fallback when no participant
  column exists, with a printed warning.

## Synthetic data generator

- Synthetic policy labels come from a **documented linear risk-score
  formula** (weighted sum of the four features, thresholds, per-archetype
  offset, Gaussian noise sd 0.3, 1% one-step label flip) rather than a black-box
  generator — see the module docstring in `src/data/synthetic.py` for the
  exact weights and thresholds and why they were chosen.
- **1000 synthetic participants**, split evenly across 8 archetypes (each with
  its own feature weights), plus an individual random offset and per-person
  weight jitter. Each participant has a simulated **person profile**: 5 scales ×
  3 Likert items (1-5), each item a noisy (sd 0.4) measurement of one latent
  trait. The profile measures the traits; it does not copy the label.
- **Lower noise is a choice, not a finding.** The response noise (0.3) and flip
  rate (1%) were lowered from 0.9 / 5% while building the personalized models.
  The headline metrics (~0.91-0.92 accuracy) depend on these settings, and real
  participants will be noisier. Re-measure on real data before quoting them.

## Models

- **Two models only**, as specified: multiclass Logistic Regression
  (`sklearn.linear_model.LogisticRegression`) and a shallow Decision Tree
  (`max_depth=4`, `min_samples_leaf=15`) to keep it interpretable and avoid
  overfitting on a modest dataset.
- **Confidence threshold default: 0.6** (`CONFIDENCE_THRESHOLD` in
  `.env.example` / `config/config.py`). Chosen as a reasonable
  "more-likely-than-not-plus-margin" bar for a 3-class problem (baseline
  random-guess confidence would be ~0.33); adjustable via environment
  variable without code changes.
- **Default model: Logistic Regression** (`DEFAULT_MODEL` env var), since
  it is the more directly interpretable of the two for the policy engine's
  plain-language explanations, though both are trained, saved, and
  comparable via the Streamlit "Model Explainability" page and
  `results/tables/model_comparison.csv`.

## Agent / planner

- The action planner (`src/agent/planner.py`) is **deterministic
  keyword/regex matching**, explicitly not an LLM, per Section 20's
  allowance. It is built behind a single `plan(request) -> list[AgentAction]`
  function so an LLM-based planner could be substituted later without
  touching the policy engine, feature estimator, or integrations.
- Clause splitting is a naive split on commas / " and " — documented as a
  known limitation in the module docstring rather than hidden.
- Novel-action feature estimation (`src/features/action_feature_estimator.py`)
  derives its base table directly from the hand-designed action catalog
  (averaged per `(application, action_type)`) so there is one source of
  truth, then applies small, explainable parameter-based adjustments
  (external party, large recipient list, draft-only, underspecified,
  explicit irreversibility hint).

## Integrations

- **Real mode uses Google for all three apps** (Gmail, Google Calendar,
  Google Tasks), which replaced Notion as the task tracker. Google Keep
  was considered but its API is only available to Google Workspace
  accounts. One OAuth sign-in (`python run.py google-auth`) covers all
  three; the token lives in `secrets/` (git-ignored).
- **Gmail is drafts-only.** Email is the least reversible action in the
  set, so even after the policy says AUTO_EXECUTE or the user confirms,
  the real integration saves a draft and the user presses Send.
- **Calendar invites aren't emailed** (`sendUpdates="none"`), and only
  attendees given as email addresses are added as guests.
- **Google Tasks has no priority/assignee fields**; those actions append a
  line to the task's notes instead of failing.
- Mock integrations persist their simulated mailbox/calendar/task-board
  state to small JSON files under `data/mock_state/` (gitignored is not
  applied — kept for demo reproducibility) so a Streamlit demo session's
  actions are visible/consistent across reruns.
- The integration factory (`src/integrations/factory.py`) always falls
  back to mock on any real-mode failure (missing credentials, API error at
  construction time) rather than crashing the app.

## Experiments

- Since no live user study has been run, the baseline-comparison
  experiment (Section 27) runs over the **held-out test split of the
  synthetic dataset** and labels every output "SIMULATION RESULTS." See
  [RESEARCH_INTEGRITY.md](RESEARCH_INTEGRITY.md) for the full data-
  provenance explanation and the documented cost model behind
  `simulated_trust_score` / `simulated_time_cost_seconds`.

## Tooling

- Python 3.10, a project-local `.venv`, and `requirements.txt` (no
  Poetry/pipenv) — keeps the setup a single `pip install -r
  requirements.txt` away from working, appropriate for a course project.
- `pytest` over `unittest` for the test suite (Section 33), with a shared
  `tests/conftest.py` fixture that trains small models into a `tmp_path`
  so tests never depend on `models/` already being populated from a prior
  `python run.py train` run.

## Request understanding (Gemini planner)

- **Gemini interprets, the learned policy decides.** The LLM only maps a
  request to catalogued actions and fills in parameters plus the same three
  risk flags the keyword planner sets (external / under-specified /
  irreversible). Feature estimation and the AUTO / NOTIFY / ASK decision are
  unchanged, so the research model remains the thing being evaluated.
- **Constrained output.** `action_type` is an enum of the catalog's 29 types;
  invalid items are dropped and an empty/failed answer falls back to the
  keyword planner, so the agent never silently does nothing.
- **Reproducibility.** Experiments should run with `PLANNER=keyword`; the
  Gemini planner is for the interactive demo. Temperature is 0.
- **Privacy.** With a key set, typed requests are sent to Google's Gemini API.
