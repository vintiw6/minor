# Cross-App Task Delegation Boundaries

**Understanding and Modelling User Preferences for Agentic Task Automation
Across Applications**

B.Tech (Hons.) VII Semester Minor Project — CSVTU Bhilai, Dept. of CSE
Vinayak Tiwari (CC7524) · Aditya Verma (CC7481) · Guide: Mrs. Divya Shukla

---

## 1. Project Overview

Agentic AI assistants increasingly act across email, calendars, and task
trackers on a user's behalf. This project studies, empirically, where users
draw the line between actions they're comfortable delegating to an agent and
actions they want to review first — and builds a working cross-app agent
that applies the learned boundary.

It has two halves, kept visible throughout the codebase:

- **Research contribution** — a labeled dataset, an interpretable ML model
  of the delegation boundary, and cross-app generalization analysis
  (`src/data/`, `src/evaluation/`, `notebooks/`).
- **Engineering contribution** — a working cross-app agent that plans
  multi-step requests and applies the learned policy against real (Notion)
  and mock (email, calendar) integrations (`src/agent/`,
  `src/integrations/`, `src/policy/`, `app/`).

## 2. Research Question

Do four interpretable action features — **reversibility**, **third-party
visibility**, **stakes**, and **ambiguity** — predict whether a user wants
an action auto-executed, executed-with-notification, or held for
confirmation? And does that boundary generalize across email, calendar, and
a task tracker, or is it app-specific?

See the full synopsis in the repo root PDF for the complete problem
statement, literature review, and methodology.

## 3. Architecture

```text
Preference elicitation → Dataset creation → EDA → ML training →
Model comparison → Policy engine → Cross-app agent →
Application integrations → Baseline comparison → Evaluation →
Design-rule extraction
```

```text
cross-app-delegation/
├── app/                 Streamlit UI (Dashboard, Preference Study, Agent,
│                         Experiments, Model Explainability)
├── src/
│   ├── data/             schema, action catalog, synthetic generator,
│   │                     validation, loaders (real + synthetic)
│   ├── features/         feature encoding for ML + heuristic feature
│   │                     estimation for novel agent-planned actions
│   ├── models/            training + train/test splitting
│   ├── evaluation/        metrics, model comparison, interpretability,
│   │                     cross-app generalization, EDA, design rules
│   ├── policy/            the policy engine + safety fallback
│   ├── agent/              action representation, rule-based planner,
│   │                     orchestrator
│   ├── integrations/       BaseIntegration hierarchy, mock email/calendar/
│   │                     notion, real Notion, factory (mock<->real switch)
│   └── experiments/        baseline policies + simulation framework
├── notebooks/            thin notebooks that import & call the src/ modules
├── data/{raw,processed,synthetic}/
├── models/               trained model .joblib + .meta.json
├── results/{figures,tables,metrics,model,rules,reports}/
├── tests/                pytest suite
├── config/               central Settings (env-driven)
├── docs/                 feature definitions, assumptions, Notion setup,
│                         research-integrity notes
├── run.py                unified CLI for the whole pipeline
└── .env.example
```

Design principle: **DATA / ML / POLICY / AGENT / INTEGRATIONS / UI /
EVALUATION are separated.** The ML pipeline never imports anything
application-specific; the agent never talks to a mock/real API directly,
only through `BaseIntegration`; the policy engine only ever loads an
already-trained model, it never re-implements decision logic.

## 4. Dataset

- **50 hand-designed actions** (17 email / 17 calendar / 16 Notion), each
  with a documented `reasoning` string — `src/data/actions.py` →
  `data/processed/actions.csv`.
- **Feature encoding**: every feature is 0=Low / 1=Medium / 2=High. Full
  definitions: [`docs/FEATURE_DEFINITIONS.md`](docs/FEATURE_DEFINITIONS.md).
- **Synthetic preference data** (SYNTHETIC-labeled, for pipeline
  development): 45 simulated participants × 50 actions, generated from a
  documented risk-score formula with per-archetype thresholds and noise —
  `src/data/synthetic.py`. See
  [`docs/RESEARCH_INTEGRITY.md`](docs/RESEARCH_INTEGRITY.md) for exactly
  what is synthetic vs. real in this repo right now.
- **Real participant data**: collect via the Streamlit **Preference Study**
  page, or load any CSV (including a raw Google Forms export) with
  `src.data.loader.load_real_preferences()` — column names are matched
  against aliases automatically, no source-code changes needed.

## 5. ML Pipeline

Two interpretable models, trained only on the four features (deliberately
excluding `application` — see
[`docs/ASSUMPTIONS.md`](docs/ASSUMPTIONS.md) for why):

- **Logistic Regression** (multiclass) — coefficients per policy class.
- **Decision Tree** (`max_depth=4`) — feature importance + exported rules +
  tree diagram.

Evaluation: accuracy / precision / recall / F1 (macro), confusion matrices,
mean confidence, per-application breakdowns, and **leave-one-application-out
generalization** (train on 2 apps, test on the 3rd, for every combination).
Splits are **participant-aware** (`GroupShuffleSplit`) to avoid leaking one
participant's labeling style across train/test.

## 6. Policy Engine & Safety Fallback

`src/policy/engine.py` loads a trained model and turns a feature dict into
`(policy, confidence, reason)`. If confidence falls below
`CONFIDENCE_THRESHOLD` (default 0.6), or features are missing/out-of-range,
it **forces `ASK_FIRST`** regardless of the raw prediction — a system safety
mechanism layered on top of the model, not a learned behavior.

## 7. Cross-App Agent

```text
REQUEST → PLANNING (rule-based, src/agent/planner.py) → ACTION EXTRACTION
→ FEATURE ESTIMATION (src/features/action_feature_estimator.py)
→ POLICY ENGINE → AUTO / NOTIFY / ASK → EXECUTION (src/integrations/)
```

The planner is explicit, deterministic keyword/regex matching — not an LLM
— built behind one function (`plan(request) -> list[AgentAction]`) so an
LLM planner could later be swapped in without touching anything downstream.

## 8. Installation

Requires Python 3.10+.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## 9. Running the Pipeline

Everything goes through `run.py`:

```bash
python run.py actions      # regenerate data/processed/actions.csv
python run.py synthetic    # generate synthetic preference data
python run.py validate     # validate actions + preferences
python run.py dataset      # build the merged modeling dataset
python run.py eda          # EDA figures + summary
python run.py train        # train Logistic Regression + Decision Tree
python run.py evaluate     # model comparison + confusion matrices
python run.py interpret    # coefficients, feature importance, tree diagram
python run.py crossapp     # cross-app generalization evaluation
python run.py rules        # design-rule extraction
python run.py experiment   # baseline-vs-learned-policy simulation
python run.py agent        # CLI agent demo

python run.py all          # run the entire pipeline in order
python run.py app          # launch the Streamlit UI
```

## 10. Running Notebooks

```bash
jupyter lab notebooks/
```

Notebooks are thin — they import and call `src/` functions rather than
duplicating logic, so results are identical whether produced via CLI,
notebook, or the Streamlit app. Run them in numeric order (`01_...` through
`06_...`).

## 11. Running the Streamlit App

```bash
python run.py app
# or: streamlit run app/main.py
```

Pages: **Dashboard** (dataset/model snapshot) · **Preference Study**
(elicitation UI for real participants) · **Agent** (interactive cross-app
demo) · **Experiments** (baseline comparison — clearly labeled simulation
results) · **Model Explainability** (coefficients, tree, design rules).

## 12. Synthetic Mode (default)

No API credentials required. `INTEGRATION_MODE=mock` (default in
`.env.example`) uses `MockEmailIntegration` / `MockCalendarIntegration` /
`MockNotionIntegration`, which simulate execution and persist a demo
mailbox/calendar/task-board to `data/mock_state/*.json`.

## 13. Real API Mode

Copy `.env.example` to `.env`. Set `INTEGRATION_MODE=real`. Real mode is
implemented for **Notion**; email/calendar remain mock-only (documented
extension points — see `docs/ASSUMPTIONS.md`). The factory
(`src/integrations/factory.py`) always falls back to mock if credentials
are missing or a real API call fails at setup — the project never crashes
for lack of API keys.

## 14. Notion Setup

Full walkthrough: [`docs/NOTION_SETUP.md`](docs/NOTION_SETUP.md) (create an
integration, share your database, get the database ID, configure `.env`,
test the connection).

## 15. Email/Calendar Setup

Not required for the default demo. `BaseEmailIntegration` /
`BaseCalendarIntegration` (`src/integrations/base.py`) are ready to receive
a real implementation (e.g. Gmail API / Google Calendar API via OAuth) —
follow the same pattern as `src/integrations/notion_integration.py` and
register it in `src/integrations/factory.py`. Isolate any OAuth flow from
the rest of the app, same as Notion's credential handling.

## 16. Running Experiments

```bash
python run.py experiment
```

Compares **Always-Ask**, **Always-Auto**, and the **Learned Policy** on the
held-out test split, reporting: accuracy vs. participant preference,
unwanted-auto-action rate, unnecessary-confirmation rate, a simulated
time-cost proxy, and a simulated trust-score proxy. **These are
SIMULATION RESULTS** — see
[`docs/RESEARCH_INTEGRITY.md`](docs/RESEARCH_INTEGRITY.md).

## 17. Understanding Results

All generated artifacts land under `results/`:

- `results/figures/` — every chart (EDA, confusion matrices, tree diagram,
  coefficient heatmap, baseline comparison)
- `results/tables/` — every CSV table (model comparison, per-app metrics,
  cross-app generalization, baseline experiment)
- `results/rules/` — decision-tree text rules + ranked, evidence-backed
  design rules (`design_rules.md`)
- `results/reports/` — validation report, EDA summary text

## 18. Testing

```bash
pytest
```

Covers feature extraction, dataset validation, model load/predict, policy
prediction, the confidence fallback, mock integrations, action execution,
and experiment calculations. Tests train small models into a `tmp_path` via
a shared fixture, so they never depend on `models/` already being
populated.

## 19. Limitations

- The synthetic-data-derived results in this repo are a **pipeline
  demonstration**, not a research finding — no real participant study has
  been run yet (see `docs/RESEARCH_INTEGRITY.md`).
- The planner is rule-based, not an LLM; it handles the demo-style requests
  in the project spec well but will mis-parse more free-form phrasing.
- Real integrations are implemented for Notion only; email/calendar are
  mock-only in this build.
- The decision tree's per-leaf confidence naturally drops in regions where
  synthetic participant archetypes disagree most (medium-risk actions) —
  expected given the deliberately-added label noise, not a bug.

## 20. Future Work

- Run the real 30–50-participant elicitation study via the Streamlit
  Preference Study page and re-fit the models on real data.
- Live deployment with a small user group; replace the simulated
  trust/time-cost proxies with real measurements (Section 27 of the
  synopsis).
- Implement real email/calendar integrations (Gmail API / Google Calendar
  API) behind the existing `BaseEmailIntegration`/`BaseCalendarIntegration`
  interfaces.
- Swap the rule-based planner for an LLM-based one behind the same
  `plan()` interface.
- Explore per-participant personalization (currently the model learns one
  population-level boundary).
