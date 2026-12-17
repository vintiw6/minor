# Cross-App Task Delegation Boundaries

**Understanding and Modelling User Preferences for Agentic Task Automation
Across Applications**

B.Tech (Hons.) VII Semester Minor Project — CSVTU Bhilai, Dept. of CSE
Vinayak Tiwari (CC7524) · Aditya Verma (CC7481) · Janvi Baghel (CCxxxx) · Guide: Mrs. Divya Shukla

---

## At a glance

An AI assistant that works across **Gmail, Google Calendar and Google
Tasks**, and decides for each step whether to **just do it**, **do it and
tell you**, or **ask you first**. That decision comes from an interpretable
machine-learning model of user preferences. Building and testing that model
is the research half of the project.

**How a request is handled**

```text
"Remind me to pay rent by Friday, and ask Priya if she's free for lunch Thursday"
   │
   ├─ 1. Understand   Gemini (or offline keyword rules) splits it into steps:
   │                  Tasks → create "Pay rent" (due Fri) · Gmail → email Priya
   ├─ 2. Score risk   each step gets four features: reversibility,
   │                  third-party visibility, stakes, ambiguity (Low/Med/High)
   ├─ 3. Decide       the trained model picks AUTO_EXECUTE / NOTIFY / ASK_FIRST;
   │                  low confidence (< 0.6) always falls back to ASK_FIRST
   └─ 4. Act          safe steps run immediately; risky ones wait for Confirm
```

**What's in the project**

| Part | What it does | Where |
|---|---|---|
| Agent app | Chat-style home page. Each step is shown as a card with what happened, what was understood and why; Confirm/Deny for risky steps | `app/ui/agent_console.py` |
| Request understanding | **Gemini** (`gemini-3.1-flash-lite`, with backup models), validated against the action catalog; **keyword rules** as offline fallback | `src/agent/llm_planner.py`, `src/agent/planner.py` |
| Google integrations | Real Gmail (**drafts only, never sends**), Calendar (guests never emailed; bulk "cancel all meetings on Nov 4" with a preview), Tasks. Mock versions when not signed in | `src/integrations/` |
| Policy model | Logistic Regression + Decision Tree on the four action features **plus a short person profile** (5 self-report scales), with a confidence safety fallback; 4-feature versions kept as baselines | `src/models/`, `src/policy/` |
| Data | 50 hand-designed scenarios; synthetic preferences for pipeline development; **real preferences** from the in-app study or a **Google Form** | `src/data/` |
| Research outputs | EDA, model comparison, cross-app generalization, design rules, baseline experiment | `src/evaluation/`, `results/` |

**Current status**

- The models are trained on **synthetic data only** so far.
- A **15-person Google Forms pilot** is ready to run: `run.py form` generates
  the form and `run.py import-forms` imports the responses. Real answers are
  then used automatically when you retrain (`TRAINING_DATA=both`).
- Live Google mode and the Gemini planner both work. Both are optional; without
  credentials everything runs offline in practice (mock) mode.
- 110 automated tests (`pytest`).

**Quick start**

```bash
pip install -r requirements.txt
python run.py all          # build data, train models, run evaluations
python run.py app          # open the app (Agent is the home page)
```

Optional: connect Google ([`docs/GOOGLE_SETUP.md`](docs/GOOGLE_SETUP.md)),
add a Gemini key (`GEMINI_API_KEY` in `.env`), collect real data
([`docs/GOOGLE_FORMS.md`](docs/GOOGLE_FORMS.md)).

---

## Workflow

The project runs in two connected loops: a **research loop** that produces
the policy model, and an **agent loop** that uses it on real requests.

```mermaid
flowchart LR
    subgraph R["Research loop"]
        A["50 scenarios<br/>(action catalog)"] --> B["Preferences<br/>synthetic + real"]
        B --> C["Validate &<br/>build dataset"]
        C --> D["Train models<br/>LR + Decision Tree"]
        D --> E["Evaluate<br/>cross-app, rules,<br/>baselines"]
        F["Google Form /<br/>in-app study"] -->|import-forms| B
    end
    subgraph G["Agent loop"]
        H["User request"] --> I["Understand<br/>Gemini / keywords"]
        I --> J["Score risk<br/>4 features"]
        J --> K{"Policy model"}
        K -->|AUTO| L["Do it"]
        K -->|NOTIFY| M["Do it + tell user"]
        K -->|ASK| N["Wait for Confirm"]
        L & M & N --> O["Gmail · Calendar · Tasks"]
    end
    D -->|trained model| K
```

### Step by step

| # | Step | Command | Output |
|---|---|---|---|
| 1 | **Set up** the environment | `pip install -r requirements.txt` | Python packages |
| 2 | **Build the dataset and train** (scenarios → synthetic preferences → validation → dataset → models) | `python run.py all` | `data/processed/`, `models/` |
| 3 | **Review the research results** (EDA, model comparison, cross-app generalization, design rules, baseline experiment) | produced by step 2 | `results/figures/`, `results/tables/`, `results/rules/` |
| 4 | **Use the agent**: type requests and confirm risky steps | `python run.py app` | Actions in mock apps, or your Google account |
| 5 | *(optional)* **Go live**: sign in to Google and add a Gemini key | `python run.py google-auth`, then edit `.env` | Real Gmail drafts, events, tasks |
| 6 | **Collect real preferences**: generate the form, share it, download the responses | `python run.py form` | `results/google_form/create_form.gs` |
| 7 | **Import the responses** | `python run.py import-forms <export.csv>` | `data/raw/google_forms_responses.csv` |
| 8 | **Retrain with real data** (`TRAINING_DATA=both`) and compare with step 3 | `python run.py all` | Updated `models/` and `results/` |
| 9 | **Check everything still works** | `pytest` | 110 tests |

Steps 4–5 can be done at any time after step 2. Steps 6–8 are the
real-data loop: repeat them as more participants respond. Re-importing a
newer download doesn't duplicate anyone.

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
  multi-step requests and applies the learned policy against real Google
  (Gmail drafts, Google Calendar, Google Tasks) or mock integrations (`src/agent/`,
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
├── app/                 Streamlit UI (single page: the Agent)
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
│   │                     tasks, real Gmail/Calendar/Tasks, factory
│   └── experiments/        baseline policies + simulation framework
├── notebooks/            thin notebooks that import & call the src/ modules
├── data/{raw,processed,synthetic}/
├── models/               trained model .joblib + .meta.json
├── results/{figures,tables,metrics,model,rules,reports}/
├── tests/                pytest suite
├── config/               central Settings (env-driven)
├── docs/                 feature definitions, assumptions, Google setup,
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

- **50 hand-designed actions** (17 email / 17 calendar / 16 Google Tasks), each
  with a documented `reasoning` string — `src/data/actions.py` →
  `data/processed/actions.csv`.
- **Feature encoding**: every feature is 0=Low / 1=Medium / 2=High. Full
  definitions: [`docs/FEATURE_DEFINITIONS.md`](docs/FEATURE_DEFINITIONS.md).
- **Synthetic preference data** (SYNTHETIC-labeled, for pipeline
  development): 1000 simulated participants × 50 actions (50,000 rows),
  generated from a documented risk-score formula with 8 archetypes,
  per-person weights and noise — `src/data/synthetic.py`. Each simulated
  participant also answers a **person profile**: 5 scales × 3 Likert items
  (automation comfort, undo concern, privacy concern, stakes concern,
  clarity need), simulated as noisy measurements of their latent traits. See
  [`docs/RESEARCH_INTEGRITY.md`](docs/RESEARCH_INTEGRITY.md) for exactly
  what is synthetic vs. real in this repo right now.
- **Real participant data**: collect via a Google Form (the Streamlit
  preference-study page, `app/ui/preference_study.py`, is no longer linked
  in the app) (`python run.py form` → `python run.py import-forms
  <export.csv>`; see [`docs/GOOGLE_FORMS.md`](docs/GOOGLE_FORMS.md)). Every
  real file in `data/raw/` is included in training when
  `TRAINING_DATA=both` (default) or `real`; `synthetic` excludes it.

## 5. ML Pipeline

Two interpretable models (still deliberately excluding `application` — see
[`docs/ASSUMPTIONS.md`](docs/ASSUMPTIONS.md) for why). People label the same
action differently, so the 4 action features alone cap accuracy at ~76-80%
regardless of dataset size. The main models are therefore **personalized**:
4 action features + 5 profile scales + 4 profile×action interactions
(e.g. privacy concern × visibility) + their sum (`personal_risk_index`).
Profiles missing from a row default to the neutral midpoint 3.0.

- **Logistic Regression** (multiclass, standardized inputs) — coefficients per policy class.
- **Decision Tree** (depth/leaf size tuned by grouped CV) — feature importance + exported rules +
  tree diagram (top levels).
- `*_baseline` versions of both use the 4 action features only.

Held-out participants (synthetic data, 1000 people):

| Model | Accuracy | Precision | Recall | F1 (macro) |
|---|---|---|---|---|
| Logistic Regression (personalized) | 0.924 | 0.908 | 0.907 | 0.908 |
| Decision Tree (personalized) | 0.914 | 0.896 | 0.895 | 0.895 |
| Logistic Regression (4-feature baseline) | 0.817 | 0.786 | 0.792 | 0.789 |
| Decision Tree (4-feature baseline) | 0.817 | 0.786 | 0.792 | 0.789 |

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
REQUEST → PLANNING (Gemini or keyword rules) → ACTION EXTRACTION
→ FEATURE ESTIMATION (src/features/action_feature_estimator.py)
→ POLICY ENGINE → AUTO / NOTIFY / ASK → EXECUTION (src/integrations/)
```

Both planners sit behind the same interface, so nothing downstream knows
which one read the request. See section 15b.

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

python run.py google-auth  # one-time Google sign-in for live mode
python run.py form [--n 10]               # generate the Google Form
python run.py import-forms <export.csv>   # import its responses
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

The **Agent** is the home page: a chat where you type a request and get one
card per step, with Confirm/Deny for risky steps and your live Google
tasks/events/drafts in the sidebar. It is the app's only page: research
statistics are not shown in the app. They are saved as plots in
[`results/plots/`](results/plots/README.md) (`python run.py plots`).

## 12. Synthetic Mode (default)

No API credentials required. `INTEGRATION_MODE=mock` (default in
`.env.example`) uses `MockEmailIntegration` / `MockCalendarIntegration` /
`MockTasksIntegration`, which simulate execution and persist a demo
mailbox/calendar/task-board to `data/mock_state/*.json`.

## 13. Real API Mode

Copy `.env.example` to `.env` and set `INTEGRATION_MODE=real`. Real mode
uses **your Google account** for all three apps with one sign-in:

| App | What the agent does for real | Safety default |
|---|---|---|
| Gmail | Saves every email as a **draft** | Never sends; you press Send |
| Google Calendar | Creates (incl. repeating), moves, renames and cancels events; invites/removes guests; reminders; "cancel all events on a day" | Guests are never emailed (`sendUpdates="none"`); bulk cancels show a preview and ask first |
| Google Tasks | Creates, completes, deletes tasks; due dates | Priority/assignee are written into notes (no such fields in Tasks) |

The factory (`src/integrations/factory.py`) falls back to mock if you aren't
signed in or the Google client fails to start, so the project never crashes
for lack of credentials. The Agent page shows which mode is active and a
live view of your tasks, upcoming events and latest drafts.

## 14. Google Setup

Full walkthrough: [`docs/GOOGLE_SETUP.md`](docs/GOOGLE_SETUP.md). Short version:

```bash
# 1. Enable Gmail, Google Calendar and Google Tasks APIs; create a "Desktop app" OAuth client
# 2. Save its JSON as secrets/google_credentials.json
python run.py google-auth   # 3. sign in once in the browser
# 4. set INTEGRATION_MODE=real in .env, then:
python run.py app
```

## 15. Why Google Tasks (not Keep) and why drafts

Google Keep's API is only available to Google Workspace accounts, not
personal Gmail, so Google Tasks is the notes/to-do app. Gmail is
drafts-only because a sent email can't be taken back.

## 15b. Understanding requests: Gemini or keyword rules

The agent reads requests in one of two ways (`PLANNER` in `.env`):

- **Gemini** (`src/agent/llm_planner.py`, used when `GEMINI_API_KEY` is set):
  understands free-form phrasing and writes short email bodies. It must answer
  in a fixed JSON schema restricted to the 29 catalogued action types; anything
  else is dropped. **Gemini only interprets the request — the learned policy
  still decides auto / notify / ask.** Requests are sent to Google's Gemini API.
- **Keyword rules** (`src/agent/planner.py`): deterministic and offline. Used
  when there's no key, when `PLANNER=keyword` (for reproducible experiments),
  and automatically whenever a Gemini call fails. The Agent page shows which
  one read each request.

Get a free key at <https://aistudio.google.com/apikey>, then set
`GEMINI_API_KEY=` in `.env` and restart the app.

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

- `results/plots/` — **the statistics plots for the report** (14 PNGs + an
  index `README.md`): headline metrics, all models, confusion matrices,
  cross-app, per-app, learning curve, noise robustness, personalization,
  feature importance, LR coefficients, policy mix, profile effect,
  simulation, calibration. Regenerate with `python run.py plots`.
- `results/figures/` — pipeline charts (EDA, confusion matrices, tree diagram,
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
  demonstration**, not a research finding. No real participant study has
  been run yet; a 15-person Google Forms pilot is prepared (see
  `docs/RESEARCH_INTEGRITY.md`). 15 people is enough to validate the model
  against real preferences, not to train on real data alone.
- Without a Gemini key the planner is rule-based; it covers common phrasings
  but will mis-read unusual free-form requests. With Gemini, results can vary
  slightly between runs (temperature 0 keeps this small).
- Live Gmail only creates drafts; reply, forward, archive, label and
  unsubscribe work in practice (mock) mode only. Bulk actions exist for
  calendar events, not yet for tasks.
- The decision tree's per-leaf confidence naturally drops in regions where
  synthetic participant archetypes disagree most (medium-risk actions) —
  expected given the deliberately-added label noise, not a bug.

## 20. Future Work

- Run the 15-person Google Forms pilot, report how often the
  synthetic-trained model agrees with real majority preferences, then scale
  to 30–50 participants and re-fit the models on real data.
- Live deployment with a small user group; replace the simulated
  trust/time-cost proxies with real measurements (Section 27 of the
  synopsis).
- Extend live Gmail beyond drafts (reply, forward, archive), which needs a
  broader Gmail permission, and bulk actions for tasks.
- Explore per-participant personalization (currently the model learns one
  population-level boundary).
