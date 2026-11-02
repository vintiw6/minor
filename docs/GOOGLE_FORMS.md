# Collecting real preferences with Google Forms

Real people answer "should the assistant just do this, do it and tell me, or
ask me first?" for a set of scenarios. Their answers train the policy model
alongside (or instead of) the synthetic data.

## 1. Generate the form

```bash
python run.py form            # 10 scenarios (default)
python run.py form --n 15     # or more, up to all 50
```

This writes two files to `results/google_form/`:

- `create_form.gs`: a script that builds the form for you
- `questions.md`: the same questions, if you'd rather build the form by hand

The scenarios are balanced across Email / Calendar / To-do list and across
low / medium / high risk. The same command always gives the same questions.

## 2. Create the form (one click)

1. Open <https://script.google.com> and click **New project**.
2. Delete the sample code, paste the whole of `create_form.gs`, and press **Ctrl+S**.
3. Click **Run** (function `createDelegationForm`) and approve the permission prompt.
   If you see "Google hasn't verified this app", click *Advanced* → *Go to … (unsafe)*;
   it's your own script.
4. Open **Execution log**. It shows two links:
   - **Share this link**: send it to participants
   - **Edit the form**: your copy, where responses arrive

Each question is multiple choice with three answers:
*Just do it — no need to tell me* · *Do it, then let me know* · *Ask me first*.
There's one optional comment box at the end.

**Don't reword the questions.** The importer matches answers back to
scenarios by their text. Small edits are tolerated, rewrites aren't.

## 3. Download the responses

In the form editor: **Responses** tab → **⋮** → **Download responses (.csv)**.
You'll get one row per person and one column per question.

## 4. Import them

```bash
python run.py import-forms "path/to/the downloaded responses.csv"
```

It prints how many people and answers were imported. Answers are saved in
long format to `data/raw/google_forms_responses.csv`. Each person gets an
anonymous ID like `GF_3f9a…`. Importing a newer download of the same form
later is safe: people already imported aren't duplicated.

`data/raw/` holds real study data. Decide whether it should be committed to
git before you push the repository.

## 5. Retrain

```bash
python run.py all
```

The models now learn from your real responses. Which data is used is set in
`.env`:

| `TRAINING_DATA` | Uses |
|---|---|
| `both` (default) | synthetic + all real responses (in-app study + Google Forms) |
| `real` | real responses only. Needs enough people (roughly 20+) to be meaningful |
| `synthetic` | generated data only (the original demo) |

## How many people do I need?

With 10 questions each, 10 people give 100 labelled answers. That's enough to
check whether real preferences match the synthetic assumptions, but too few
to train on alone. Keep `TRAINING_DATA=both` until you have about 20–30
people, then compare `both` and `real` with `python run.py evaluate`.
