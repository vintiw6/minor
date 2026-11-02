"""Google Forms: form generation, response import, and real data reaching training."""
import pandas as pd

from src.data.google_forms import OPTIONS, answer_to_policy, build_form_files, import_responses, select_actions
from src.data.loader import load_training_preferences


def test_selected_scenarios_are_balanced_across_apps():
    chosen = select_actions(10)
    assert len(chosen) == 10 and chosen["action_id"].is_unique
    counts = chosen["application"].value_counts()
    assert set(counts.index) == {"email", "calendar", "tasks"} and counts.max() - counts.min() <= 1
    assert chosen["expected_policy"].nunique() == 3  # mixes low / medium / high risk


def test_form_files_contain_every_question_and_the_three_options(tmp_path):
    gs, md = build_form_files(10, out_dir=tmp_path)
    script = gs.read_text(encoding="utf-8")
    for description in select_actions(10)["description"]:
        assert description in script
    for option in OPTIONS:
        assert option in script


def test_answer_text_maps_to_policies():
    assert answer_to_policy("Just do it — no need to tell me") == "AUTO_EXECUTE"
    assert answer_to_policy("Do it, then let me know") == "NOTIFY"
    assert answer_to_policy("Ask me first") == "ASK_FIRST"
    assert answer_to_policy("ask first") == "ASK_FIRST"
    assert answer_to_policy(float("nan")) is None


def _fake_export(path, n_people=2, edit_one_title=False):
    chosen = select_actions(10)
    titles = [f"{i}. {d}" for i, d in enumerate(chosen["description"], start=1)]
    opts = list(OPTIONS)
    rows = []
    for r in range(n_people):
        row = {"Timestamp": f"11/3/2026 1{r}:00:00"}
        row.update({t: opts[(i + r) % 3] for i, t in enumerate(titles)})
        row["Anything you'd like to add? (optional)"] = "hello" if r == 0 else None
        rows.append(row)
    df = pd.DataFrame(rows)
    if edit_one_title:  # small wording edits in the form still match
        df = df.rename(columns={titles[0]: titles[0].replace(".", "!")})
    df.to_csv(path, index=False)
    return chosen


def test_import_converts_wide_export_to_long_rows_without_duplicates(tmp_path):
    export = tmp_path / "export.csv"
    chosen = _fake_export(export, n_people=2, edit_one_title=True)
    out = tmp_path / "google_forms_responses.csv"

    first = import_responses(export, out_path=out)
    again = import_responses(export, out_path=out)

    assert first["questions_matched"] == 10 and first["answers_in_export"] == 20
    assert again["new_rows_added"] == 0 and again["total_rows"] == 20
    rows = pd.read_csv(out)
    assert set(rows["action_id"]) == set(chosen["action_id"])
    assert rows["participant_id"].str.startswith("GF_").all() and rows["participant_id"].nunique() == 2
    assert (rows["source"] == "REAL").all()


def test_imported_responses_reach_the_training_data(tmp_path, monkeypatch):
    from config import settings

    raw = tmp_path / "raw"
    raw.mkdir()
    monkeypatch.setattr(settings, "raw_data_dir", raw)
    export = tmp_path / "export.csv"
    _fake_export(export, n_people=3)
    import_responses(export, out_path=raw / "google_forms_responses.csv")

    real_only = load_training_preferences("real")
    assert len(real_only) == 30 and (real_only["source"] == "REAL").all()
    both = load_training_preferences("both")
    assert (both["source"] == "REAL").sum() == 30 and (both["source"] == "SYNTHETIC").sum() > 0
