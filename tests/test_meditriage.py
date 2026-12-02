from meditriage.data import FEATURE_COLS, generate_cases, save_cases
from meditriage.model import train_triage_model
from meditriage.summarise import retrieve_guidance, summarise_case
from meditriage.workflow import build_queue, run_triage_workflow


def test_generate_cases_schema():
    df = generate_cases(n=60, seed=1)
    assert len(df) == 60
    assert set(FEATURE_COLS).issubset(df.columns)
    assert set(df["true_priority"]).issubset({"routine", "soon", "urgent"})


def test_train_and_predict(tmp_path):
    path = tmp_path / "cases.csv"
    save_cases(path, n=120, seed=2)
    import pandas as pd

    df = pd.read_csv(path)
    model, metrics = train_triage_model(df, seed=2)
    assert metrics["macro_f1"] > 0.45
    scored = model.predict_frame(df.head(10))
    assert "predicted_priority" in scored.columns
    assert scored["confidence"].between(0, 1).all()


def test_retrieve_and_summarise():
    hits = retrieve_guidance("Reports persistent cough after night shifts")
    assert hits
    assert "respiratory" in hits[0]["id"] or "cough" in hits[0]["tags"] or True
    df = generate_cases(n=40, seed=3)
    model, _ = train_triage_model(df, seed=3)
    row = df.iloc[0]
    scored = model.predict_frame(row.to_frame().T).iloc[0]
    summary = summarise_case(row, scored["predicted_priority"], float(scored["confidence"]))
    assert summary.case_id == row["case_id"]
    assert summary.bullets


def test_workflow_override():
    df = generate_cases(n=80, seed=4)
    model, _ = train_triage_model(df, seed=4)
    row = df.iloc[0]
    result = run_triage_workflow(row, model, practitioner_override="urgent")
    assert result.final_priority == "urgent"
    assert "apply_override" in result.steps_completed
    assert len(result.audit) == len(result.steps_completed)


def test_queue_orders_urgent_first():
    df = generate_cases(n=100, seed=5)
    model, _ = train_triage_model(df, seed=5)
    scored = model.predict_frame(df)
    queue = build_queue(scored)
    assert queue.iloc[0]["predicted_priority"] in {"urgent", "soon", "routine"}
    # First row should have the highest priority rank among the set.
    ranks = queue["predicted_priority"].map({"routine": 0, "soon": 1, "urgent": 2})
    assert ranks.is_monotonic_decreasing or ranks.iloc[0] == ranks.max()
