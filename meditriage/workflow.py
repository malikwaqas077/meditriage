"""Simple agentic-style triage workflow with practitioner override."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .model import TriageModel, priority_rank
from .summarise import CaseSummary, summarise_case


STEPS = [
    "ingest_case",
    "score_risk",
    "retrieve_guidance",
    "draft_summary",
    "queue_for_practitioner",
    "apply_override",
]


@dataclass
class WorkflowResult:
    case_id: str
    steps_completed: list[str]
    predicted_priority: str
    final_priority: str
    confidence: float
    summary: CaseSummary
    explanation: list[dict]
    override_applied: bool = False
    audit: list[str] = field(default_factory=list)


def run_triage_workflow(
    row: pd.Series,
    model: TriageModel,
    practitioner_override: str | None = None,
) -> WorkflowResult:
    """Run a fixed, auditable sequence a product agent could orchestrate."""
    steps: list[str] = []
    audit: list[str] = []

    steps.append("ingest_case")
    audit.append(f"Ingested {row['case_id']} ({row['role']} / {row['site']}).")

    scored = model.predict_frame(row.to_frame().T).iloc[0]
    predicted = str(scored["predicted_priority"])
    confidence = float(scored["confidence"])
    steps.append("score_risk")
    audit.append(f"Model priority={predicted}, confidence={confidence:.2f}.")

    explanation = model.explain_row(row)
    steps.append("retrieve_guidance")
    summary = summarise_case(row, predicted, confidence)
    audit.append(
        f"Retrieved {len(summary.retrieved)} guidance snippet(s) for case notes."
    )
    steps.append("draft_summary")
    audit.append("Drafted practitioner-facing case summary.")

    steps.append("queue_for_practitioner")
    if summary.needs_practitioner:
        audit.append("Flagged for practitioner-supervised review.")
    else:
        audit.append("Queued as supervised auto-suggest (practitioner can still override).")

    final = predicted
    override_applied = False
    if practitioner_override and practitioner_override in {"routine", "soon", "urgent"}:
        steps.append("apply_override")
        override_applied = practitioner_override != predicted
        final = practitioner_override
        audit.append(
            f"Practitioner override: {predicted} → {final} "
            f"(rank delta {priority_rank(final) - priority_rank(predicted)})."
        )
    else:
        steps.append("apply_override")
        audit.append("No practitioner override supplied; keeping model suggestion.")

    return WorkflowResult(
        case_id=str(row["case_id"]),
        steps_completed=steps,
        predicted_priority=predicted,
        final_priority=final,
        confidence=confidence,
        summary=summary,
        explanation=explanation,
        override_applied=override_applied,
        audit=audit,
    )


def build_queue(scored: pd.DataFrame) -> pd.DataFrame:
    """Order the caseload like an OH inbox: urgent first, then confidence."""
    out = scored.copy()
    out["rank"] = out["predicted_priority"].map(priority_rank)
    return out.sort_values(
        ["rank", "confidence", "days_overdue"], ascending=[False, False, False]
    ).reset_index(drop=True)
