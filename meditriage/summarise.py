"""Lightweight retrieval + templated case summarisation (no external LLM)."""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

# Tiny knowledge base a real product might pull from OH guidance / SOPs.
KNOWLEDGE_BASE = [
    {
        "id": "kb-hearing",
        "tags": ["hearing", "audiometry", "noise"],
        "title": "Noise / audiometry follow-up",
        "guidance": (
            "If audiometry is overdue and the role involves noisy plant, prioritise "
            "surveillance booking and confirm hearing-protection compliance."
        ),
    },
    {
        "id": "kb-msd",
        "tags": ["back", "lifting", "physiotherapy", "msd"],
        "title": "Manual handling / MSD pathway",
        "guidance": (
            "For recurrent lifting-related pain, consider OH assessment, task review "
            "and early physiotherapy before symptoms become chronic."
        ),
    },
    {
        "id": "kb-skin",
        "tags": ["dermatitis", "gloves", "latex", "skin"],
        "title": "Skin surveillance",
        "guidance": (
            "Hand dermatitis with inconsistent glove use needs skin surveillance, "
            "product review and clear return-to-work advice."
        ),
    },
    {
        "id": "kb-mental",
        "tags": ["anxiety", "fatigue", "sleep", "night-shift", "return-to-work"],
        "title": "Fatigue / mental health support",
        "guidance": (
            "Night-shift fatigue or anxiety after absence often needs a supervised "
            "plan: manager liaison, workload review and timed OH follow-up."
        ),
    },
    {
        "id": "kb-respiratory",
        "tags": ["cough", "respiratory", "fever"],
        "title": "Respiratory symptom triage",
        "guidance": (
            "New or persistent cough after shifts should be triaged promptly with "
            "symptom screening and, where indicated, clinical review."
        ),
    },
    {
        "id": "kb-routine",
        "tags": ["routine", "questionnaire", "complete"],
        "title": "Routine surveillance",
        "guidance": (
            "Complete questionnaires with no new symptoms can stay on the routine "
            "queue unless overdue thresholds or exposure risk escalate priority."
        ),
    },
]


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def retrieve_guidance(notes: str, top_k: int = 2) -> list[dict]:
    note_tokens = _tokens(notes)
    scored = []
    for doc in KNOWLEDGE_BASE:
        overlap = len(note_tokens.intersection(doc["tags"]))
        # Also score title words lightly.
        overlap += 0.5 * len(note_tokens.intersection(_tokens(doc["title"])))
        scored.append((overlap, doc))
    scored.sort(key=lambda x: x[0], reverse=True)
    hits = [doc for score, doc in scored if score > 0][:top_k]
    if not hits:
        return [KNOWLEDGE_BASE[-1]]
    return hits


@dataclass
class CaseSummary:
    case_id: str
    headline: str
    bullets: list[str]
    retrieved: list[dict]
    needs_practitioner: bool


def summarise_case(row: pd.Series, predicted_priority: str, confidence: float) -> CaseSummary:
    retrieved = retrieve_guidance(str(row.get("notes", "")))
    overdue = int(row.get("days_overdue", 0))
    bullets = [
        f"Role/site: {row.get('role')} at {row.get('site')}.",
        f"Surveillance overdue by {overdue} days; prior flags={int(row.get('prior_flags', 0))}.",
        f"Symptom/exposure signals: symptom_score={float(row.get('symptom_score', 0)):.2f}, "
        f"exposure_risk={float(row.get('exposure_risk', 0)):.2f}.",
        f"Free-text note: {row.get('notes')}",
    ]
    for doc in retrieved:
        bullets.append(f"Retrieved guidance ({doc['title']}): {doc['guidance']}")

    needs_practitioner = predicted_priority == "urgent" or confidence < 0.55
    headline = (
        f"Suggested priority **{predicted_priority}** "
        f"(model confidence {confidence:.0%})"
        + (" — practitioner review required." if needs_practitioner else ".")
    )
    return CaseSummary(
        case_id=str(row.get("case_id")),
        headline=headline,
        bullets=bullets,
        retrieved=retrieved,
        needs_practitioner=needs_practitioner,
    )
