"""Synthetic occupational-health surveillance cases (not real patient data)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FEATURE_COLS = [
    "days_overdue",
    "prior_flags",
    "symptom_score",
    "exposure_risk",
    "role_hazard",
    "absence_days_90d",
    "age_band",
    "questionnaire_incomplete",
]

ROLE_HAZARD = {
    "warehouse": 0.8,
    "driver": 0.7,
    "office": 0.2,
    "lab": 0.9,
    "retail": 0.4,
    "care": 0.75,
}

SYMPTOM_NOTES = [
    "Reports persistent cough after night shifts; no fever today.",
    "Occasional lower-back pain after lifting; wants physiotherapy advice.",
    "Mild dermatitis on hands; uses gloves inconsistently.",
    "Anxiety about return-to-work after long absence; manager referral.",
    "Hearing concerns near noisy plant; last audiometry overdue.",
    "No new symptoms; routine surveillance questionnaire complete.",
    "Fatigue and poor sleep; night-shift rotation for 8 months.",
    "Possible latex sensitivity; works in clinical support role.",
]


def _latent_risk(row: pd.Series) -> float:
    score = (
        0.22 * row["days_overdue"] / 90.0
        + 0.18 * row["prior_flags"] / 3.0
        + 0.20 * row["symptom_score"]
        + 0.15 * row["exposure_risk"]
        + 0.12 * row["role_hazard"]
        + 0.08 * row["absence_days_90d"] / 20.0
        + 0.05 * row["age_band"] / 4.0
        + 0.10 * row["questionnaire_incomplete"]
    )
    return float(np.clip(score, 0.0, 1.0))


def generate_cases(n: int = 240, seed: int = 42) -> pd.DataFrame:
    """Invent a small OH surveillance caseload with a learnable triage label."""
    rng = np.random.default_rng(seed)
    roles = list(ROLE_HAZARD)
    rows = []
    for i in range(n):
        role = roles[int(rng.integers(0, len(roles)))]
        row = {
            "case_id": f"OH-{1000 + i}",
            "site": f"Site-{int(rng.integers(1, 9))}",
            "role": role,
            "days_overdue": int(rng.integers(0, 120)),
            "prior_flags": int(rng.integers(0, 4)),
            "symptom_score": float(rng.random()),
            "exposure_risk": float(rng.random()),
            "role_hazard": ROLE_HAZARD[role],
            "absence_days_90d": int(rng.integers(0, 25)),
            "age_band": int(rng.integers(1, 5)),
            "questionnaire_incomplete": int(rng.random() < 0.18),
            "notes": SYMPTOM_NOTES[int(rng.integers(0, len(SYMPTOM_NOTES)))],
        }
        risk = _latent_risk(pd.Series(row))
        # Practitioner-style priority label with noise.
        noise = float(rng.normal(0, 0.08))
        if risk + noise >= 0.62:
            label = "urgent"
        elif risk + noise >= 0.38:
            label = "soon"
        else:
            label = "routine"
        row["true_priority"] = label
        row["latent_risk"] = round(risk, 4)
        rows.append(row)
    return pd.DataFrame(rows)


def save_cases(path: Path | str, n: int = 240, seed: int = 42) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_cases(n=n, seed=seed)
    df.to_csv(path, index=False)
    return path


def load_cases(path: Path | str | None = None) -> pd.DataFrame:
    if path is None:
        path = Path(__file__).resolve().parents[1] / "data" / "surveillance_cases.csv"
    path = Path(path)
    if not path.exists():
        save_cases(path)
    return pd.read_csv(path)
