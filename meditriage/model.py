"""Explainable triage model for synthetic OH surveillance cases."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import FEATURE_COLS

PRIORITY_ORDER = {"routine": 0, "soon": 1, "urgent": 2}
PRIORITY_LABELS = ["routine", "soon", "urgent"]


@dataclass
class TriageModel:
    pipeline: Pipeline
    feature_names: list[str]
    classes_: list[str]

    def predict_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        proba = self.pipeline.predict_proba(df[FEATURE_COLS])
        pred = self.pipeline.predict(df[FEATURE_COLS])
        out = df.copy()
        out["predicted_priority"] = pred
        for i, label in enumerate(self.classes_):
            out[f"p_{label}"] = proba[:, i]
        out["confidence"] = proba.max(axis=1)
        return out

    def explain_row(self, row: pd.Series, top_k: int = 5) -> list[dict]:
        """Local linear contribution proxy using scaled features × coefficients."""
        clf: LogisticRegression = self.pipeline.named_steps["clf"]
        scaler: ColumnTransformer = self.pipeline.named_steps["prep"]
        x = row[FEATURE_COLS].to_frame().T
        x_scaled = scaler.transform(x)[0]
        # One-vs-rest coefficients for the predicted class.
        pred = self.pipeline.predict(x)[0]
        class_index = list(clf.classes_).index(pred)
        coefs = clf.coef_[class_index]
        contrib = x_scaled * coefs
        order = np.argsort(np.abs(contrib))[::-1][:top_k]
        return [
            {
                "feature": FEATURE_COLS[i],
                "value": float(row[FEATURE_COLS[i]]),
                "contribution": float(contrib[i]),
            }
            for i in order
        ]


def train_triage_model(
    df: pd.DataFrame, seed: int = 42, test_size: float = 0.25
) -> tuple[TriageModel, dict]:
    X = df[FEATURE_COLS]
    y = df["true_priority"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    pipeline = Pipeline(
        steps=[
            (
                "prep",
                ColumnTransformer(
                    [("num", StandardScaler(), FEATURE_COLS)], remainder="drop"
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)
    y_hat = pipeline.predict(X_test)
    metrics = {
        "macro_f1": float(f1_score(y_test, y_hat, average="macro")),
        "report": classification_report(y_test, y_hat, digits=3),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }
    model = TriageModel(
        pipeline=pipeline,
        feature_names=FEATURE_COLS,
        classes_=list(pipeline.named_steps["clf"].classes_),
    )
    return model, metrics


def priority_rank(label: str) -> int:
    return PRIORITY_ORDER.get(label, 0)
