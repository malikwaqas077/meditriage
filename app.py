"""Streamlit dashboard for MediTriage."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from meditriage.data import FEATURE_COLS, load_cases
from meditriage.model import train_triage_model
from meditriage.workflow import build_queue, run_triage_workflow

st.set_page_config(page_title="MediTriage", page_icon="🩺", layout="wide")

st.title("MediTriage")
st.caption(
    "Synthetic occupational-health surveillance triage demo — predictive priority, "
    "retrieved guidance, explainability, and practitioner-supervised override. "
    "Not a medical device. No real patient data."
)


@st.cache_resource
def _load_bundle():
    df = load_cases()
    model, metrics = train_triage_model(df)
    scored = model.predict_frame(df)
    queue = build_queue(scored)
    return df, model, metrics, queue


cases, model, metrics, queue = _load_bundle()

with st.sidebar:
    st.header("Filters")
    priorities = st.multiselect(
        "Predicted priority",
        options=["urgent", "soon", "routine"],
        default=["urgent", "soon", "routine"],
    )
    sites = sorted(queue["site"].unique())
    site_filter = st.multiselect("Site", options=sites, default=sites)
    st.divider()
    st.metric("Macro F1 (held-out)", f"{metrics['macro_f1']:.3f}")
    st.caption(f"Train {metrics['n_train']} · Test {metrics['n_test']}")

filtered = queue[
    queue["predicted_priority"].isin(priorities) & queue["site"].isin(site_filter)
]

tab_queue, tab_case, tab_model = st.tabs(["Triage queue", "Case workflow", "Model card"])

with tab_queue:
    st.subheader("Practitioner inbox")
    st.dataframe(
        filtered[
            [
                "case_id",
                "site",
                "role",
                "days_overdue",
                "predicted_priority",
                "confidence",
                "prior_flags",
                "notes",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )
    counts = filtered["predicted_priority"].value_counts().reindex(
        ["urgent", "soon", "routine"]
    ).fillna(0)
    c1, c2, c3 = st.columns(3)
    c1.metric("Urgent", int(counts.get("urgent", 0)))
    c2.metric("Soon", int(counts.get("soon", 0)))
    c3.metric("Routine", int(counts.get("routine", 0)))

with tab_case:
    st.subheader("Agentic triage workflow (auditable steps)")
    case_ids = filtered["case_id"].tolist()
    if not case_ids:
        st.warning("No cases match the current filters.")
    else:
        case_id = st.selectbox("Case", case_ids)
        override = st.selectbox(
            "Practitioner override (optional)",
            options=["(none)", "urgent", "soon", "routine"],
        )
        row = cases.loc[cases["case_id"] == case_id].iloc[0]
        result = run_triage_workflow(
            row,
            model,
            practitioner_override=None if override == "(none)" else override,
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Model suggestion", result.predicted_priority)
        m2.metric("Final priority", result.final_priority)
        m3.metric("Confidence", f"{result.confidence:.0%}")

        st.markdown(result.summary.headline)
        for bullet in result.summary.bullets:
            st.markdown(f"- {bullet}")

        st.markdown("#### Why this suggestion (feature contributions)")
        st.dataframe(pd.DataFrame(result.explanation), hide_index=True)

        st.markdown("#### Workflow audit trail")
        for step, note in zip(result.steps_completed, result.audit):
            st.write(f"**{step}** — {note}")

        if result.summary.needs_practitioner:
            st.info("This case is flagged for practitioner-supervised review.")

with tab_model:
    st.subheader("Honest limits")
    st.markdown(
        """
- Data is **synthetic** and invented for a KTP application demo.
- The classifier is a small multinomial logistic regression — chosen for
  transparency, not state-of-the-art accuracy.
- Summaries use **keyword retrieval + templates**, not a hosted LLM, so the
  demo runs offline and stays cheap to operate.
- A production MediWork integration would need clinical validation, governance,
  audit logging, and human oversight by design.
"""
    )
    st.code(metrics["report"])
    st.markdown("#### Features used")
    st.write(", ".join(FEATURE_COLS))
