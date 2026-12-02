# MediTriage

**Explainable occupational-health surveillance triage** (synthetic demo).

Walkthrough video: [docs/MediTriage_Demo_Waqas_Ahmad.mp4](docs/MediTriage_Demo_Waqas_Ahmad.mp4) · Dashboard: `streamlit run app.py`

A self-initiated prototype built for the **Brunel University London × Kinseed**
KTP Associate – AI Software Developer role (MediWork). It shows the shape of
work the KTP describes — predictive triage, retrieved guidance, workflow
automation and practitioner-supervised decision support — on **invented** data
only. It is not affiliated with Kinseed or Brunel, not a medical device, and not
trained on real patient records.

```
synthetic OH cases ──► risk / priority model ──► retrieval + summary
        │                        │                      │
        └──────────► auditible agentic workflow ◄───────┘
                              │
                     practitioner override
```

## What it demonstrates

| MediWork-style need (from the KTP brief) | What MediTriage shows |
|---|---|
| Health surveillance triage | Priority queue: `urgent` / `soon` / `routine` |
| Predictive models | Multinomial logistic regression on surveillance features |
| Explainability | Per-case feature contributions for the suggested priority |
| Summarisation + RAG-style grounding | Keyword retrieval over a tiny OH guidance KB + templated summary |
| Agentic workflow | Fixed auditable steps: ingest → score → retrieve → draft → queue → override |
| Practitioner-supervised support | Human override with an audit trail |
| Cost-effectiveness | Runs fully offline; no paid LLM API |

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q
streamlit run app.py
```

The first run creates `data/surveillance_cases.csv` if it is missing.

## Honest limits

- **Synthetic data.** Roles, sites, notes and labels are generated. Nothing here
  is clinical truth.
- **Small model on purpose.** Logistic regression keeps the demo inspectable.
  A production MediWork feature would need proper validation, calibration,
  monitoring and governance.
- **No hosted LLM.** Summaries are retrieval + templates so the demo is cheap,
  reproducible and safe to share in an application pack.
- **Scope.** This is a portfolio slice of triage + supervised workflow, not a
  full referrals / case-management platform.

## Repository layout

```
meditriage/     data generation, model, summariser, workflow
app.py          Streamlit practitioner dashboard
tests/          unit tests run in CI
data/           generated synthetic caseload
docs/           walkthrough video (added after application submission)
```

## Licence

MIT — see `LICENSE`.
