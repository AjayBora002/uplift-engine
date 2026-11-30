# Causal Uplift Engine

An end-to-end uplift modeling system that identifies customers whose behavior
changes because of a marketing treatment, rather than customers who would have
converted anyway.

## Problem

Traditional response models answer: “Who is likely to convert?”

Uplift models answer: “Who will convert **because we contacted or incentivized them**?”

This matters because discounts, ads, retention offers, and outreach often waste
budget on customers who would have converted regardless.

## Dataset

Criteo Uplift Prediction Dataset.

It contains randomized treatment assignment, features, and conversion/visit
labels, enabling causal uplift evaluation.

## What is built

- Response-model baseline
- S-learner and T-learner
- X-learner
- Class-transformation uplift model
- EconML causal forest
- Qini curve, AUUC, uplift-by-decile analysis
- Bootstrap confidence intervals
- Covariate balance and overlap checks
- DoWhy-style refutation tests
- Budget-aware profit policy simulator
- FastAPI inference service
- Streamlit policy dashboard
- MLflow experiment tracking
- Dockerized services

## Quickstart

```bash
cp .env.example .env
docker compose up -d db mlflow
make download
python scripts/ingest.py --rows 1000000
make train
make policy
make api
make dashboard
```

## Key result format

> Targeting the top 30% by predicted uplift captured X% of available incremental
> conversions, versus Y% for a response-model policy, at the same campaign budget.