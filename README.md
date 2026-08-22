# Churn Model Versioning & Rollback System

A FastAPI-based ML model versioning system for customer churn prediction supporting live version switching, A/B split traffic routing, and instant rollback, with a hand-built admin panel for control and comparison.

## Overview

Real ML systems rarely run on a single, permanently-deployed model.

This project demonstrates that full lifecycle: three trained model versions, an API to list/switch/route between them, live A/B comparison tracking, and a rollback mechanism that requires no server restart or code change just a version switch.

## Features

**Three model versions**, each trained differently to produce genuinely different performance trade-offs (not just cosmetic variants)
**Version listing & switching API** inspect metadata (accuracy/precision/recall) for every version, switch which one is "live" at runtime
**A/B split routing** randomly splits prediction traffic between two versions, tracking live comparison stats
**Instant rollback** switching versions takes effect immediately on the next prediction request, with zero downtime
**Hand-coded admin panel** version comparison table, live A/B bars, and a test-prediction form to try the live model against real input

## Tech Stack

- **Models:** scikit-learn (Logistic Regression, Random Forest two configurations), trained and evaluated in Google Colab
- **Backend:** FastAPI, Pydantic
- **Frontend:** Hand-coded HTML/CSS/JavaScript
- **Data:** Telco Customer Churn dataset (Kaggle)

## The Three Versions

| Version | Approach | Accuracy | Precision | Recall |
|---|---|---|---|---|
| v1 | Logistic Regression (baseline) | 78.8% | 61.6% | 53.2% |
| v2 | Random Forest (default params) | 77.6% | 60.1% | 46.0% |
| v3 | Random Forest (tuned, class-weighted) | 74.0% | 50.6% | 75.4% |

These aren't just different hyperparameters for their own sake they demonstrate a real trade-off. v3 catches far more actual churn cases (75% recall) at the cost of more false alarms (51% precision), while v1 is more conservative. Which version a business should run "live" depends on whether missed churn or false alarms are more costly exactly the kind of decision this versioning system is built to support without needing a code deployment to change.

Notably, a Gradient Boosting model tested separately achieved the highest raw accuracy (79%) but only 48% recall a reminder that accuracy alone doesn't tell you which model actually serves the business goal.

## Running Locally

bash
git clone https://github.com/sohail2365/churn-model-versioning-system.git
cd churn-model-versioning-system

python -m venv venv
venv\\Scripts\\activate        # Windows
# source venv/bin/activate   # macOS/Linux

pip install -r requirements.txt

uvicorn main:app --reload

Then open `admin-panel.html` in your browser.

## API Endpoints

`GET /versions`  list all model versions with metadata
`POST /set-active-version` switch the live model version
`POST /predict` get a churn prediction from the currently active version
`POST /predict-ab` get a prediction with traffic randomly split between v1/v3
`GET /ab-stats` view live A/B comparison stats

## Known Limitations

Only two of the three versions (v1, v3) are included in A/B routing the third serves as a comparison baseline.
Traffic split is a fixed 50/50, a production system would likely support configurable/gradual rollout percentages.
No persistent storage for A/B stats, they reset on server restart.

## Project Structure


├── main.py                          # FastAPI backend versioning, A/B routing, prediction
├── admin-panel.html                 # Admin panel frontend
├── churn_model_v1.pkl / v2.pkl / v3.pkl
├── model_versions_metadata.json
├── std_scaler.pkl / robust_scaler_churn.pkl
├── requirements.txt
└── README.md

## Author

Built by **Sohail Sandhu** self-taught AI developer.
Email: maazsandhu464664@gmail.com