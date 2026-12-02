<p><img src="Completed_Project_Documentation/branding/cdac-bangalore.png" alt="C-DAC Bangalore" height="35">&nbsp;&nbsp;&nbsp;<img src="Completed_Project_Documentation/branding/acts.png" alt="ACTS" height="35"></p>

# ReturnIQ — E-Commerce Return Risk Intelligence

**Project #18 · PGCP-AI · August 2026 batch · Offline Mode · C-DAC Bangalore**

Registered group **PGCP-CD-00004**, led by **Abhay Gupta**, with **Mr. Abhishek Dhiman** as project mentor. The submission package lists the roster and links to the current report, specifications, and deck. [Project documentation](Completed_Project_Documentation/PROJECT_DOCUMENTATION_PACKAGE.md)

ReturnIQ scores an e-commerce order at checkout, explains the score, prices the return in
rupees, and prescribes a non-punitive intervention. It is built around the C-DAC brief:
XGBoost classifier, SMOTE for class imbalance, cost-sensitive threshold tuning, top-10 feature
importance, and an estimated return reduction in ₹.

---

## Project team and collaborators

| Team member | Project focus |
| --- | --- |
| [Abhay Gupta](https://github.com/Abs6187) | Project lead, coordination and API integration |
| [Anish Kumar](https://github.com/Anish-2001) | Model training and evaluation |
| [Shivi Prajapati](https://github.com/shivi-prajapati) | Dashboard and prediction explanations |
| [Hemant Singh Rathore](https://github.com/Hemant-2704) | Dataset sourcing and exploratory analysis |
| [Abhishek Anil Jadhav](https://github.com/AbhishekJadhav111) | Data cleaning and feature engineering |

## Quick start

```bash
python -m pip install -r requirements.txt

python data/build_dataset.py      # generates data/raw/*.csv (49,000 orders)
python src/train.py               # XGBoost + SMOTE, writes models/ and reports/
python src/analytics.py           # segments, price/discount/rating bands, windows
python src/cohorts.py             # acquisition cohorts, retention, CLV
python src/drift.py               # PSI reference profile + held-out monitor sample
python src/reviews_insights.py    # review sentiment + complaint themes
python src/run_sql.py             # SQL pack → reports/sql_outputs/
python src/retrain.py --dry-run   # drift/age decision without training
python src/sync.py --platform amazon --dry-run   # connector request plan
python -m pytest tests -q          # original coverage plus v4 regression tests

uvicorn api.main:app --port 8000  # API + web UI at http://localhost:8000
streamlit run dashboard/app.py --server.port 8501
```

## Svelte dashboard

With Node.js 20.19+, 22.12+, or a newer supported LTS, build the dashboard from the project root and start FastAPI:

```bash
npm --prefix frontend ci
npm --prefix frontend run build
python -m uvicorn api.main:app --port 8000
```

Open `http://localhost:8000/`. The Svelte dashboard includes portfolio analytics,
order scoring, seller CSV uploads, what-if scenarios, intervention experiments, and
model health. The original web app is available at `/legacy/`.

For frontend development, keep FastAPI running and use `npm --prefix frontend run dev`.
Open `http://localhost:5173/dashboard/`. The Vite proxy uses `http://127.0.0.1:8000`
by default. Set `RETURNIQ_API_ORIGIN` before starting Vite if FastAPI runs elsewhere.
Enter an API key using the dashboard header when the server requires one.

### Sample CSV and explanation check

In **Risk portfolio → Score a seller export**, download **Sample CSV**, select the
file, leave platform detection on automatic, and click **Score CSV**. The sample
contains eight synthetic checkout orders spanning all eight product categories.
`delivery_days` represents an estimate available at checkout. Dates are fixed for
repeatable demonstrations. The importer reports defaults for omitted fields, and
inference uses the saved preprocessing medians for additional missing features.

With FastAPI running, check the complete sample using:

```bash
python scripts/test_demo_csv.py
```

The script uploads `frontend/public/sample_orders.csv`, verifies that every row is
scored, compares the CSV results with `/api/predict`, and calls `/api/explain` for
each order. It checks that `sigmoid(base_value + sum(contributions))` reproduces
the return probability within 0.001, allowing for rounded SHAP output. Positive
contributions raise risk and negative contributions lower it. Contributions are
in log-odds. The printed top driver is the largest absolute contribution and can
point either way.

Use `--base-url https://your-server` to check another deployment. For a protected
server, set `RETURNIQ_API_KEY` in the script's environment. Single-order calls
create demo entries in the backend prediction audit. A successful check confirms
API consistency and explanation arithmetic. Assess predictive accuracy using
the project's held-out evaluation.

> Need public data instead of marketplace APIs? See
> [EDUCATIONAL_SOURCES.md](EDUCATIONAL_SOURCES.md) for verified academic repos and datasets that
> ship the data, with licences and how to plug them into this pipeline.
>
> Teaching or assessing this project? See [EDUCATIONAL_PURPOSE.md](EDUCATIONAL_PURPOSE.md) for the
> learning outcomes, the **seller integration ladder (CSV → scheduled exports → OMS → browser
> automation → official API)**, assessment evidence, lab exercises and what not to overclaim.

## Dataset scope

Download the public CSVs and view the data card at [ReturnIQ Ecommerce Returns on Kaggle](https://www.kaggle.com/datasets/abhaygupta619/returniq-ecommerce-returns/data). The published CSVs match the bundled files in `data/raw/` used for the model evaluation below. The [data dictionary](data/ReturnIQ_Kaggle_Data_Dictionary.txt) records how the project produced the data through an Indian e-commerce simulation.

## Results on the held-out demo cohort

9,326 mature orders held out by time, with a 15.4% return rate. Training uses a
30-day order-date return window and a conservative observation cutoff of 30 September
2026. Of 49,000 orders, 46,410 have mature labels and 2,590 remain pending. Training
windows end before validation/test periods; encoders fit only the fitting fold.

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic regression | 0.356 | 0.578 | 0.441 | 0.786 |
| Random forest | 0.368 | 0.597 | 0.456 | 0.790 |
| XGBoost (plain) | 0.377 | 0.612 | 0.467 | 0.793 |
| **ReturnIQ (SMOTE + XGBoost)** | **0.408** | 0.557 | **0.471** | **0.802** |

Baseline classification metrics use each model's top quartile of test scores;
ReturnIQ uses its frozen validation-selected threshold (21.1% flagged on test).
ROC-AUC compares ranking independently of those threshold policies.

- Threshold **0.30**, chosen by a cost-sensitive sweep under a 25% alert-capacity cap.
- Refund regressor MAE **₹453.71** on returned orders.
- Conditional return-reason classifier: **52.1% accuracy**, **0.372 macro-F1**;
  majority-class baseline **34.1% accuracy**, **0.085 macro-F1**, on 1,439 returned
  held-out orders. Six reason groups; uncertain estimates use general outreach.
- What-if savings are assumptions. The intervention workflow collects actual costs
  and randomized treatment/control outcomes; no real-world reduction is claimed.

## Research-backed v4 additions

Read [RESEARCH_AND_INTEGRATION.md](RESEARCH_AND_INTEGRATION.md) for the primary
research, design decisions, limitations and statistical methods, and
[INTEGRATION_GUIDE.md](INTEGRATION_GUIDE.md) for the API workflow.

- **Label maturity:** `src/outcomes.py` keeps both early returns and unresolved
  non-returns pending until their complete observation window passes. Configure with
  `python src/train.py --as-of 2026-09-30 --window-days 30`. Supply `--as-of` only when
  the export is complete through that date; it is not inferred from the latest return.
- **Reason-based actions:** `src/reasons.py` predicts a distribution conditional on
  a return using transaction features. Current-order review text is excluded. The
  API exposes the reason distribution and routes sufficiently strong estimates to
  fitting guidance, packaging checks, listing review or delivery updates.
- **Measured interventions:** both interfaces offer an **Intervention measurement**
  workflow (the Streamlit tab is **Interventions**). Create a fixed-plan experiment,
  enroll scored orders, record actions, confirm delivery, then confirm final outcomes
  after the deadline. The server never sends SMS, email or calls.
- **Evaluation:** one order per customer, stored 50/50 allocation, intent-to-treat
  comparison, explicit missing outcomes, Newcombe 95% intervals and an allocation
  mismatch check. Reports remain exploratory until enrollment closes, follow-up is
  complete and the planned sample target is met. Target size is not a power analysis.

## What is implemented

| Layer | Detail |
|---|---|
| Data | `data/build_dataset.py` → customers, products, orders, order items, returns with `return_date`, `return_reason`, `refund_amount`, `days_to_return` |
| Features | 21 features; historical returns must occur strictly before the scored order; checkout delivery duration must be an estimate known at scoring |
| Model | `XGBClassifier` + `SMOTE(0.5)` + early stopping; separate `XGBRegressor` for refunds |
| Explainability | exact **TreeSHAP** via `pred_contribs`; top-5 drivers per prediction, global ranking, waterfall |
| Threshold | cost sweep (FN = ₹3,284 average return cost, FP = ₹125 intervention) under capacity cap |
| Business | expected loss = P × (refund + ₹200 handling), 35% preventable share, what-if ROI |
| API | `/api/predict`, `/api/explain`, `/api/sample_batch`, `/api/simulate_what_if`, `/api/upload_csv`, `/api/analytics`, `/api/cohorts`, `/api/reviews/insights`, `/api/connectors`, `/api/model_info`, `/api/predictions`, `/api/audit/summary`, `/api/drift` |
| Audit | every prediction persisted to SQLite with latency, model version, tier and feature vector; 7-day summary endpoint |
| Drift | PSI per feature against the training reference, stable/watch/drift, with calendar and tenure features excluded |
| Ingestion | Amazon / Flipkart / Meesho CSV detection and mapping; derives basket value and reports defaults |
| Connectors | live Amazon SP-API (LWA + SigV4, paginated Orders/Returns) and Flipkart Seller API (client credentials); dry-run plan mode; credentials from env |
| Security | optional `X-API-Key`, sliding-window rate limit (120/min), both env-configurable |
| Analytics | customer segments, price / discount / rating bands, payment split, return windows, monthly trend |
| Cohorts & CLV | 24 acquisition cohorts, 12-month retention, net CLV after refunds and ₹175 return handling → `reports/cohorts.json` |
| BDA layer | five SQL queries over the same SQLite database → `reports/sql_outputs/`, plus cohort/CLV job |
| Review insights | lexicon sentiment + complaint themes by category, served at `/api/reviews/insights`; deliberately **not** a model feature because reviews are post-delivery |
| Retraining | `src/retrain.py` triggers on drift or model age, trains a candidate in isolation, promotes only within 0.005 AUC, logs every decision; scheduled weekly via GitHub Actions, Windows Task Scheduler or cron |
| UI | existing HTML/JS app on :8000 (form updated to the real features), Streamlit dashboard with portfolio, segments & reviews & cohorts, risk book, what-if and model-health tabs |
| Tests | pytest coverage across features, business rules, inference, API, storage, drift, adapters, analytics, sentiment, retraining, connectors, cohorts, maturity, reasons and experiments |

## Repository layout

```
api/main.py              FastAPI gateway and static UI mount
dashboard/app.py         Streamlit seller dashboard (5 tabs)
data/build_dataset.py    reproducible project data generator
data/raw/*.csv           generated tables
data/returniq.db         SQLite: raw tables + prediction audit
sql/*.sql                five analytical queries
src/features.py          feature engineering and inference mapping
src/train.py             training, threshold tuning, TreeSHAP, artefacts
src/predict.py           Predictor with per-order explanations
src/business.py          rupee cost model and what-if maths
src/outcomes.py          return-window maturity and temporal embargo
src/reasons.py           conditional reason model and action routing
src/experiments.py       persistent assignments, actions, deliveries and outcomes
src/intervention_dashboard.py  Streamlit intervention controls
src/storage.py           prediction audit log
src/drift.py             PSI reference and monitor
src/ingest.py            marketplace export adapters
src/analytics.py         segments and band analytics
src/cohorts.py           retention and CLV by acquisition cohort
src/reviews_insights.py  review sentiment and complaint themes
src/retrain.py           guarded retraining and promotion
src/sync.py              connector-driven order sync (dry-run or live)
src/connectors/          Amazon SP-API (LWA + SigV4) and Flipkart Seller API
src/run_sql.py           SQL pack runner
src/security.py          API key and rate limiter
.github/workflows/       CI (tests) and weekly guarded retrain
scripts/                 Windows Task Scheduler and cron templates
models/                  classifier, regressor, encoders, metrics, drift profile
reports/                 metrics, analytics, cohorts, reviews, sql_outputs, retrain log
tests/                   pytest suite
```

## Honest limits

- The evaluation covers the ReturnIQ project cohort. The data generation process models COD,
  discounts, delay, customer history, rating and category. Measure retailer-specific performance
  on a seller export with complete outcome coverage.
- Interventions are limited to size confirmation, fitting guides, quality-check packaging and
  outreach. The API exposes no cancel/refuse/surcharge action, by design.
- Review sentiment is an insight layer, not a model feature: reviews are written after delivery, and
  using them at checkout would leak the outcome.
- Older product reviews could be valid if timestamped before the scored order; historical
  review aggregates are deferred. The new reason model uses transaction features only.
- Reason probabilities are uncalibrated estimates, not causal diagnoses. Rare reason
  groups have weak performance; see `models/reason_metrics.json` for class-level results.
- Delivery duration in the project dataset is realized duration. A checkout deployment must
  supply a pre-order delivery estimate and validate that feature against real data.
- The marketplace connectors are implemented and unit-tested against mocked transports, but have not
  been exercised against live seller credentials here — that needs the seller's LWA/Flipkart keys.
- Retraining is scheduled by template (GitHub Actions, Task Scheduler, cron); nothing has been
  registered on this machine.
- Drift monitoring excludes calendar and tenure features by design; they move with time rather than
  indicating a change in seller behaviour.
