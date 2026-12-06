# Customer Churn & Retention Engine

An applied machine learning system and interactive retention simulator built on the IBM Telco Customer Churn dataset (`7,043` customers, `26.54%` churn rate). Rather than outputting static risk scores alone, the app attributes **individual customer churn drivers** using XGBoost tree contributions (`pred_contribs`), ranks **retention scenario levers** (contract upgrades, support and security add-on plans, automatic billing enrollment), and surfaces a **prioritized at risk action list**.

> **Live Interactive Demo:** [![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://vishal-churn-retention.streamlit.app/) **[Launch Customer Churn & Retention Engine](https://vishal-churn-retention.streamlit.app/)**
>
> ![Live Streamlit App](figures/live_demo_ui.png)

---

## Key Results vs. Baseline

- **73.5% recall on churners at 57.9% precision** (`F1 = 0.648`, `ROC AUC = 0.847`, tuned XGBoost at threshold `0.595`), compared to **49.7% precision** (`F1 = 0.611`) for the Logistic Regression baseline (**+8.1 pp precision**, **+3.7 pp F1**) and **51.5% precision** (`F1 = 0.627`) for tuned XGBoost at the default `0.50` threshold. The baseline has higher recall (79.1%); the tuned model gives up 5.6 points of recall for fewer false alarms. *These are the figures the live app reports. An older XGBoost build selects threshold `0.564` and gives 77.0% recall at 55.3% precision (`F1 = 0.644`).*
- **2.57x targeting lift:** Contacting the top **20%** highest risk customers captures **51.3%** of all churners; top **30%** captures **66.3%** (`2.21x` lift); top **40%** captures **78.9%** (`1.97x` lift).

![System Architecture](figures/02_system_architecture.png)

---

## Key Capabilities

- **Five Model Benchmark & Automated Tuning:** Evaluates Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, and XGBoost via stratified 5 fold cross validation (`80/20` stratified split), then runs `GridSearchCV` on the top performer.
- **Business Aligned Threshold Optimization:** Tunes the decision threshold on the Precision and Recall curve (`0.595` vs default `0.50`) to maximize F1 while balancing missed churners against false alarms.
- **Individual Customer Explainability:** Uses exact XGBoost feature contributions (`DMatrix(..., pred_contribs=True)`) aggregated back to human readable raw features (e.g., `Contract: Month-to-month`, `Tenure: 2 months`).
- **Interactive Retention Scenario Simulator:** Re-scores each customer under actionable interventions (1 year and 2 year contracts, Tech Support, Online Security, automatic card billing) and ranks the top risk reducing actions.
- **Dual Web Runtime:** Run either the **Streamlit app** (`streamlit_app.py`) or the standalone **Python HTTP + HTML/JS app** (`app.py` + `web/index.html`) with local model caching (`cache/model_cache.joblib`).

---

## Model Performance (Test Set, `n = 1,409`)

| Model | 5 Fold CV AUC | Test ROC AUC | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression (Baseline at 0.50) | 0.8457 | 0.8420 | 0.7324 | 0.4975 | 0.7914 | 0.6109 |
| Decision Tree (at 0.50) | 0.8266 | 0.8286 | 0.7317 | 0.4966 | 0.7914 | 0.6103 |
| Random Forest (at 0.50) | 0.8468 | 0.8430 | 0.7686 | 0.5456 | 0.7674 | 0.6378 |
| Gradient Boosting (at 0.50) | 0.8464 | 0.8435 | 0.8006 | 0.6632 | 0.5053 | 0.5736 |
| XGBoost (Baseline at 0.50) | 0.8462 | 0.8449 | 0.7516 | 0.5217 | 0.7727 | 0.6228 |
| **XGBoost (Tuned at 0.595)** | **0.8495** | **0.8474** | **0.7878** | **0.5789** | **0.7353** | **0.6478** |

*Tuned XGBoost hyperparameters:* `max_depth=3`, `learning_rate=0.02`, `n_estimators=300` (`scale_pos_weight=2.769`).  
*Confusion Matrix at `0.595`:* `TP = 275`, `FP = 200`, `FN = 99`, `TN = 835`.

| ROC Curves | Threshold Performance | Cumulative Gains |
|---|---|---|
| ![ROC Curves](figures/08_roc_curves.png) | ![Threshold Performance](figures/10_threshold_tradeoff.png) | ![Cumulative Gains](figures/12_cumulative_gains_curve.png) |

---

## Project Structure

```text
customer-churn-retention-tool/
├── streamlit_app.py                            # Deployable Streamlit dashboard & simulator
├── app.py                                      # Standalone HTTP server, ML pipeline, & REST API
├── Dockerfile                                  # Container image for Hugging Face Spaces / Render / Azure
├── web/
│   └── index.html                              # Interactive 4 tab UI for app.py
├── scripts/
│   ├── exploratory_analysis.py                 # EDA summary & charts (figures 03 to 06)
│   ├── train_and_evaluate.py                   # Five model benchmark, tuning, & charts (figures 07 to 11)
│   ├── decile_lift_and_fairness.py             # Decile lift, cumulative gains (fig 12), & subgroup metrics
│   └── cli_demo.py                             # Standalone CLI training & evaluation demo
├── data/
│   └── telco_churn.csv                         # IBM Telco Customer Churn dataset (7,043 rows)
├── figures/                                    # Architecture, EDA, and model evaluation plots
├── requirements.txt
├── start_app.bat                               # Windows quick launcher
└── README.md
```

---

## Quickstart & Deployment

### 1. Run Locally (Streamlit UI or Standalone HTTP App)
```bash
pip install -r requirements.txt

# Option 1: Streamlit dashboard
streamlit run streamlit_app.py

# Option 2: Lightweight Python HTTP server (http://127.0.0.1:8765)
python app.py
```
On Windows, you can also double click `start_app.bat`.

### 2. Deploy
- **Streamlit Community Cloud:** Point a new app to this repository with main file `streamlit_app.py`.
- **Docker / Hugging Face Spaces / Azure Container Apps:**
  ```bash
  docker build -t churn-retention-engine .
  docker run -p 7860:7860 churn-retention-engine
  ```

### 3. Run Analysis & Demo Scripts
```bash
python scripts/cli_demo.py
python scripts/exploratory_analysis.py
python scripts/train_and_evaluate.py
python scripts/decile_lift_and_fairness.py
```

---

## Standalone Server API Endpoints (`app.py`)

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/summary` | Dataset metadata, five model comparison, tuned metrics, gains curve, and top 25 at risk customers |
| `GET` | `/api/sample?kind=high\|low\|random` | Sample a customer record from the test set (or `?id=<customerID>`) |
| `POST` | `/api/predict` | Score a customer JSON payload and return churn probability, risk band, top drivers, and retention levers |
