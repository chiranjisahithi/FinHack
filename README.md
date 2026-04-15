# SentimentSpill 🧠

**AI hype spillover · Pre-earnings direction predictor**

> FinHack 2026 · Case 4

---

## Overview

SentimentSpill is a machine learning web app that predicts stock price direction before earnings announcements for major AI-sector companies. It leverages NLP-derived sentiment scores and cross-company "hype spillover" signals to beat a naive baseline.

Key finding: sentiment features drive a **+13.2% accuracy lift** over a no-sentiment baseline (46.8% → 60.0%).

---

## Features

| Tab                  | Description                                                                           |
| -------------------- | ------------------------------------------------------------------------------------- |
| 🔮 Predictor         | Select a company + earnings date and get a BULLISH/BEARISH prediction with confidence |
| 📊 Q1 2026 Test      | Out-of-sample test results on Q1 2026 earnings events                                 |
| 📈 Sentiment History | Sentiment trend over time with earnings outcome markers                               |
| 🕸 Spillover Network | NVIDIA hype spillover correlations + cross-company heatmap                            |
| 🏆 Model Comparison  | Accuracy comparison across 6 ML models                                                |
| 💹 Stock Prices      | Live price charts (line, candlestick, area) with earnings markers                     |

---

## Companies Covered

NVDA · AMD · INTC · MSFT · GOOGL · META · AMZN · SMCI · ARM

---

## Model

- **Final model:** Random Forest (60.0% cross-validated accuracy)
- **Top features:** Sentiment score (22%), Peer spillover (18%), VIX at earnings (17%), Pre-momentum (16–13%)
- **Compared against:** Logistic Regression, Gradient Boosting, SVM, XGBoost, Baseline

---

## Setup

```bash
pip install streamlit pandas numpy plotly yfinance scikit-learn
streamlit run app.py
```

---

## Data

| File                            | Description                            |
| ------------------------------- | -------------------------------------- |
| `data/features.csv`             | Engineered features per earnings event |
| `data/sentiment_scores.csv`     | Raw NLP sentiment scores               |
| `data/test_results_q1_2026.csv` | Q1 2026 out-of-sample predictions      |
| `data/model.pkl`                | Trained Random Forest model            |
| `data/scaler.pkl`               | Feature scaler                         |
| `data/features_list.pkl`        | Ordered feature list                   |

---

## Tech Stack

- **Frontend:** Streamlit + Plotly
- **ML:** scikit-learn (Random Forest)
- **Data:** Yahoo Finance (yfinance), Alpha Vantage
- **Language:** Python 3
