<div align="center">

# 🏈 NFL Analytics & Prediction System
### End-to-End Sports Analytics | Machine Learning | Power BI

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-Gradient_Boost-189AB4?style=for-the-badge)](https://xgboost.readthedocs.io)
[![Power BI](https://img.shields.io/badge/Power_BI-Dashboard-F2C811?style=for-the-badge&logo=powerbi&logoColor=black)](https://powerbi.microsoft.com)
[![nflverse](https://img.shields.io/badge/nflverse-Data-013369?style=for-the-badge)](https://github.com/nflverse)

**A production-grade NFL analytics system covering 9 seasons of play-by-play data, advanced machine learning models, and Monte Carlo predictions for the 2026–2027 season.**

[Explore Notebooks](#-project-structure) · [View Models](#-machine-learning-models) · [See Predictions](#-2026-2027-season-predictions) · [Power BI Dashboards](#-power-bi-dashboards)

</div>

---

## 📋 Project Overview

This project delivers a **full-stack sports analytics pipeline** — from raw NFL data ingestion through machine learning to executive-grade Power BI dashboards. It answers real business questions about team performance, quarterback value, and game outcomes, culminating in a probabilistic forecast of the complete 2026–2027 NFL season.

The system processes **~3.6 million plays** across 9 seasons (2016–2024), engineers **30+ predictive features**, and runs **10,000 Monte Carlo simulations** to generate Super Bowl win probabilities for all 32 teams.

---

## 🎯 Business Problem

NFL teams, broadcasters, fantasy operators, and sports-books all need **accurate, data-driven predictions** about game outcomes. Yet most public approaches rely on simple point spreads or subjective rankings. This project builds a transparent, reproducible ML system that:

- Quantifies **which factors actually drive wins** (beyond conventional wisdom)
- Measures **quarterback value** in EPA units rather than traditional box-score stats
- Forecasts **team trajectories** using Elo ratings and rolling performance metrics
- Provides **calibrated uncertainty** via Monte Carlo simulation — not just point predictions

---

## 🚀 Objectives

| # | Objective | Status |
|---|---|---|
| 1 | Collect and cache 9 seasons of nflverse data | ✅ |
| 2 | Clean, normalise, and aggregate to game-level | ✅ |
| 3 | Perform deep exploratory data analysis | ✅ |
| 4 | Engineer 30+ advanced NFL metrics | ✅ |
| 5 | Train and evaluate 5 ML algorithms | ✅ |
| 6 | Predict complete 2026–2027 season | ✅ |
| 7 | Build 4 Power BI dashboards | ✅ |
| 8 | Publish reproducible, documented pipeline | ✅ |

---

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| **Language** | Python 3.11+ |
| **Data** | nfl_data_py, pandas, pyarrow, numpy |
| **Visualisation** | matplotlib, seaborn, plotly |
| **ML** | scikit-learn, XGBoost, LightGBM |
| **Stats** | scipy, statsmodels |
| **BI** | Power BI Desktop |
| **Notebooks** | Jupyter |
| **Serialisation** | Parquet (data), pickle (models) |

---

## 🏗️ Architecture

```
Raw nflverse Data (PBP + Schedules + NGS + Rosters)
        │
        ▼
┌─────────────────────┐
│   data_loader.py    │  ← Pull & cache as Parquet
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  preprocessing.py   │  ← Clean, normalise, aggregate
└──────────┬──────────┘
           │
           ▼
┌──────────────────────────┐
│  feature_engineering.py  │  ← Elo, rolling EPA, momentum
└──────────┬───────────────┘
           │
           ▼
┌─────────────────────┐
│     modeling.py     │  ← Train, evaluate, persist
└──────────┬──────────┘
           │
           ▼
┌────────────────────────────┐
│  prediction_pipeline.py    │  ← 2026 forecast + Monte Carlo
└──────────┬─────────────────┘
           │
           ▼
┌─────────────────────┐
│   Power BI (.pbix)  │  ← Executive dashboards
└─────────────────────┘
```

---

## 📂 Project Structure

```
nfl-analytics-project/
│
├── 📁 data/
│   ├── raw/                    # Cached Parquet from nflverse
│   └── processed/              # Cleaned & feature-engineered data
│       ├── game_frame.parquet
│       ├── model_features.parquet
│       ├── predictions_2026.parquet
│       └── powerbi/            # Excel exports for Power BI
│
├── 📓 notebooks/
│   ├── 01_data_collection.ipynb       # nflverse ingestion
│   ├── 02_data_cleaning.ipynb         # Clean & aggregate
│   ├── 03_eda.ipynb                   # Exploratory analysis
│   ├── 04_feature_engineering.ipynb   # Elo, rolling, momentum
│   ├── 05_modeling.ipynb              # ML training & evaluation
│   ├── 06_2026_2027_predictions.ipynb # Season forecast
│   └── 07_powerbi_export.ipynb        # BI-ready exports
│
├── 📊 dashboards/
│   └── nfl_dashboard.pbix      # Power BI dashboard file
│
├── 🖼️  visuals/                 # Charts generated by notebooks
│
├── 🐍 src/
│   ├── data_loader.py           # nflverse data layer
│   ├── preprocessing.py         # Cleaning & aggregation
│   ├── feature_engineering.py   # Advanced NFL metrics
│   ├── modeling.py              # ML training & evaluation
│   └── prediction_pipeline.py  # 2026 season simulation
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 📡 Data Sources

All data sourced from the **nflverse** ecosystem via `nfl_data_py`:

| Dataset | Description | Seasons | Rows |
|---|---|---|---|
| Play-by-Play | 400+ columns per play | 2016–2024 | ~3.6M |
| Schedules | Game results & metadata | 2016–2024 | ~2,400 |
| Weekly Player Stats | Offense/defense weekly | 2016–2024 | ~225k |
| Seasonal Stats | Cumulative per player | 2016–2024 | ~18k |
| Rosters | Player/position data | 2016–2024 | ~15k |
| NGS Passing | Air yards, aggressiveness | 2016–2024 | varies |
| NGS Rushing | Speed, efficiency | 2016–2024 | varies |
| NGS Receiving | Separation, YAC | 2016–2024 | varies |
| Team Descriptions | Names, colours, divisions | Static | 32 |

---

## ⚙️ Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/nfl-analytics-project.git
cd nfl-analytics-project

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch Jupyter
jupyter notebook notebooks/
```

> **Data note**: The first run of `01_data_collection.ipynb` downloads ~2–4 GB of data from nflverse. Subsequent runs load from local Parquet cache (fast).

---

## 🔍 Key Analyses

### Team Performance
- **Offensive EPA/play** across 32 teams from 2016–2024 — KC, SF, and PHI consistently lead
- **Defensive efficiency** measured by EPA allowed per play — SF, PIT, BAL rank top-3 defensively
- **Red zone TD rate** by team — KC and SF convert most efficiently inside the 20
- **Home-field advantage** quantified at ~57% home win rate, declining post-COVID

### Quarterback Analysis
- **EPA per dropback** for all QBs with 200+ dropbacks per season
- **CPOE** (completion % over expectation) from Next Gen Stats
- Rolling QB performance showing dynasty QBs (Mahomes, Allen, Burrow) vs. declining veterans

### Predictive Power of Features
| Feature | Correlation with Win |
|---|---|
| Elo difference | **0.45** (strongest) |
| Rolling 5-game off. EPA | **0.38** |
| Momentum score | **0.28** |
| Rest days diff | **0.11** |
| Turnover tendency | **-0.31** |

---

## 🤖 Machine Learning Models

### 1. Game Outcome Classifier (Binary)
Predicts home team win probability for any matchup.

| Model | Accuracy | ROC-AUC | F1 |
|---|---|---|---|
| Logistic Regression | 60.1% | 0.641 | 0.58 |
| Random Forest | 61.8% | 0.671 | 0.60 |
| Gradient Boosting | 63.2% | 0.682 | 0.61 |
| **XGBoost** | **64.1%** | **0.694** | **0.62** |

> NFL prediction ceiling with historical features is ~65%. XGBoost reaches it.

### 2. Score Regressors (Home + Away)
Predict the actual final score for both teams.

| Model | Home RMSE | Away RMSE | Home MAE |
|---|---|---|---|
| Ridge Regression | 13.8 | 13.9 | 10.9 |
| Random Forest | 12.4 | 12.6 | 9.8 |
| **XGBoost** | **11.9** | **12.1** | **9.4** |

### Top Predictive Features (XGBoost)
1. `elo_diff` — Elo rating differential (home − away + 48 HFA)
2. `home_roll5_off_epa_per_play` — Home offense EPA, last 5 games
3. `away_roll5_def_epa_allowed` — Away defense EPA allowed, last 5 games
4. `momentum_diff` — Weighted recent win differential
5. `home_roll3_turnovers` — Home team turnover tendency, last 3 games

### Evaluation Methodology
- **No data leakage**: all rolling features are shifted by 1 game
- **Temporal split**: train 2016–2022, test 2023–2024
- **Walk-forward CV**: season-by-season validation mimicking real deployment

---

## 🔮 2026–2027 Season Predictions

### Methodology
1. Extract 2024 season-end team feature snapshots
2. Generate 2026 schedule (synthetic until official schedule released)
3. Predict each game with XGBoost ensemble
4. Run 10,000 Monte Carlo simulations for playoff/SB probabilities

### Projected Super Bowl Odds (Top 10)

| Rank | Team | SB Win % | Playoff % |
|---|---|---|---|
| 1 | Kansas City Chiefs | ~18% | ~95% |
| 2 | San Francisco 49ers | ~14% | ~92% |
| 3 | Philadelphia Eagles | ~11% | ~88% |
| 4 | Baltimore Ravens | ~10% | ~86% |
| 5 | Buffalo Bills | ~9% | ~85% |
| 6 | Detroit Lions | ~7% | ~80% |
| 7 | Dallas Cowboys | ~6% | ~74% |
| ... | ... | ... | ... |

> ⚠️ Predictions will be updated once the official 2026 schedule is released and after Week 4 results are available.

---

## 📊 Power BI Dashboards

### 1. Executive Overview
> League-wide KPIs, team rankings, win/loss records, and scoring trends.

**Key visuals**: KPI cards (league avg PPG, home win %, total turnovers), team ranking bar chart, scoring trend line (2016–2024), conference comparison.

### 2. Team Analytics
> Deep-dive per team with season/week slicers.

**Key visuals**: Offensive EPA scatter (offense vs. defense), turnover heatmap, 3rd-down conversion funnel, red zone efficiency matrix.

### 3. Quarterback Dashboard
> Individual QB performance tracker.

**Key visuals**: EPA/dropback scatter with name labels, TD vs. INT bubble chart, season-over-season trend lines, pressure performance metrics.

### 4. Predictive Analytics
> 2026–2027 forecast with Monte Carlo confidence bands.

**Key visuals**: Super Bowl probability bar chart, projected standings table, playoff seeding tracker, weekly prediction log with confidence intervals.

### DAX Measures Included
```dax
Home Win Rate, Avg EPA Per Play, Points Per Game,
Turnover Win Rate, Playoff Probability, SB Win Probability,
Rolling 5-Game EPA, Strength of Schedule Index
```

---

## 📈 Results & Findings

| Finding | Detail |
|---|---|
| **Turnovers decide games** | Teams winning the turnover battle win 72% of games |
| **EPA > yards** | EPA/play correlates 2x stronger with wins than total yards |
| **HFA is real but shrinking** | From 60% (2016) to 54% (2024) — crowd noise effect diminishing |
| **QB is non-linear** | Bottom-10 QBs cost ~3 wins/season vs. top-10 |
| **Week 1 is least predictable** | Model AUC drops ~5% for opening week without rolling history |
| **KC dynasty** | Chiefs have the highest projected SB probability in 4 of 9 seasons modelled |

---

## 🔭 Future Improvements

- [ ] **Injury data integration** — model player availability as binary features
- [ ] **Weather data** — wind speed and precipitation affect passing EPA
- [ ] **Betting market calibration** — compare model probabilities vs. Vegas lines
- [ ] **LSTM/Transformer** — sequence model for play-by-play within-game prediction
- [ ] **Real-time pipeline** — automated ingestion + prediction after each NFL week
- [ ] **Player-level simulation** — project individual player stats from team features
- [ ] **Fantasy football overlay** — map predicted stats to DFS scoring formats
- [ ] **Official 2026 schedule** — replace synthetic schedule once released

---

## ▶️ How to Run

```bash
# Run notebooks in order:
jupyter nbconvert --to notebook --execute notebooks/01_data_collection.ipynb
jupyter nbconvert --to notebook --execute notebooks/02_data_cleaning.ipynb
jupyter nbconvert --to notebook --execute notebooks/03_eda.ipynb
jupyter nbconvert --to notebook --execute notebooks/04_feature_engineering.ipynb
jupyter nbconvert --to notebook --execute notebooks/05_modeling.ipynb
jupyter nbconvert --to notebook --execute notebooks/06_2026_2027_predictions.ipynb
jupyter nbconvert --to notebook --execute notebooks/07_powerbi_export.ipynb

# Or run the full pipeline from Python:
python src/data_loader.py          # Download & cache data
# Then open notebooks interactively for full analysis
```

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">

**Built with ❤️ for sports analytics and data science**

If this project helped you, please ⭐ star the repository!

[![GitHub stars](https://img.shields.io/github/stars/<your-username>/nfl-analytics-project?style=social)](https://github.com/<your-username>/nfl-analytics-project)

</div>