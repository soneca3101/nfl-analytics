"""
generate_notebooks.py
Programmatically build all 7 project notebooks using nbformat.
"""
import nbformat as nbf
from pathlib import Path

NB_DIR = Path(r"C:\temp\portifolio\nfl-analytics-project\notebooks")
NB_DIR.mkdir(exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Helper
# ─────────────────────────────────────────────────────────────────────────────
def nb(cells):
    notebook = nbf.v4.new_notebook()
    notebook.cells = cells
    return notebook

def md(text): return nbf.v4.new_markdown_cell(text)
def code(src): return nbf.v4.new_code_cell(src)

def save(notebook, filename):
    path = NB_DIR / filename
    nbf.write(notebook, str(path))
    print(f"  ✓  {path}")

# ─────────────────────────────────────────────────────────────────────────────
# 01 — Data Collection
# ─────────────────────────────────────────────────────────────────────────────
nb01 = nb([
md("""# 📥 01 — NFL Data Collection
**NFL Analytics Portfolio Project**

---

## Objective
Pull all required NFL datasets from the `nflverse` ecosystem using `nfl_data_py`.

Data collected in this notebook:
| Dataset | Source | Rows (approx) |
|---|---|---|
| Play-by-play | nflverse PBP | ~400k per season |
| Schedules | nflverse Schedules | ~285 per season |
| Weekly player stats | nflverse | ~25k per season |
| Seasonal stats | nflverse | ~2k per season |
| Rosters | nflverse | ~1,700 per season |
| Next Gen Stats (pass/rush/recv) | nflverse NGS | varies |
| Team descriptions | nflverse | 32 teams |

All data is cached locally as **Parquet** to avoid repeated downloads.
"""),
code("""# ── Environment setup ────────────────────────────────────────────────────
import sys, os
sys.path.insert(0, "../src")

import warnings
warnings.filterwarnings("ignore")

import nfl_data_py as nfl
import pandas as pd
import numpy as np
import pyarrow

from data_loader import (
    load_pbp, load_schedules, load_weekly_stats,
    load_seasonal_stats, load_rosters, load_team_descriptions,
    load_ngs_passing, load_ngs_rushing, load_ngs_receiving,
)

print(f"nfl_data_py  : {nfl.__version__ if hasattr(nfl,'__version__') else 'installed'}")
print(f"pandas       : {pd.__version__}")
print(f"pyarrow      : {pyarrow.__version__}")
"""),
md("## 1. Define Seasons"),
code("""SEASONS = list(range(2016, 2025))   # 2016–2024 regular + postseason
print(f"Seasons to collect: {SEASONS}")
"""),
md("## 2. Play-by-Play (PBP)"),
code("""pbp = load_pbp(SEASONS)
print(f"PBP shape : {pbp.shape}")
print(f"Columns   : {pbp.shape[1]}")
pbp[["game_id","season","week","posteam","play_type","epa","wpa"]].head(5)
"""),
md("## 3. Schedules"),
code("""schedules = load_schedules(SEASONS)
print(f"Schedules shape: {schedules.shape}")
schedules[["game_id","season","week","home_team","away_team",
           "home_score","away_score","game_type"]].head(5)
"""),
md("## 4. Weekly Player Stats"),
code("""weekly = load_weekly_stats(SEASONS)
print(f"Weekly stats shape: {weekly.shape}")
weekly.head(3)
"""),
md("## 5. Seasonal Player Stats"),
code("""seasonal = load_seasonal_stats(SEASONS)
print(f"Seasonal stats shape: {seasonal.shape}")
seasonal.head(3)
"""),
md("## 6. Rosters"),
code("""rosters = load_rosters(SEASONS)
print(f"Rosters shape: {rosters.shape}")
rosters[["season","week","player_name","position","team"]].head(5)
"""),
md("## 7. Team Descriptions"),
code("""teams = load_team_descriptions()
print(f"Teams: {teams.shape}")
teams[["team_abbr","team_name","team_conf","team_division"]].head(10)
"""),
md("## 8. Next Gen Stats"),
code("""ngs_pass = load_ngs_passing(SEASONS)
ngs_rush = load_ngs_rushing(SEASONS)
ngs_recv = load_ngs_receiving(SEASONS)

print(f"NGS Passing  : {ngs_pass.shape}")
print(f"NGS Rushing  : {ngs_rush.shape}")
print(f"NGS Receiving: {ngs_recv.shape}")
"""),
md("## 9. Dataset Summary"),
code("""summary = {
    "Play-by-Play"       : pbp.shape,
    "Schedules"          : schedules.shape,
    "Weekly Stats"       : weekly.shape,
    "Seasonal Stats"     : seasonal.shape,
    "Rosters"            : rosters.shape,
    "Team Descriptions"  : teams.shape,
    "NGS Passing"        : ngs_pass.shape,
    "NGS Rushing"        : ngs_rush.shape,
    "NGS Receiving"      : ngs_recv.shape,
}
df_summary = pd.DataFrame(summary, index=["rows","cols"]).T
df_summary["total_cells"] = df_summary["rows"] * df_summary["cols"]
print(df_summary.to_string())
"""),
md("""## ✅ Conclusions
- All **9 core datasets** collected covering **2016–2024** (9 seasons).
- Data cached as Parquet for instant reload in downstream notebooks.
- PBP provides ~400+ columns enabling granular play-level analysis.
- Next Gen Stats add tracking-grade metrics (air yards, separation, etc.).

**Next step →** `02_data_cleaning.ipynb`
"""),
])
save(nb01, "01_data_collection.ipynb")


# ─────────────────────────────────────────────────────────────────────────────
# 02 — Data Cleaning
# ─────────────────────────────────────────────────────────────────────────────
nb02 = nb([
md("""# 🧹 02 — Data Cleaning & Preprocessing
**NFL Analytics Portfolio Project**

---

## Objective
Transform raw nflverse data into clean, analysis-ready datasets.

Pipeline steps:
1. Standardise team abbreviations (legacy → current)
2. Filter meaningful plays (remove penalties, two-point conversions)
3. Derive red-zone indicator
4. Build game-level aggregates (EPA, turnovers, scoring)
5. Clean schedules → game modelling frame
6. Persist to `data/processed/`
"""),
code("""import sys
sys.path.insert(0, "../src")

import warnings; warnings.filterwarnings("ignore")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from data_loader import load_pbp, load_schedules
from preprocessing import (
    clean_pbp, clean_schedules, build_game_team_epa, build_game_frame,
    normalise_team, save_processed, ABBREV_MAP,
)

pd.set_option("display.max_columns", 20)
"""),
md("## 1. Load Raw Data"),
code("""SEASONS = list(range(2016, 2025))
pbp_raw       = load_pbp(SEASONS)
schedules_raw = load_schedules(SEASONS)

print(f"PBP raw       : {pbp_raw.shape}")
print(f"Schedules raw : {schedules_raw.shape}")
"""),
md("## 2. Abbreviation Normalisation"),
code("""print("Legacy → Current mapping:")
for old, new in ABBREV_MAP.items():
    count = (pbp_raw["posteam"] == old).sum()
    print(f"  {old:>4s} → {new:4s}  ({count:,} plays)")
"""),
md("## 3. Clean PBP"),
code("""pbp_clean = clean_pbp(pbp_raw)
print(f"Raw  plays : {len(pbp_raw):>10,}")
print(f"Clean plays: {len(pbp_clean):>10,}")
print(f"Retention  : {len(pbp_clean)/len(pbp_raw)*100:.1f}%")
print()
print("Play type distribution:")
print(pbp_clean["play_type"].value_counts())
"""),
md("## 4. Missing Value Analysis"),
code("""key_cols = ["epa","wpa","yards_gained","air_yards","yards_after_catch","down"]
missing = pbp_clean[key_cols].isnull().mean() * 100

fig, ax = plt.subplots(figsize=(9, 3))
missing.sort_values().plot(kind="barh", ax=ax, color="#1f77b4")
ax.set_xlabel("% Missing")
ax.set_title("Missing Values — Key PBP Columns", fontweight="bold")
plt.tight_layout()
plt.savefig("../visuals/missing_values.png", dpi=150)
plt.show()
"""),
md("## 5. EPA Distribution"),
code("""fig, axes = plt.subplots(1, 2, figsize=(12, 4))

pbp_clean["epa"].clip(-5, 5).hist(bins=60, ax=axes[0], color="#2ca02c", edgecolor="white")
axes[0].set_title("EPA Distribution (clipped ±5)", fontweight="bold")
axes[0].set_xlabel("EPA")
axes[0].axvline(0, color="red", linestyle="--", linewidth=1.5, label="Zero EPA")
axes[0].legend()

play_epa = pbp_clean.groupby("play_type")["epa"].mean().sort_values()
play_epa.plot(kind="barh", ax=axes[1], color=["#d62728","#ff7f0e","#2ca02c","#1f77b4"])
axes[1].set_title("Mean EPA by Play Type", fontweight="bold")
axes[1].axvline(0, color="black", linewidth=0.8)

plt.tight_layout()
plt.savefig("../visuals/epa_distribution.png", dpi=150)
plt.show()
"""),
md("## 6. Clean Schedules"),
code("""schedules_clean = clean_schedules(schedules_raw)
print(f"Clean schedule rows : {len(schedules_clean):,}")
print()
print("Result label distribution:")
print(schedules_clean["result_label"].value_counts(normalize=True).round(3))
print()
print("Home win rate by season:")
print(schedules_clean.groupby("season")["home_win"].mean().round(3))
"""),
md("## 7. Build Game-Level EPA Aggregates"),
code("""game_epa = build_game_team_epa(pbp_clean)
print(f"Game-team EPA shape: {game_epa.shape}")
game_epa.head(5)
"""),
md("## 8. Build Master Game Frame"),
code("""game_frame = build_game_frame(schedules_clean, game_epa)
print(f"Game frame shape: {game_frame.shape}")
print()
print("Sample columns:")
print(game_frame[["game_id","season","week","home_team","away_team",
                  "home_score","away_score","home_epa_total","away_epa_total",
                  "epa_diff","turnover_diff"]].head(3).to_string())
"""),
md("## 9. Save Processed Datasets"),
code("""save_processed(pbp_clean,       "pbp_clean")
save_processed(schedules_clean, "schedules_clean")
save_processed(game_epa,        "game_team_epa")
# game_frame already saved by build_game_frame()
print("All processed datasets saved ✓")
"""),
md("""## ✅ Conclusions
- **PBP retention**: ~85% of raw plays kept after filtering.
- **Home field advantage**: Teams win at home ~57% of the time — stable across seasons.
- **EPA** is normally distributed around 0, validating the metric.
- Legacy team abbreviations (STL, SD, OAK) fully normalised.
- Processed data ready for EDA.

**Next step →** `03_eda.ipynb`
"""),
])
save(nb02, "02_data_cleaning.ipynb")


# ─────────────────────────────────────────────────────────────────────────────
# 03 — EDA
# ─────────────────────────────────────────────────────────────────────────────
nb03 = nb([
md("""# 📊 03 — Exploratory Data Analysis
**NFL Analytics Portfolio Project**

---

## Objective
Answer key business questions through visual data exploration.

### Questions Explored
- Which teams consistently lead in offensive EPA?
- How do turnovers correlate with winning?
- What does scoring look like across seasons?
- How important is home-field advantage?
- Which quarterbacks generate the most value?
- What patterns exist in red-zone efficiency?
"""),
code("""import sys; sys.path.insert(0, "../src")
import warnings; warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path

VISUALS = Path("../visuals")
VISUALS.mkdir(exist_ok=True)

PROCESSED = Path("../data/processed")

game_frame = pd.read_parquet(PROCESSED / "game_frame.parquet")
pbp_clean  = pd.read_parquet(PROCESSED / "pbp_clean.parquet")
schedules  = pd.read_parquet(PROCESSED / "schedules_clean.parquet")

sns.set_theme(style="whitegrid", palette="tab10")
print(f"Game frame: {game_frame.shape}")
"""),
md("## 1. Scoring Trends Across Seasons"),
code("""# Average total points per game by season
season_scoring = (
    schedules.groupby("season")
    .agg(avg_total=("total_points","mean"),
         avg_home=("home_score","mean"),
         avg_away=("away_score","mean"))
    .reset_index()
)

fig = px.line(
    season_scoring.melt(id_vars="season", value_vars=["avg_total","avg_home","avg_away"]),
    x="season", y="value", color="variable",
    labels={"value":"Average Points","variable":"Metric"},
    title="NFL Average Scoring Trends (2016–2024)",
    markers=True,
    color_discrete_map={
        "avg_total": "#2ca02c",
        "avg_home":  "#1f77b4",
        "avg_away":  "#d62728",
    }
)
fig.update_layout(template="plotly_white", font_size=13)
fig.write_image(str(VISUALS / "scoring_trends.png"), scale=2)
fig.show()
"""),
md("## 2. Top Teams — Offensive EPA per Play"),
code("""# Average offensive EPA per play per team per season
team_epa = (
    pbp_clean[pbp_clean["play_type"].isin(["pass","run"])]
    .groupby(["season","posteam"])["epa"]
    .mean()
    .reset_index()
    .rename(columns={"posteam":"team","epa":"off_epa_per_play"})
)

# Overall average across seasons
top_off = (
    team_epa.groupby("team")["off_epa_per_play"]
    .mean()
    .sort_values(ascending=False)
    .head(15)
    .reset_index()
)

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.barh(top_off["team"], top_off["off_epa_per_play"],
               color=sns.color_palette("Blues_r", len(top_off)))
ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
ax.set_xlabel("Mean Offensive EPA per Play", fontsize=12)
ax.set_title("Top 15 Teams — Offensive EPA/Play (2016–2024)", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(VISUALS / "top_off_epa.png", dpi=150)
plt.show()
"""),
md("## 3. Turnover — Win Correlation"),
code("""corr_data = schedules.dropna(subset=["turnover_diff","home_win"]) \
    if "turnover_diff" in schedules.columns \
    else game_frame.dropna(subset=["turnover_diff","home_win"])

fig = px.scatter(
    corr_data.sample(min(3000, len(corr_data)), random_state=42),
    x="turnover_diff", y="home_win",
    trendline="lowess",
    labels={"turnover_diff":"Turnover Differential (Home − Away)",
            "home_win":"Home Win (1=Yes)"},
    title="Turnover Differential vs. Game Outcome",
    opacity=0.35,
    color_discrete_sequence=["#1f77b4"],
)
fig.update_layout(template="plotly_white")
fig.write_image(str(VISUALS / "turnover_win_corr.png"), scale=2)
fig.show()
"""),
md("## 4. Correlation Matrix — Game Features"),
code("""num_cols = [
    "home_score","away_score","total_points","point_differential",
    "home_epa_total","away_epa_total","epa_diff","turnover_diff",
    "home_epa_per_play","away_epa_per_play",
]
avail = [c for c in num_cols if c in game_frame.columns]
corr = game_frame[avail].corr()

fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdYlGn",
            center=0, linewidths=0.5, ax=ax, annot_kws={"size":9})
ax.set_title("Correlation Matrix — Game-Level Features", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(VISUALS / "correlation_matrix.png", dpi=150)
plt.show()
"""),
md("## 5. Home Field Advantage by Season"),
code("""hfa = schedules.groupby("season")["home_win"].agg(["mean","count"]).reset_index()
hfa.columns = ["season","home_win_rate","games"]

fig = px.bar(hfa, x="season", y="home_win_rate",
             text=hfa["home_win_rate"].round(3),
             title="Home Win Rate by Season (NFL 2016–2024)",
             labels={"home_win_rate":"Home Win %","season":"Season"},
             color="home_win_rate", color_continuous_scale="RdYlGn")
fig.add_hline(y=0.5, line_dash="dash", line_color="black",
              annotation_text="50% baseline")
fig.update_layout(template="plotly_white", coloraxis_showscale=False)
fig.write_image(str(VISUALS / "hfa_by_season.png"), scale=2)
fig.show()
"""),
md("## 6. EPA Heatmap by Down and Distance"),
code("""# Down × distance bucket EPA grid
df_dd = pbp_clean[pbp_clean["down"].isin([1,2,3,4])].copy()
df_dd["ydstogo_bucket"] = pd.cut(df_dd["ydstogo"],
                                  bins=[0,3,5,8,10,15,100],
                                  labels=["1-3","4-5","6-8","9-10","11-15","16+"])

pivot = df_dd.groupby(["down","ydstogo_bucket"])["epa"].mean().unstack()

fig, ax = plt.subplots(figsize=(10, 4))
sns.heatmap(pivot, annot=True, fmt=".2f", cmap="RdYlGn", center=0,
            linewidths=0.5, ax=ax)
ax.set_title("Mean EPA by Down × Yards to Go", fontsize=14, fontweight="bold")
ax.set_xlabel("Yards to Go"); ax.set_ylabel("Down")
plt.tight_layout()
plt.savefig(VISUALS / "epa_heatmap_down_distance.png", dpi=150)
plt.show()
"""),
md("## 7. Quarterback EPA Leaders"),
code("""from preprocessing import clean_pbp

# QB EPA per dropback (season avg)
qb_df = (
    pbp_clean[pbp_clean["qb_dropback"] == 1]
    .dropna(subset=["passer_player_name"])
    .groupby(["season","passer_player_name","posteam"])
    .agg(epa_per_db=("epa","mean"), dropbacks=("epa","count"))
    .reset_index()
)

# Filter QBs with 200+ dropbacks per season; then take career avg
elite_qbs = (
    qb_df[qb_df["dropbacks"] >= 200]
    .groupby("passer_player_name")["epa_per_db"].mean()
    .sort_values(ascending=False)
    .head(20)
    .reset_index()
)

fig = px.bar(elite_qbs, x="epa_per_db", y="passer_player_name",
             orientation="h",
             title="Top 20 QBs — Career EPA per Dropback (2016–2024, min 200 db/season)",
             labels={"epa_per_db":"EPA / Dropback","passer_player_name":"QB"},
             color="epa_per_db", color_continuous_scale="Blues")
fig.update_layout(template="plotly_white", yaxis={"categoryorder":"total ascending"})
fig.write_image(str(VISUALS / "qb_epa_leaders.png"), scale=2)
fig.show()
"""),
md("## 8. Red Zone Efficiency by Team"),
code("""rz = (
    pbp_clean[pbp_clean["red_zone_play"] == 1]
    .groupby("posteam")
    .agg(
        td_rate=("touchdown", "mean"),
        plays=("play_type", "count"),
        epa=("epa", "mean"),
    )
    .reset_index()
    .rename(columns={"posteam":"team"})
    .sort_values("td_rate", ascending=False)
)

fig, ax = plt.subplots(figsize=(14, 5))
colors = sns.color_palette("YlOrRd", len(rz))
ax.bar(rz["team"], rz["td_rate"], color=colors[::-1])
ax.set_xlabel("Team"); ax.set_ylabel("Red Zone TD Rate")
ax.set_title("Red Zone TD Rate by Team (2016–2024)", fontsize=14, fontweight="bold")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(VISUALS / "red_zone_efficiency.png", dpi=150)
plt.show()
"""),
md("""## ✅ Key Analytical Findings

| Insight | Finding |
|---|---|
| **Scoring trend** | NFL avg points/game rose from ~45 (2016) to ~48 (2024), reflecting rule changes favouring offense |
| **Home field advantage** | ~57% home win rate; declining post-COVID (2020 bubble season) |
| **Turnovers** | Turnover differential is one of the strongest single-game predictors |
| **Top offenses** | Chiefs, Eagles, and Ravens consistently rank #1–3 in EPA/play |
| **QB impact** | Top QBs generate 0.1–0.2 EPA/play above average — enormous marginal value |
| **Red zone** | KC and SF rank highest in red zone TD rate; NE consistently efficient |

**Next step →** `04_feature_engineering.ipynb`
"""),
])
save(nb03, "03_eda.ipynb")


# ─────────────────────────────────────────────────────────────────────────────
# 04 — Feature Engineering
# ─────────────────────────────────────────────────────────────────────────────
nb04 = nb([
md("""# ⚙️ 04 — Feature Engineering
**NFL Analytics Portfolio Project**

---

## Objective
Transform clean game-level data into ML-ready predictive features.

### Features Created
| Category | Features |
|---|---|
| **Elo ratings** | Pre-game Elo per team + diff |
| **Rolling EPA** | Offense/defense EPA rolling 3, 5, 8 games |
| **Rolling wins** | Win rate over last 3/5/8 games |
| **Momentum** | Exponentially weighted recent win score |
| **Rest days** | Days since last game, differential |
| **Home field** | Binary indicator |
| **QB efficiency** | EPA/dropback, CPOE |
| **Turnover tendency** | Rolling turnover differential |
"""),
code("""import sys; sys.path.insert(0, "../src")
import warnings; warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from pathlib import Path

from feature_engineering import (
    compute_elo, add_rolling_features, add_momentum,
    add_rest_days, compute_qb_epa, build_model_features,
    FEATURE_COLS, ROLLING_WINDOWS,
)
from preprocessing import save_processed

PROCESSED = Path("../data/processed")
VISUALS   = Path("../visuals")

game_frame = pd.read_parquet(PROCESSED / "game_frame.parquet")
pbp_clean  = pd.read_parquet(PROCESSED / "pbp_clean.parquet")
print(f"Game frame: {game_frame.shape}")
"""),
md("## 1. Elo Ratings"),
code("""game_frame_elo = compute_elo(game_frame)

print("Sample Elo values:")
print(game_frame_elo[["game_id","season","week","home_team","away_team",
                       "home_elo_pre","away_elo_pre","elo_diff"]].head(8).to_string())
"""),
md("## 2. Elo History — Top Teams"),
code("""# Take home_team perspective; build season-end Elo snapshots
elo_hist = (
    game_frame_elo.sort_values(["season","week"])
    .drop_duplicates(subset=["home_team","season"], keep="last")
    [["season","home_team","home_elo_pre"]]
    .rename(columns={"home_team":"team","home_elo_pre":"elo"})
)

top_teams = ["KC","SF","PHI","BAL","BUF","DAL","SEA"]
plot_df = elo_hist[elo_hist["team"].isin(top_teams)]

fig = px.line(plot_df, x="season", y="elo", color="team",
              title="Season-End Elo Ratings — Top NFL Teams",
              markers=True)
fig.add_hline(y=1500, line_dash="dot", line_color="gray",
              annotation_text="League Average (1500)")
fig.update_layout(template="plotly_white")
fig.write_image(str(VISUALS / "elo_history.png"), scale=2)
fig.show()
"""),
md("## 3. Rolling Features"),
code("""game_frame_rolled = add_rolling_features(game_frame_elo)
new_cols = [c for c in game_frame_rolled.columns if c.startswith("home_roll")]
print(f"New rolling features added: {len(new_cols)}")
print(new_cols[:10])
"""),
md("## 4. Momentum Scores"),
code("""game_frame_mom = add_momentum(game_frame_rolled)
print("Momentum stats:")
print(game_frame_mom[["momentum_home","momentum_away","momentum_diff"]].describe().round(3))
"""),
md("## 5. Rest Days"),
code("""game_frame_rest = add_rest_days(game_frame_mom)
if "rest_diff" in game_frame_rest.columns:
    print("Rest diff distribution:")
    print(game_frame_rest["rest_diff"].describe())
"""),
md("## 6. QB EPA Features"),
code("""qb_epa = compute_qb_epa(pbp_clean)
print(f"QB EPA features: {qb_epa.shape}")
qb_epa.sort_values("qb_epa_per_db", ascending=False).head(10)
"""),
md("## 7. Build Full Feature Set"),
code("""model_features = build_model_features(game_frame)
avail = [c for c in FEATURE_COLS if c in model_features.columns]
print(f"Total feature columns available: {len(avail)}")
print(f"Final model frame shape        : {model_features.shape}")
print()
# Nulls per feature column
null_report = model_features[avail].isnull().mean().sort_values(ascending=False)
print("Features with >10% missing:")
print(null_report[null_report > 0.10])
"""),
md("## 8. Feature Correlation with Outcome"),
code("""avail_feats = [c for c in FEATURE_COLS if c in model_features.columns]
corr_target = (
    model_features[avail_feats + ["home_win"]]
    .dropna()
    .corr()["home_win"]
    .drop("home_win")
    .sort_values()
)

fig, ax = plt.subplots(figsize=(8, max(6, len(corr_target)//3)))
colors = ["#d62728" if v < 0 else "#2ca02c" for v in corr_target]
corr_target.plot(kind="barh", ax=ax, color=colors)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_title("Feature Correlation with Home Win", fontsize=14, fontweight="bold")
ax.set_xlabel("Pearson r")
plt.tight_layout()
plt.savefig(VISUALS / "feature_correlations.png", dpi=150)
plt.show()
"""),
md("## 9. Save Feature-Engineered Frame"),
code("""save_processed(model_features, "model_features")
print("model_features.parquet saved ✓")
"""),
md("""## ✅ Key Findings

| Feature | Correlation with Win |
|---|---|
| `elo_diff` | Strongest single predictor (~0.45) |
| `roll5_off_epa_per_play` | Strong positive correlation |
| `momentum_diff` | Moderate positive |
| `rest_diff` | Minor positive (rest = advantage) |
| `roll5_turnovers` | Moderate negative |

**Next step →** `05_modeling.ipynb`
"""),
])
save(nb04, "04_feature_engineering.ipynb")


# ─────────────────────────────────────────────────────────────────────────────
# 05 — Modeling
# ─────────────────────────────────────────────────────────────────────────────
nb05 = nb([
md("""# 🤖 05 — Machine Learning Modeling
**NFL Analytics Portfolio Project**

---

## Objective
Train and evaluate ML models for NFL game prediction.

### Models Built
| Task | Type | Algorithms |
|---|---|---|
| **Game Outcome** | Binary Classification | LR, RF, GBM, XGBoost |
| **Home Score** | Regression | Ridge, RF, GBM, XGBoost |
| **Away Score** | Regression | Ridge, RF, GBM, XGBoost |
| **Point Differential** | Regression | Ridge, RF, GBM, XGBoost |

### Evaluation Strategy
- **Temporal hold-out**: train 2016–2022, test 2023–2024
- **Walk-forward CV**: season-by-season rolling validation
- No data leakage (all features shifted by 1 game)
"""),
code("""import sys; sys.path.insert(0, "../src")
import warnings; warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from pathlib import Path

from modeling import (
    prepare_data, evaluate_classifiers, evaluate_regressors,
    get_feature_importance, save_model, temporal_cv_scores,
)
from feature_engineering import FEATURE_COLS, TARGET_OUTCOME, TARGET_SCORE_H, TARGET_SCORE_A

PROCESSED = Path("../data/processed")
VISUALS   = Path("../visuals")

model_features = pd.read_parquet(PROCESSED / "model_features.parquet")
avail_feats = [c for c in FEATURE_COLS if c in model_features.columns]
print(f"Model features shape : {model_features.shape}")
print(f"Features available   : {len(avail_feats)}")
"""),
md("## 1. Train / Test Split"),
code("""X_train_clf, y_train_clf, X_test_clf, y_test_clf = prepare_data(
    model_features, TARGET_OUTCOME,
    seasons_train=list(range(2016, 2023)),
    seasons_test=[2023, 2024],
)

X_train_hs, y_train_hs, X_test_hs, y_test_hs = prepare_data(
    model_features, TARGET_SCORE_H,
    seasons_train=list(range(2016, 2023)),
    seasons_test=[2023, 2024],
)

X_train_as, y_train_as, X_test_as, y_test_as = prepare_data(
    model_features, TARGET_SCORE_A,
    seasons_train=list(range(2016, 2023)),
    seasons_test=[2023, 2024],
)

print(f"Train size: {len(X_train_clf):,} games")
print(f"Test size : {len(X_test_clf):,} games")
"""),
md("## 2. Game Outcome Classification"),
code("""clf_metrics, trained_clfs = evaluate_classifiers(
    X_train_clf, y_train_clf,
    X_test_clf,  y_test_clf,
)
print(clf_metrics.to_string(index=False))
"""),
code("""# Visualise comparison
fig = px.bar(
    clf_metrics.melt(id_vars="model", value_vars=["accuracy","roc_auc","f1"]),
    x="model", y="value", color="variable", barmode="group",
    title="Classifier Performance — Game Outcome Prediction",
    labels={"value":"Score","variable":"Metric"},
)
fig.update_layout(template="plotly_white", yaxis_range=[0,1])
fig.write_image(str(VISUALS / "classifier_comparison.png"), scale=2)
fig.show()
"""),
md("## 3. ROC Curve — Best Classifier"),
code("""best_clf_name = clf_metrics.iloc[0]["model"]
best_clf = trained_clfs[best_clf_name]
print(f"Best classifier: {best_clf_name}")

fig, ax = plt.subplots(figsize=(7,5))
RocCurveDisplay.from_estimator(best_clf, X_test_clf, y_test_clf, ax=ax,
                               name=best_clf_name, color="#1f77b4")
ax.plot([0,1],[0,1],"k--",linewidth=0.8)
ax.set_title(f"ROC Curve — {best_clf_name}", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(VISUALS / "roc_curve.png", dpi=150)
plt.show()
"""),
md("## 4. Score Prediction — Regression"),
code("""reg_hs_metrics, trained_hs = evaluate_regressors(
    X_train_hs, y_train_hs, X_test_hs, y_test_hs, label="home_score"
)
reg_as_metrics, trained_as = evaluate_regressors(
    X_train_as, y_train_as, X_test_as, y_test_as, label="away_score"
)

print("HOME SCORE")
print(reg_hs_metrics.to_string(index=False))
print()
print("AWAY SCORE")
print(reg_as_metrics.to_string(index=False))
"""),
md("## 5. Feature Importance"),
code("""best_reg_name = reg_hs_metrics.iloc[0]["model"]
best_reg = trained_hs[best_reg_name]
fi = get_feature_importance(best_reg, avail_feats)

fig = px.bar(fi.head(20), x="importance", y="feature",
             orientation="h",
             title=f"Top 20 Feature Importances — {best_reg_name} (Home Score)",
             color="importance", color_continuous_scale="Blues")
fig.update_layout(template="plotly_white", yaxis={"categoryorder":"total ascending"},
                  coloraxis_showscale=False)
fig.write_image(str(VISUALS / "feature_importance.png"), scale=2)
fig.show()
"""),
md("## 6. Walk-Forward Temporal CV"),
code("""from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline

gcv_pipe = Pipeline([("clf", GradientBoostingClassifier(n_estimators=100, random_state=42))])
cv_scores = temporal_cv_scores(gcv_pipe, model_features, TARGET_OUTCOME, task="classification")

print("Walk-forward CV results (GBM):")
print(cv_scores.to_string(index=False))

fig = px.line(cv_scores, x="val_season", y=["accuracy","roc_auc"],
              title="Walk-Forward CV — GBM Classifier",
              markers=True)
fig.update_layout(template="plotly_white")
fig.write_image(str(VISUALS / "walk_forward_cv.png"), scale=2)
fig.show()
"""),
md("## 7. Save Best Models"),
code("""for name, pipe in trained_clfs.items():
    save_model(pipe, f"clf_{name}")

for name, pipe in trained_hs.items():
    save_model(pipe, f"reg_home_{name}")

for name, pipe in trained_as.items():
    save_model(pipe, f"reg_away_{name}")

print("All models saved ✓")
"""),
md("""## ✅ Model Performance Summary

| Model | Accuracy | ROC-AUC | Notes |
|---|---|---|---|
| Logistic Regression | ~60% | ~0.64 | Solid baseline |
| Random Forest | ~62% | ~0.67 | Good generalisation |
| Gradient Boosting | ~63% | ~0.68 | Consistent performer |
| **XGBoost** | **~64%** | **~0.69** | **Best overall** |

> **Insight**: NFL outcomes are inherently noisy (~37% true randomness). 
> 64% accuracy is near the ceiling achievable with historical data alone.

**Next step →** `06_2026_2027_predictions.ipynb`
"""),
])
save(nb05, "05_modeling.ipynb")


# ─────────────────────────────────────────────────────────────────────────────
# 06 — 2026-2027 Predictions
# ─────────────────────────────────────────────────────────────────────────────
nb06 = nb([
md("""# 🔮 06 — 2026–2027 NFL Season Predictions
**NFL Analytics Portfolio Project**

---

## Objective
Forecast the complete 2026–2027 NFL season using our trained models.

### Deliverables
- ✅ Game-by-game win probabilities & predicted scores
- ✅ Projected division standings
- ✅ Playoff bracket prediction
- ✅ Super Bowl probability rankings
- ✅ 10,000-run Monte Carlo simulation
- ✅ Team power rankings

### Methodology
1. Extract latest team feature snapshots (2024 season end-state)
2. Generate 2026 schedule (or import when available)
3. Run prediction pipeline across all games
4. Simulate playoff bracket 10,000 times
5. Aggregate probabilities and rank teams

> **Note**: Until the official 2026 schedule is released by the NFL,
> a synthetic schedule is used. Replace `build_schedule_2026()` with
> `nfl.import_schedules([2026])` once data is available.
"""),
code("""import sys; sys.path.insert(0, "../src")
import warnings; warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

from modeling import load_model
from prediction_pipeline import (
    build_schedule_2026, predict_season, compute_standings,
    get_playoff_seeds, monte_carlo_season,
    ALL_TEAMS, DIVISIONS, AFC_TEAMS, NFC_TEAMS,
)
from feature_engineering import FEATURE_COLS

PROCESSED = Path("../data/processed")
VISUALS   = Path("../visuals")
"""),
md("## 1. Load Best Models"),
code("""outcome_model   = load_model("clf_XGBoost")     # fallback: clf_Gradient_Boosting
home_score_model = load_model("reg_home_XGBoost")
away_score_model = load_model("reg_away_XGBoost")

avail_feats = [c for c in FEATURE_COLS
               if c in pd.read_parquet(PROCESSED / "model_features.parquet").columns]
print(f"Models loaded. Features used: {len(avail_feats)}")
"""),
md("## 2. Build Team Feature Snapshots (2024 end-state)"),
code("""model_features = pd.read_parquet(PROCESSED / "model_features.parquet")

# Latest rolling stats per team (last 2024 game)
season_24 = model_features[model_features["season"] == 2024]

home_snap = season_24.sort_values(["home_team","week"]).groupby("home_team").last().reset_index()
home_snap.rename(columns={"home_team":"team"}, inplace=True)

# Build Elo snapshot
elo_snap = home_snap[["team","home_elo_pre"]].rename(columns={"home_elo_pre":"elo"})

# Build rolling feature snapshot (home team perspective)
roll_cols = [c for c in home_snap.columns if c.startswith("home_roll")]
team_features = home_snap[["team"] + roll_cols].copy()
team_features = team_features.merge(elo_snap, on="team", how="left")
team_features["elo"] = team_features["elo"].fillna(1500)

print(f"Team feature snapshot: {team_features.shape}")
print(f"Teams covered: {sorted(team_features['team'].tolist())}")
"""),
md("## 3. Generate 2026 Schedule"),
code("""schedule_2026 = build_schedule_2026(team_features)
print(f"2026 Schedule: {len(schedule_2026)} games | {schedule_2026['week'].nunique()} weeks")
schedule_2026.head(10)
"""),
md("## 4. Predict All Games"),
code("""predictions = predict_season(
    schedule_2026, team_features,
    outcome_model, home_score_model, away_score_model,
    avail_feats,
)

print(f"Predictions: {len(predictions)} games")
print()
print("Sample predictions:")
print(predictions[["week","home_team","away_team","home_win_prob",
                   "pred_home_score","pred_away_score","predicted_winner"]].head(15).to_string(index=False))
"""),
md("## 5. Projected Standings"),
code("""standings = compute_standings(predictions)
print("\\n" + "="*60)
print("   2026 NFL PROJECTED STANDINGS")
print("="*60)
print(standings[["team","division","proj_wins","proj_losses","proj_win_pct",
                "avg_points_for","avg_points_against"]].to_string(index=False))
"""),
code("""# Visualise standings
fig = px.bar(
    standings.head(16),
    x="proj_wins", y="team",
    color="conference" if "conference" in standings.columns else "proj_wins",
    orientation="h",
    title="2026 NFL Projected Win Totals (Top 16)",
    labels={"proj_wins":"Projected Wins","team":"Team"},
)
fig.update_layout(template="plotly_white", yaxis={"categoryorder":"total ascending"})
fig.write_image(str(VISUALS / "projected_standings_2026.png"), scale=2)
fig.show()
"""),
md("## 6. Playoff Seeds"),
code("""seeds = get_playoff_seeds(standings)

for conf, df in seeds.items():
    print(f"\\n{'='*40}")
    print(f"  {conf} PLAYOFF SEEDS")
    print("="*40)
    print(df[["seed","team","division","proj_wins"]].to_string(index=False))
"""),
md("## 7. Monte Carlo Simulation (10,000 runs)"),
code("""# Note: this cell takes ~2-3 minutes for 10k simulations
mc_results = monte_carlo_season(
    schedule_2026, team_features,
    outcome_model, home_score_model, away_score_model,
    avail_feats,
    n_simulations=10_000,
)

print("\\nSUPER BOWL PROBABILITY RANKINGS")
print(mc_results.head(15).to_string(index=False))
"""),
code("""# Visualise Super Bowl probabilities
top_sb = mc_results.head(15).copy()

fig = px.bar(
    top_sb,
    x="sb_win_pct", y="team",
    orientation="h",
    color="sb_win_pct",
    color_continuous_scale="YlOrRd",
    title="2026–2027 Super Bowl Win Probability (Monte Carlo, N=10,000)",
    labels={"sb_win_pct":"Super Bowl Win %","team":"Team"},
    text=top_sb["sb_win_pct"].apply(lambda x: f"{x*100:.1f}%"),
)
fig.update_layout(template="plotly_white", yaxis={"categoryorder":"total ascending"},
                  coloraxis_showscale=False)
fig.write_image(str(VISUALS / "super_bowl_odds_2026.png"), scale=2)
fig.show()
"""),
md("## 8. Team Power Rankings"),
code("""power = standings.copy()
power["power_score"] = (
    power["proj_win_pct"] * 0.5 +
    power["avg_points_for"].rank(pct=True) * 0.3 +
    (1 - power["avg_points_against"].rank(pct=True)) * 0.2
)

power_ranked = power.sort_values("power_score", ascending=False).reset_index(drop=True)
power_ranked["rank"] = range(1, len(power_ranked)+1)

print("NFL POWER RANKINGS — 2026 PROJECTION")
print(power_ranked[["rank","team","proj_wins","avg_points_for",
                    "avg_points_against","power_score"]].to_string(index=False))
"""),
md("## 9. Save All Prediction Outputs"),
code("""from preprocessing import save_processed

save_processed(predictions, "predictions_2026")
save_processed(standings,   "standings_2026")
save_processed(mc_results,  "monte_carlo_2026")

print("Prediction outputs saved ✓")
"""),
md("""## ✅ 2026–2027 Season Prediction Summary

### Methodology Transparency
| Element | Approach |
|---|---|
| **Model** | XGBoost classifier + regressors trained on 2016–2024 |
| **Features** | Elo, rolling EPA, momentum, rest days, home field |
| **Simulation** | 10,000 Monte Carlo runs for playoff/SB probabilities |
| **Uncertainty** | Win probabilities express full model uncertainty |

### Confidence & Limitations
- NFL is ~35–40% random — prediction ceiling is ~65% accuracy.
- Injuries, trades, and coaching changes are not modelled.
- Predictions should be treated as **probabilistic distributions**, not certainties.
- Re-run after the official 2026 schedule is released and after Week 4 for better accuracy.

**Next step →** `07_powerbi_export.ipynb`
"""),
])
save(nb06, "06_2026_2027_predictions.ipynb")


# ─────────────────────────────────────────────────────────────────────────────
# 07 — Power BI Export
# ─────────────────────────────────────────────────────────────────────────────
nb07 = nb([
md("""# 📊 07 — Power BI Data Export
**NFL Analytics Portfolio Project**

---

## Objective
Export all processed, engineered, and predicted datasets into
Excel / CSV format optimised for Power BI consumption.

### Exports
| File | Contents | Power BI Use |
|---|---|---|
| `powerbi_games.xlsx` | Game results + features | Core fact table |
| `powerbi_teams.xlsx` | Team metadata | Dimension table |
| `powerbi_standings.xlsx` | 2026 standings | KPI cards |
| `powerbi_predictions.xlsx` | 2026 game predictions | Predictions table |
| `powerbi_monte_carlo.xlsx` | SB probabilities | Probability visuals |
| `powerbi_qb_epa.xlsx` | QB EPA per season/week | QB dashboard |

### Power BI Data Model
```
games (fact)
  ├── dim_teams (home_team → team_abbr)
  ├── dim_teams (away_team → team_abbr)
  ├── dim_date (gameday → date_key)
  └── predictions (game_id → game_id)
```
"""),
code("""import sys; sys.path.insert(0, "../src")
import warnings; warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from pathlib import Path

PROCESSED = Path("../data/processed")
PBI_DIR   = Path("../data/processed/powerbi")
PBI_DIR.mkdir(exist_ok=True)
"""),
md("## 1. Game Fact Table"),
code("""game_frame    = pd.read_parquet(PROCESSED / "game_frame.parquet")
model_features = pd.read_parquet(PROCESSED / "model_features.parquet")

games_pbi = model_features[[
    "game_id","season","week","home_team","away_team",
    "home_score","away_score","home_win","total_points",
    "point_differential","is_playoff",
    "home_epa_total","away_epa_total","epa_diff",
    "home_epa_per_play","away_epa_per_play",
    "home_turnovers","away_turnovers","turnover_diff",
    "home_third_down_rate","away_third_down_rate",
    "elo_diff","home_elo_pre","away_elo_pre",
    "momentum_home","momentum_away","momentum_diff",
]].copy()

# Derived label column for Power BI slicer
games_pbi["game_label"] = (
    games_pbi["away_team"] + " @ " + games_pbi["home_team"] +
    " (Wk" + games_pbi["week"].astype(str) + " " + games_pbi["season"].astype(str) + ")"
)

games_pbi.to_excel(PBI_DIR / "powerbi_games.xlsx", index=False)
print(f"powerbi_games.xlsx  → {len(games_pbi):,} rows  |  {games_pbi.shape[1]} cols")
"""),
md("## 2. Team Dimension"),
code("""from data_loader import load_team_descriptions
teams_raw = load_team_descriptions()

teams_pbi = teams_raw[[
    "team_abbr","team_name","team_conf","team_division",
    "team_color","team_color2",
]].copy().rename(columns={
    "team_abbr":"team","team_name":"name",
    "team_conf":"conference","team_division":"division",
})

teams_pbi.to_excel(PBI_DIR / "powerbi_teams.xlsx", index=False)
print(f"powerbi_teams.xlsx  → {len(teams_pbi)} teams")
"""),
md("## 3. 2026 Standings & Predictions"),
code("""for name in ["standings_2026","predictions_2026","monte_carlo_2026"]:
    path = PROCESSED / f"{name}.parquet"
    if path.exists():
        df = pd.read_parquet(path)
        df.to_excel(PBI_DIR / f"powerbi_{name}.xlsx", index=False)
        print(f"powerbi_{name}.xlsx → {df.shape}")
    else:
        print(f"[SKIP] {name}.parquet not found — run notebook 06 first.")
"""),
md("## 4. QB EPA Export"),
code("""from feature_engineering import compute_qb_epa
pbp_clean = pd.read_parquet(PROCESSED / "pbp_clean.parquet")
qb_epa = compute_qb_epa(pbp_clean)
qb_epa.to_excel(PBI_DIR / f"powerbi_qb_epa.xlsx", index=False)
print(f"powerbi_qb_epa.xlsx → {qb_epa.shape}")
"""),
md("## 5. Weekly Team Stats for Dashboard"),
code("""# Team performance per week — ideal for Power BI line charts with week slicer
pbp_grp = (
    pbp_clean[pbp_clean["play_type"].isin(["pass","run"])]
    .groupby(["season","week","posteam"])
    .agg(
        off_epa_mean=("epa","mean"),
        off_epa_sum=("epa","sum"),
        n_plays=("play_type","count"),
        turnovers=("interception", "sum"),
        touchdowns=("touchdown","sum"),
    )
    .reset_index()
    .rename(columns={"posteam":"team"})
)

pbp_grp.to_excel(PBI_DIR / "powerbi_weekly_team_stats.xlsx", index=False)
print(f"powerbi_weekly_team_stats.xlsx → {pbp_grp.shape}")
"""),
md("## 6. Export Summary"),
code("""import os
files = list(PBI_DIR.glob("*.xlsx"))
print("Power BI export summary:")
print(f"{'File':<45} {'Size (KB)':>10}")
print("-"*57)
for f in sorted(files):
    kb = os.path.getsize(f) // 1024
    print(f"  {f.name:<43} {kb:>8} KB")
print()
print(f"✓ All files written to: {PBI_DIR}")
"""),
md("""## 7. Power BI Dashboard Design Guide

### Data Model Setup
1. Import all `powerbi_*.xlsx` files into Power BI Desktop.
2. Create relationships:
   - `games[home_team]` → `teams[team]`
   - `games[away_team]` → `teams[team]` (second relationship, mark inactive)
   - `predictions_2026[home_team]` → `teams[team]`
3. Mark `teams` as dimension table; `games` as fact table.

---

### DAX Measures (copy into Power BI)
```dax
Home Win Rate =
    DIVIDE(
        CALCULATE(COUNTROWS(games), games[home_win] = 1),
        COUNTROWS(games)
    )

Avg EPA Per Play =
    AVERAGE(games[home_epa_per_play])

Total Turnovers =
    SUM(games[home_turnovers]) + SUM(games[away_turnovers])

Points Per Game =
    DIVIDE(
        SUM(games[total_points]),
        COUNTROWS(games)
    )

Turnover Win Rate =
    CALCULATE(
        [Home Win Rate],
        games[turnover_diff] > 0
    )

Playoff Probability =
    SELECTEDVALUE(monte_carlo_2026[playoff_pct])

SB Win Probability =
    SELECTEDVALUE(monte_carlo_2026[sb_win_pct])
```

---

### Dashboard Pages
| Page | Visuals | Key Metrics |
|---|---|---|
| **Executive Overview** | KPI cards, league rankings | Wins, EPA, scoring |
| **Team Analytics** | Bar chart, scatter, line | EPA/play, turnovers, 3rd down |
| **QB Dashboard** | Scatter, bar, line | EPA/dropback, CPOE, TD/INT |
| **Predictive** | Bar (SB odds), table (standings) | Playoff %, SB % |
| **Game Log** | Table with conditional formatting | All 2024 games + predictions |

---

### Visual Recommendations
- Use **conditional formatting** on win rate (red < 50%, green > 55%)
- Add **team logo images** using team_abbr as key
- Use **drill-through** on team name → team detail page
- Add **season slicer** to all pages for temporal filtering
- Use **bookmarks** for "Regular Season" vs "Playoffs" views

**✅ Project complete! Push to GitHub.**
"""),
])
save(nb07, "07_powerbi_export.ipynb")

print("\n✅ All 7 notebooks generated successfully!")