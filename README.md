# Football Predictor

End-to-end football match prediction system covering the top 5 European leagues and 4 African leagues. Predicts **1X2, Over/Under 2.5, and BTTS** probabilities using an ensemble of Poisson regression and XGBoost trained on rolling features (Elo, form, H2H, attack/defence strength).

## Project Status

- [x] **Stage 1** — Project scaffold: DB models, Pydantic schemas, config system
- [x] **Stage 2** — Data ingestion: football-data.org API client, FBref/Understat/SofaScore scrapers, repository layer
- [x] **Stage 3** — Feature engineering: Elo, rolling form (windows 5 & 10), H2H, attack/defence strength, FeatureBuilder (zero look-ahead)
- [x] **Stage 4** — Prediction models: Poisson, XGBoost, weighted ensemble, evaluation (RPS, Brier, AUC)
- [x] **Stage 5** — Backtesting: walk-forward CV, calibration analysis (ECE, BSS), fractional-Kelly betting simulation
- [x] **Stage 6** — CLI: `fp` command wrapping the full pipeline with Rich tables

## Quick start

### Prerequisites
- Python 3.11+  ·  [uv](https://docs.astral.sh/uv/)

```bash
# 1. Install
uv sync --extra dev

# 2. Configure
cp .env.example .env          # add FOOTBALL_DATA_API_KEY

# 3. Initialise DB
python scripts/init_db.py
python scripts/seed_leagues.py

# 4. Fetch data (two most-recent seasons, all 5 European leagues)
uv run fp fetch EPL 2024      # or: python scripts/fetch_all.py

# 5. Build features
uv run fp features --all      # or: python scripts/build_all_features.py

# 6. Train
uv run fp train --all         # or: python scripts/train_model.py --all

# 7. Generate predictions
uv run fp predict EPL 2024-25

# 8. View
uv run fp status
uv run fp upcoming --league EPL --days 14
uv run fp picks    --min-prob 0.55
uv run fp results  --league EPL --last 20
```

> **Windows users**: add `PYTHONIOENCODING=utf-8` to your `.env` (already set) and run via `uv run` to ensure Rich renders correctly.

## CLI reference

| Command | Description |
|---|---|
| `fp status` | DB summary — leagues, match counts, predictions |
| `fp fetch EPL 2024` | Ingest one league-season from football-data.org |
| `fp features [EPL 2024-25 \| --all]` | Build feature parquets |
| `fp train [EPL 2024-25 \| --all]` | Train ensemble, print eval metrics |
| `fp predict EPL 2024-25` | Store predictions for upcoming matches |
| `fp upcoming [--league] [--days 7]` | Upcoming matches + probabilities |
| `fp picks [--league] [--min-prob 0.50]` | High-confidence picks only |
| `fp results [--league] [--last 20]` | Recent results vs predictions |
| `fp backtest [EPL 2024-25]` | Walk-forward calibration + betting sim |

## League coverage

| Code | League | Sources |
|---|---|---|
| EPL | English Premier League | football-data.org, FBref, Understat |
| LALIGA | La Liga | football-data.org, FBref, Understat |
| SERIEA | Serie A | football-data.org, FBref, Understat |
| BUNDESLIGA | Bundesliga | football-data.org, FBref, Understat |
| LIGUE1 | Ligue 1 | football-data.org, FBref, Understat |
| KPL | Kenyan Premier League | SofaScore |
| NPFL | Nigeria Professional FL | SofaScore |
| PSL | South African DStv Premiership | SofaScore |
| EPL_EGY | Egyptian Premier League | SofaScore |

## API key

Register at [football-data.org](https://www.football-data.org/client/register) (free tier: 10 req/min, last 2 completed seasons). Add the key to `.env` as `FOOTBALL_DATA_API_KEY=...`.

## Backtest results (10 league-seasons, 32 walk-forward windows)

| Model | 1X2 RPS↓ | 1X2 Acc | O/U Brier↓ | O/U AUC↑ | BTTS AUC↑ |
|---|---|---|---|---|---|
| Poisson | 0.218 | 50.1% | 0.259 | 0.581 | — |
| XGBoost | 0.210 | 51.0% | 0.251 | 0.551 | 0.549 |
| **Ensemble** | **0.207** | **50.8%** | **0.250** | **0.565** | **0.541** |

Home-win ECE = 0.028, BSS = +0.10 (10% better than base rate).
O/U and BTTS calibration will improve when xG data (Understat scraper) is added.

## Running tests

```bash
uv run pytest          # 152 tests
uv run pytest -v -k backtest   # backtest suite only
```
