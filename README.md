# World Cup 2026 Match Win Probability Predictor ⚽

A live Streamlit app that combines 49,000+ historical international football results with real-time 2026 World Cup data to predict match outcomes and simulate the full knockout bracket.

## Features

- **Match Win Probability Predictor** — Select any two teams and get home win / draw / away win probabilities from a logistic regression model trained on 49,000+ international results
- **Monte Carlo Knockout Bracket Simulator** — Simulates the full Round of 32 knockout tournament up to 2,000 times using live group standings, producing champion probabilities and round-by-round heatmaps
- **Head-to-Head Deep Dive** — Historical matchup stats, biggest victories, World Cup record, and a 10-year cumulative wins trend chart
- **Live Score Integration** — Real-time 2026 World Cup scores via the ESPN API, with fallbacks to worldcup26.ir and openfootball; auto-refreshes every 5 minutes
- **Team Rankings** — Ranks all qualified teams by average win probability against 10 benchmark nations
- **Dark / Light theme toggle**

## Tech Stack

- Python
- Streamlit
- scikit-learn (Logistic Regression)
- Plotly
- pandas / NumPy
- ESPN REST API (live scores)
- Monte Carlo simulation

## Data Sources

- [martj42/international_results](https://github.com/martj42/international_results) — 49,000+ international match results (1872–2026)
- ESPN Scoreboard API — real-time 2026 World Cup scores
- [worldcup26.ir](https://worldcup26.ir) — secondary live data
- [openfootball/worldcup.json](https://github.com/openfootball/worldcup.json) — tertiary fallback

## Model

Logistic regression with 15 features per matchup (win rate, avg goals scored/conceded, recent form, World Cup win rate — both raw and differential). Trained on all available historical matches. Accuracy ~55%.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```
