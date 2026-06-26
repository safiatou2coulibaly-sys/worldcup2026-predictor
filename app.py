import streamlit as st
import numpy as np
import pandas as pd
import requests
import plotly.graph_objects as go
import plotly.express as px
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from datetime import datetime, timedelta, timezone
import time

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="World Cup 2026 Predictor",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════════════════════════════════════
# AUTO-REFRESH every 5 minutes
# ═══════════════════════════════════════════════════════════════════════════════
REFRESH_INTERVAL = 300  # seconds

now_ts = time.time()
if "last_refresh_ts" not in st.session_state:
    st.session_state["last_refresh_ts"] = now_ts

seconds_since_refresh = now_ts - st.session_state["last_refresh_ts"]
if seconds_since_refresh >= REFRESH_INTERVAL:
    st.session_state["last_refresh_ts"] = now_ts
    st.cache_data.clear()
    st.rerun()

# ═══════════════════════════════════════════════════════════════════════════════
# THEME TOGGLE
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    theme_choice = st.radio(
        "🎨 Theme",
        options=["🌙 Dark", "☀️ Light"],
        index=0 if st.session_state.get("theme", "dark") == "dark" else 1,
        key="theme_radio",
    )
    is_dark = theme_choice == "🌙 Dark"
    st.session_state["theme"] = "dark" if is_dark else "light"

    st.markdown("---")
    if st.button("🔄 Refresh Live Data"):
        st.session_state["last_refresh_ts"] = time.time()
        st.cache_data.clear()
        st.rerun()

    secs_remaining = max(0, REFRESH_INTERVAL - int(seconds_since_refresh))
    mins, secs = divmod(secs_remaining, 60)
    st.markdown(
        f"<div style='font-size:0.78rem;color:#909094;margin-top:0.3rem;'>"
        f"⏱ Next auto-refresh in {mins}m {secs:02d}s</div>",
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown(
        "<div style='font-size:0.78rem;color:#909094;'>World Cup 2026 Predictor<br>"
        "Trained on 49,000+ matches · ~55% accuracy</div>",
        unsafe_allow_html=True,
    )

# ── Theme colour tokens ───────────────────────────────────────────────────────
if is_dark:
    BG          = "#1D1D20"
    BG2         = "#2a2a2f"
    BG3         = "#333340"
    TEXT        = "#fbfbff"
    TEXT2       = "#909094"
    BORDER      = "#444"
    ACCENT      = "#ffd400"
    TAB_ACTIVE  = "#333340"
    INPUT_BG    = "#2a2a2f"
    CARD_BORDER = "#333340"
    BTN_TEXT    = "#1D1D20"
    LIVE_ROW_BG = "#2a2a2f"
    SHARE_BG    = "#1a2a1a"
    SHARE_BORDER= "#17b26a"
    SHARE_TEXT  = "#8DE5A1"
else:
    BG          = "#f5f5f7"
    BG2         = "#ffffff"
    BG3         = "#e8e8ed"
    TEXT        = "#1D1D20"
    TEXT2       = "#555560"
    BORDER      = "#cccccc"
    ACCENT      = "#d4a000"
    TAB_ACTIVE  = "#ffffff"
    INPUT_BG    = "#ffffff"
    CARD_BORDER = "#dddddd"
    BTN_TEXT    = "#1D1D20"
    LIVE_ROW_BG = "#ffffff"
    SHARE_BG    = "#f0fff4"
    SHARE_BORDER= "#17b26a"
    SHARE_TEXT  = "#1a6b3a"

PLOT_BG = BG
PLOT_PAPER = BG

# ── Dynamic CSS ───────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
  html, body, [data-testid="stAppViewContainer"] {{
      background-color: {BG};
      color: {TEXT};
  }}
  [data-testid="stHeader"]  {{ background-color: {BG}; }}
  [data-testid="stSidebar"] {{ background-color: {BG2}; border-right: 1px solid {BORDER}; }}
  .block-container {{ padding-top: 2rem; padding-bottom: 2rem; }}
  h1, h2, h3, h4 {{ color: {TEXT}; }}
  .stSelectbox label {{ color: {TEXT} !important; }}
  div[data-baseweb="select"] > div {{
      background-color: {INPUT_BG} !important;
      border-color: {BORDER} !important;
      color: {TEXT} !important;
  }}
  .stButton > button {{
      background: linear-gradient(135deg, #ffd400, #ff9900);
      color: {BTN_TEXT};
      font-weight: 700;
      font-size: 1.1rem;
      border: none;
      border-radius: 8px;
      padding: 0.6rem 2.5rem;
      width: 100%;
  }}
  .stButton > button:hover {{ opacity: 0.88; }}
  .metric-card {{
      background: {BG2};
      border-radius: 10px;
      padding: 1rem 1.2rem;
      margin-bottom: 0.5rem;
      border: 1px solid {CARD_BORDER};
  }}
  .metric-label {{ color: {TEXT2}; font-size: 0.85rem; margin-bottom: 0.2rem; }}
  .metric-value {{ color: {TEXT}; font-size: 1.35rem; font-weight: 700; }}
  .metric-delta-pos {{ color: #17b26a; font-size: 0.8rem; }}
  .metric-delta-neg {{ color: #f04438; font-size: 0.8rem; }}
  .h2h-card {{
      background: {BG2};
      border-radius: 12px;
      padding: 1.2rem 1.4rem;
      text-align: center;
      margin-bottom: 0.5rem;
      border: 1px solid {CARD_BORDER};
  }}
  .h2h-card-label {{ color: {TEXT2}; font-size: 0.82rem; letter-spacing: 0.06em; text-transform: uppercase; margin-bottom: 0.4rem; }}
  .h2h-card-value {{ font-size: 2.2rem; font-weight: 900; line-height: 1; }}
  .h2h-card-sub   {{ color: {TEXT2}; font-size: 0.78rem; margin-top: 0.3rem; }}
  .victory-card {{
      background: {BG2};
      border-left: 4px solid {ACCENT};
      border-radius: 8px;
      padding: 0.9rem 1.1rem;
      margin-bottom: 0.4rem;
  }}
  .victory-score {{ color: {ACCENT}; font-size: 1.5rem; font-weight: 900; }}
  .victory-meta  {{ color: {TEXT2}; font-size: 0.8rem; margin-top: 0.2rem; }}
  .section-header {{
      color: {ACCENT};
      font-size: 1.1rem;
      font-weight: 700;
      letter-spacing: 0.05em;
      text-transform: uppercase;
      margin: 1.5rem 0 0.8rem 0;
      border-bottom: 1px solid {BG3};
      padding-bottom: 0.4rem;
  }}
  .winner-banner {{
      background: {BG2};
      border-left: 5px solid {ACCENT};
      border-radius: 8px;
      padding: 1rem 1.5rem;
      font-size: 1.2rem;
      font-weight: 700;
      color: {TEXT};
      margin-bottom: 1rem;
  }}
  .share-card {{
      background: {SHARE_BG};
      border: 1px solid {SHARE_BORDER};
      border-radius: 10px;
      padding: 1rem 1.4rem;
      margin: 1rem 0 0.5rem 0;
      font-size: 0.95rem;
      color: {SHARE_TEXT};
      font-family: monospace;
      word-break: break-word;
      line-height: 1.6;
  }}
  .live-badge {{
      display: inline-block;
      background: #17b26a;
      color: #fff;
      font-size: 0.72rem;
      font-weight: 800;
      letter-spacing: 0.1em;
      padding: 2px 9px;
      border-radius: 20px;
      margin-right: 8px;
      vertical-align: middle;
      animation: pulse 2s infinite;
  }}
  @keyframes pulse {{
      0%   {{ opacity: 1; }}
      50%  {{ opacity: 0.55; }}
      100% {{ opacity: 1; }}
  }}
  .live-row {{
      background: {LIVE_ROW_BG};
      border-radius: 8px;
      padding: 0.55rem 1rem;
      margin-bottom: 0.35rem;
      font-size: 0.95rem;
      border: 1px solid {CARD_BORDER};
  }}
  .score-badge {{
      background: {BG3};
      color: {ACCENT};
      font-weight: 800;
      padding: 2px 10px;
      border-radius: 6px;
      font-size: 1rem;
      margin: 0 6px;
  }}
  .upcoming-badge {{
      background: #1a3a5c;
      color: #A1C9F4;
      font-weight: 700;
      padding: 2px 9px;
      border-radius: 6px;
      font-size: 0.82rem;
      margin-left: 8px;
  }}
  .form-update-banner {{
      background: #1a3a2a;
      border-left: 4px solid #17b26a;
      border-radius: 6px;
      padding: 0.5rem 1rem;
      margin-bottom: 0.4rem;
      font-size: 0.88rem;
      color: #8DE5A1;
  }}
  table {{ color: {TEXT} !important; }}
  thead tr th {{ background-color: {BG2} !important; color: {ACCENT} !important; }}
  tbody tr:nth-child(even) {{ background-color: {BG3} !important; }}
  [data-testid="stDataFrame"] {{ background: {BG2}; }}
  .stAlert {{ background: {BG2} !important; color: {TEXT} !important; }}
  .stTabs [data-baseweb="tab-list"] {{ background-color: {BG}; gap: 4px; }}
  .stTabs [data-baseweb="tab"] {{
      background-color: {BG2};
      color: {TEXT2};
      border-radius: 6px 6px 0 0;
      padding: 0.5rem 1.2rem;
      font-weight: 600;
  }}
  .stTabs [aria-selected="true"] {{
      background-color: {TAB_ACTIVE} !important;
      color: {ACCENT} !important;
  }}
  .stRadio label {{ color: {TEXT} !important; }}
  @media (max-width: 768px) {{
    .team-selector-row > div {{ flex-direction: column !important; }}
    .h2h-cards-row {{ display: grid !important; grid-template-columns: 1fr 1fr !important; gap: 0.5rem; }}
    .stat-compare-row {{ display: grid !important; grid-template-columns: 1fr 1fr !important; gap: 0.5rem; }}
    .victory-score {{ font-size: 1.1rem !important; }}
    .h2h-card-value {{ font-size: 1.6rem !important; }}
    .winner-banner {{ font-size: 1rem !important; }}
    .share-card {{ font-size: 0.82rem !important; }}
  }}
  footer {{ visibility: hidden; }}
</style>
""", unsafe_allow_html=True)

# ── Teams to always exclude ───────────────────────────────────────────────────
BANNED_TEAMS = {"Russia"}

# ── Tournament start date ─────────────────────────────────────────────────────
WC_START = datetime(2026, 6, 11, tzinfo=timezone.utc)

# ═══════════════════════════════════════════════════════════════════════════════
# TEAM NAME NORMALISATION
# ═══════════════════════════════════════════════════════════════════════════════
TEAM_NAME_MAP = {
    "USA":                      "United States",
    "United States":            "United States",
    "Korea Republic":           "South Korea",
    "Republic of Korea":        "South Korea",
    "South Korea":              "South Korea",
    "IR Iran":                  "Iran",
    "Islamic Republic of Iran": "Iran",
    "Côte d'Ivoire":            "Côte d'Ivoire",
    "Ivory Coast":              "Côte d'Ivoire",
    "Cote d'Ivoire":            "Côte d'Ivoire",
    "Cote dIvoire":             "Côte d'Ivoire",
    "Türkiye":                  "Turkey",
    "Turkey":                   "Turkey",
    "Czechia":                  "Czech Republic",
    "Czech Republic":           "Czech Republic",
    "Curaçao":                  "Curacao",
    "Curacao":                  "Curacao",
    "DR Congo":                 "DR Congo",
    "Congo DR":                 "DR Congo",
    "DRC":                      "DR Congo",
    "New Zealand":              "New Zealand",
    "South Africa":             "South Africa",
    "Saudi Arabia":             "Saudi Arabia",
    "Costa Rica":               "Costa Rica",
    "Sweden":                   "Sweden",
    "Scotland":                 "Scotland",
    "Haiti":                    "Haiti",
    "Honduras":                 "Honduras",
    "Venezuela":                "Venezuela",
    "Algeria":                  "Algeria",
    "Tunisia":                  "Tunisia",
    "Cameroon":                 "Cameroon",
    "Ghana":                    "Ghana",
    "Senegal":                  "Senegal",
    "Morocco":                  "Morocco",
    "Nigeria":                  "Nigeria",
    "Egypt":                    "Egypt",
    "Ecuador":                  "Ecuador",
    "Paraguay":                 "Paraguay",
    "Chile":                    "Chile",
    "Colombia":                 "Colombia",
    "Peru":                     "Peru",
    "Indonesia":                "Indonesia",
    "Hungary":                  "Hungary",
    "Slovakia":                 "Slovakia",
    "Slovenia":                 "Slovenia",
    "Serbia":                   "Serbia",
    "Panama":                   "Panama",
    "Jordan":                   "Jordan",
    "Norway":                   "Norway",
    "Argentina":                "Argentina",
    "Brazil":                   "Brazil",
    "France":                   "France",
    "Germany":                  "Germany",
    "Spain":                    "Spain",
    "England":                  "England",
    "Portugal":                 "Portugal",
    "Netherlands":              "Netherlands",
    "Italy":                    "Italy",
    "Uruguay":                  "Uruguay",
    "Mexico":                   "Mexico",
    "Japan":                    "Japan",
    "Australia":                "Australia",
    "Belgium":                  "Belgium",
    "Croatia":                  "Croatia",
    "Denmark":                  "Denmark",
    "Poland":                   "Poland",
    "Switzerland":              "Switzerland",
    "Canada":                   "Canada",
    "Qatar":                    "Qatar",
}

def normalise_team(name: str) -> str:
    if not name:
        return name
    name = name.strip()
    return TEAM_NAME_MAP.get(name, name)


# ═══════════════════════════════════════════════════════════════════════════════
# DATA LOADING & MODEL
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner="📊 Loading match data & training model…")
def load_and_build():
    # ── 1. Historical results from GitHub ────────────────────────────────────
    github_url = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
    df = pd.read_csv(github_url, parse_dates=["date"])

    # ── 2a. PRIMARY live source: ESPN scoreboard (no auth, real-time) ─────────
    espn_rows = []
    try:
        espn_url = (
            "https://site.api.espn.com/apis/site/v2/sports/soccer/fifa.world/scoreboard"
            "?limit=100&dates=20260611-20260720"
        )
        resp = requests.get(espn_url, timeout=15, headers={"Accept": "application/json"})
        resp.raise_for_status()
        espn_data = resp.json()
        for event in espn_data.get("events", []):
            competitions = event.get("competitions", [])
            if not competitions:
                continue
            comp        = competitions[0]
            status      = comp.get("status", {})
            status_type = status.get("type", {})
            state       = status_type.get("state", "").lower()
            completed   = status_type.get("completed", False)
            competitors = comp.get("competitors", [])
            if len(competitors) < 2:
                continue
            home_c = next((c for c in competitors if c.get("homeAway") == "home"), competitors[0])
            away_c = next((c for c in competitors if c.get("homeAway") == "away"), competitors[1])
            home   = normalise_team((home_c.get("team", {}).get("displayName") or
                                     home_c.get("team", {}).get("shortDisplayName") or "").strip())
            away   = normalise_team((away_c.get("team", {}).get("displayName") or
                                     away_c.get("team", {}).get("shortDisplayName") or "").strip())
            if not home or not away:
                continue
            try:
                hs  = int(home_c.get("score", "0") or 0)
                as_ = int(away_c.get("score", "0") or 0)
            except (ValueError, TypeError):
                hs = as_ = 0
            date_str = comp.get("date") or event.get("date") or ""
            match_dt = pd.to_datetime(date_str, utc=True, errors="coerce")
            clock    = status.get("displayClock", "")
            period   = status.get("period", 0)
            espn_rows.append({
                "home": home, "away": away,
                "home_score": hs, "away_score": as_,
                "match_dt": match_dt.to_pydatetime() if pd.notna(match_dt) else None,
                "state": state,
                "completed": completed,
                "clock": clock,
                "period": period,
                "group": "",
            })
    except Exception:
        espn_rows = []

    # ── 2b. SECONDARY: worldcup26.ir ─────────────────────────────────────────
    wc_rows = []
    try:
        resp2 = requests.get(
            "https://worldcup26.ir/get/games",
            timeout=15,
            headers={"Accept": "application/json"},
        )
        resp2.raise_for_status()
        payload = resp2.json()
        raw = []
        if isinstance(payload, list):
            raw = payload
        elif isinstance(payload, dict):
            for key in ("data", "games", "results", "matches", "items"):
                if key in payload and isinstance(payload[key], list):
                    raw = payload[key]; break
            if not raw:
                for v in payload.values():
                    if isinstance(v, list): raw = v; break
        for g in raw:
            home = normalise_team((g.get("home_team_name_en") or "").strip())
            away = normalise_team((g.get("away_team_name_en") or "").strip())
            finished = str(g.get("finished", "")).upper()
            if not home or not away: continue
            if finished not in ("TRUE", "1", "YES", "FINISHED"): continue
            h_score = g.get("home_score")
            a_score = g.get("away_score")
            date_raw = g.get("local_date") or ""
            try:
                hs  = float(h_score)  if h_score  not in (None, "", "null") else float("nan")
                as_ = float(a_score) if a_score not in (None, "", "null") else float("nan")
            except (ValueError, TypeError):
                hs = as_ = float("nan")
            if pd.isna(hs) or pd.isna(as_): continue
            wc_rows.append({
                "date": pd.to_datetime(date_raw, format="%m/%d/%Y %H:%M", errors="coerce"),
                "home_team": home, "away_team": away,
                "home_score": hs, "away_score": as_,
                "tournament": "FIFA World Cup",
                "city": "", "country": "United States", "neutral": True,
            })
    except Exception:
        wc_rows = []

    # ── 2c. TERTIARY: openfootball ────────────────────────────────────────────
    of_rows = []
    try:
        of_url  = "https://raw.githubusercontent.com/openfootball/worldcup.json/master/2026/worldcup.json"
        of_resp = requests.get(of_url, timeout=15)
        of_resp.raise_for_status()
        of_data = of_resp.json()
        for m in of_data.get("matches", []):
            home = normalise_team((m.get("team1") or "").strip())
            away = normalise_team((m.get("team2") or "").strip())
            if not home or not away: continue
            score = m.get("score") or {}
            ft = score.get("ft")
            if not ft or len(ft) < 2: continue
            try:
                hs2, as2 = float(ft[0]), float(ft[1])
            except (TypeError, ValueError):
                continue
            date_str = m.get("date") or ""
            of_rows.append({
                "date": pd.to_datetime(date_str, errors="coerce"),
                "home_team": home, "away_team": away,
                "home_score": hs2, "away_score": as2,
                "tournament": "FIFA World Cup",
                "city": m.get("ground") or "",
                "country": "United States", "neutral": True,
            })
    except Exception:
        of_rows = []

    # ── 2d. Convert ESPN completed rows to historical format ──────────────────
    espn_hist_rows = []
    for r in espn_rows:
        if r["completed"] and r["home"] and r["away"]:
            raw_dt = r["match_dt"]
            if raw_dt:
                ts = pd.Timestamp(raw_dt)
                norm_dt = ts.tz_convert(None) if ts.tzinfo else ts
            else:
                norm_dt = pd.NaT
            espn_hist_rows.append({
                "date": norm_dt,
                "home_team": r["home"], "away_team": r["away"],
                "home_score": float(r["home_score"]), "away_score": float(r["away_score"]),
                "tournament": "FIFA World Cup",
                "city": "", "country": "United States", "neutral": True,
            })

    # Priority merge: ESPN > worldcup26.ir > openfootball (no duplicates)
    all_live_rows = list(espn_hist_rows)
    seen_keys = {(r["home_team"], r["away_team"]) for r in espn_hist_rows}
    for r in wc_rows:
        key = (r["home_team"], r["away_team"])
        if key not in seen_keys:
            all_live_rows.append(r); seen_keys.add(key)
    for r in of_rows:
        key = (r["home_team"], r["away_team"])
        if key not in seen_keys:
            all_live_rows.append(r); seen_keys.add(key)

    if all_live_rows:
        live_df = pd.DataFrame(all_live_rows).dropna(subset=["home_score", "away_score"])
        existing_keys = set(zip(df["date"].dt.date, df["home_team"], df["away_team"]))
        new_mask = live_df.apply(
            lambda r: (r["date"].date() if pd.notna(r["date"]) else None,
                       r["home_team"], r["away_team"]) not in existing_keys, axis=1)
        all_df = pd.concat([df, live_df[new_mask]], ignore_index=True)
    else:
        all_df = df.copy()

    all_df = all_df.dropna(subset=["home_score", "away_score"]).sort_values("date").reset_index(drop=True)

    # ── 3. Feature engineering ────────────────────────────────────────────────
    def _get_matches(team, data, n=None):
        mask = (data["home_team"] == team) | (data["away_team"] == team)
        m = data[mask].sort_values("date")
        return m.tail(n) if n else m

    def _compute_features(team, data, last_n=50, recent_n=10):
        matches = _get_matches(team, data, n=last_n)
        if matches.empty: return None
        wins = draws = losses = 0
        gs_list, gc_list = [], []
        for _, row in matches.iterrows():
            gs = row["home_score"] if row["home_team"] == team else row["away_score"]
            gc = row["away_score"] if row["home_team"] == team else row["home_score"]
            gs_list.append(gs); gc_list.append(gc)
            if gs > gc: wins += 1
            elif gs == gc: draws += 1
            else: losses += 1
        total = len(matches)
        recent = matches.tail(recent_n)
        recent_wins = sum(
            1 for _, r in recent.iterrows()
            if (r["home_score"] if r["home_team"] == team else r["away_score"]) >
               (r["away_score"] if r["home_team"] == team else r["home_score"])
        )
        wc = _get_matches(team, all_df[all_df["tournament"] == "FIFA World Cup"])
        wc_wins = sum(
            1 for _, r in wc.iterrows()
            if (r["home_score"] if r["home_team"] == team else r["away_score"]) >
               (r["away_score"] if r["home_team"] == team else r["home_score"])
        )
        return {
            "team": team, "matches_used": total,
            "win_rate": round(wins / total, 4),
            "avg_goals_scored": round(np.mean(gs_list), 4),
            "avg_goals_conceded": round(np.mean(gc_list), 4),
            "recent_form": round(recent_wins / max(len(recent), 1), 4),
            "wc_win_rate": round(wc_wins / max(len(wc), 1), 4),
            "wc_matches": len(wc),
        }

    all_teams = sorted(t for t in set(all_df["home_team"]).union(set(all_df["away_team"])) if t not in BANNED_TEAMS)
    records = [r for t in all_teams if (r := _compute_features(t, all_df)) is not None]
    team_features = pd.DataFrame(records).set_index("team")

    # ── 4. Train model ────────────────────────────────────────────────────────
    valid_teams = set(team_features.index)
    rows = []
    for _, row in all_df.iterrows():
        h, a = row["home_team"], row["away_team"]
        if h not in valid_teams or a not in valid_teams: continue
        hs, as_ = row["home_score"], row["away_score"]
        if pd.isna(hs) or pd.isna(as_): continue
        outcome = "win" if hs > as_ else ("draw" if hs == as_ else "loss")
        hf, af = team_features.loc[h], team_features.loc[a]
        rows.append({
            "win_rate_diff":       hf["win_rate"]           - af["win_rate"],
            "goals_scored_diff":   hf["avg_goals_scored"]   - af["avg_goals_scored"],
            "goals_conceded_diff": hf["avg_goals_conceded"]  - af["avg_goals_conceded"],
            "recent_form_diff":    hf["recent_form"]        - af["recent_form"],
            "wc_win_rate_diff":    hf["wc_win_rate"]        - af["wc_win_rate"],
            "home_win_rate":       hf["win_rate"],
            "home_avg_scored":     hf["avg_goals_scored"],
            "home_avg_conceded":   hf["avg_goals_conceded"],
            "home_recent_form":    hf["recent_form"],
            "home_wc_win_rate":    hf["wc_win_rate"],
            "away_win_rate":       af["win_rate"],
            "away_avg_scored":     af["avg_goals_scored"],
            "away_avg_conceded":   af["avg_goals_conceded"],
            "away_recent_form":    af["recent_form"],
            "away_wc_win_rate":    af["wc_win_rate"],
            "outcome": outcome,
        })
    mdf = pd.DataFrame(rows)
    feat_cols = [c for c in mdf.columns if c != "outcome"]
    X, y = mdf[feat_cols].values, mdf["outcome"].values
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)
    lr_model = LogisticRegression(max_iter=1000, random_state=42, multi_class="multinomial", solver="lbfgs")
    lr_model.fit(X_s, y)

    # ── 5. Rankings ───────────────────────────────────────────────────────────
    benchmarks = ["Germany", "France", "Spain", "England", "Argentina",
                  "Brazil", "Portugal", "Netherlands", "Italy", "Uruguay"]
    candidates = [t for t in team_features.index if team_features.loc[t, "wc_matches"] >= 5 and t not in BANNED_TEAMS]

    def _rank_predict(home, away, tf=team_features, sc=scaler, lrm=lr_model):
        hf, af = tf.loc[home], tf.loc[away]
        x = sc.transform(np.array([[
            hf["win_rate"] - af["win_rate"], hf["avg_goals_scored"] - af["avg_goals_scored"],
            hf["avg_goals_conceded"] - af["avg_goals_conceded"], hf["recent_form"] - af["recent_form"],
            hf["wc_win_rate"] - af["wc_win_rate"],
            hf["win_rate"], hf["avg_goals_scored"], hf["avg_goals_conceded"], hf["recent_form"], hf["wc_win_rate"],
            af["win_rate"], af["avg_goals_scored"], af["avg_goals_conceded"], af["recent_form"], af["wc_win_rate"],
        ]]))
        proba = lrm.predict_proba(x)[0]
        return {c: round(float(p), 4) for c, p in zip(lrm.classes_, proba)}

    scores = []
    for team in candidates:
        opps = [o for o in benchmarks if o != team and o in team_features.index]
        if not opps: continue
        wp = np.mean([_rank_predict(team, o)["win"] for o in opps])
        scores.append({
            "team": team,
            "avg_win_prob": round(float(wp), 4),
            "win_rate":     round(float(team_features.loc[team, "win_rate"]), 4),
            "recent_form":  round(float(team_features.loc[team, "recent_form"]), 4),
            "wc_win_rate":  round(float(team_features.loc[team, "wc_win_rate"]), 4),
        })
    ranking_df = pd.DataFrame(scores).sort_values("avg_win_prob", ascending=False).reset_index(drop=True)
    ranking_df.index += 1

    espn_count = len([r for r in espn_rows if r["completed"]])
    wc_count   = len(wc_rows)
    of_count   = len(of_rows)
    return all_df, team_features, scaler, lr_model, ranking_df, espn_count, wc_count, of_count


all_df, team_features, scaler, lr_model, ranking_df, _espn_count, _wc_count, _of_count = load_and_build()


# ═══════════════════════════════════════════════════════════════════════════════
# LIVE GAMES — TTL=300
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_data(ttl=300, show_spinner=False)
def fetch_live_games():
    now_utc       = datetime.now(timezone.utc)
    cutoff_future = now_utc + timedelta(hours=48)

    result = {
        "fetched_at":     now_utc,
        "finished":       [],
        "live":           [],
        "upcoming":       [],
        "recent_results": [],
        "api_ok":         False,
        "source":         "none",
        "source_detail":  "",
    }

    # ── SOURCE A: ESPN ────────────────────────────────────────────────────────
    espn_finished = []
    espn_live     = []
    espn_upcoming = []
    espn_ok       = False
    try:
        date_from = (now_utc - timedelta(days=30)).strftime("%Y%m%d")
        date_to   = (now_utc + timedelta(days=14)).strftime("%Y%m%d")
        espn_url  = (
            f"https://site.api.espn.com/apis/site/v2/sports/soccer/fifa.world/scoreboard"
            f"?limit=200&dates={date_from}-{date_to}"
        )
        resp = requests.get(espn_url, timeout=15, headers={"Accept": "application/json"})
        resp.raise_for_status()
        espn_data = resp.json()

        for event in espn_data.get("events", []):
            competitions = event.get("competitions", [])
            if not competitions: continue
            comp        = competitions[0]
            status      = comp.get("status", {})
            status_type = status.get("type", {})
            state       = status_type.get("state", "").lower()
            completed   = status_type.get("completed", False)
            clock       = status.get("displayClock", "")
            period      = status.get("period", 0)
            competitors = comp.get("competitors", [])
            if len(competitors) < 2: continue
            home_c = next((c for c in competitors if c.get("homeAway") == "home"), competitors[0])
            away_c = next((c for c in competitors if c.get("homeAway") == "away"), competitors[1])
            home   = normalise_team((home_c.get("team", {}).get("displayName") or "").strip())
            away   = normalise_team((away_c.get("team", {}).get("displayName") or "").strip())
            if not home or not away: continue
            try:
                hs  = int(home_c.get("score") or 0)
                as_ = int(away_c.get("score") or 0)
            except (ValueError, TypeError):
                hs = as_ = 0
            date_str     = comp.get("date") or event.get("date") or ""
            match_dt_raw = pd.to_datetime(date_str, utc=True, errors="coerce")
            match_dt     = match_dt_raw.to_pydatetime() if pd.notna(match_dt_raw) else None
            notes        = comp.get("notes", [])
            group_note   = ""
            for note in notes:
                txt = note.get("headline") or note.get("text") or ""
                if "group" in txt.lower() or "round" in txt.lower():
                    group_note = txt; break
            record = {
                "home": home, "away": away,
                "home_score": hs, "away_score": as_,
                "match_dt": match_dt, "group": group_note,
                "clock": clock, "period": period,
            }
            if completed or state == "post":
                espn_finished.append(record); espn_ok = True
            elif state == "in":
                espn_live.append(record); espn_ok = True
            elif state == "pre" and match_dt and match_dt <= cutoff_future:
                espn_upcoming.append(record)
    except Exception:
        espn_ok = False

    # ── SOURCE B: worldcup26.ir ───────────────────────────────────────────────
    wc26_finished = []
    wc26_live     = []
    wc26_upcoming = []
    wc26_ok       = False
    try:
        resp2 = requests.get("https://worldcup26.ir/get/games", timeout=15, headers={"Accept": "application/json"})
        resp2.raise_for_status()
        payload = resp2.json()
        raw = []
        if isinstance(payload, list): raw = payload
        elif isinstance(payload, dict):
            for key in ("data", "games", "results", "matches", "items"):
                if key in payload and isinstance(payload[key], list):
                    raw = payload[key]; break
            if not raw:
                for v in payload.values():
                    if isinstance(v, list): raw = v; break
        for g in raw:
            home = normalise_team((g.get("home_team_name_en") or "").strip())
            away = normalise_team((g.get("away_team_name_en") or "").strip())
            if not home or not away: continue
            finished_flag = str(g.get("finished", "")).upper() in ("TRUE", "1", "YES", "FINISHED")
            time_elapsed  = g.get("time_elapsed") or ""
            in_progress   = not finished_flag and str(time_elapsed).strip() not in ("", "0", "null", "None")
            h_score, a_score = g.get("home_score"), g.get("away_score")
            try:
                hs  = int(float(h_score))  if h_score  not in (None, "", "null") else None
                as_ = int(float(a_score))  if a_score  not in (None, "", "null") else None
            except (ValueError, TypeError):
                hs = as_ = None
            date_raw = g.get("local_date") or ""
            match_dt = pd.to_datetime(date_raw, format="%m/%d/%Y %H:%M", errors="coerce")
            match_dt = match_dt.replace(tzinfo=timezone.utc) if pd.notna(match_dt) else None
            record = {
                "home": home, "away": away,
                "home_score": hs, "away_score": as_,
                "match_dt": match_dt, "group": g.get("group") or "",
                "clock": time_elapsed, "period": 0,
            }
            if finished_flag and hs is not None and as_ is not None:
                wc26_finished.append(record); wc26_ok = True
            elif in_progress:
                wc26_live.append(record); wc26_ok = True
            elif match_dt and match_dt >= now_utc and match_dt <= cutoff_future:
                wc26_upcoming.append(record)
    except Exception:
        wc26_ok = False

    # ── SOURCE C: openfootball ────────────────────────────────────────────────
    of_finished = []
    of_ok       = False
    try:
        of_url  = "https://raw.githubusercontent.com/openfootball/worldcup.json/master/2026/worldcup.json"
        of_resp = requests.get(of_url, timeout=15)
        of_resp.raise_for_status()
        of_data = of_resp.json()
        for m in of_data.get("matches", []):
            home = normalise_team((m.get("team1") or "").strip())
            away = normalise_team((m.get("team2") or "").strip())
            if not home or not away: continue
            score = m.get("score") or {}
            ft = score.get("ft")
            if not ft or len(ft) < 2: continue
            try:
                hs2, as2 = int(ft[0]), int(ft[1])
            except (TypeError, ValueError):
                continue
            date_str = m.get("date") or ""
            match_dt = pd.to_datetime(date_str, errors="coerce")
            match_dt = match_dt.replace(tzinfo=timezone.utc) if pd.notna(match_dt) else None
            of_finished.append({
                "home": home, "away": away,
                "home_score": hs2, "away_score": as2,
                "match_dt": match_dt,
                "group": (m.get("group") or "").replace("Group ", "").strip(),
                "clock": "", "period": 0,
            })
            of_ok = True
    except Exception:
        of_ok = False

    # ── MERGE ─────────────────────────────────────────────────────────────────
    all_finished = list(espn_finished)
    seen = {(r["home"], r["away"]) for r in espn_finished}
    for r in wc26_finished:
        if (r["home"], r["away"]) not in seen:
            all_finished.append(r); seen.add((r["home"], r["away"]))
    for r in of_finished:
        if (r["home"], r["away"]) not in seen:
            all_finished.append(r); seen.add((r["home"], r["away"]))

    all_finished_sorted = sorted(
        all_finished,
        key=lambda r: r["match_dt"] or datetime.min.replace(tzinfo=timezone.utc),
        reverse=True,
    )

    live_now         = espn_live if espn_live else wc26_live
    upcoming         = espn_upcoming if espn_upcoming else wc26_upcoming
    upcoming_sorted  = sorted(upcoming, key=lambda r: r["match_dt"] or now_utc)

    source_parts = []
    if espn_ok:   source_parts.append(f"ESPN ({len(espn_finished)} results, {len(espn_live)} live)")
    if wc26_ok:   source_parts.append(f"worldcup26.ir ({len(wc26_finished)} results)")
    if of_ok:     source_parts.append(f"openfootball ({len(of_finished)} results)")
    source = " + ".join(source_parts) if source_parts else "none"

    result["api_ok"]         = espn_ok or wc26_ok or of_ok
    result["source"]         = source
    result["source_detail"]  = source
    result["finished"]       = all_finished_sorted
    result["recent_results"] = all_finished_sorted
    result["live"]           = live_now
    result["upcoming"]       = upcoming_sorted
    return result


def _fmt_dt(dt, fmt="%d %b %Y %H:%M UTC"):
    return "—" if dt is None else dt.strftime(fmt)


def render_live_panel(live_data: dict):
    fetched_at = live_data["fetched_at"]
    api_ok     = live_data["api_ok"]
    recent     = live_data["recent_results"]
    upcoming   = live_data["upcoming"]
    live_now   = live_data["live"]
    source     = live_data.get("source", "unknown")

    if not api_ok:
        badge_color, badge_label = "#f04438", "API OFFLINE"
        badge_ts = f"Last attempted {_fmt_dt(fetched_at, '%H:%M UTC')}"
    elif live_now:
        badge_color, badge_label = "#f04438", "● LIVE"
        badge_ts = f"Updated {_fmt_dt(fetched_at, '%H:%M UTC')} · auto-refreshes every 5 min"
    else:
        badge_color, badge_label = "#17b26a", "● LIVE"
        badge_ts = f"Updated {_fmt_dt(fetched_at, '%H:%M UTC')} · auto-refreshes every 5 min"

    expander_label = (
        f"📡 Live Data  —  {len(recent)} result(s) this tournament  ·  "
        f"{len(upcoming)} upcoming  ·  {len(live_now)} in progress"
    )

    with st.expander(expander_label, expanded=(len(recent) > 0 or len(live_now) > 0)):
        st.markdown(
            f"<span style='background:{badge_color};color:#fff;font-size:0.72rem;"
            f"font-weight:800;letter-spacing:0.1em;padding:2px 9px;border-radius:20px;"
            f"margin-right:8px;'>{badge_label}</span>"
            f"<span style='color:{TEXT2};font-size:0.82rem;'>{badge_ts}</span>"
            + (f" &nbsp;<span style='color:{TEXT2};font-size:0.75rem;'>· {source}</span>" if source != "none" else ""),
            unsafe_allow_html=True,
        )
        if not api_ok:
            st.markdown(f"<div style='color:#f04438;font-size:0.85rem;margin-top:0.4rem;'>⚠️ Could not reach any live data source.</div>", unsafe_allow_html=True)
            return

        for m in recent[:3]:
            date_str  = _fmt_dt(m["match_dt"], "%d %b") if m["match_dt"] else "recently"
            hs, as_   = m["home_score"], m["away_score"]
            score_str = f"{hs}–{as_}" if hs is not None else "?–?"
            st.markdown(f"<div class='form-update-banner'>🔄 Team stats refreshed after <b>{m['home']} {score_str} {m['away']}</b> on {date_str}</div>", unsafe_allow_html=True)

        if live_now:
            st.markdown(f"<div style='color:{ACCENT};font-weight:700;font-size:0.88rem;margin:0.6rem 0 0.3rem 0;'>⚡ In Progress</div>", unsafe_allow_html=True)
            for m in live_now:
                clock_str = f" <span style='color:{TEXT2};font-size:0.78rem;'>{m['clock']}</span>" if m.get("clock") else ""
                hs  = m["home_score"] if m["home_score"] is not None else "–"
                as_ = m["away_score"] if m["away_score"] is not None else "–"
                st.markdown(f"<div class='live-row'><b>{m['home']}</b><span class='score-badge'>{hs} – {as_}</span><b>{m['away']}</b>{clock_str}</div>", unsafe_allow_html=True)

        if recent:
            st.markdown(f"<div style='color:{ACCENT};font-weight:700;font-size:0.88rem;margin:0.6rem 0 0.3rem 0;'>✅ Results — Most Recent 10</div>", unsafe_allow_html=True)
            hdr = st.columns([3, 2, 3, 2])
            for lbl, col in zip(["Home", "Score", "Away", "Date"], hdr):
                col.markdown(f"<span style='color:{TEXT2};font-size:0.78rem;'>{lbl}</span>", unsafe_allow_html=True)
            for m in recent[:10]:
                c0, c1, c2, c3 = st.columns([3, 2, 3, 2])
                hs, as_ = m["home_score"], m["away_score"]
                if hs is not None and as_ is not None:
                    if hs > as_:   hs_s, as_s = "font-weight:800;color:#8DE5A1;", f"color:{TEXT2};"
                    elif as_ > hs: hs_s, as_s = f"color:{TEXT2};", "font-weight:800;color:#8DE5A1;"
                    else:          hs_s = as_s = "color:#FFB482;"
                    score_disp = f"{hs} – {as_}"
                else:
                    hs_s = as_s = f"color:{TEXT};"
                    score_disp = "– vs –"
                c0.markdown(f"<span style='{hs_s}'>{m['home']}</span>", unsafe_allow_html=True)
                c1.markdown(f"<span style='background:{BG3};color:{ACCENT};font-weight:800;padding:1px 7px;border-radius:5px;'>{score_disp}</span>", unsafe_allow_html=True)
                c2.markdown(f"<span style='{as_s}'>{m['away']}</span>", unsafe_allow_html=True)
                c3.markdown(f"<span style='color:{TEXT2};font-size:0.82rem;'>{_fmt_dt(m['match_dt'], '%d %b')}</span>", unsafe_allow_html=True)

            if len(recent) > 10:
                with st.expander(f"Show all {len(recent)} results"):
                    for m in recent[10:]:
                        c0, c1, c2, c3 = st.columns([3, 2, 3, 2])
                        hs, as_ = m["home_score"], m["away_score"]
                        if hs is not None and as_ is not None:
                            if hs > as_:   hs_s, as_s = "font-weight:800;color:#8DE5A1;", f"color:{TEXT2};"
                            elif as_ > hs: hs_s, as_s = f"color:{TEXT2};", "font-weight:800;color:#8DE5A1;"
                            else:          hs_s = as_s = "color:#FFB482;"
                            score_disp = f"{hs} – {as_}"
                        else:
                            hs_s = as_s = f"color:{TEXT};"
                            score_disp = "– vs –"
                        c0.markdown(f"<span style='{hs_s}'>{m['home']}</span>", unsafe_allow_html=True)
                        c1.markdown(f"<span style='background:{BG3};color:{ACCENT};font-weight:800;padding:1px 7px;border-radius:5px;'>{score_disp}</span>", unsafe_allow_html=True)
                        c2.markdown(f"<span style='{as_s}'>{m['away']}</span>", unsafe_allow_html=True)
                        c3.markdown(f"<span style='color:{TEXT2};font-size:0.82rem;'>{_fmt_dt(m['match_dt'], '%d %b')}</span>", unsafe_allow_html=True)

        if upcoming:
            st.markdown(f"<div style='color:{ACCENT};font-weight:700;font-size:0.88rem;margin:0.6rem 0 0.3rem 0;'>🗓️ Upcoming (next 48 h)</div>", unsafe_allow_html=True)
            for m in upcoming[:8]:
                ko  = _fmt_dt(m["match_dt"], "%d %b %H:%M UTC") if m["match_dt"] else "TBC"
                grp = f" · {m['group']}" if m.get("group") else ""
                st.markdown(
                    f"<div class='live-row' style='border-left:3px solid #A1C9F4;'>"
                    f"<b>{m['home']}</b><span style='color:{TEXT2};margin:0 8px;'>vs</span>"
                    f"<b>{m['away']}</b><span class='upcoming-badge'>{ko}{grp}</span></div>",
                    unsafe_allow_html=True)

        if not recent and not upcoming and not live_now:
            st.markdown(f"<div style='color:{TEXT2};font-size:0.88rem;padding:0.4rem 0;'>No live data available right now.</div>", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE-LEVEL predict_match + sim helpers
# ═══════════════════════════════════════════════════════════════════════════════

def predict_match(home: str, away: str) -> dict:
    hf, af = team_features.loc[home], team_features.loc[away]
    x = scaler.transform(np.array([[
        hf["win_rate"] - af["win_rate"], hf["avg_goals_scored"] - af["avg_goals_scored"],
        hf["avg_goals_conceded"] - af["avg_goals_conceded"], hf["recent_form"] - af["recent_form"],
        hf["wc_win_rate"] - af["wc_win_rate"],
        hf["win_rate"], hf["avg_goals_scored"], hf["avg_goals_conceded"], hf["recent_form"], hf["wc_win_rate"],
        af["win_rate"], af["avg_goals_scored"], af["avg_goals_conceded"], af["recent_form"], af["wc_win_rate"],
    ]]))
    proba = lr_model.predict_proba(x)[0]
    return {c: round(float(p), 4) for c, p in zip(lr_model.classes_, proba)}


def sim_winner(team_a: str, team_b: str, rng: np.random.Generator) -> str:
    p     = predict_match(team_a, team_b)
    adj_a = p.get("win", 0.33) + p.get("draw", 0.33) * 0.5
    adj_b = p.get("loss", 0.34) + p.get("draw", 0.33) * 0.5
    total = adj_a + adj_b
    return team_a if rng.random() < (adj_a / total) else team_b


# ═══════════════════════════════════════════════════════════════════════════════
# H2H DEEP DIVE
# ═══════════════════════════════════════════════════════════════════════════════

def render_h2h_deep_dive(home_team: str, away_team: str, df: pd.DataFrame):
    h2h_mask = (
        ((df["home_team"] == home_team) & (df["away_team"] == away_team)) |
        ((df["home_team"] == away_team) & (df["away_team"] == home_team))
    )
    h2h_all = df[h2h_mask].sort_values("date", ascending=False).reset_index(drop=True)
    st.markdown("<div class='section-header'>🤝 Head-to-Head Deep Dive</div>", unsafe_allow_html=True)
    if h2h_all.empty:
        st.info(f"No historical head-to-head matches found between {home_team} and {away_team}.")
        return

    h_wins = h_draws = h_losses = 0
    goals_for_home = goals_for_away = 0
    for _, r in h2h_all.iterrows():
        if r["home_team"] == home_team: hg, ag = int(r["home_score"]), int(r["away_score"])
        else: hg, ag = int(r["away_score"]), int(r["home_score"])
        goals_for_home += hg; goals_for_away += ag
        if hg > ag: h_wins += 1
        elif hg == ag: h_draws += 1
        else: h_losses += 1

    total_h2h = len(h2h_all)
    avg_goals_per_game = (goals_for_home + goals_for_away) / total_h2h

    c1, c2, c3, c4, c5 = st.columns(5)
    cards = [
        (f"{home_team} Wins", h_wins,   "#8DE5A1", f"{h_wins/total_h2h*100:.0f}% win rate"),
        ("Draws",             h_draws,  "#FFB482", f"{h_draws/total_h2h*100:.0f}% of matches"),
        (f"{away_team} Wins", h_losses, "#FF9F9B", f"{h_losses/total_h2h*100:.0f}% win rate"),
        ("Total Matches",     total_h2h,"#A1C9F4", f"since {h2h_all['date'].min().year if pd.notna(h2h_all['date'].min()) else '?'}"),
        ("Avg Goals/Game",    f"{avg_goals_per_game:.2f}", "#D0BBFF", f"{goals_for_home}–{goals_for_away} total"),
    ]
    for col, (label, value, color, sub) in zip([c1, c2, c3, c4, c5], cards):
        col.markdown(
            f"<div class='h2h-card'>"
            f"<div class='h2h-card-label'>{label}</div>"
            f"<div class='h2h-card-value' style='color:{color};'>{value}</div>"
            f"<div class='h2h-card-sub'>{sub}</div>"
            f"</div>", unsafe_allow_html=True)

    left_col, right_col = st.columns(2)
    with left_col:
        st.markdown(f"<div style='color:{ACCENT};font-weight:700;font-size:0.9rem;margin-bottom:0.5rem;'>🏅 Biggest Victories</div>", unsafe_allow_html=True)
        home_wins_df = h2h_all[h2h_all.apply(lambda r: (
            int(r["home_score"]) > int(r["away_score"]) if r["home_team"] == home_team
            else int(r["away_score"]) > int(r["home_score"])), axis=1)]
        if not home_wins_df.empty:
            margins = home_wins_df.apply(lambda r: (
                int(r["home_score"]) - int(r["away_score"]) if r["home_team"] == home_team
                else int(r["away_score"]) - int(r["home_score"])), axis=1)
            best_row = home_wins_df.loc[margins.idxmax()]
            sc = (f"{int(best_row['home_score'])}–{int(best_row['away_score'])}" if best_row["home_team"] == home_team
                  else f"{int(best_row['away_score'])}–{int(best_row['home_score'])}")
            dt_str = str(best_row["date"].date()) if pd.notna(best_row["date"]) else "?"
            st.markdown(f"<div class='victory-card'><div style='font-weight:700;color:{TEXT};'>{home_team}</div><div class='victory-score'>{sc}</div><div class='victory-meta'>{dt_str} · {best_row.get('tournament','')}</div></div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div style='color:{TEXT2};font-size:0.85rem;'>{home_team} has no wins in this fixture.</div>", unsafe_allow_html=True)

        away_wins_df = h2h_all[h2h_all.apply(lambda r: (
            int(r["away_score"]) > int(r["home_score"]) if r["home_team"] == home_team
            else int(r["home_score"]) > int(r["away_score"])), axis=1)]
        if not away_wins_df.empty:
            margins_a = away_wins_df.apply(lambda r: (
                int(r["away_score"]) - int(r["home_score"]) if r["home_team"] == home_team
                else int(r["home_score"]) - int(r["away_score"])), axis=1)
            best_row_a = away_wins_df.loc[margins_a.idxmax()]
            sc_a = (f"{int(best_row_a['away_score'])}–{int(best_row_a['home_score'])}" if best_row_a["home_team"] == home_team
                    else f"{int(best_row_a['home_score'])}–{int(best_row_a['away_score'])}")
            dt_str_a = str(best_row_a["date"].date()) if pd.notna(best_row_a["date"]) else "?"
            st.markdown(f"<div class='victory-card' style='border-left-color:#FF9F9B;'><div style='font-weight:700;color:{TEXT};'>{away_team}</div><div class='victory-score' style='color:#FF9F9B;'>{sc_a}</div><div class='victory-meta'>{dt_str_a} · {best_row_a.get('tournament','')}</div></div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div style='color:{TEXT2};font-size:0.85rem;'>{away_team} has no wins in this fixture.</div>", unsafe_allow_html=True)

    with right_col:
        st.markdown(f"<div style='color:{ACCENT};font-weight:700;font-size:0.9rem;margin-bottom:0.5rem;'>🌍 World Cup Record</div>", unsafe_allow_html=True)
        wc_h2h = h2h_all[h2h_all["tournament"] == "FIFA World Cup"]
        if wc_h2h.empty:
            st.markdown(f"<div style='background:{BG2};border-radius:10px;padding:1.2rem;text-align:center;color:{TEXT2};font-size:0.9rem;'>These teams have never met at a FIFA World Cup.</div>", unsafe_allow_html=True)
        else:
            wc_hw = wc_hd = wc_hl = 0
            for _, r in wc_h2h.iterrows():
                if r["home_team"] == home_team: hg, ag = int(r["home_score"]), int(r["away_score"])
                else: hg, ag = int(r["away_score"]), int(r["home_score"])
                if hg > ag: wc_hw += 1
                elif hg == ag: wc_hd += 1
                else: wc_hl += 1
            wc_total = len(wc_h2h)
            st.markdown(
                f"<div style='background:{BG2};border-radius:10px;padding:1rem 1.2rem;border:1px solid {CARD_BORDER};'>"
                f"<div style='display:flex;justify-content:space-around;text-align:center;'>"
                f"<div><div style='color:#8DE5A1;font-size:1.8rem;font-weight:900;'>{wc_hw}</div><div style='color:{TEXT2};font-size:0.78rem;'>{home_team}</div></div>"
                f"<div><div style='color:#FFB482;font-size:1.8rem;font-weight:900;'>{wc_hd}</div><div style='color:{TEXT2};font-size:0.78rem;'>Draws</div></div>"
                f"<div><div style='color:#FF9F9B;font-size:1.8rem;font-weight:900;'>{wc_hl}</div><div style='color:{TEXT2};font-size:0.78rem;'>{away_team}</div></div>"
                f"</div><div style='text-align:center;color:{TEXT2};font-size:0.78rem;margin-top:0.6rem;'>{wc_total} World Cup meeting{'s' if wc_total != 1 else ''}</div></div>",
                unsafe_allow_html=True)

    st.markdown(f"<div style='color:{ACCENT};font-weight:700;font-size:0.9rem;margin:1.2rem 0 0.5rem 0;'>📈 Last 10 Years Trend (2016–2026)</div>", unsafe_allow_html=True)
    recent_decade = h2h_all[h2h_all["date"] >= "2016-01-01"].sort_values("date")
    if recent_decade.empty:
        st.markdown(f"<div style='color:{TEXT2};font-size:0.85rem;'>No matches between these teams in the last 10 years.</div>", unsafe_allow_html=True)
    else:
        trend_rows = []
        h_cum = a_cum = d_cum = 0
        for _, r in recent_decade.iterrows():
            if r["home_team"] == home_team: hg, ag = int(r["home_score"]), int(r["away_score"])
            else: hg, ag = int(r["away_score"]), int(r["home_score"])
            if hg > ag: h_cum += 1
            elif hg == ag: d_cum += 1
            else: a_cum += 1
            trend_rows.append({"date": r["date"], home_team: h_cum, away_team: a_cum, "Draws": d_cum})
        trend_df  = pd.DataFrame(trend_rows)
        date_strs = [str(d.date()) for d in trend_df["date"]]
        fig_trend = go.Figure()
        fig_trend.add_trace(go.Scatter(x=date_strs, y=trend_df[home_team].tolist(), mode="lines+markers", name=home_team, line=dict(color="#8DE5A1", width=2.5), marker=dict(size=7)))
        fig_trend.add_trace(go.Scatter(x=date_strs, y=trend_df[away_team].tolist(), mode="lines+markers", name=away_team, line=dict(color="#FF9F9B", width=2.5), marker=dict(size=7)))
        fig_trend.add_trace(go.Scatter(x=date_strs, y=trend_df["Draws"].tolist(), mode="lines+markers", name="Draws", line=dict(color="#FFB482", width=2, dash="dot"), marker=dict(size=6)))
        fig_trend.update_layout(
            paper_bgcolor=PLOT_PAPER, plot_bgcolor=PLOT_BG,
            xaxis=dict(tickfont=dict(size=11, color=TEXT), gridcolor=BG3, zeroline=False),
            yaxis=dict(title="Cumulative wins", tickfont=dict(size=11, color=TEXT), title_font=dict(color=TEXT2), gridcolor=BG3, zeroline=False),
            legend=dict(font=dict(color=TEXT, size=12), bgcolor=BG2, bordercolor=BG3, borderwidth=1),
            margin=dict(t=10, b=40, l=60, r=20), height=260,
        )
        st.plotly_chart(fig_trend, use_container_width=True)

    st.markdown(f"<div style='color:{ACCENT};font-weight:700;font-size:0.9rem;margin:1rem 0 0.5rem 0;'>📋 Last 10 Matches</div>", unsafe_allow_html=True)
    last10 = h2h_all.head(10)
    table_rows = []
    for _, r in last10.iterrows():
        ht, at = r["home_team"], r["away_team"]
        hs_v, as_v = int(r["home_score"]), int(r["away_score"])
        hg, ag = (hs_v, as_v) if r["home_team"] == home_team else (as_v, hs_v)
        result_str = f"✅ {home_team} won" if hg > ag else ("🟡 Draw" if hg == ag else f"✅ {away_team} won")
        table_rows.append({
            "Date": str(r["date"].date()) if pd.notna(r["date"]) else "—",
            "Home": ht, "Score": f"{hs_v} – {as_v}", "Away": at,
            "Tournament": r.get("tournament", ""), "Result": result_str,
        })
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# BRACKET / MONTE CARLO
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner="🏟️ Fetching group standings…", ttl=300)
def fetch_group_standings():
    groups = {}
    try:
        resp = requests.get("https://worldcup26.ir/get/groups", timeout=10, headers={"Accept": "application/json"})
        resp.raise_for_status()
        data = resp.json()
        raw_groups = []
        if isinstance(data, list): raw_groups = data
        elif isinstance(data, dict):
            for key in ("data", "groups", "results"):
                if key in data and isinstance(data[key], list):
                    raw_groups = data[key]; break
            if not raw_groups:
                for k, v in data.items():
                    if isinstance(v, list): raw_groups.append({"group": k, "teams": v})
        for grp in raw_groups:
            letter    = (grp.get("group") or grp.get("name") or grp.get("id") or "?").upper().strip()
            if not letter or letter == "?": continue
            teams_raw = grp.get("teams") or grp.get("standings") or []
            team_names = []
            for t in teams_raw:
                if isinstance(t, str): name = normalise_team(t.strip())
                elif isinstance(t, dict): name = normalise_team((t.get("name_en") or t.get("team_name_en") or t.get("name") or t.get("team") or "").strip())
                else: name = ""
                if name and name in team_features.index and name not in BANNED_TEAMS:
                    team_names.append(name)
            if len(team_names) >= 2:
                groups[letter] = team_names[:4]
    except Exception:
        pass

    if not groups:
        try:
            of_url  = "https://raw.githubusercontent.com/openfootball/worldcup.json/master/2026/worldcup.json"
            of_resp = requests.get(of_url, timeout=15)
            of_resp.raise_for_status()
            of_data = of_resp.json()
            grp_pts = {}
            for m in of_data.get("matches", []):
                grp  = (m.get("group") or "").replace("Group ", "").strip()
                if not grp: continue
                home = normalise_team((m.get("team1") or "").strip())
                away = normalise_team((m.get("team2") or "").strip())
                score = m.get("score") or {}
                ft = score.get("ft")
                if not ft or len(ft) < 2: continue
                try:
                    hs, as_ = int(ft[0]), int(ft[1])
                except (TypeError, ValueError):
                    continue
                if grp not in grp_pts: grp_pts[grp] = {}
                for team in [home, away]:
                    if team not in grp_pts[grp]: grp_pts[grp][team] = {"pts": 0, "gd": 0, "gf": 0}
                gd_h = hs - as_
                if hs > as_: grp_pts[grp][home]["pts"] += 3
                elif hs == as_: grp_pts[grp][home]["pts"] += 1; grp_pts[grp][away]["pts"] += 1
                else: grp_pts[grp][away]["pts"] += 3
                grp_pts[grp][home]["gd"] += gd_h; grp_pts[grp][away]["gd"] -= gd_h
                grp_pts[grp][home]["gf"] += hs; grp_pts[grp][away]["gf"] += as_
            for grp, teams_dict in grp_pts.items():
                sorted_teams = sorted(teams_dict.keys(), key=lambda t: (teams_dict[t]["pts"], teams_dict[t]["gd"], teams_dict[t]["gf"]), reverse=True)
                valid = [t for t in sorted_teams if t in team_features.index and t not in BANNED_TEAMS]
                if len(valid) >= 2: groups[grp] = valid
        except Exception:
            pass

    return groups if groups else {}


def build_bracket_from_groups(groups: dict, wc_teams: list) -> list:
    first_place, second_place, third_place = [], [], []
    for letter in sorted(groups.keys()):
        teams = groups[letter]
        if len(teams) >= 1: first_place.append(teams[0])
        if len(teams) >= 2: second_place.append(teams[1])
        if len(teams) >= 3: third_place.append(teams[2])
    qualifiers = first_place + second_place
    needed = 32 - len(qualifiers)
    if needed > 0:
        ranked_thirds = sorted(
            [t for t in third_place if t in team_features.index and t not in BANNED_TEAMS],
            key=lambda t: team_features.loc[t, "win_rate"], reverse=True)
        qualifiers += ranked_thirds[:needed]
    if len(qualifiers) < 32:
        remaining = [t for t in wc_teams if t not in qualifiers and t not in BANNED_TEAMS]
        remaining_sorted = sorted(remaining, key=lambda t: team_features.loc[t, "win_rate"] if t in team_features.index else 0, reverse=True)
        qualifiers += remaining_sorted[:32 - len(qualifiers)]
    qualifiers = qualifiers[:32]
    bracket, n = [], len(qualifiers)
    for i in range(n // 2):
        bracket.append(qualifiers[i])
        bracket.append(qualifiers[n - 1 - i])
    return bracket


def run_monte_carlo(bracket_teams: list, n_sims: int = 1000) -> pd.DataFrame:
    round_names = ["R32", "R16", "QF", "SF", "Final", "Champion"]
    counts = {team: {r: 0 for r in round_names} for team in bracket_teams}
    rng = np.random.default_rng(42)
    for _ in range(n_sims):
        current_round = list(bracket_teams)
        for rnd in round_names:
            for team in current_round: counts[team][rnd] += 1
            if rnd == "Champion": break
            next_round = []
            for i in range(0, len(current_round), 2):
                winner = sim_winner(current_round[i], current_round[i + 1], rng) if i + 1 < len(current_round) else current_round[i]
                next_round.append(winner)
            current_round = next_round
    rows = [{"team": team, **{rnd: round(counts[team][rnd] / n_sims, 4) for rnd in round_names}} for team in bracket_teams]
    return pd.DataFrame(rows).sort_values("Champion", ascending=False).reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════════════════════
# WC 2026 TEAMS
# ═══════════════════════════════════════════════════════════════════════════════
WC2026_TEAMS = sorted([
    "Argentina", "Australia", "Belgium", "Brazil", "Cameroon", "Canada",
    "Chile", "Colombia", "Costa Rica", "Croatia", "Denmark", "Ecuador",
    "Egypt", "England", "France", "Germany", "Ghana", "Honduras", "Hungary",
    "Indonesia", "Iran", "Italy", "Japan", "Mexico", "Morocco", "Netherlands",
    "New Zealand", "Nigeria", "Panama", "Paraguay", "Peru", "Poland",
    "Portugal", "Saudi Arabia", "Senegal", "Serbia", "Slovakia", "Slovenia",
    "South Korea", "Spain", "Switzerland", "United States", "Uruguay",
    "Venezuela", "Algeria", "Côte d'Ivoire", "Qatar", "South Africa",
])
WC2026_TEAMS = [t for t in WC2026_TEAMS if t in team_features.index and t not in BANNED_TEAMS]

PALETTE = ["#ffd400","#A1C9F4","#8DE5A1","#FFB482","#D0BBFF",
           "#FF9F9B","#1F77B4","#9467BD","#8C564B","#E377C2"]

_top_champ_name = ranking_df.iloc[0]["team"]  if not ranking_df.empty else "Argentina"
_top_champ_prob = ranking_df.iloc[0]["avg_win_prob"] if not ranking_df.empty else 0.0

# ═══════════════════════════════════════════════════════════════════════════════
# UI — HEADER
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown(f"""
<div style="text-align:center; padding: 1rem 0 0.5rem 0;">
  <span style="font-size:3rem;">⚽</span>
  <h1 style="color:{ACCENT}; margin:0.2rem 0 0.1rem 0; font-size:2.4rem; font-weight:800; letter-spacing:0.02em;">
    World Cup 2026 Predictor
  </h1>
  <p style="color:{TEXT2}; font-size:1rem; margin-top:0.2rem;">
    Logistic regression trained on 49,000+ international matches · Live scores via ESPN · Auto-refreshes every 5 minutes
  </p>
</div>
""", unsafe_allow_html=True)
st.markdown(f"<hr style='border-color:{BG3}; margin:0.5rem 0 1.5rem 0;'>", unsafe_allow_html=True)

live_data = fetch_live_games()

# ═══════════════════════════════════════════════════════════════════════════════
# TABS
# ═══════════════════════════════════════════════════════════════════════════════
tab_predict, tab_bracket, tab_standings = st.tabs([
    "🔮 Match Predictor",
    "🏆 Knockout Bracket Simulator",
    "📊 Team Rankings",
])

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — MATCH PREDICTOR
# ─────────────────────────────────────────────────────────────────────────────
with tab_predict:
    render_live_panel(live_data)
    st.markdown("<div style='margin-top:1rem;'></div>", unsafe_allow_html=True)

    col1, col_vs, col2, col_btn = st.columns([5, 1, 5, 3])
    with col1:
        default_home = WC2026_TEAMS.index("Brazil") if "Brazil" in WC2026_TEAMS else 0
        home_team = st.selectbox("🏠  Home Team", WC2026_TEAMS, index=default_home)
    with col_vs:
        st.markdown(f"<div style='text-align:center;padding-top:2rem;color:{ACCENT};font-size:1.6rem;font-weight:800;'>vs</div>", unsafe_allow_html=True)
    with col2:
        default_away = WC2026_TEAMS.index("Argentina") if "Argentina" in WC2026_TEAMS else 1
        away_team = st.selectbox("✈️  Away Team", WC2026_TEAMS, index=default_away)
    with col_btn:
        st.markdown("<div style='padding-top:1.7rem;'>", unsafe_allow_html=True)
        predict_clicked = st.button("🔮  Predict", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    if predict_clicked:
        if home_team == away_team:
            st.warning("Please select two different teams.")
        else:
            probs  = predict_match(home_team, away_team)
            win_p  = probs.get("win",  0)
            draw_p = probs.get("draw", 0)
            loss_p = probs.get("loss", 0)

            if win_p >= draw_p and win_p >= loss_p:
                winner_text = f"🟢  Predicted winner: <span style='color:#8DE5A1'>{home_team}</span> ({win_p*100:.1f}%)"
            elif loss_p >= win_p and loss_p >= draw_p:
                winner_text = f"🔴  Predicted winner: <span style='color:#FF9F9B'>{away_team}</span> ({loss_p*100:.1f}%)"
            else:
                winner_text = f"🟡  Most likely outcome: <span style='color:#FFB482'>Draw</span> ({draw_p*100:.1f}%)"
            st.markdown(f"<div class='winner-banner'>{winner_text}</div>", unsafe_allow_html=True)

            labels     = [f"{home_team} Win", "Draw", f"{away_team} Win"]
            values     = [win_p * 100, draw_p * 100, loss_p * 100]
            bar_colors = ["#8DE5A1", "#FFB482", "#FF9F9B"]
            fig = go.Figure()
            for label, value, color in zip(labels, values, bar_colors):
                fig.add_trace(go.Bar(
                    y=[label], x=[value], orientation="h",
                    marker_color=color,
                    text=[f"<b>{value:.1f}%</b>"],
                    textposition="outside",
                    textfont=dict(size=18, color=TEXT),
                    width=0.5,
                ))
            fig.update_layout(
                paper_bgcolor=PLOT_PAPER, plot_bgcolor=PLOT_BG,
                xaxis=dict(title="Probability (%)", range=[0, max(values) * 1.35],
                           tickfont=dict(size=13, color=TEXT), title_font=dict(color=TEXT2),
                           gridcolor=BG3, zeroline=False),
                yaxis=dict(tickfont=dict(size=16, color=TEXT), showgrid=False, zeroline=False, autorange="reversed"),
                showlegend=False,
                margin=dict(t=20, b=40, l=20, r=100),
                height=280, bargap=0.3,
            )
            st.plotly_chart(fig, use_container_width=True)

            # Share card
            st.markdown(f"<div class='section-header'>📤 Share This Prediction</div>", unsafe_allow_html=True)
            share_text = (
                f"⚽ World Cup 2026 Predictor says:\n"
                f"{home_team} {win_p*100:.1f}% vs {away_team} {loss_p*100:.1f}%, "
                f"Draw {draw_p*100:.1f}%\n"
                f"🏆 Most likely champion: {_top_champ_name} ({_top_champ_prob*100:.1f}% avg win prob)\n"
                f"Try it: https://worldcup2026safiatou.app.zerve.ai"
            )
            st.markdown(f"<div class='share-card'>{share_text.replace(chr(10), '<br>')}</div>", unsafe_allow_html=True)
            escaped = share_text.replace("`", "'").replace("\n", "\\n")
            st.markdown(f"""
            <button onclick="navigator.clipboard.writeText(`{escaped}`).then(() => {{
                this.innerText = '✅ Copied!';
                this.style.background = '#17b26a';
                setTimeout(() => {{ this.innerText = '📋 Copy to Clipboard'; this.style.background = ''; }}, 2000);
            }})" style="
                background: linear-gradient(135deg, {ACCENT}, #ff9900);
                color: {BTN_TEXT};
                font-weight: 700;
                font-size: 0.95rem;
                border: none;
                border-radius: 8px;
                padding: 0.5rem 1.6rem;
                cursor: pointer;
                margin-top: 0.3rem;
                transition: opacity 0.2s;
            ">📋 Copy to Clipboard</button>
            """, unsafe_allow_html=True)

            st.markdown("<div class='section-header'>📊 Team Stats Comparison</div>", unsafe_allow_html=True)
            hf_s = team_features.loc[home_team]
            af_s = team_features.loc[away_team]
            stat_cols = st.columns(5)
            stats = [
                ("Win Rate",           "win_rate",           True),
                ("Avg Goals Scored",   "avg_goals_scored",   True),
                ("Avg Goals Conceded", "avg_goals_conceded", False),
                ("Recent Form",        "recent_form",        True),
                ("WC Win Rate",        "wc_win_rate",        True),
            ]
            for col, (label, key, higher_is_better) in zip(stat_cols, stats):
                hv, av = hf_s[key], af_s[key]
                diff = hv - av
                if abs(diff) < 0.001:
                    delta_html = f"<span style='color:{TEXT2};'>≈ Equal</span>"
                elif (diff > 0) == higher_is_better:
                    delta_html = f"<span class='metric-delta-pos'>▲ {home_team} +{abs(diff):.3f}</span>"
                else:
                    delta_html = f"<span class='metric-delta-neg'>▼ {away_team} +{abs(diff):.3f}</span>"
                col.markdown(
                    f"<div class='metric-card'>"
                    f"<div class='metric-label'>{label}</div>"
                    f"<div class='metric-value'>{hv:.3f} <span style='color:{TEXT2};font-size:0.8rem;'>vs</span> {av:.3f}</div>"
                    f"{delta_html}</div>",
                    unsafe_allow_html=True)

            render_h2h_deep_dive(home_team, away_team, all_df)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — KNOCKOUT BRACKET SIMULATOR
# ─────────────────────────────────────────────────────────────────────────────
with tab_bracket:
    st.markdown(f"""
    <p style='color:{TEXT2}; margin-bottom:1rem;'>
    Uses live group standings to seed the Round of 32 bracket, then runs
    <b style='color:{ACCENT};'>Monte Carlo simulations</b> of the full knockout tournament
    using the logistic regression model. Draws in knockout rounds are resolved 50/50 (ET/pens).
    </p>
    """, unsafe_allow_html=True)

    n_sims_choice = st.select_slider("Number of simulations", options=[100, 250, 500, 1000, 2000], value=1000)
    simulate_btn  = st.button("🎲  Simulate Tournament", use_container_width=False)

    if simulate_btn or "bracket_results" not in st.session_state:
        with st.spinner("Running Monte Carlo simulations…"):
            groups        = fetch_group_standings()
            bracket_teams = build_bracket_from_groups(groups, WC2026_TEAMS)
            bracket_teams = [t for t in bracket_teams if t in team_features.index and t not in BANNED_TEAMS]
            if len(bracket_teams) < 32:
                extras        = [t for t in WC2026_TEAMS if t not in bracket_teams and t not in BANNED_TEAMS]
                extras_sorted = sorted(extras, key=lambda t: team_features.loc[t, "win_rate"] if t in team_features.index else 0, reverse=True)
                bracket_teams += extras_sorted[:32 - len(bracket_teams)]
            bracket_teams = bracket_teams[:32]
            sim_df        = run_monte_carlo(bracket_teams, n_sims=n_sims_choice)
            st.session_state["bracket_results"] = sim_df
            st.session_state["bracket_teams"]   = bracket_teams
            st.session_state["n_sims_used"]      = n_sims_choice

    sim_df = st.session_state.get("bracket_results", pd.DataFrame())

    if not sim_df.empty:
        n_used = st.session_state.get("n_sims_used", n_sims_choice)
        st.markdown(f"<div class='section-header'>🏆 Top 10 Most Likely World Cup 2026 Champions — {n_used:,} simulations</div>", unsafe_allow_html=True)

        top10_sim = sim_df.head(10).reset_index(drop=True)
        top10_sim.index += 1
        fig_champ = go.Figure()
        for i, row in top10_sim.iterrows():
            fig_champ.add_trace(go.Bar(
                y=[f"{i}. {row['team']}"], x=[row["Champion"] * 100],
                orientation="h", marker_color=PALETTE[(i - 1) % len(PALETTE)],
                text=[f"<b>{row['Champion']*100:.1f}%</b>"],
                textposition="outside", textfont=dict(size=14, color=TEXT), width=0.55,
            ))
        fig_champ.update_layout(
            paper_bgcolor=PLOT_PAPER, plot_bgcolor=PLOT_BG,
            xaxis=dict(title="Champion Probability (%)", range=[0, top10_sim["Champion"].max() * 160],
                       tickfont=dict(size=12, color=TEXT), title_font=dict(color=TEXT2),
                       gridcolor=BG3, zeroline=False),
            yaxis=dict(tickfont=dict(size=14, color=TEXT), autorange="reversed", showgrid=False, zeroline=False),
            showlegend=False, margin=dict(t=10, b=40, l=20, r=100), height=440, bargap=0.25,
        )
        st.plotly_chart(fig_champ, use_container_width=True)

        st.markdown("<div class='section-header'>📈 Round-by-Round Qualification Probabilities</div>", unsafe_allow_html=True)
        round_cols = ["R32", "R16", "QF", "SF", "Final", "Champion"]
        heat_df    = sim_df[["team"] + round_cols].head(32).set_index("team")
        z_vals     = (heat_df[round_cols].values * 100).tolist()
        x_labels   = ["Round of 32", "Round of 16", "Quarter-Final", "Semi-Final", "Final", "Champion"]
        y_labels   = list(heat_df.index)
        text_matrix = [[f"{v:.0f}%" for v in row] for row in z_vals]

        fig_heat = go.Figure(data=go.Heatmap(
            z=z_vals, x=x_labels, y=y_labels,
            text=text_matrix, texttemplate="%{text}",
            textfont=dict(size=10, color="#fbfbff"),
            colorscale=[[0.0,"#1D1D20"],[0.15,"#1a3a5c"],[0.35,"#1F77B4"],[0.60,"#ffd400"],[0.80,"#ff9900"],[1.0,"#17b26a"]],
            showscale=True,
            colorbar=dict(tickfont=dict(color=TEXT, size=11), title=dict(text="Prob %", font=dict(color=TEXT2, size=11)), tickformat=".0f"),
            hovertemplate="<b>%{y}</b><br>%{x}: %{z:.1f}%<extra></extra>",
        ))
        fig_heat.update_layout(
            paper_bgcolor=PLOT_PAPER, plot_bgcolor=PLOT_BG,
            xaxis=dict(tickfont=dict(size=12, color=ACCENT), side="top"),
            yaxis=dict(tickfont=dict(size=11, color=TEXT), autorange="reversed"),
            margin=dict(t=40, b=20, l=140, r=80),
            height=max(520, len(y_labels) * 22),
        )
        st.plotly_chart(fig_heat, use_container_width=True)

        with st.expander("📋 Full simulation results table"):
            display_sim = sim_df.copy()
            display_sim.index += 1
            for col in round_cols:
                display_sim[col] = display_sim[col].apply(lambda v: f"{v*100:.1f}%")
            st.dataframe(display_sim, use_container_width=True)

        st.caption(f"Bracket seeded from live group standings · {n_used:,} Monte Carlo simulations · Knockout draws resolved 50/50 · Model accuracy ~55%")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — TEAM RANKINGS
# ─────────────────────────────────────────────────────────────────────────────
with tab_standings:
    st.markdown("<div class='section-header'>🏆 Top 10 Strongest Teams — World Cup 2026</div>", unsafe_allow_html=True)

    top10 = ranking_df[~ranking_df["team"].isin(BANNED_TEAMS)].head(10).reset_index(drop=True)
    top10.index += 1
    fig_top = go.Figure()
    for i, row in top10.iterrows():
        fig_top.add_trace(go.Bar(
            y=[f"{i}. {row['team']}"], x=[row["avg_win_prob"] * 100],
            orientation="h", marker_color=PALETTE[(i - 1) % len(PALETTE)],
            text=[f"<b>{row['avg_win_prob']*100:.1f}%</b>"],
            textposition="outside", textfont=dict(size=14, color=TEXT), width=0.6,
        ))
    fig_top.update_layout(
        paper_bgcolor=PLOT_PAPER, plot_bgcolor=PLOT_BG,
        xaxis=dict(title="Avg Win Probability vs Benchmark Teams (%)",
                   range=[0, top10["avg_win_prob"].max() * 145],
                   tickfont=dict(size=12, color=TEXT), title_font=dict(color=TEXT2),
                   gridcolor=BG3, zeroline=False),
        yaxis=dict(tickfont=dict(size=14, color=TEXT), autorange="reversed", showgrid=False, zeroline=False),
        showlegend=False, margin=dict(t=10, b=80, l=20, r=100), height=500, bargap=0.25,
    )
    st.plotly_chart(fig_top, use_container_width=True)
    st.caption("Strength = avg win probability vs Germany, France, Spain, England, Argentina, Brazil, Portugal, Netherlands, Italy, Uruguay")


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div style="text-align:center; color:{TEXT2}; font-size:0.8rem; margin-top:2rem;
     padding-top:1rem; border-top:1px solid {BG3};">
  Model accuracy ~55% · Trained on 49,000+ international results (1872–2026) ·
  Live scores via ESPN API · Does not account for injuries, squad depth, or real-time form
</div>
""", unsafe_allow_html=True)
