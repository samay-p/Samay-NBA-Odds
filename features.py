# features.py
# Read player game logs from DB, compute rolling windows & minutes distributions
import pandas as pd
import numpy as np
from db import get_engine, read_table
from config_example import DB_PATH
from scipy.stats import truncnorm
import re

engine = get_engine(DB_PATH)

def load_player_logs(player_name=None, player_id=None):
    df = read_table(engine, 'player_game_logs')
    if df is None:
        raise RuntimeError("No player_game_logs table in DB. Run fetch_data.py first.")
    if player_name:
        df = df[df['player_name'].str.lower() == player_name.lower()]
    if player_id:
        df = df[df['player_id'] == player_id]
    df = df.sort_values('GAME_DATE').reset_index(drop=True)
    return df

def add_rolling_stats(df, stat='PTS', windows=(5,10,30)):
    # require MIN column
    df = df.copy()
    # per-minute stat for stable modeling
    df['ppm'] = df.apply(lambda r: (r[stat] / r['MIN']) if r['MIN'] > 0 else 0.0, axis=1)
    for w in windows:
        df[f'{stat}_rolling_mean_{w}'] = df[stat].rolling(w, min_periods=1).mean()
        df[f'{stat}_ppm_mean_{w}'] = df['ppm'].rolling(w, min_periods=1).mean()
        df[f'{stat}_ppm_std_{w}'] = df['ppm'].rolling(w, min_periods=1).std().fillna(0.0)
        df[f'min_mean_{w}'] = df['MIN'].rolling(w, min_periods=1).mean()
        df[f'min_std_{w}'] = df['MIN'].rolling(w, min_periods=1).std().fillna(1.5)
    return df

def minutes_distribution(df, last_n=10):
    # returns mean and std of minutes based on last_n games and empirical distribution
    recent = df['MIN'].tail(last_n)
    mu = float(recent.mean())
    sd = float(recent.std()) if recent.std() > 0 else 3.0
    return mu, sd

def ppm_distribution(df, stat='PTS', last_n=20):
    # returns mean and std of per-minute productivity (ppm)
    df = df.copy()
    df['ppm'] = df.apply(lambda r: (r[stat] / r['MIN']) if r['MIN'] > 0 else 0.0, axis=1)
    recent = df['ppm'].tail(last_n)
    mu = float(recent.mean()) if not recent.empty else 0.2
    sd = float(recent.std()) if recent.std() > 0 else max(0.05, mu*0.3)
    return mu, sd

def dnp_probability(df, last_n=30):
    # estimate probability of DNP (MIN == 0) from recent history
    recent = df['MIN'].tail(last_n)
    zeros = (recent == 0).sum()
    p = (zeros / max(1, len(recent)))
    # small smoothing:
    return min(max(p, 0.0), 0.9)

def get_truncated_normal_samples(mu, sd, lower, upper, size):
    # helper: truncated normal sampling using scipy truncnorm
    if sd <= 0:
        return np.clip(np.full(size, mu), lower, upper)
    a, b = (lower - mu) / sd, (upper - mu) / sd
    return truncnorm.rvs(a, b, loc=mu, scale=sd, size=size)

def load_team_stats(engine):
    """Load team_stats table and return DataFrame. Handles varied column names."""
    try:
        tdf = read_table(engine, 'team_stats')
    except Exception:
        tdf = None
    if tdf is None:
        raise RuntimeError("team_stats table not found in DB. Run fetch_and_store_team_defense() first.")
    # normalize column names if possible
    # common columns: TEAM_ID, TEAM_NAME, TEAM_ABBREVIATION, DEF_RATING
    # ensure DEF_RATING exists (if not, try to infer a defensive metric)
    if 'DEF_RATING' not in tdf.columns:
        # heuristic fallback: try columns with 'DEF' in name
        for c in tdf.columns:
            if 'DEF' in c.upper() and 'RATING' in c.upper():
                tdf = tdf.rename(columns={c: 'DEF_RATING'})
                break
    return tdf

def parse_opponent_from_matchup(matchup):
    """
    Parse opponent 3-letter code from matchup string format like:
    'LAL vs BOS' or 'LAL @ BOS'
    Returns the opponent uppercase abbreviation 'BOS' or None if not parsable.
    """
    if not isinstance(matchup, str):
        return None
    # common format: "XXX vs YYY" or "XXX @ YYY"
    m = re.search(r'([A-Z]{2,3})\s*(?:@|vs)\s*([A-Z]{2,3})', matchup)
    if m:
        # first group is player's team, second is opponent
        return m.group(2)
    # fallback: try last 3 uppercase letters
    m2 = re.search(r'([A-Z]{3})$', matchup.strip())
    if m2:
        return m2.group(1)
    return None

def opponent_def_multiplier(upcoming_opp, engine):
    """
    Compute multiplier = (opponent_def_rating / league_def_rating)
    - If multiplier < 1 => opponent is better-than-average defense (reduces scoring)
    - If multiplier > 1 => opponent is worse-than-average defense (increases scoring)
    upcoming_opp: string like 'BOS' or full team name; function tries to match either.
    """
    tdf = load_team_stats(engine)
    # normalize team identifier search
    upcoming_opp = (upcoming_opp or "").upper().strip()
    # try match on TEAM_ABBREVIATION, TEAM_NAME, TEAM_ID (string)
    possible_cols = [c for c in tdf.columns if c.upper() in ('TEAM_ABBREVIATION','TEAM_NAME','TEAM')]
    # league average
    if 'DEF_RATING' not in tdf.columns:
        # fallback: use 'PTS_ALLOW_PER_G' or 'OPP_PTS' if present
        for alt in ['PTS_ALLOW_PER_G','OPP_PTS','OPP_PTS_PER_GAME','PTS_ALLOW']:
            if alt in tdf.columns:
                tdf = tdf.rename(columns={alt:'DEF_RATING'})
                break
    league_def = float(tdf['DEF_RATING'].astype(float).mean())
    # try to find opponent row
    opp_row = None
    if 'TEAM_ABBREVIATION' in tdf.columns:
        mask = tdf['TEAM_ABBREVIATION'].astype(str).str.upper() == upcoming_opp
        if mask.any():
            opp_row = tdf[mask].iloc[0]
    if opp_row is None and 'TEAM_NAME' in tdf.columns:
        mask = tdf['TEAM_NAME'].astype(str).str.upper().str.contains(upcoming_opp)
        if mask.any():
            opp_row = tdf[mask].iloc[0]
    # last resort: try team id numeric match
    if opp_row is None:
        try:
            numeric = int(upcoming_opp)
            mask = tdf['TEAM_ID'].astype(int) == numeric
            if mask.any():
                opp_row = tdf[mask].iloc[0]
        except Exception:
            pass
    if opp_row is None:
        # couldn't match opponent; return neutral multiplier 1.0
        return 1.0
    opp_def = float(opp_row['DEF_RATING'])
    # multiplier: opponent_def / league_def (if opponent_def lower -> multiplier < 1 => harder defense)
    mul = opp_def / league_def if league_def > 0 else 1.0
    # sanity clamp (avoid extreme ratios)
    mul = max(0.7, min(1.3, mul))
    return mul

def opponent_3pt_multiplier(upcoming_opp, engine):
    """
    Adjust per-minute 3PT made for the upcoming opponent.
    Returns a multiplier: >1 means opponent allows more 3PT, <1 means tougher perimeter defense.
    """
    tdf = load_team_stats(engine)
    league_avg = None

    # try to find a column like 'OPP_3P_PCT' or 'OPPONENT_3P_ALLOWED'
    col_candidates = [c for c in tdf.columns if '3P' in c.upper() and ('ALLOW' in c.upper() or 'OPP' in c.upper())]
    if not col_candidates:
        print("No opponent 3PT stat found, using neutral multiplier 1.0")
        return 1.0
    stat_col = col_candidates[0]

    # league average
    league_avg = float(tdf[stat_col].astype(float).mean())

    # find opponent row
    opp_row = None
    upcoming_opp = (upcoming_opp or "").upper().strip()
    if 'TEAM_ABBREVIATION' in tdf.columns:
        mask = tdf['TEAM_ABBREVIATION'].astype(str).str.upper() == upcoming_opp
        if mask.any():
            opp_row = tdf[mask].iloc[0]
    if opp_row is None and 'TEAM_NAME' in tdf.columns:
        mask = tdf['TEAM_NAME'].astype(str).str.upper().str.contains(upcoming_opp)
        if mask.any():
            opp_row = tdf[mask].iloc[0]

    if opp_row is None:
        return 1.0  # fallback neutral

    opp_stat = float(opp_row[stat_col])
    mul = opp_stat / league_avg if league_avg > 0 else 1.0
    mul = max(0.7, min(1.3, mul))  # clamp extreme adjustments
    return mul
