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
    df = df.copy()
    df['ppm'] = df.apply(lambda r: (r[stat] / r['MIN']) if r['MIN'] > 0 else 0.0, axis=1)
    for w in windows:
        df[f'{stat}_rolling_mean_{w}'] = df[stat].rolling(w, min_periods=1).mean()
        df[f'{stat}_ppm_mean_{w}'] = df['ppm'].rolling(w, min_periods=1).mean()
        df[f'{stat}_ppm_std_{w}'] = df['ppm'].rolling(w, min_periods=1).std().fillna(0.0)
        df[f'min_mean_{w}'] = df['MIN'].rolling(w, min_periods=1).mean()
        df[f'min_std_{w}'] = df['MIN'].rolling(w, min_periods=1).std().fillna(1.5)
    return df

def minutes_distribution(df, last_n=10):
    recent = df['MIN'].tail(last_n)
    mu = float(recent.mean())
    sd = float(recent.std()) if recent.std() > 0 else 3.0
    return mu, sd

def ppm_distribution(df, stat='PTS', last_n=20):
    df = df.copy()
    df['ppm'] = df.apply(lambda r: (r[stat] / r['MIN']) if r['MIN'] > 0 else 0.0, axis=1)
    recent = df['ppm'].tail(last_n)
    mu = float(recent.mean()) if not recent.empty else 0.2
    sd = float(recent.std()) if recent.std() > 0 else max(0.05, mu*0.3)
    return mu, sd

def dnp_probability(df, last_n=30):
    recent = df['MIN'].tail(last_n)
    zeros = (recent == 0).sum()
    p = zeros / max(1, len(recent))
    return min(max(p, 0.0), 0.9)

def get_truncated_normal_samples(mu, sd, lower, upper, size):
    if sd <= 0:
        return np.clip(np.full(size, mu), lower, upper)
    a, b = (lower - mu) / sd, (upper - mu) / sd
    return truncnorm.rvs(a, b, loc=mu, scale=sd, size=size)

def load_team_stats(engine):
    df = read_table(engine, 'team_stats')
    if df is None:
        raise RuntimeError("team_stats table not found. Run fetch_and_store_team_defense() first.")
    return df

def parse_opponent_from_matchup(matchup):
    if not isinstance(matchup, str):
        return None
    m = re.search(r'([A-Z]{2,3})\s*(?:@|vs)\s*([A-Z]{2,3})', matchup)
    if m:
        return m.group(2)
    m2 = re.search(r'([A-Z]{3})$', matchup.strip())
    if m2:
        return m2.group(1)
    return None

def opponent_def_multiplier(upcoming_opp, engine):
    tdf = load_team_stats(engine)
    upcoming_opp = (upcoming_opp or "").upper().strip()
    league_def = float(tdf['DEF_RATING'].mean()) if 'DEF_RATING' in tdf.columns else 100.0
    opp_row = None
    if 'TEAM_ABBREVIATION' in tdf.columns:
        mask = tdf['TEAM_ABBREVIATION'].str.upper() == upcoming_opp
        if mask.any():
            opp_row = tdf[mask].iloc[0]
    if opp_row is None and 'TEAM_NAME' in tdf.columns:
        mask = tdf['TEAM_NAME'].str.upper().str.contains(upcoming_opp)
        if mask.any():
            opp_row = tdf[mask].iloc[0]
    if opp_row is None:
        return 1.0
    opp_def = float(opp_row['DEF_RATING'])
    mul = opp_def / league_def if league_def > 0 else 1.0
    return max(0.7, min(1.3, mul))

def opponent_3pt_multiplier(upcoming_opp, engine):
    """
    Use exact columns from updated team_stats table:
    OPP_FGM3 = opponent 3PT made
    OPP_FGA3 = opponent 3PT attempted
    OPP_FG3_PCT = opponent 3PT %
    """
    tdf = load_team_stats(engine)
    upcoming_opp = (upcoming_opp or "").upper().strip()

    # find opponent row
    opp_row = None
    if 'TEAM_ABBREVIATION' in tdf.columns:
        mask = tdf['TEAM_ABBREVIATION'].str.upper() == upcoming_opp
        if mask.any():
            opp_row = tdf[mask].iloc[0]
    if opp_row is None and 'TEAM_NAME' in tdf.columns:
        mask = tdf['TEAM_NAME'].str.upper().str.contains(upcoming_opp)
        if mask.any():
            opp_row = tdf[mask].iloc[0]
    if opp_row is None:
        print("No opponent 3PT stat found, using neutral multiplier 1.0")
        return 1.0

    # use OPP_FG3_PCT for multiplier
    if 'OPP_FG3_PCT' not in tdf.columns:
        print("No opponent 3PT stat found, using neutral multiplier 1.0")
        return 1.0

    league_avg = float(tdf['OPP_FG3_PCT'].mean())
    opp_stat = float(opp_row['OPP_FG3_PCT'])
    mul = opp_stat / league_avg if league_avg > 0 else 1.0
    return max(0.7, min(1.3, mul))
