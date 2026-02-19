# fetch_data.py
# Fetch player game logs and team-level defensive stats into SQLite DB
# Uses nba_api (free). This module fetches player logs on demand.

import time
from nba_api.stats.static import players
from nba_api.stats.endpoints import playergamelog, leaguedashteamstats
import pandas as pd
from db import get_engine, df_to_table
from config_example import DB_PATH, SEASON
from tqdm import tqdm
from sqlalchemy import text
from sqlalchemy import Table, Column, Integer, String, Float, DateTime, MetaData

engine = get_engine(DB_PATH)

def find_player_by_name(full_name):
    """
    Very robust player lookup.
    Handles spacing, case, partial names, and suffixes.
    """
    name_clean = full_name.strip().lower()

    # ---------- exact search ----------
    try:
        found = players.find_players_by_full_name(full_name)
        if found:
            return found[0]
    except Exception:
        pass

    # ---------- load all players ----------
    all_players = players.get_players()

    # ---------- substring match ----------
    for p in all_players:
        if name_clean in p["full_name"].lower():
            return p

    # ---------- word match ----------
    parts = name_clean.split()

    for p in all_players:
        pname = p["full_name"].lower()
        if all(part in pname for part in parts):
            return p

    # ---------- last resort: remove suffixes ----------
    suffixes = [" jr.", " sr.", " ii", " iii", " iv"]
    for p in all_players:
        pname = p["full_name"].lower()
        for s in suffixes:
            pname = pname.replace(s, "")
        if name_clean in pname:
            return p

    raise ValueError(f"No player found for: {full_name}")

def fetch_player_game_log(player_id, season=SEASON, recent_games=None):
    df = playergamelog.PlayerGameLog(player_id=player_id, season=season).get_data_frames()[0]

    if df.empty:
        return pd.DataFrame()

    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'], errors='coerce')

    def parse_min(x):
        try:
            if isinstance(x, str) and ":" in x:
                mm, ss = x.split(':')
                return float(mm) + float(ss)/60.0
            return float(x)
        except Exception:
            return 0.0

    df['MIN'] = df['MIN'].apply(parse_min)
    df = df[df['MIN'] > 0]

    if recent_games is not None:
        df = df.sort_values('GAME_DATE', ascending=False).head(recent_games)

    df['3PT'] = df.get('FG3M', 0)

    if 'GAME_ID' not in df.columns:
        df['GAME_ID'] = [f"unknown_{i}" for i in range(len(df))]
    else:
        df['GAME_ID'] = df['GAME_ID'].fillna('').astype(str)
        for i, val in enumerate(df['GAME_ID']):
            if val.strip() == '':
                df.at[i, 'GAME_ID'] = f"unknown_{i}"

    keepcols = [
        'GAME_ID','GAME_DATE','MATCHUP','WL','MIN','PTS','REB','AST',
        'FGM','FGA','FG3M','FG3A','FTA','OREB','DREB','STL','BLK','TOV','3PT'
    ]
    df = df[[c for c in keepcols if c in df.columns]]

    return df

def store_player_logs(player_name, recent_games=None):
    p = find_player_by_name(player_name)
    pid = p['id']
    df = fetch_player_game_log(pid, recent_games=recent_games)
    if df is None or df.empty:
        print("No logs fetched")
        return

    df['player_id'] = pid
    df['player_name'] = p['full_name']

    metadata = MetaData()
    table = Table(
        'player_game_logs', metadata,
        Column('GAME_ID', String, nullable=False),
        Column('GAME_DATE', DateTime),
        Column('MATCHUP', String),
        Column('WL', String),
        Column('MIN', Float),
        Column('PTS', Float),
        Column('REB', Float),
        Column('AST', Float),
        Column('FGM', Float),
        Column('FGA', Float),
        Column('FG3M', Float),
        Column('FG3A', Float),
        Column('FTA', Float),
        Column('OREB', Float),
        Column('DREB', Float),
        Column('STL', Float),
        Column('BLK', Float),
        Column('TOV', Float),
        Column('3PT', Float),
        Column('player_id', Integer),
        Column('player_name', String),
        extend_existing=True
    )
    metadata.create_all(engine)

    with engine.begin() as conn:
        conn.execute(text("DELETE FROM player_game_logs WHERE player_id = :pid"), {"pid": pid})

    df_to_table(df, engine, 'player_game_logs', if_exists='append')
    print(f"Stored {len(df)} game logs for {player_name}")

def fetch_and_store_team_defense(season=SEASON):
    # Fetch team opponent stats
    tdf = leaguedashteamstats.LeagueDashTeamStats(
        season=season, per_mode_detailed='PerGame', measure_type_detailed_defense='Opponent'
    ).get_data_frames()[0]

    # Map NBA API columns to expected names
    column_map = {}
    if 'TEAM_ABBREVIATION' not in tdf.columns and 'TEAM' in tdf.columns:
        column_map['TEAM'] = 'TEAM_ABBREVIATION'
    if 'FG3_PCT' not in tdf.columns:
        if 'FG3_PCT_OPP' in tdf.columns:
            column_map['FG3_PCT_OPP'] = 'FG3_PCT'
        elif 'FG3_PCT' not in tdf.columns:
            column_map['FG3_PCT'] = 'FG3_PCT'  # fallback to itself

    tdf = tdf.rename(columns=column_map)

    # Only keep columns that exist
    keep = [c for c in [
        'TEAM_ID', 'TEAM_NAME', 'TEAM_ABBREVIATION',
        'DEF_RATING', 'PTS', 'FG3M', 'FG3A', 'FG3_PCT'
    ] if c in tdf.columns]

    df = tdf[keep].copy()

    df_to_table(df, engine, 'team_stats', if_exists='replace')
    print("Stored team defensive stats")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--player', help="Full player name to fetch", default=None)
    parser.add_argument('--recent_games', type=int, default=None, help="Number of most recent games to use")
    args = parser.parse_args()
    if args.player:
        store_player_logs(args.player, recent_games=args.recent_games)
    else:
        print("Provide --player \"Full Name\" to fetch logs.")
