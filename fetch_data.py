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
import sqlite3

engine = get_engine(DB_PATH)

def find_player_by_name(full_name):
    found = players.find_players_by_full_name(full_name)
    if not found:
        raise ValueError(f"No player found for: {full_name}")
    return found[0]  # dictionary contains 'id', 'full_name'

def fetch_player_game_log(player_id, season=SEASON, recent_games=None):
    """
    Fetches player game logs for the requested season, adds a 3PT column,
    normalizes minutes, ignores games with 0 minutes, optionally limits to
    recent N games, keeps important columns, and stores the logs in SQLite.
    Returns a pandas DataFrame.
    """
    # fetch the logs
    df = playergamelog.PlayerGameLog(player_id=player_id, season=season).get_data_frames()[0]

    if df.empty:
        return pd.DataFrame()  # nothing to store

    # convert GAME_DATE to datetime
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'], errors='coerce')

    # normalize MIN column into minutes as float (e.g., '36:45' → 36.75)
    def parse_min(x):
        try:
            if isinstance(x, str) and ":" in x:
                mm, ss = x.split(':')
                return float(mm) + float(ss)/60.0
            return float(x)
        except Exception:
            return 0.0

    df['MIN'] = df['MIN'].apply(parse_min)

    # ignore games where player didn't play (MIN == 0)
    df = df[df['MIN'] > 0]

    # optionally only use the most recent N games
    if recent_games is not None:
        df = df.sort_values('GAME_DATE', ascending=False).head(recent_games)

    # add '3PT' column for simulator
    if 'FG3M' in df.columns:
        df['3PT'] = df['FG3M']
    else:
        df['3PT'] = 0

    # ensure GAME_ID exists and is string
    if 'GAME_ID' not in df.columns:
        df['GAME_ID'] = [f"unknown_{i}" for i in range(len(df))]
    else:
        # fill missing GAME_IDs with unique strings
        df['GAME_ID'] = df['GAME_ID'].fillna('').astype(str)
        for i, val in enumerate(df['GAME_ID']):
            if val.strip() == '':
                df.at[i, 'GAME_ID'] = f"unknown_{i}"

    # keep only important columns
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

    # add player id and name
    df['player_id'] = pid
    df['player_name'] = p['full_name']

    # ensure table exists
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
    metadata.create_all(engine)  # creates table if it doesn't exist

    # delete previous rows for this player
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM player_game_logs WHERE player_id = :pid"), {"pid": pid})

    # insert new rows
    df_to_table(df, engine, 'player_game_logs', if_exists='append')
    print(f"Stored {len(df)} game logs for {player_name}")

def fetch_and_store_team_defense(season=SEASON):
    # LeagueDashTeamStats returns team-level stats
    tdf = leaguedashteamstats.LeagueDashTeamStats(
        season=season, per_mode_detailed='PerGame'
    ).get_data_frames()[0]

    # pick whatever defensive columns exist
    keep = [c for c in tdf.columns if any(x in c for x in ['TEAM_ID','TEAM_NAME','PTS_ALLOW','DEF_RATING'])]
    if not keep:
        keep = list(tdf.columns)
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
