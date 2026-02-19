from nba_api.stats.endpoints import leaguedashteamstats

df = leaguedashteamstats.LeagueDashTeamStats(season='2025-26', per_mode_detailed='PerGame').get_data_frames()[0]
print(df.columns.tolist())