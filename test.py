from nba_api.stats.endpoints import playergamelog
import pandas as pd

# Replace with Stephen Curry’s player ID
player_id = 201939
df = playergamelog.PlayerGameLog(player_id=player_id).get_data_frames()[0]

print(df.columns)