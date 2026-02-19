import sqlite3
from config_example import DB_PATH

conn = sqlite3.connect(DB_PATH)
c = conn.cursor()
c.execute("DROP TABLE IF EXISTS player_game_logs")
conn.commit()
conn.close()
print("Dropped player_game_logs table")
