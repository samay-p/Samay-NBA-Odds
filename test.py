from nba_api.stats.static import players

plist = players.get_players()

# check if Wemby exists
matches = [p for p in plist if "wemb" in p["full_name"].lower()]

print("Matches:", matches[:5])
print("Total players:", len(plist))



### RUN THIS FIRST: pip uninstall nba_api -y
# THEN THIS: pip install --upgrade nba_api
