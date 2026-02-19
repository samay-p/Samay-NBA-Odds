from fetch_data import store_player_logs, fetch_and_store_team_defense
from simulator import simulate_player_stat, expected_value_from_odds
from utils import american_to_decimal

def get_input(prompt, default=None, convert_func=None):
    """Helper: ask user for input, return default if empty, optionally convert."""
    val = input(f"{prompt} [{'default: '+str(default) if default is not None else ''}]: ").strip()
    if val == '':
        return default
    if convert_func:
        try:
            return convert_func(val)
        except Exception:
            print(f"Invalid input, using default {default}")
            return default
    return val

def main():
    print("=== NBA Player Prop Simulation ===")

    player = get_input("Enter player full name", default=None)
    if not player:
        print("Player name is required. Exiting.")
        return

    prop = get_input("Enter prop (points, rebounds, assists, 3PT)", default="points")
    line = get_input("Enter betting line for prop", default=20.5, convert_func=float)
    odds = get_input("Enter bookmaker odds (leave blank to skip)", default=None, convert_func=float)
    odds_type = get_input("Enter odds type (decimal/american)", default="decimal").lower()
    upcoming_opp = get_input("Enter upcoming opponent (e.g., LAL) or leave blank", default=None)
    recent_games = get_input("Number of recent games to use (leave blank for all)", default=None, convert_func=int)

    print("\nFetching player logs (this may take a few seconds)...")
    store_player_logs(player, recent_games=recent_games)

    print("Fetching team defensive stats...")
    fetch_and_store_team_defense()

    print("Running Monte Carlo simulation...")
    result = simulate_player_stat(
        player_name=player,
        prop=prop,
        line=line,
        upcoming_opponent=upcoming_opp
    )

    # EV/Kelly calculations
    if odds is not None:
        dec_odds = odds
        if odds_type == 'american':
            dec_odds = american_to_decimal(odds)
            if isinstance(dec_odds, tuple):
                dec_odds = dec_odds[0]
            dec_odds = float(dec_odds)

        ev, kelly = expected_value_from_odds(result['p_over'], dec_odds)
        kelly_conservative = 0.25 * kelly
        result['ev'] = ev
        result['kelly'] = kelly
        result['kelly_conservative'] = kelly_conservative

    # print results
    print("\n=== RESULT ===")
    print(f"Player: {player}")
    print(f"Prop: {prop}, Line: {line}")
    print(f"Model mean {prop}: {result['mean']:.2f}")
    print(f"P(>{line}): {result['p_over']*100:.2f}%")
    print(f"Median: {result['median']:.2f}, Std: {result['std']:.2f}")

    if 'ev' in result:
        print(f"Against {odds_type} odds {odds}, EV per $1 bet = {result['ev']:.4f}")
        print(f"Kelly fraction (raw) = {result['kelly']:.3f}, recommended stake fraction (0.25*Kelly) = {result['kelly_conservative']:.3f}")

if __name__ == "__main__":
    main()
