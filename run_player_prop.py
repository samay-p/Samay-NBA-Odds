import argparse
from fetch_data import store_player_logs, fetch_and_store_team_defense
from simulator import simulate_player_stat

def main():
    parser = argparse.ArgumentParser(description="Run NBA player prop simulation")
    parser.add_argument('--player', type=str, required=True, help='Player full name')
    parser.add_argument('--prop', type=str, default='points', help='Stat prop to simulate (points, rebounds, assists, etc.)')
    parser.add_argument('--line', type=float, required=True, help='Betting line for the prop')
    parser.add_argument('--odds', type=float, required=True, help='Bookmaker odds (decimal or american)')
    parser.add_argument('--odds_type', type=str, default='decimal', choices=['decimal','american'], help='Type of odds input')
    parser.add_argument('--upcoming_opp', type=str, default=None, help='Upcoming opponent team abbreviation (e.g., BOS, LAL)')
    parser.add_argument('--recent_games', type=int, default=None, help="Number of recent games to use for simulation")

    args = parser.parse_args()

    print("Fetching player logs (this may take a few seconds)...")
    store_player_logs(args.player)

    print("Fetching team defensive stats...")
    fetch_and_store_team_defense()

    print("Running Monte Carlo simulation...")
    result = simulate_player_stat(
        player_name=args.player,
        prop=args.prop,
        line=args.line,
        upcoming_opponent=args.upcoming_opp  # <--- pass opponent here
    )

    # print results
    print("\n=== RESULT ===")
    print(f"Player: {args.player}")
    print(f"Prop: {args.prop}, Line: {args.line}")
    print(f"Model mean {args.prop}: {result['mean']:.2f}")
    print(f"P(>{args.line}): {result['p_over']*100:.2f}%")
    print(f"Median: {result['median']:.2f}, Std: {result['std']:.2f}")
    if 'ev' in result:
       print(f"Against {args.odds_type} odds {args.odds}, EV per $1 bet = {result['ev']:.4f}")
    else:
       print(f"EV could not be calculated for {args.player} vs {args.upcoming_opp}")
    if 'ev' in result and 'kelly' in result:
       print(f"Against {args.odds_type} odds {args.odds}, EV per $1 bet = {result['ev']:.4f}")
       print(f"Kelly fraction (raw) = {result['kelly']:.3f}, recommended stake fraction (conservative 0.25*Kelly) = {result['kelly_conservative']:.3f}")
    else:
       print("EV/Kelly fraction could not be calculated for this matchup due to missing opponent stats")
    
if __name__ == "__main__":
    main()
