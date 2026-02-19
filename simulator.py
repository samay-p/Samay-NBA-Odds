# simulator.py
# Monte Carlo simulation for player prop (points/rebounds/assists/3PT) using minutes + ppm distributions
import numpy as np
from features import (
    load_player_logs,
    add_rolling_stats,
    minutes_distribution,
    ppm_distribution,
    dnp_probability,
    get_truncated_normal_samples,
    opponent_def_multiplier,
    opponent_3pt_multiplier
)
from config_example import NUM_SIMULATIONS
from db import get_engine
from config_example import DB_PATH
from utils import decimal_to_probability, american_to_decimal

engine = get_engine(DB_PATH)

def simulate_player_stat(player_name, prop='points', line=20.5, sims=NUM_SIMULATIONS, upcoming_opponent=None):
    """
    Monte Carlo simulation of a player's prop stat.
    Applies opponent adjustments for points/3PT.
    Returns dictionary with mean, median, std, probability over line, and raw samples.
    """
    # map prop names to player game log columns
    prop_map = {
        'points': 'PTS',
        'rebounds': 'REB',
        'assists': 'AST',
        '3pt': '3PT',
        '3ptm': '3PT',
        'threept': '3PT'
    }

    prop_lower = prop.lower()
    if prop_lower not in prop_map:
        raise ValueError("prop must be one of 'points','rebounds','assists','3pt'")

    stat_col = prop_map[prop_lower]

    # load logs
    df = load_player_logs(player_name=player_name)
    if df is None or df.empty:
        raise RuntimeError("No game logs found. Run fetch_data.store_player_logs first.")

    # rolling stats for stability
    df = add_rolling_stats(df, stat=stat_col, windows=(5,10,20))

    # estimate DNP probability
    p_dnp = dnp_probability(df, last_n=30)
    # minutes distribution
    mu_min, sd_min = minutes_distribution(df, last_n=10)
    # per-minute productivity distribution
    mu_ppm, sd_ppm = ppm_distribution(df, stat=stat_col, last_n=20)

    # opponent adjustments
    multiplier_used = 1.0
    if upcoming_opponent:
        try:
            if stat_col == 'PTS':
                multiplier_used = opponent_def_multiplier(upcoming_opponent, engine)
            elif stat_col == '3PT':
                multiplier_used = opponent_3pt_multiplier(upcoming_opponent, engine)
            else:
                multiplier_used = opponent_def_multiplier(upcoming_opponent, engine)
            mu_ppm *= multiplier_used
        except Exception as e:
            print(f"No opponent multiplier found, using neutral 1.0: {e}")
            multiplier_used = 1.0

    # Monte Carlo
    dnp_samples = np.random.binomial(1, p_dnp, size=sims)  # 1 = did not play
    mins_samples = get_truncated_normal_samples(mu_min, sd_min, 0.0, 48.0, sims)
    ppm_samples = np.random.normal(mu_ppm, sd_ppm, size=sims)
    ppm_samples = np.clip(ppm_samples, 0.0, None)
    stats = mins_samples * ppm_samples
    stats = stats * (1 - dnp_samples)  # zero if DNP

    # compute stats
    prob_over = float((stats > line).mean())
    mean_pred = float(stats.mean())
    std_pred = float(stats.std())
    median_pred = float(np.median(stats))

    return {
        'player': player_name,
        'prop': stat_col,
        'line': line,
        'p_over': prob_over,
        'mean': mean_pred,
        'std': std_pred,
        'median': median_pred,
        'sims_samples': stats,
        'opponent_multiplier': multiplier_used
    }

def expected_value_from_odds(prob_model, odds, odds_type='decimal', stake=1.0):
    """
    Calculate EV and Kelly fraction for given probability and odds.
    odds_type can be 'decimal' or 'american'.
    Returns tuple (EV, Kelly fraction)
    """
    # convert to decimal if needed
    if odds_type == 'american':
        odds = american_to_decimal(odds)

    payout = odds - 1.0
    ev = prob_model * payout - (1 - prob_model) * stake
    # Kelly fraction
    kelly = ev / payout if payout > 0 else 0.0
    return ev, kelly

if __name__ == '__main__':
    import argparse
    from fetch_data import store_player_logs
    parser = argparse.ArgumentParser()
    parser.add_argument('--player', required=True)
    parser.add_argument('--prop', default='points')
    parser.add_argument('--line', type=float, required=True)
    parser.add_argument('--odds', type=float, default=None)
    parser.add_argument('--odds_type', choices=['decimal','american'], default='decimal')
    parser.add_argument('--upcoming_opp', default=None)
    args = parser.parse_args()

    # fetch player logs if missing
    try:
        store_player_logs(args.player)
    except Exception as e:
        print("Fetch may have failed or already exists:", e)

    res = simulate_player_stat(args.player, prop=args.prop, line=args.line, sims=20000, upcoming_opponent=args.upcoming_opp)

    print(f"\nPlayer: {res['player']}, Prop: {res['prop']} vs line {res['line']}")
    print(f"Model mean: {res['mean']:.2f}, median: {res['median']:.2f}, std: {res['std']:.2f}")
    print(f"Probability OVER {res['line']}: {res['p_over']*100:.2f}%")

    if args.odds is not None:
        ev, kelly = expected_value_from_odds(res['p_over'], args.odds, args.odds_type)
        print(f"EV per $1 bet = {ev:.4f}, Kelly fraction = {kelly:.4f}")
