# simulator.py
# Monte-Carlo simulation for player prop (points/rebounds/assists) using minutes + ppm distributions
import numpy as np
from features import load_player_logs, add_rolling_stats, minutes_distribution, ppm_distribution, dnp_probability, get_truncated_normal_samples
from config_example import NUM_SIMULATIONS
import pandas as pd
from utils import decimal_to_probability
import joblib
from db import get_engine
from config_example import DB_PATH
from features import opponent_def_multiplier, opponent_3pt_multiplier

engine = get_engine(DB_PATH)

def simulate_player_stat(player_name, prop='points', line=20.5, sims=NUM_SIMULATIONS, upcoming_opponent=None):
    # map prop names to player game log columns
    prop_map = {
    'points': 'PTS',
    'rebounds': 'REB',
    'assists': 'AST',
    '3PT': '3PT',
    '3pt': '3PT',        # add this for 3PT made
    '3ptm': '3PT',       # optional alias
    'threept': '3PT'     # optional alias
    }

       # normalize input to lowercase
    prop = prop.lower()

    # validate
    if prop not in prop_map:
       raise ValueError("prop must be one of 'points','rebounds','assists','3pt'")

     # column in player logs
    stat_col = prop_map[prop]


    df = load_player_logs(player_name=player_name)
    if df is None or df.empty:
        raise RuntimeError("No game logs for player. Run fetch_data.store_player_logs first.")

    df = add_rolling_stats(df, stat=stat_col, windows=(5,10,20))
    # estimate DNP prob
    p_dnp = dnp_probability(df, last_n=30)
    # minutes distribution
    mu_min, sd_min = minutes_distribution(df, last_n=10)
    # per-minute productivity distribution
    mu_ppm, sd_ppm = ppm_distribution(df, stat=stat_col, last_n=20)
    
    # apply opponent adjustments
    if upcoming_opponent:
        try:
            if prop.lower() == 'points':
                mul = opponent_def_multiplier(upcoming_opponent, engine)
                mu_ppm = mu_ppm * mul
            elif prop.lower() in ['3pt', '3ptm', 'threept']:
                mul = opponent_3pt_multiplier(upcoming_opponent, engine)
                mu_ppm = mu_ppm * mul
            else:
                # can extend to rebounds/assists later if needed
                mul = opponent_def_multiplier(upcoming_opponent, engine)
                mu_ppm = mu_ppm * mul
        except Exception as e:
            print("Opponent adjustment skipped:", e)

    # Monte Carlo:
    sims_values = np.zeros(sims)
    # sample DNPs
    dnp_samples = np.random.binomial(1, p_dnp, size=sims)  # 1 if DNP (not playing)
    # sample minutes conditional on playing (truncated at 0..48)
    mins_samples = get_truncated_normal_samples(mu_min, sd_min, 0.0, 48.0, sims)
    # sample ppm
    ppm_samples = np.random.normal(mu_ppm, sd_ppm, size=sims)
    ppm_samples = np.clip(ppm_samples, 0.0, None)
    stats = mins_samples * ppm_samples
    stats = stats * (1 - dnp_samples)  # zero if DNP
    sims_values = stats

    # compute outputs
    prob_over = float((sims_values > line).mean())
    mean_pred = float(sims_values.mean())
    std_pred = float(sims_values.std())
    median_pred = float(np.median(sims_values))

    results = {
        'player': player_name,
        'prop': prop,
        'line': line,
        'p_over': prob_over,
        'mean': mean_pred,
        'std': std_pred,
        'median': median_pred,
        'sims_samples': sims_values  # large, only return if needed
    }
    return results

def expected_value_from_odds(prob_model, decimal_odds, stake=1.0):
    # EV = p * (payout) - (1 - p) * stake
    # decimal_odds is decimal (e.g., 1.95); payout = (decimal_odds * stake) - stake = stake*(decimal_odds - 1)
    payout = decimal_odds - 1.0
    ev = prob_model * payout - (1 - prob_model) * 1.0
    return ev

if __name__ == '__main__':
    # tiny CLI demo
    import argparse
    from fetch_data import store_player_logs
    parser = argparse.ArgumentParser()
    parser.add_argument('--player', required=True)
    parser.add_argument('--prop', default='points')
    parser.add_argument('--line', type=float, required=True)
    parser.add_argument('--odds', type=float, default=None)
    parser.add_argument('--odds_type', choices=['decimal','american'], default='decimal')
    args = parser.parse_args()
    # fetch player logs if not present
    try:
        store_player_logs(args.player)
    except Exception as e:
        print("Fetch may have failed or already exist:", e)
    res = simulate_player_stat(args.player, prop=args.prop, line=args.line, sims=20000)
    print(f"\nModel: {res['player']} {res['prop']} vs line {res['line']}")
    print(f"Model mean: {res['mean']:.2f}, median: {res['median']:.2f}, std: {res['std']:.2f}")
    print(f"Probability OVER {res['line']}: {res['p_over']*100:.2f}%")
    if args.odds:
        dec = args.odds
        if args.odds_type == 'american':
            # convert american to decimal
            from utils import american_to_decimal
            dec = american_to_decimal(args.odds)
        ev = expected_value_from_odds(res['p_over'], dec)
        print(f"Against decimal odds {dec:.3f}, EV per $1 bet = {ev:.4f}")
