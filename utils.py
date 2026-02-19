# utils.py - small utilities
import math

def american_to_decimal(amt):
    # amt can be string or int: e.g., -120 or +150
    amt = float(amt)
    if amt > 0:
        return 1 + (amt / 100.0)
    else:
        return 1 + (100.0 / abs(amt))

def decimal_to_probability(dec):
    # dec: decimal odds
    return 1.0 / dec

def american_to_probability(amt):
    return decimal_to_probability(american_to_decimal(amt))
