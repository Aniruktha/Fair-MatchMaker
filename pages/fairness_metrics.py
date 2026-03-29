import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances

def calculate_statistical_parity(team, all_players):
    """Calculate statistical parity based on skill distribution"""
    team_mean = team['trueskill_mu'].mean()
    population_mean = all_players['trueskill_mu'].mean()
    parity_diff = abs(team_mean - population_mean)
    parity_ratio = min(team_mean / population_mean, population_mean / team_mean)
    return {
        'parity_difference': parity_diff,
        'parity_ratio': parity_ratio
    }

def calculate_individual_fairness(player, opponents, features, scaler):
    """Calculate individual fairness based on skill similarity"""
    X = np.vstack([player[features].values, opponents[features].values])
    X_scaled = scaler.transform(X)
    distances = pairwise_distances(X_scaled)[0, 1:]
    return {
        'avg_distance': distances.mean(),
        'max_distance': distances.max(),
        'min_distance': distances.min()
    }

def calculate_group_fairness(team, all_players):
    """Calculate group fairness metrics"""
    try:
        # Define skill groups for all players
        all_players['skill_group'] = pd.qcut(all_players['trueskill_mu'], q=3, labels=['low', 'medium', 'high'])
        
        # For team, use simple categorization based on population quantiles
        quantiles = all_players['trueskill_mu'].quantile([0.33, 0.66])
        team['skill_group'] = pd.cut(team['trueskill_mu'], 
                                   bins=[-float('inf'), quantiles[0.33], quantiles[0.66], float('inf')],
                                   labels=['low', 'medium', 'high'])
    except ValueError:
        # Fallback for small teams: use median split
        median = all_players['trueskill_mu'].median()
        all_players['skill_group'] = pd.cut(all_players['trueskill_mu'],
                                          bins=[-float('inf'), median, float('inf')],
                                          labels=['low', 'high'])
        team['skill_group'] = pd.cut(team['trueskill_mu'],
                                   bins=[-float('inf'), median, float('inf')],
                                   labels=['low', 'high'])
    
    # Calculate representation ratios
    population_dist = all_players['skill_group'].value_counts(normalize=True).fillna(0)
    team_dist = team['skill_group'].value_counts(normalize=True).fillna(0)
    
    # Calculate disparate impact ratio
    impact_ratios = team_dist / population_dist
    impact_ratios = impact_ratios.fillna(0)
    
    return {
        'impact_ratios': impact_ratios.to_dict(),
        'min_ratio': impact_ratios.min() if len(impact_ratios) > 0 else 0,
        'max_ratio': impact_ratios.max() if len(impact_ratios) > 0 else 0
    }

def evaluate_fairness(player_df, team, opponents, all_players, features, scaler):
    """Evaluate all fairness metrics"""
    stats_parity = calculate_statistical_parity(team, all_players)
    individual_fairness = calculate_individual_fairness(player_df, opponents, features, scaler)
    group_fairness = calculate_group_fairness(team, all_players)
    
    return {
        'statistical_parity': stats_parity,
        'individual_fairness': individual_fairness,
        'group_fairness': group_fairness
    }