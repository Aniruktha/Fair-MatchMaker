import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def explain_matchmaking(rf_model, player_features, feature_names):
    """
    Generate SHAP explanations for matchmaking decisions
    """
    # Create explainer for the random forest model
    explainer = shap.TreeExplainer(rf_model)
    
    # Calculate SHAP values
    shap_values = explainer.shap_values(player_features)
    
    # Convert to numpy array and ensure correct shape
    if isinstance(shap_values, list):
        shap_values = np.array(shap_values[1])
    shap_values = np.atleast_2d(shap_values)
    
    # Create explanation dictionary
    feature_importance = {}
    for idx, feature in enumerate(feature_names):
        # Take mean absolute value for each feature
        feature_importance[feature] = float(np.mean(np.abs(shap_values[:, idx])))
        
    # Sort features by importance
    sorted_features = dict(sorted(feature_importance.items(), 
                                key=lambda x: float(x[1]), 
                                reverse=True))
    
    # Calculate fairness metrics based on SHAP values
    fairness_metrics = {
        'feature_bias': {},
        'overall_bias': np.mean(np.abs(shap_values)),
        'max_impact': np.max(np.abs(shap_values)),
        'feature_contributions': sorted_features
    }
    
    # Calculate feature bias
    for idx, feature in enumerate(feature_names):
        fairness_metrics['feature_bias'][feature] = float(np.mean(np.abs(shap_values[:, idx])))
    
    return fairness_metrics

def plot_shap_summary(explainer, player_features, feature_names):
    """
    Create simple bar plot of SHAP values
    """
    # Calculate SHAP values and handle different output formats
    shap_values = explainer.shap_values(player_features)
    if isinstance(shap_values, list):
        # For multi-class, take the mean across all classes
        shap_values = np.mean([np.abs(sv) for sv in shap_values], axis=0)
    else:
        shap_values = np.abs(shap_values)
    
    # Ensure we have the right shape
    shap_values = np.mean(shap_values, axis=0) if shap_values.ndim > 1 else shap_values
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 5))
    
    # Create simple bar plot with values for each feature
    importances = np.array([float(val) for val in shap_values])
    y_pos = np.arange(len(feature_names))
    
    # Plot horizontal bars
    bars = ax.barh(y_pos, importances)
    
    # Customize plot
    ax.set_yticks(y_pos)
    ax.set_yticklabels(feature_names)
    ax.set_xlabel('Feature Importance')
    ax.set_title('Feature Impact on Matchmaking')
    
    # Color all bars red
    for bar in bars:
        bar.set_color('red')
    
    plt.tight_layout()
    return fig

def get_feature_impact_explanation(fairness_metrics):
    """
    Generate human-readable explanation of feature impacts
    """
    contributions = fairness_metrics['feature_contributions']
    total_impact = sum(contributions.values())
    
    explanations = []
    for feature, impact in contributions.items():
        percentage = (impact / total_impact) * 100
        if percentage > 20:
            impact_level = "very high"
        elif percentage > 15:
            impact_level = "high"
        elif percentage > 10:
            impact_level = "moderate"
        else:
            impact_level = "low"
            
        explanations.append(f"{feature} has {impact_level} impact ({percentage:.1f}%)")
    
    return explanations

def plot_feature_importance_bar(feature_contributions):
    """
    Plot a robust bar chart from a dict of feature -> importance values.
    This avoids recomputing SHAP values during rendering.
    """
    # Ensure deterministic ordering by descending importance
    items = sorted(feature_contributions.items(), key=lambda x: float(x[1]), reverse=True)
    feature_names = [name for name, _ in items]
    importances = np.array([float(val) for _, val in items])

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 5))
    y_pos = np.arange(len(feature_names))

    bars = ax.barh(y_pos, importances, color='red')

    ax.set_yticks(y_pos)
    ax.set_yticklabels(feature_names)
    ax.set_xlabel('Feature Importance')
    ax.set_title('Feature Impact on Matchmaking (SHAP-based)')
    plt.tight_layout()
    return fig