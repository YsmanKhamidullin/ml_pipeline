"""
A/B Test Results Analysis
"""

import os
import sys
import pandas as pd
import numpy as np
from scipy import stats
from collections import Counter

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import LOG_PATH


def analyze_ab_results(log_path=None, ground_truth_path=None):
    """
    Analyzes A/B test results from prediction logs.

    Args:
        log_path: Path to predictions CSV log (default: from config)
        ground_truth_path: Optional path to ground truth data for accuracy metrics

    Returns:
        dict: Analysis results with metrics and recommendations
    """
    if log_path is None:
        log_path = LOG_PATH

    # Check if log file exists
    if not os.path.exists(log_path):
        print(f"Error: Log file not found: {log_path}")
        return None

    # Load prediction logs
    print(f"Loading prediction logs from {log_path}...")
    df = pd.read_csv(log_path)

    print(f"Total predictions: {len(df)}")
    print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

    # Split by model version
    production_df = df[df['model_version'] == 'Production']
    staging_df = df[df['model_version'] == 'Staging']

    print(f"\nProduction predictions: {len(production_df)} ({len(production_df)/len(df)*100:.1f}%)")
    print(f"Staging predictions: {len(staging_df)} ({len(staging_df)/len(df)*100:.1f}%)")

    if len(production_df) == 0 or len(staging_df) == 0:
        print("\nWarning: Need predictions from both models for comparison")
        return None

    results = {
        'total_predictions': len(df),
        'production_count': len(production_df),
        'staging_count': len(staging_df),
        'production_ratio': len(production_df) / len(df),
        'staging_ratio': len(staging_df) / len(df)
    }

    # Analyze prediction distributions
    print("\n" + "="*60)
    print("PREDICTION DISTRIBUTION")
    print("="*60)

    prod_predictions = production_df['prediction'].values
    staging_predictions = staging_df['prediction'].values

    print("\nProduction model predictions:")
    print(f"  Distribution: {dict(Counter(prod_predictions))}")
    print(f"  Mean: {np.mean(prod_predictions):.3f}")
    print(f"  Std: {np.std(prod_predictions):.3f}")

    print("\nStaging model predictions:")
    print(f"  Distribution: {dict(Counter(staging_predictions))}")
    print(f"  Mean: {np.mean(staging_predictions):.3f}")
    print(f"  Std: {np.std(staging_predictions):.3f}")

    results['production_mean'] = float(np.mean(prod_predictions))
    results['production_std'] = float(np.std(prod_predictions))
    results['staging_mean'] = float(np.mean(staging_predictions))
    results['staging_std'] = float(np.std(staging_predictions))

    # Statistical significance test
    print("\n" + "="*60)
    print("STATISTICAL SIGNIFICANCE TEST")
    print("="*60)

    # For classification: Chi-square test
    # For continuous metrics: T-test
    try:
        # Chi-square test for prediction distributions
        contingency_table = pd.crosstab(
            pd.Series(['Production']*len(prod_predictions) + ['Staging']*len(staging_predictions)),
            pd.Series(list(prod_predictions) + list(staging_predictions))
        )

        chi2, p_value, dof, expected = stats.chi2_contingency(contingency_table)

        print(f"\nChi-square test:")
        print(f"  Chi2 statistic: {chi2:.4f}")
        print(f"  P-value: {p_value:.4f}")
        print(f"  Degrees of freedom: {dof}")

        results['chi2_statistic'] = float(chi2)
        results['p_value'] = float(p_value)

        if p_value < 0.05:
            print(f"\n  → Statistically significant difference detected (p < 0.05)")
        else:
            print(f"\n  → No statistically significant difference (p >= 0.05)")

    except Exception as e:
        print(f"Error in statistical test: {e}")
        results['p_value'] = None

    # If ground truth is available, calculate accuracy metrics
    if ground_truth_path and os.path.exists(ground_truth_path):
        print("\n" + "="*60)
        print("ACCURACY METRICS (with ground truth)")
        print("="*60)

        ground_truth = pd.read_csv(ground_truth_path)

        # This would require matching predictions with ground truth
        # Implementation depends on how predictions are logged
        print("\nNote: Ground truth comparison not implemented in this demo")
        print("In production, match predictions with actual outcomes and calculate:")
        print("  - Accuracy, Precision, Recall, F1 Score")
        print("  - Confusion Matrix")
        print("  - ROC-AUC if probabilities are logged")

    # Recommendation
    print("\n" + "="*60)
    print("RECOMMENDATION")
    print("="*60)

    recommendation = "KEEP CURRENT PRODUCTION MODEL"
    reasoning = []

    # Check sample sizes
    min_sample_size = 100
    if len(production_df) < min_sample_size or len(staging_df) < min_sample_size:
        reasoning.append(f"⚠ Insufficient sample size (need at least {min_sample_size} predictions per model)")

    # Check statistical significance
    if results.get('p_value') is not None:
        if results['p_value'] < 0.05:
            reasoning.append("✓ Statistically significant difference detected")
            # In real scenario, compare actual performance metrics
            # For now, just check if there's a difference
            recommendation = "CONSIDER PROMOTING STAGING TO PRODUCTION"
            reasoning.append("ℹ Manual review of business metrics recommended before promotion")
        else:
            reasoning.append("✗ No statistically significant difference")
            reasoning.append("→ Current Production model performs similarly to Staging")

    results['recommendation'] = recommendation
    results['reasoning'] = reasoning

    print(f"\n{recommendation}\n")
    for reason in reasoning:
        print(f"  {reason}")

    print("\n" + "="*60)
    print("NEXT STEPS")
    print("="*60)
    print("\n1. Review business metrics (conversion, revenue, user satisfaction)")
    print("2. Check model performance over time")
    print("3. Analyze prediction latency and system load")
    print("4. If Staging performs better:")
    print("   python scripts/register_model.py --action promote")

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Analyze A/B Test Results")
    parser.add_argument("--log-path", help="Path to predictions log CSV")
    parser.add_argument("--ground-truth", help="Path to ground truth CSV")

    args = parser.parse_args()

    results = analyze_ab_results(
        log_path=args.log_path,
        ground_truth_path=args.ground_truth
    )

    if results:
        print(f"\n{'='*60}")
        print("SUMMARY")
        print(f"{'='*60}")
        for key, value in results.items():
            if isinstance(value, (int, float)):
                print(f"{key}: {value}")
