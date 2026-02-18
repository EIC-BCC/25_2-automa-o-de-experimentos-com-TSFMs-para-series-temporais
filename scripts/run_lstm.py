#!/usr/bin/env python3
"""
LSTM Experiments Runner
========================
This script runs LSTM experiments for time series forecasting.

Supports two variants:
- LSTM+diff: LSTM with differencing preprocessing
- LSTM+diff+jitter: LSTM with differencing and jittering augmentation

Author: TCC Project
License: Apache 2.0
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Setup paths
ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR / "lstm" / "src" / "integrations"))

from ts_lstm import ts_lstm_create, ts_lstm_fit, ts_lstm_predict


def load_dataset(dataset_path: Path) -> pd.DataFrame:
    """Load a dataset from CSV."""
    return pd.read_csv(dataset_path)


def calculate_smape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Calculate Symmetric Mean Absolute Percentage Error."""
    actual = np.array(actual).flatten()
    predicted = np.array(predicted).flatten()
    
    denominator = (np.abs(actual) + np.abs(predicted))
    # Avoid division by zero
    mask = denominator != 0
    if not np.any(mask):
        return 0.0
    
    smape = 100 * np.mean(2 * np.abs(actual[mask] - predicted[mask]) / denominator[mask])
    return float(smape)


def run_rolling_origin(
    series: np.ndarray,
    train_size: int,
    test_size: int,
    input_size: int = 6,
    epochs: int = 10000,
    use_jitter: bool = False
) -> List[Dict]:
    """
    Run rolling origin evaluation (one-step-ahead).
    
    For each test point, train on all available data up to that point
    and predict the next value.
    """
    results = []
    
    for i in range(test_size):
        current_train_end = train_size + i
        train_data = series[:current_train_end]
        actual = series[current_train_end]
        
        # Train model
        model = ts_lstm_create(
            input_size=input_size,
            epochs=epochs,
            use_jitter=use_jitter
        )
        
        start_time = time.time()
        model = ts_lstm_fit(model, train_data)
        prediction = ts_lstm_predict(model, train_data, steps_ahead=1)[0]
        exec_time = time.time() - start_time
        
        smape = calculate_smape([actual], [prediction])
        
        results.append({
            'step': i + 1,
            'rolling_origin': True,
            'actual': float(actual),
            'prediction': float(prediction),
            'smape': smape,
            'exec_time': exec_time
        })
    
    return results


def run_steps_ahead(
    series: np.ndarray,
    train_size: int,
    test_size: int,
    input_size: int = 6,
    epochs: int = 10000,
    use_jitter: bool = False
) -> List[Dict]:
    """
    Run multi-step-ahead evaluation.
    
    Train once on training data and predict all test steps at once.
    """
    train_data = series[:train_size]
    test_data = series[train_size:train_size + test_size]
    
    # Train model
    model = ts_lstm_create(
        input_size=input_size,
        epochs=epochs,
        use_jitter=use_jitter
    )
    
    start_time = time.time()
    model = ts_lstm_fit(model, train_data)
    predictions = ts_lstm_predict(model, train_data, steps_ahead=test_size)
    exec_time = time.time() - start_time
    
    results = []
    for i in range(test_size):
        smape = calculate_smape([test_data[i]], [predictions[i]])
        results.append({
            'step': i + 1,
            'rolling_origin': False,
            'actual': float(test_data[i]),
            'prediction': float(predictions[i]),
            'smape': smape,
            'exec_time': exec_time / test_size  # Distribute time
        })
    
    return results


def process_dataset(
    dataset_name: str,
    dataset_path: Path,
    results_dir: Path,
    train_size: int,
    test_size: int,
    input_size: int,
    epochs: int,
    use_jitter: bool,
    model_name: str
) -> None:
    """Process a single dataset."""
    print(f"\n{'='*60}")
    print(f"Processing dataset: {dataset_name}")
    print(f"Model: {model_name}")
    print(f"{'='*60}")
    
    # Load data
    df = load_dataset(dataset_path)
    
    # Get series columns (skip first column if it's a date/index)
    series_cols = df.columns[1:] if len(df.columns) > 1 else df.columns
    
    # Create output directory
    output_dir = results_dir / dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    all_results = []
    
    for col in series_cols:
        print(f"\n  Series: {col}")
        
        series = df[col].dropna().values
        
        # Adjust sizes for shorter series
        actual_train_size = train_size
        actual_test_size = test_size
        min_required = train_size + test_size
        
        if len(series) < min_required:
            actual_train_size = int(len(series) * 0.8)
            actual_test_size = len(series) - actual_train_size
            if actual_test_size < 1 or actual_train_size < input_size + 2:
                print(f"    Skipping: insufficient data ({len(series)} observations)")
                continue
            print(f"    Adjusted: train={actual_train_size}, test={actual_test_size}")
        
        try:
            # Rolling origin evaluation
            print(f"    Running rolling origin evaluation...")
            ro_results = run_rolling_origin(
                series, actual_train_size, actual_test_size,
                input_size, epochs, use_jitter
            )
            
            # Steps ahead evaluation
            print(f"    Running steps ahead evaluation...")
            sa_results = run_steps_ahead(
                series, actual_train_size, actual_test_size,
                input_size, epochs, use_jitter
            )
            
            # Combine results
            for r in ro_results + sa_results:
                r['dataset'] = dataset_name
                r['series'] = col
                r['model'] = model_name
                r['train_size'] = actual_train_size
                r['test_size'] = actual_test_size
                all_results.append(r)
            
            # Calculate average SMAPE
            ro_smape = np.mean([r['smape'] for r in ro_results])
            sa_smape = np.mean([r['smape'] for r in sa_results])
            print(f"    Rolling Origin SMAPE: {ro_smape:.2f}")
            print(f"    Steps Ahead SMAPE: {sa_smape:.2f}")
            
        except Exception as e:
            print(f"    ERROR: {e}")
            continue
    
    # Save results
    if all_results:
        # Save as CSV
        csv_path = output_dir / f"{dataset_name}_results.csv"
        pd.DataFrame(all_results).to_csv(csv_path, index=False)
        print(f"\n  Saved: {csv_path}")
        
        # Save as JSON
        json_path = output_dir / f"{dataset_name}_results.json"
        with open(json_path, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f"  Saved: {json_path}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Run LSTM experiments on time series datasets'
    )
    parser.add_argument(
        '--datasets',
        type=str,
        nargs='+',
        help='List of datasets to process (default: all)',
        default=None
    )
    parser.add_argument(
        '--train-size',
        type=int,
        default=58,
        help='Number of training observations'
    )
    parser.add_argument(
        '--test-size',
        type=int,
        default=5,
        help='Number of test observations'
    )
    parser.add_argument(
        '--window-size',
        type=int,
        default=6,
        help='Sliding window size for LSTM input'
    )
    parser.add_argument(
        '--augment',
        type=str,
        choices=['none', 'jitter'],
        default='none',
        help='Data augmentation method (none or jitter)'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=10000,
        help='Maximum number of training epochs'
    )
    
    args = parser.parse_args()
    
    # Configuration
    datasets_dir = ROOT_DIR / "datasets"
    use_jitter = args.augment == 'jitter'
    model_name = "lstm_jitter" if use_jitter else "lstm_diff"
    results_dir = ROOT_DIR / "results" / model_name
    
    # Get datasets
    if args.datasets:
        datasets = args.datasets
    else:
        datasets = [d.name for d in datasets_dir.iterdir() 
                   if d.is_dir() and not d.name.startswith('.')]
    
    print("=" * 60)
    print(f"LSTM Time Series Experiments ({model_name})")
    print("=" * 60)
    print(f"Window size: {args.window_size}")
    print(f"Max epochs: {args.epochs}")
    print(f"Augmentation: {args.augment}")
    print(f"Train size: {args.train_size}")
    print(f"Test size: {args.test_size}")
    print(f"Datasets: {', '.join(datasets)}")
    print("=" * 60)
    
    # Process each dataset
    for dataset_name in sorted(datasets):
        dataset_path = datasets_dir / dataset_name / "input" / f"{dataset_name}.csv"
        
        if not dataset_path.exists():
            print(f"\nSkipping {dataset_name}: dataset file not found")
            continue
        
        process_dataset(
            dataset_name=dataset_name,
            dataset_path=dataset_path,
            results_dir=results_dir,
            train_size=args.train_size,
            test_size=args.test_size,
            input_size=args.window_size,
            epochs=args.epochs,
            use_jitter=use_jitter,
            model_name=model_name
        )
    
    print("\n" + "=" * 60)
    print("All LSTM experiments completed!")
    print(f"Results saved to: {results_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
