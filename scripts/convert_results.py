#!/usr/bin/env python3
"""
Results Converter
=================
Convert .rdata result files to CSV and JSON format.

Author: TCC Project
License: Apache 2.0
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import List, Dict, Any
import csv

# Setup paths
ROOT_DIR = Path(__file__).parent.parent  # Go up one level from scripts/


def rdata_to_dict(rdata_file: Path) -> List[Dict[str, Any]]:
    """Convert an R .rdata file to a list of dictionaries."""
    
    # R script to load .rdata and output as JSON
    r_script = f"""
library(jsonlite)

# Load the .rdata file
load("{rdata_file}")

# Convert results data frame to JSON
if (exists("results")) {{
  json_str <- toJSON(results, pretty = TRUE, auto_unbox = TRUE)
  cat(json_str)
}} else {{
  cat("[]")
}}
"""
    
    try:
        result = subprocess.run(
            ["Rscript", "--vanilla", "-e", r_script],
            capture_output=True,
            text=True,
            check=True
        )
        
        # Parse JSON output
        data = json.loads(result.stdout)
        return data if isinstance(data, list) else [data]
    
    except subprocess.CalledProcessError as e:
        print(f"Error processing {rdata_file}: {e}", file=sys.stderr)
        print(f"stderr: {e.stderr}", file=sys.stderr)
        return []
    except json.JSONDecodeError as e:
        print(f"Error parsing JSON from {rdata_file}: {e}", file=sys.stderr)
        print(f"Output: {result.stdout}", file=sys.stderr)
        return []


def save_as_csv(data: List[Dict[str, Any]], output_file: Path):
    """Save data as CSV file."""
    if not data:
        print(f"No data to save for {output_file}")
        return
    
    # Get all keys from all records
    all_keys = set()
    for record in data:
        all_keys.update(record.keys())
    
    # Sort keys for consistent column order
    fieldnames = sorted(all_keys)
    
    # Move common fields to the front
    priority_fields = ['dataset', 'country', 'model', 'mode', 'test_size', 'steps_ahead', 
                      'rolling_origin', 'actual', 'prediction', 'error', 'smape', 
                      'train_size', 'epochs']
    
    ordered_fields = []
    for field in priority_fields:
        if field in fieldnames:
            ordered_fields.append(field)
            fieldnames.remove(field)
    ordered_fields.extend(fieldnames)
    
    with open(output_file, 'w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=ordered_fields)
        writer.writeheader()
        
        for record in data:
            # Convert lists to strings for CSV
            row = {}
            for key in ordered_fields:
                value = record.get(key, '')
                if isinstance(value, list):
                    row[key] = str(value)
                else:
                    row[key] = value
            writer.writerow(row)
    
    print(f"Saved CSV: {output_file} ({len(data)} records)")


def save_as_json(data: List[Dict[str, Any]], output_file: Path):
    """Save data as JSON file."""
    if not data:
        print(f"No data to save for {output_file}")
        return
    
    with open(output_file, 'w') as jsonfile:
        json.dump(data, jsonfile, indent=2)
    
    print(f"Saved JSON: {output_file} ({len(data)} records)")


def convert_results(results_dir: Path, models: List[str]):
    """Convert all .rdata files to CSV and JSON."""
    
    for model in models:
        model_dir = results_dir / model
        if not model_dir.exists():
            print(f"Skipping {model}: directory not found")
            continue
        
        print(f"\n{'='*60}")
        print(f"Converting {model} results")
        print('='*60)
        
        # Process each dataset
        for dataset_dir in sorted(model_dir.iterdir()):
            if not dataset_dir.is_dir():
                continue
            
            dataset_name = dataset_dir.name
            print(f"\nProcessing dataset: {dataset_name}")
            
            # Find all .rdata files
            rdata_files = list(dataset_dir.glob("*.rdata"))
            
            if not rdata_files:
                print(f"  No .rdata files found in {dataset_dir}")
                continue
            
            # Combine all results from this dataset
            all_data = []
            for rdata_file in sorted(rdata_files):
                print(f"  Reading: {rdata_file.name}")
                data = rdata_to_dict(rdata_file)
                all_data.extend(data)
            
            if all_data:
                # Determine mode from model name
                mode = "zero_shot" if model == "lag_llama" else "default"
                
                # Add dataset and model info if missing
                for record in all_data:
                    if 'dataset' not in record or not record['dataset']:
                        record['dataset'] = dataset_name
                    if 'model' not in record or not record['model']:
                        record['model'] = model
                    if 'mode' not in record or not record['mode']:
                        record['mode'] = mode
                
                # Save combined results
                csv_file = dataset_dir / f"{dataset_name}_results.csv"
                json_file = dataset_dir / f"{dataset_name}_results.json"
                
                save_as_csv(all_data, csv_file)
                save_as_json(all_data, json_file)
            else:
                print(f"  No data extracted from {len(rdata_files)} files")
    
    print(f"\n{'='*60}")
    print("All conversions completed!")
    print('='*60)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Convert .rdata result files to CSV and JSON'
    )
    parser.add_argument(
        '--results-dir',
        type=str,
        default=str(ROOT_DIR / "results"),
        help='Results directory'
    )
    parser.add_argument(
        '--models',
        type=str,
        nargs='+',
        default=['chronos', 'lag_llama', 'arima', 'lstm_diff', 'lstm_jitter'],
        help='Models to process'
    )
    
    args = parser.parse_args()
    
    results_dir = Path(args.results_dir)
    if not results_dir.exists():
        print(f"Error: Results directory not found: {results_dir}")
        sys.exit(1)
    
    convert_results(results_dir, args.models)


if __name__ == "__main__":
    main()

