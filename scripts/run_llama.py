#!/usr/bin/env python3
"""
Lag-Llama Experiments Runner (R interface)
===========================================
This script runs Lag-Llama experiments using the existing R infrastructure.
It sources the R integration files and experiment.R files directly.

Author: TCC Project
License: Apache 2.0
"""

import argparse
import subprocess
import sys
from pathlib import Path

# Setup paths
ROOT_DIR = Path(__file__).parent.parent  # Go up one level from scripts/


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Run Lag-Llama experiments on time series datasets (using R)'
    )
    parser.add_argument(
        '--datasets',
        type=str,
        nargs='+',
        help='List of datasets to process (default: all)',
        default=None
    )
    parser.add_argument(
        '--mode',
        type=str,
        default='zero-shot',
        choices=['zero-shot', 'fine-tuned'],
        help='Prediction mode'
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
        '--epochs',
        type=int,
        default=50,
        help='Number of epochs for fine-tuning (ignored in zero-shot mode)'
    )
    
    args = parser.parse_args()
    
    # Check if R is available
    import shutil
    r_cmd = shutil.which("Rscript")
    if not r_cmd:
        print("Error: Rscript not found. Please install R and ensure Rscript is in PATH.")
        sys.exit(1)
    
    # Build minimal R code that sources existing files
    datasets_dir = ROOT_DIR / "datasets"
    llama_r_file = ROOT_DIR / "llama" / "src" / "integrations" / "ts_lag_llama.R"
    results_dir = ROOT_DIR / "results" / "lag_llama"
    
    # Get datasets to process
    if args.datasets:
        datasets_list = args.datasets
    else:
        datasets_list = [d.name for d in datasets_dir.iterdir() if d.is_dir() and not d.name.startswith('.')]
    
    zero_shot_str = "TRUE" if args.mode == "zero-shot" else "FALSE"
    
    r_code = f"""
# Configure reticulate BEFORE loading it (prevents segfault)
venv_python <- file.path("{ROOT_DIR}", ".venv", "bin", "python")
if (file.exists(venv_python)) {{
  Sys.setenv(RETICULATE_PYTHON = venv_python)
}} else {{
  Sys.setenv(RETICULATE_PYTHON = Sys.which("python3"))
}}

# Install reticulate if needed
if (!require("reticulate", quietly = TRUE)) {{
  install.packages("reticulate", repos = "https://cloud.r-project.org/")
}}

# Source Lag-Llama R integration
source("{llama_r_file}")

# Pre-load Python module globally to avoid reloading for each model
llama_python_file <- file.path("{ROOT_DIR}", "llama", "src", "integrations", "ts_lag_llama.py")
reticulate::source_python(llama_python_file, envir = .GlobalEnv)

# Setup
datasets_dir <- "{datasets_dir}"
results_dir <- "{results_dir}"
dir.create(results_dir, recursive = TRUE, showWarnings = FALSE)

datasets <- c({', '.join([f'"{d}"' for d in datasets_list])})

cat("\\n============================================================\\n")
cat("Running Lag-Llama experiments\\n")
cat("Mode:", "{args.mode}", "\\n")
cat("Train size:", {args.train_size}, "\\n")
cat("Test size:", {args.test_size}, "\\n")
if (!{zero_shot_str}) {{
  cat("Epochs:", {args.epochs}, "\\n")
}}
cat("Datasets:", paste(datasets, collapse = ", "), "\\n")
cat("============================================================\\n\\n")

# Process each dataset
for (dataset_name in datasets) {{
  dataset_path <- file.path(datasets_dir, dataset_name, "input", paste0(dataset_name, ".csv"))
  
  if (!file.exists(dataset_path)) {{
    warning(paste("Dataset not found:", dataset_path))
    next
  }}
  
  # Source experiment.R from this dataset
  experiment_file <- file.path(datasets_dir, dataset_name, "experiment.R")
  if (!file.exists(experiment_file)) {{
    warning(paste("experiment.R not found:", experiment_file))
    next
  }}
  source(experiment_file)
  
  # Load dataset
  data <- read.csv(dataset_path, stringsAsFactors = FALSE)
  series_cols <- colnames(data)[-1]
  if (length(series_cols) == 0) {{
    series_cols <- colnames(data)
  }}
  
  # Change to dataset directory
  original_wd <- getwd()
  setwd(file.path(datasets_dir, dataset_name))
  
    # Process each series
    for (series_name in series_cols) {{
      cat("\\nProcessing:", dataset_name, "-", series_name, "\\n")
      
      x <- data[[series_name]]
      x <- x[!is.na(x)]
      
      # Adjust train_size and test_size based on available data
      min_required <- {args.train_size} + {args.test_size}
      if (length(x) < min_required) {{
        # For shorter series, use 80% for training and 20% for testing
        adjusted_train_size <- floor(length(x) * 0.8)
        adjusted_test_size <- length(x) - adjusted_train_size
        if (adjusted_test_size < 1) {{
          warning(paste("Skipping", series_name, "- insufficient data (only", length(x), "observations)"))
          next
        }}
        cat("  Adjusted train_size:", adjusted_train_size, ", test_size:", adjusted_test_size, "\\n")
      }} else {{
        adjusted_train_size <- {args.train_size}
        adjusted_test_size <- {args.test_size}
      }}
      
      # Create model and run experiment
      model <- ts_lag_llama()
      # Filename format expected by experiment.R: modelname_country
      # The experiment extracts country using sub(".*?_", "", filename)
      filename <- paste0("lagllama_", series_name)
      
      tryCatch({{
        # Create directories first - use series_name as country (e.g., "china_gdp")
        create_directories(series_name)
        
        # Run the experiment
        run_ml(x = x, filename = filename, base_model = model, 
               train_size = adjusted_train_size, test_size = adjusted_test_size, 
               ro = TRUE, steps_ahead = 1,
               params = list(zero_shot = {zero_shot_str}, epochs = {args.epochs}))
      
        # Copy results to centralized directory
        dataset_results_dir <- file.path(results_dir, dataset_name)
        dir.create(dataset_results_dir, recursive = TRUE, showWarnings = FALSE)
        
        # Find result files - the filename pattern is complex: filename_sw-00_preprocess_augment.rdata
        # Search in all subdirectories of results/
        result_files <- character(0)
        if (dir.exists("results")) {{
          # Get all subdirectories in results/
          result_dirs <- list.dirs("results", recursive = FALSE)
          for (rdir in result_dirs) {{
            # Look for files matching the base filename pattern
            files_in_dir <- list.files(rdir, pattern = paste0("^", filename, ".*[.]rdata$"), full.names = TRUE)
            result_files <- c(result_files, files_in_dir)
          }}
        }}
        
        if (length(result_files) > 0) {{
          for (file in result_files) {{
            file.copy(file, dataset_results_dir, overwrite = TRUE)
          }}
          cat("  Completed:", series_name, "-", length(result_files), "result file(s) copied\\n")
        }} else {{
          # Try to find any .rdata files that might match
          all_rdata <- list.files("results", pattern = "[.]rdata$", full.names = TRUE, recursive = TRUE)
          matching_files <- all_rdata[grepl(filename, basename(all_rdata))]
          if (length(matching_files) > 0) {{
            for (file in matching_files) {{
              file.copy(file, dataset_results_dir, overwrite = TRUE)
            }}
            cat("  Completed:", series_name, "-", length(matching_files), "result file(s) copied (found by pattern match)\\n")
          }} else {{
            cat("  Warning: No result files found for", series_name, "- checked", length(all_rdata), "total .rdata files\\n")
          }}
        }}
      }}, error = function(e) {{
        cat("  ERROR processing", series_name, ":", e$message, "\\n")
      }})
  }}
  
  setwd(original_wd)
}}

cat("\\n============================================================\\n")
cat("All Lag-Llama experiments completed!\\n")
cat("Results saved to:", results_dir, "\\n")
cat("============================================================\\n")
"""
    
    print("=" * 60)
    print("Running Lag-Llama experiments using R interface")
    print("=" * 60)
    print(f"Root directory: {ROOT_DIR}")
    print(f"Mode: {args.mode}")
    print(f"Train size: {args.train_size}")
    print(f"Test size: {args.test_size}")
    if args.mode == 'fine-tuned':
        print(f"Epochs: {args.epochs}")
    print(f"Datasets: {', '.join(datasets_list)}")
    print("=" * 60)
    print()
    
    # Execute R code
    try:
        result = subprocess.run(
            [r_cmd, "--vanilla", "-e", r_code],
            cwd=str(ROOT_DIR),
            check=True
        )
        sys.exit(result.returncode)
    except subprocess.CalledProcessError as e:
        print(f"Error running R code: {e}")
        sys.exit(e.returncode)
    except FileNotFoundError:
        print("Error: Rscript not found. Please install R.")
        sys.exit(1)


if __name__ == "__main__":
    main()
