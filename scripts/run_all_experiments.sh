#!/bin/bash
# Run all experiments: Chronos, Lag-Llama, ARIMA, and LSTM variants
# Then convert results to CSV and JSON

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$ROOT_DIR"

echo "============================================================"
echo "Running All Time Series Forecasting Experiments"
echo "============================================================"
echo ""

# Run Chronos experiments
echo "1/6: Running Chronos experiments..."
python3 scripts/run_chronos.py --device cpu 2>&1 | tee logs/chronos_run.log
echo ""

# Run Lag-Llama experiments  
echo "2/6: Running Lag-Llama experiments..."
python3 scripts/run_llama.py --mode zero-shot 2>&1 | tee logs/lag_llama_run.log
echo ""

# Run ARIMA experiments
echo "3/6: Running ARIMA experiments..."
python3 scripts/run_arima.py 2>&1 | tee logs/arima_run.log
echo ""

# Run LSTM+diff experiments
echo "4/6: Running LSTM+diff experiments..."
python3 scripts/run_lstm.py --augment none 2>&1 | tee logs/lstm_diff_run.log
echo ""

# Run LSTM+diff+jitter experiments
echo "5/6: Running LSTM+diff+jitter experiments..."
python3 scripts/run_lstm.py --augment jitter 2>&1 | tee logs/lstm_jitter_run.log
echo ""

# Convert all results to CSV and JSON
echo "6/6: Converting results to CSV and JSON..."
python3 scripts/convert_results.py --models chronos lag_llama arima lstm_diff lstm_jitter 2>&1 | tee logs/conversion.log
echo ""

echo "============================================================"
echo "All experiments completed!"
echo "============================================================"
echo ""
echo "Results location:"
echo "  - results/chronos/{dataset}/{dataset}_results.{csv,json}"
echo "  - results/lag_llama/{dataset}/{dataset}_results.{csv,json}"
echo "  - results/arima/{dataset}/{dataset}_results.{csv,json}"
echo "  - results/lstm_diff/{dataset}/{dataset}_results.{csv,json}"
echo "  - results/lstm_jitter/{dataset}/{dataset}_results.{csv,json}"
echo ""
echo "Total files:"
find results -name "*_results.csv" 2>/dev/null | wc -l | xargs echo "  CSV files:"
find results -name "*_results.json" 2>/dev/null | wc -l | xargs echo "  JSON files:"
find results -name "*.rdata" 2>/dev/null | wc -l | xargs echo "  RDATA files:"

