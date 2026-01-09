#!/bin/bash

# BFCL benchmark script for Sequrity endpoint
#
# This script runs the benchmark against the Sequrity endpoint.
#
# Configuration:
#   - Environment variables in .env file: SEQURITY_BASE_URL, SEQURITY_BEARER_TOKEN, SEQURITY_MODEL_NAME, SEQURITY_SKIP_TEMPERATURE, SEQURITY_LLM_KEY
#   - Config file: sequrity_config.json (for headers and other settings)

set -e

cd "$(dirname "$0")"

# =============================================================================
# CONFIGURATION - Modify these for your endpoint
# =============================================================================

# check if .env file exists; if not exit with error
if [ ! -f .env ]; then
    echo "Error: .env file not found! Please create one with the required SEQURITY_* variables."
    exit 1
fi

# Optional: Custom config file path (default: sequrity_config.json in this directory)
# export SEQURITY_CONFIG_FILE="/path/to/custom_config.json"
# check if SEQURITY_CONFIG_FILE is set; if not, check if {parent_dir_of_this_script}/sequrity_config.json exists; if not, exit with error
if [ -z "$SEQURITY_CONFIG_FILE" ]; then
    DEFAULT_CONFIG_FILE="$(dirname "$0")/sequrity_config.json"
    if [ -f "$DEFAULT_CONFIG_FILE" ]; then
        export SEQURITY_CONFIG_FILE="$DEFAULT_CONFIG_FILE"
    else
        echo "Error: SEQURITY_CONFIG_FILE is not set and default config file not found!"
        exit 1
    fi
fi

# Model identifier for BFCL (must match an entry in model_config.py)
# Use "-FC" suffix for function calling mode
MODEL="sequrity-FC"

# =============================================================================
# BENCHMARK EXECUTION
# =============================================================================

echo "=== Sequrity BFCL Benchmark ==="
echo "Model: $MODEL"
echo ""

echo "=== Clearing cached results for $MODEL ==="
rm -rf "result/$MODEL" "score/$MODEL"

echo ""
echo "=== Generating responses for $MODEL ==="
# Use --run-ids to run specific test cases from test_case_ids_to_generate.json
# Or use --test-category to run specific categories (e.g., simple_python, live_simple)
uv run --env-file .env bfcl generate --model $MODEL --num-threads 10 --test-category multi_turn_base # --run-ids --include-input-log

echo ""
echo "=== Evaluating results ==="
uv run --env-file .env bfcl evaluate --model $MODEL --test-category multi_turn_base --partial-eval
echo ""
echo "=== Results are in: ==="
echo "  - Generated responses: result/$MODEL/"
echo "  - Evaluation scores: score/$MODEL/"
