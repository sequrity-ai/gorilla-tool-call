#!/bin/bash

# BFCL benchmark script for Sequrity endpoint
#
# This script runs the benchmark against the Sequrity endpoint.
#
# Configuration:
#   - Environment variables: SEQURITY_BASE_URL, SEQURITY_API_KEY, SEQURITY_MODEL_NAME
#   - Config file: sequrity_config.json (for headers and other settings)

set -e

cd "$(dirname "$0")"

# =============================================================================
# CONFIGURATION - Modify these for your endpoint
# =============================================================================

# Base URL for the Sequrity endpoint (without /chat/completions)
export SEQURITY_BASE_URL="http://127.0.0.1:8000/v1"

# Bearer token for authentication
export SEQURITY_API_KEY="74a55696a41ed02014f608c727264e317793b51bfb2f0643c68ed832693b8df3"

# Model name to send to the API (required)
export SEQURITY_MODEL_NAME="openai/gpt-5-mini"

# Optional: Custom config file path (default: sequrity_config.json in this directory)
# export SEQURITY_CONFIG_FILE="/path/to/custom_config.json"

# Model identifier for BFCL (must match an entry in model_config.py)
# Use "-FC" suffix for function calling mode
MODEL="sequrity-FC"

# =============================================================================
# BENCHMARK EXECUTION
# =============================================================================

echo "=== Sequrity BFCL Benchmark ==="
echo "Endpoint: $SEQURITY_BASE_URL"
echo "Model: $MODEL"
echo ""

echo "=== Clearing cached results for $MODEL ==="
rm -rf "result/$MODEL" "score/$MODEL"

echo ""
echo "=== Generating responses for $MODEL ==="
# Use --run-ids to run specific test cases from test_case_ids_to_generate.json
# Or use --test-category to run specific categories (e.g., simple_python, live_simple)
uv run bfcl generate --model $MODEL --run-ids

echo ""
echo "=== Evaluating results ==="
uv run bfcl evaluate --model $MODEL --test-category simple_python --partial-eval

echo ""
echo "=== Results are in: ==="
echo "  - Generated responses: result/$MODEL/"
echo "  - Evaluation scores: score/$MODEL/"
