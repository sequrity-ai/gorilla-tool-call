#!/bin/bash

# Minimal test script for OpenAI model on a subset of simple_python tasks
# Change to your working directory
cd "$(dirname "$0")"

# The real model name can be set via the OPENAI_MODEL_NAME environment variable in .env
MODEL="gpt-5-mini-2025-08-07-FC"

echo "=== Clearing cached results for $MODEL ==="
rm -rf "result/$MODEL" "score/$MODEL"

echo "=== Generating responses for $MODEL on first 20 simple_python tasks ==="
uv run --env-file .env bfcl generate --model $MODEL --run-ids

echo ""
echo "=== Evaluating results ==="
uv run --env-file .env bfcl evaluate --model $MODEL --test-category simple_python --partial-eval
echo ""
echo "=== Results are in: ==="
echo "  - Generated responses: result/$MODEL/"
echo "  - Evaluation scores: score/$MODEL/"
