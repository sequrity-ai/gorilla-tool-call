#!/bin/bash

# Minimal test script for OpenAI model on a subset of simple_python tasks
# Change to your working directory
cd "$(dirname "$0")"

MODEL="gpt-4.1-nano-2025-04-14-FC"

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
