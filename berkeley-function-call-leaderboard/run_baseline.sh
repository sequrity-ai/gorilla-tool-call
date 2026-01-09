#!/bin/bash

# Minimal test script for OpenAI model on a subset of simple_python tasks
# Change to your working directory
cd "$(dirname "$0")"

# MODEL="gpt-4.1-nano-2025-04-14-FC"
MODEL="gpt-5.2-2025-12-11-FC"
export DISABLE_OPENAI_REASONING_SUMMARY="true"

echo "=== Clearing cached results for $MODEL ==="
rm -rf "result/$MODEL" "score/$MODEL"

echo "=== Generating responses for $MODEL ==="
uv run --env-file .env bfcl generate --model $MODEL --num-threads 10 --test-category multi_turn_base # --run-ids

echo ""
echo "=== Evaluating results ==="
uv run --env-file .env bfcl evaluate --model $MODEL --test-category multi_turn_base --partial-eval
echo ""
echo "=== Results are in: ==="
echo "  - Generated responses: result/$MODEL/"
echo "  - Evaluation scores: score/$MODEL/"
