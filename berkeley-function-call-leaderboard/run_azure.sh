#!/bin/bash

# Script to run BFCL evaluation with Azure OpenAI endpoint
#
# This script uses your Azure OpenAI deployment instead of OpenAI's direct API.
#
# Configure in .env file:
#   AZURE_OPENAI_ENDPOINT    - Your Azure OpenAI resource endpoint (e.g., https://your-resource.openai.azure.com)
#   AZURE_OPENAI_API_KEY     - Your Azure OpenAI API key
#   AZURE_OPENAI_MODEL_NAME  - Your deployment/model name (e.g., gpt-4o-mini)
#   AZURE_OPENAI_SKIP_TEMPERATURE - (optional) Set to true to skip temperature parameter

cd "$(dirname "$0")"

# Use the generic azure-openai model (reads actual model from AZURE_OPENAI_MODEL_NAME env var)
# Available models: azure-openai-FC (function calling), azure-openai (prompting)
# MODEL="azure-openai-FC"
MODEL="azure-openai"

echo "=== Running Azure OpenAI ($MODEL) ==="
echo ""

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
