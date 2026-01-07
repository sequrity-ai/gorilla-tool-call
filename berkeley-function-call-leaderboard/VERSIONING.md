# BFCL Versioning Guide

This document explains the versioning system used in the Berkeley Function Calling Leaderboard (BFCL).

## Overview

BFCL versions are **cumulative**—each new version adds new test categories while retaining all previous ones. When you run the benchmark, you are running the latest version (currently **BFCL v4**), which includes all test cases from v1, v2, v3, and v4.

## Version History

| Version | Release | Focus | Blog Post |
|---------|---------|-------|-----------|
| **v1** | Feb 2024 | Simple, Parallel, and Multiple Function Calls | [BFCL v1](https://gorilla.cs.berkeley.edu/blogs/8_berkeley_function_calling_leaderboard.html) |
| **v2** | - | Enterprise and OSS-contributed Live Data | [BFCL v2](https://gorilla.cs.berkeley.edu/blogs/12_bfcl_v2_live.html) |
| **v3** | - | Multi-Turn & Multi-Step Function Calling | [BFCL v3](https://gorilla.cs.berkeley.edu/blogs/13_bfcl_v3_multi_turn.html) |
| **v4** | Jul 2025 | Agentic Capabilities (Web Search, Memory, Format Sensitivity) | [v4 Web Search](https://gorilla.cs.berkeley.edu/blogs/15_bfcl_v4_web_search.html), [v4 Memory](https://gorilla.cs.berkeley.edu/blogs/16_bfcl_v4_memory.html), [v4 Format Sensitivity](https://gorilla.cs.berkeley.edu/blogs/17_bfcl_v4_prompt_variation.html) |

## Test Categories by Version

### BFCL v1 (Non-Live Categories)

The original release focused on basic function calling capabilities:

| Category | Description |
|----------|-------------|
| `simple_python` | Simple Python function calls |
| `simple_java` | Simple Java function calls |
| `simple_javascript` | Simple JavaScript function calls |
| `multiple` | Multiple function calls in sequence |
| `parallel` | Multiple function calls in parallel |
| `parallel_multiple` | Multiple function calls in parallel and in sequence |
| `irrelevance` | Function calls with irrelevant function documentation |

**Run v1-era tests only:**
```bash
bfcl generate --model MODEL_NAME --test-category non_live
```

### BFCL v2 (Live Categories)

Added user-contributed real-world function calling scenarios:

| Category | Description |
|----------|-------------|
| `live_simple` | User-contributed simple function calls |
| `live_multiple` | User-contributed multiple function calls in sequence |
| `live_parallel` | User-contributed multiple function calls in parallel |
| `live_parallel_multiple` | User-contributed multiple function calls in parallel and in sequence |
| `live_irrelevance` | User-contributed function calls with irrelevant function documentation |
| `live_relevance` | User-contributed function calls with relevant function documentation |

**Run v2-era tests only:**
```bash
bfcl generate --model MODEL_NAME --test-category live
```

### BFCL v3 (Multi-Turn Categories)

Introduced multi-turn conversation scenarios:

| Category | Description |
|----------|-------------|
| `multi_turn_base` | Base entries for multi-turn function calls |
| `multi_turn_miss_func` | Multi-turn function calls with missing function |
| `multi_turn_miss_param` | Multi-turn function calls with missing parameter |
| `multi_turn_long_context` | Multi-turn function calls with long context |

**Run v3-era tests only:**
```bash
bfcl generate --model MODEL_NAME --test-category multi_turn
```

### BFCL v4 (Agentic Categories)

Added agentic capabilities for real-world agent workflows:

| Category | Description |
|----------|-------------|
| `web_search_base` | Base entries for web-search calls |
| `web_search_no_snippet` | Web-search calls where snippets are withheld |
| `memory_kv` | Key-value memory backend operations |
| `memory_vector` | Vector-database memory backend operations |
| `memory_rec_sum` | Recursive-summarization memory backend operations |
| `format_sensitivity` | System prompt format sensitivity testing (non-scoring) |

**Run v4-era tests only:**
```bash
bfcl generate --model MODEL_NAME --test-category agentic
```

## Running the Benchmark

### Default Behavior (All Categories)

By default, running the benchmark evaluates all test categories from all versions:

```bash
bfcl generate --model MODEL_NAME
# This runs all categories (v1 + v2 + v3 + v4)
```

### Using Test Groups

You can use predefined test groups to run specific subsets:

| Group | Description |
|-------|-------------|
| `all` | All test categories (default) |
| `all_scoring` | All scoring categories (excludes `format_sensitivity`) |
| `single_turn` | All single-turn categories (v1 + v2) |
| `multi_turn` | All multi-turn categories (v3) |
| `agentic` | All agentic categories (v4: memory + web_search) |
| `live` | All live categories (v2) |
| `non_live` | All non-live categories (v1) |
| `memory` | All memory categories |
| `web_search` | All web search categories |
| `python` | Python-related tests |
| `non_python` | Java and JavaScript tests |

### Examples

```bash
# Run only single-turn tests (v1 + v2)
bfcl generate --model MODEL_NAME --test-category single_turn

# Run multi-turn and agentic tests (v3 + v4)
bfcl generate --model MODEL_NAME --test-category multi_turn,agentic

# Run specific individual categories
bfcl generate --model MODEL_NAME --test-category simple_python,parallel,live_simple
```

## Internal Implementation

The version prefix is defined in `bfcl_eval/constants/category_mapping.py`:

```python
VERSION_PREFIX = "BFCL_v4"
```

All data files in `bfcl_eval/data/` are prefixed with this version (e.g., `BFCL_v4_simple_python.json`), indicating the current dataset version that encompasses all test cases.

## Summary

- **You always run the latest version (v4)** when using the benchmark
- **Versions are additive**—v4 contains all tests from v1, v2, v3, and v4
- **Use `--test-category`** to filter which subset of tests to run
- **Test groups** like `non_live`, `live`, `multi_turn`, and `agentic` roughly correspond to v1, v2, v3, and v4 additions respectively
