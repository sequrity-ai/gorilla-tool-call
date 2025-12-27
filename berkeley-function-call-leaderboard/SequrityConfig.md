# Sequrity Configuration for Berkeley Function Call Leaderboard

> This file provides an example configuration used to run `run_custom_endpoint.sh` for the Berkeley Function Call Leaderboard.

Json file name: `sequrity_config.json`

```json
{
    "headers": {
        "X-Api-Key": "YOUR_API_KEY",
        "X-Security-Policy": {
            "language": "sqrt",
            "codes": "",
            "auto_gen": false
        },
        "X-Security-Features": [
            {
                "feature_name": "Dual LLM",
                "config_json": "{\"mode\": \"standard\"}"
            }
        ]
    },
    "X-Security-Config": {
        "min_num_tools_for_filtering": 10,
        "cache_tool_result": "none",
        "max_pllm_attempts": 4,
        "clear_history_every_n_attempts": 4,
        "max_nested_session_depth": 0,
        "disable_rllm": false,
        "pllm_debug_info_level": "normal",
        "clear_session_meta": "never",
        "max_n_turns": 3,
        "enable_multi_step_planning": false,
        "enabled_internal_tools": [
            "parse_with_ai",
            "verify_hypothesis"
        ],
        "restate_user_query_before_planning": false,
        "n_plans": null,
        "plan_reduction": "best"
    }
}
```
