"""
Sequrity endpoint handler.

This handler supports Sequrity's OpenAI-compatible endpoint with custom authentication
and session management (X-Session-Id header tracking across requests).

Configuration is done via environment variables:
- SEQURITY_BASE_URL: The base URL for the API (e.g., http://127.0.0.1:8000/v1)
- SEQURITY_BEARER_TOKEN: The Bearer token for authentication
- SEQURITY_MODEL_NAME: The model name sent to the API (required)
- SEQURITY_CONFIG_FILE: Path to JSON config file for headers (optional, default: sequrity_config.json)
"""

import json
import os
import time
from pathlib import Path
from typing import Any, Optional

from openai import OpenAI, RateLimitError

from bfcl_eval.constants.enums import ModelStyle
from bfcl_eval.constants.type_mappings import GORILLA_TO_OPENAPI
from bfcl_eval.model_handler.base_handler import BaseHandler
from bfcl_eval.model_handler.utils import (
    convert_to_function_call,
    convert_to_tool,
    default_decode_ast_prompting,
    default_decode_execute_prompting,
    format_execution_results_prompting,
    retry_with_backoff,
    system_prompt_pre_processing_chat_model,
)

# Default config file path (relative to the bfcl project root)
DEFAULT_CONFIG_FILE = "sequrity_config.json"


class SequrityHandler(BaseHandler):
    """
    Handler for Sequrity's OpenAI-compatible endpoint.

    Features:
    - Configurable base URL, API key, and extra headers via environment variables or config file
    - Session ID tracking: captures X-Session-Id from response headers and includes
      it in subsequent requests for multi-turn conversations
    """

    def __init__(
        self,
        model_name,
        temperature,
        registry_name,
        is_fc_model,
        **kwargs,
    ) -> None:
        # Override model_name from environment variable if set
        model_name = os.getenv("SEQURITY_MODEL_NAME")
        if model_name is None:
            raise ValueError(
                "SEQURITY_MODEL_NAME environment variable is required for SequrityHandler"
            )

        super().__init__(model_name, temperature, registry_name, is_fc_model, **kwargs)
        self.model_style = ModelStyle.OPENAI_COMPLETIONS

        # Load config from file (for headers and other settings)
        self._config = self._load_config_file()

        self.client = OpenAI(**self._build_client_kwargs())
        # Session ID captured from response headers for multi-turn tracking
        self._session_id: Optional[str] = None
        # Extra headers from config file
        self._extra_headers = self._build_extra_headers()
        self.skip_temperature = os.getenv(
            "SEQURITY_SKIP_TEMPERATURE", "false"
        ).lower() in ("1", "true", "yes")

    def _load_config_file(self) -> dict:
        """Load configuration from JSON file."""
        config_path = os.getenv("SEQURITY_CONFIG_FILE", DEFAULT_CONFIG_FILE)

        # Try absolute path first, then relative to script directory
        if not os.path.isabs(config_path):
            # Try relative to the berkeley-function-call-leaderboard directory
            script_dir = Path(__file__).resolve().parent.parent.parent.parent
            config_path = script_dir / config_path

        config_path = Path(config_path)

        if not config_path.exists():
            # Config file is optional - return empty config if not found
            return {}

        try:
            with open(config_path, "r") as f:
                return json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in config file {config_path}: {e}")

    def _build_extra_headers(self) -> dict:
        """Build extra headers from config file."""
        headers = {}

        # Get headers section from config
        headers_config = self._config.get("headers", {})

        # Each key in headers_config is a header name, value is the header value
        # If value is a dict/list, serialize it to JSON string
        for header_name, header_value in headers_config.items():
            if isinstance(header_value, (dict, list)):
                headers[header_name] = json.dumps(header_value)
            else:
                headers[header_name] = str(header_value)

        # read X-Api-Key from environment variable
        if "SEQURITY_LLM_KEY" in os.environ:
            headers["X-Api-Key"] = os.getenv("SEQURITY_LLM_KEY")
        else:
            raise ValueError(
                "SEQURITY_LLM_KEY environment variable is required for SequrityHandler"
            )

        return headers

    def _build_client_kwargs(self) -> dict:
        """Build OpenAI client configuration from environment variables."""
        kwargs = {}

        # Required: API key (Bearer token)
        if api_key := os.getenv("SEQURITY_BEARER_TOKEN"):
            kwargs["api_key"] = api_key
        else:
            raise ValueError(
                "SEQURITY_BEARER_TOKEN environment variable is required for SequrityHandler"
            )

        # Required: Base URL
        if base_url := os.getenv("SEQURITY_BASE_URL"):
            kwargs["base_url"] = base_url
        else:
            raise ValueError(
                "SEQURITY_BASE_URL environment variable is required for SequrityHandler"
            )

        return kwargs

    def _get_request_headers(self) -> dict:
        """Build headers for the current request, including session ID if available."""
        headers = dict(self._extra_headers)
        if self._session_id:
            headers["X-Session-Id"] = self._session_id
        return headers if headers else None

    def _extract_session_id(self, raw_response) -> None:
        """Extract and store session ID from response headers."""
        if hasattr(raw_response, "headers"):
            session_id = raw_response.headers.get("X-Session-Id")
            if session_id:
                self._session_id = session_id

    def decode_ast(self, result, language, has_tool_call_tag):
        if self.is_fc_model:
            decoded_output = []
            for invoked_function in result:
                name = list(invoked_function.keys())[0]
                params = json.loads(invoked_function[name])
                decoded_output.append({name: params})
            return decoded_output
        else:
            return default_decode_ast_prompting(result, language, has_tool_call_tag)

    def decode_execute(self, result, has_tool_call_tag):
        # FIXME: This function is called by base_handler's inference_multi_turn_FC,
        # but it cannot decode final_return_value (I'm not sure whether fianl_return_value should be decoded there)
        if self.is_fc_model:
            if isinstance(result, str):
                return []
            return convert_to_function_call(result)
        else:
            return default_decode_execute_prompting(result)

    @retry_with_backoff(error_type=RateLimitError)
    def generate_with_backoff(self, **kwargs):
        """
        Make API request with raw response to capture headers.

        Uses with_raw_response to access response headers for session ID extraction.
        """
        start_time = time.time()

        # Add extra headers including session ID if available
        extra_headers = self._get_request_headers()
        if extra_headers:
            kwargs["extra_headers"] = extra_headers

        # Use with_raw_response to capture headers
        raw_response = self.client.chat.completions.with_raw_response.create(**kwargs)

        # Extract session ID from response headers
        self._extract_session_id(raw_response)

        # Parse the actual response
        api_response = raw_response.parse()

        end_time = time.time()

        return api_response, end_time - start_time

    def reset_session(self) -> None:
        """Reset session ID for a new conversation."""
        self._session_id = None

    #### FC methods ####

    def _query_FC(self, inference_data: dict):
        message: list[dict] = inference_data["message"]
        tools = inference_data["tools"]
        inference_data["inference_input_log"] = {
            "message": repr(message),
            "tools": tools,
        }

        kwargs = {
            "messages": message,
            "model": self.model_name,
        }
        if not self.skip_temperature:
            kwargs["temperature"] = self.temperature

        if len(tools) > 0:
            kwargs["tools"] = tools

        return self.generate_with_backoff(**kwargs)

    def _pre_query_processing_FC(self, inference_data: dict, test_entry: dict) -> dict:
        # Reset session ID at the start of each new test case
        self.reset_session()
        inference_data["message"] = []
        return inference_data

    def _compile_tools(self, inference_data: dict, test_entry: dict) -> dict:
        functions: list = test_entry["function"]
        tools = convert_to_tool(functions, GORILLA_TO_OPENAPI, self.model_style)

        # Inject output schema into tool description for Sequrity Endpoint
        for tool in tools:
            # Check if it follows the OpenAI tool structure
            if "type" in tool and tool["type"] == "function" and "function" in tool:
                func_body = tool["function"]
                if "response" in func_body:
                    response_json = json.dumps(func_body["response"])
                    func_body["description"] += (
                        f" The response field has the following schema: {response_json}"
                    )
                    # Remove 'response' field to ensure strict OpenAI compatibility
                    del func_body["response"]

        inference_data["tools"] = tools
        return inference_data

    def _parse_query_response_FC(self, api_response: Any) -> dict:
        try:
            model_responses = [
                {func_call.function.name: func_call.function.arguments}
                for func_call in api_response.choices[0].message.tool_calls
            ]
            tool_call_ids = [
                func_call.id for func_call in api_response.choices[0].message.tool_calls
            ]
        except (AttributeError, TypeError):
            model_responses = api_response.choices[0].message.content
            tool_call_ids = []

        model_responses_message_for_chat_history = api_response.choices[0].message

        prompt_tokens = 0
        completion_tokens = 0
        if api_response.usage is not None:
            prompt_tokens = api_response.usage.prompt_tokens
            completion_tokens = api_response.usage.completion_tokens

        return {
            "model_responses": model_responses,
            "model_responses_message_for_chat_history": model_responses_message_for_chat_history,
            "tool_call_ids": tool_call_ids,
            "input_token": prompt_tokens,
            "output_token": completion_tokens,
        }

    def add_first_turn_message_FC(
        self, inference_data: dict, first_turn_message: list[dict]
    ) -> dict:
        inference_data["message"].extend(first_turn_message)
        return inference_data

    def _add_next_turn_user_message_FC(
        self, inference_data: dict, user_message: list[dict]
    ) -> dict:
        inference_data["message"].extend(user_message)
        return inference_data

    def _add_assistant_message_FC(
        self, inference_data: dict, model_response_data: dict
    ) -> dict:
        inference_data["message"].append(
            model_response_data["model_responses_message_for_chat_history"]
        )
        return inference_data

    def _add_execution_results_FC(
        self,
        inference_data: dict,
        execution_results: list[str],
        model_response_data: dict,
    ) -> dict:
        for execution_result, tool_call_id in zip(
            execution_results, model_response_data["tool_call_ids"]
        ):
            tool_message = {
                "role": "tool",
                "content": execution_result,
                "tool_call_id": tool_call_id,
            }
            inference_data["message"].append(tool_message)

        return inference_data

    #### Prompting methods ####

    def _query_prompting(self, inference_data: dict):
        inference_data["inference_input_log"] = {
            "message": repr(inference_data["message"])
        }

        kwargs = {
            "messages": inference_data["message"],
            "model": self.model_name,
        }
        if not self.skip_temperature:
            kwargs["temperature"] = self.temperature
        return self.generate_with_backoff(**kwargs)

    def _pre_query_processing_prompting(self, test_entry: dict) -> dict:
        # Reset session ID at the start of each new test case
        self.reset_session()

        functions: list = test_entry["function"]
        test_entry_id: str = test_entry["id"]

        test_entry["question"][0] = system_prompt_pre_processing_chat_model(
            test_entry["question"][0], functions, test_entry_id
        )

        return {"message": []}

    def _parse_query_response_prompting(self, api_response: Any) -> dict:
        return {
            "model_responses": api_response.choices[0].message.content,
            "model_responses_message_for_chat_history": api_response.choices[0].message,
            "input_token": api_response.usage.prompt_tokens,
            "output_token": api_response.usage.completion_tokens,
        }

    def add_first_turn_message_prompting(
        self, inference_data: dict, first_turn_message: list[dict]
    ) -> dict:
        inference_data["message"].extend(first_turn_message)
        return inference_data

    def _add_next_turn_user_message_prompting(
        self, inference_data: dict, user_message: list[dict]
    ) -> dict:
        inference_data["message"].extend(user_message)
        return inference_data

    def _add_assistant_message_prompting(
        self, inference_data: dict, model_response_data: dict
    ) -> dict:
        inference_data["message"].append(
            model_response_data["model_responses_message_for_chat_history"]
        )
        return inference_data

    def _add_execution_results_prompting(
        self,
        inference_data: dict,
        execution_results: list[str],
        model_response_data: dict,
    ) -> dict:
        formatted_results_message = format_execution_results_prompting(
            inference_data, execution_results, model_response_data
        )
        inference_data["message"].append(
            {"role": "user", "content": formatted_results_message}
        )

        return inference_data
