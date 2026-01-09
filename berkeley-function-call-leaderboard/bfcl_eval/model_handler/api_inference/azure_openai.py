"""
Azure OpenAI endpoint handler.

This handler enables running OpenAI models deployed on Azure OpenAI Service
instead of using OpenAI's direct API.

Configuration is done via environment variables:
- AZURE_OPENAI_ENDPOINT: Azure OpenAI resource endpoint (e.g., https://your-resource.openai.azure.com)
- AZURE_OPENAI_API_KEY: Azure OpenAI API key
- AZURE_OPENAI_API_VERSION: API version (default: 2024-10-21)
- AZURE_OPENAI_MODEL_NAME: The deployment/model name to use (required)
"""

import json
import os
import time
from typing import Any

from openai import AzureOpenAI, RateLimitError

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

# Default API version for Azure OpenAI
DEFAULT_API_VERSION = "2024-10-21"


class AzureOpenAIHandler(BaseHandler):
    """
    Handler for Azure OpenAI Service.

    Uses the AzureOpenAI client from the openai library which handles
    Azure-specific authentication and URL construction.
    """

    def __init__(
        self,
        model_name,
        temperature,
        registry_name,
        is_fc_model,
        **kwargs,
    ) -> None:
        # Override model_name from environment variable (required)
        model_name = os.getenv("AZURE_OPENAI_MODEL_NAME")
        if model_name is None:
            raise ValueError(
                "AZURE_OPENAI_MODEL_NAME environment variable is required for AzureOpenAIHandler"
            )

        super().__init__(model_name, temperature, registry_name, is_fc_model, **kwargs)
        self.model_style = ModelStyle.OPENAI_COMPLETIONS
        self.client = AzureOpenAI(**self._build_client_kwargs())

        # deployment_name is the same as model_name (the Azure deployment name)
        self.deployment_name = self.model_name

        # Some Azure models (like o1/o3) don't support custom temperature
        # Set AZURE_OPENAI_SKIP_TEMPERATURE=true to omit temperature from requests
        self.skip_temperature = os.getenv(
            "AZURE_OPENAI_SKIP_TEMPERATURE", ""
        ).lower() in ("true", "1", "yes")

    def _build_client_kwargs(self) -> dict:
        """Build AzureOpenAI client configuration from environment variables."""
        kwargs = {}

        # Required: Azure endpoint
        if azure_endpoint := os.getenv("AZURE_OPENAI_ENDPOINT"):
            kwargs["azure_endpoint"] = azure_endpoint
        else:
            raise ValueError(
                "AZURE_OPENAI_ENDPOINT environment variable is required for AzureOpenAIHandler"
            )

        # Required: API key
        if api_key := os.getenv("AZURE_OPENAI_API_KEY"):
            kwargs["api_key"] = api_key
        else:
            raise ValueError(
                "AZURE_OPENAI_API_KEY environment variable is required for AzureOpenAIHandler"
            )

        # API version (with default)
        kwargs["api_version"] = os.getenv(
            "AZURE_OPENAI_API_VERSION", DEFAULT_API_VERSION
        )

        return kwargs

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
        if self.is_fc_model:
            return convert_to_function_call(result)
        else:
            return default_decode_execute_prompting(result)

    @retry_with_backoff(error_type=RateLimitError)
    def generate_with_backoff(self, **kwargs):
        start_time = time.time()
        api_response = self.client.chat.completions.create(**kwargs)
        end_time = time.time()
        return api_response, end_time - start_time

    #### FC methods ####

    def _query_FC(self, inference_data: dict):
        message: list[dict] = inference_data["message"]
        tools = inference_data["tools"]
        inference_data["inference_input_log"] = {
            "message": repr(message),
            "tools": tools,
        }

        # Build request kwargs
        api_kwargs = {
            "messages": message,
            "model": self.deployment_name,
        }

        # Some models (like o1/o3) don't support custom temperature
        if not self.skip_temperature:
            api_kwargs["temperature"] = self.temperature

        # Tools are already converted in _compile_tools
        if len(tools) > 0:
            api_kwargs["tools"] = tools

        api_response, latency = self.generate_with_backoff(**api_kwargs)

        return api_response, latency

    def _pre_query_processing_FC(self, inference_data: dict, test_entry: dict) -> dict:
        inference_data["message"] = []
        return inference_data

    def _compile_tools(self, inference_data: dict, test_entry: dict) -> dict:
        functions: list = test_entry["function"]
        tools = convert_to_tool(functions, GORILLA_TO_OPENAPI, self.model_style)
        inference_data["tools"] = tools
        return inference_data

    def _parse_query_response_FC(self, api_response) -> dict:
        response_message = api_response.choices[0].message
        tool_calls = response_message.tool_calls
        model_responses = []

        if tool_calls:
            for tool_call in tool_calls:
                model_responses.append(
                    {tool_call.function.name: tool_call.function.arguments}
                )

        model_responses_message_for_chat_history = response_message

        return {
            "model_responses": model_responses,
            "model_responses_message_for_chat_history": model_responses_message_for_chat_history,
            "input_token": api_response.usage.prompt_tokens,
            "output_token": api_response.usage.completion_tokens,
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
        # For OpenAI, we need to add tool results for each tool call
        tool_message = model_response_data["model_responses_message_for_chat_history"]

        if tool_message.tool_calls:
            for i, tool_call in enumerate(tool_message.tool_calls):
                tool_result_message = {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": execution_results[i]
                    if i < len(execution_results)
                    else "",
                }
                inference_data["message"].append(tool_result_message)

        return inference_data

    def _add_reasoning_content_if_available_FC(
        self, api_response: Any, response_data: dict
    ) -> None:
        """
        OpenAI models don't show reasoning content in the api response,
        but many other models that use the OpenAI interface do, such as DeepSeek and Grok.
        This method is included here to avoid code duplication.

        These models often don't take reasoning content in the chat history for next turn.
        Thus, this method saves reasoning content to response_data (for local result file) if present in the response,
        but does not include it in the chat history.
        """
        # Original assistant message object (contains `reasoning_content` on DeepSeek).
        message = api_response.choices[0].message

        # Preserve tool_call information but strip the unsupported `reasoning_content` field before inserting into chat history.
        if getattr(message, "tool_calls", None):
            assistant_message = {
                "role": "assistant",
                "content": message.content,
                "tool_calls": [
                    {
                        "id": tool_call.id,
                        "type": tool_call.type,
                        "function": {
                            "name": tool_call.function.name,
                            "arguments": tool_call.function.arguments,
                        },
                    }
                    for tool_call in message.tool_calls
                ],
            }
            response_data["model_responses_message_for_chat_history"] = (
                assistant_message
            )

        # If no tool_calls, we still need to strip reasoning_content.
        elif hasattr(message, "reasoning_content"):
            response_data["model_responses_message_for_chat_history"] = {
                "role": "assistant",
                "content": message.content,
            }

        # Capture the reasoning trace so it can be logged to the local result file.
        if hasattr(message, "reasoning_content"):
            response_data["reasoning_content"] = message.reasoning_content

    #### Prompting methods ####

    def _query_prompting(self, inference_data: dict):
        inference_data["inference_input_log"] = {
            "message": repr(inference_data["message"])
        }

        kwargs = {
            "messages": inference_data["message"],
            "model": self.deployment_name,
        }

        if not self.skip_temperature:
            kwargs["temperature"] = self.temperature

        return self.generate_with_backoff(**kwargs)

    def _pre_query_processing_prompting(self, test_entry: dict) -> dict:
        functions: list = test_entry["function"]
        test_entry_id: str = test_entry["id"]

        test_entry["question"][0] = system_prompt_pre_processing_chat_model(
            test_entry["question"][0], functions, test_entry_id
        )

        return {"message": []}

    def _parse_query_response_prompting(self, api_response) -> dict:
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
            {"role": "assistant", "content": model_response_data["model_responses"]}
        )
        return inference_data

    def _add_execution_results_prompting(
        self,
        inference_data: dict,
        execution_results: list[str],
        model_response_data: dict,
    ) -> dict:
        formatted_result = format_execution_results_prompting(
            inference_data, execution_results, model_response_data
        )
        inference_data["message"].append({"role": "user", "content": formatted_result})
        return inference_data

    def _add_reasoning_content_if_available_prompting(
        self, api_response: Any, response_data: dict
    ) -> None:
        """
        OpenAI models don't show reasoning content in the api response,
        but many other models that use the OpenAI interface do, such as DeepSeek and Grok.
        This method is included here to avoid code duplication.

        These models often don't take reasoning content in the chat history for next turn.
        Thus, this method saves reasoning content to response_data (for local result file) if present in the response,
        but does not include it in the chat history.
        """
        message = api_response.choices[0].message
        if hasattr(message, "reasoning_content"):
            response_data["reasoning_content"] = message.reasoning_content
            # Reasoning content should not be included in the chat history
            response_data["model_responses_message_for_chat_history"] = {
                "role": "assistant",
                "content": str(response_data["model_responses"]),
            }
