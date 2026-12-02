"""OpenAI LLM provider adapter supporting native JSON Schema and tool calling."""

from typing import Any

import openai

from structured_agent.llm.protocol import LLMClient
from structured_agent.llm.types import ChatMessage, LLMResponse, TokenUsage, ToolCallPayload


class OpenAIAdapter(LLMClient):
    """Adapter for OpenAI models using official AsyncOpenAI client."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        default_model: str = "gpt-4o",
    ) -> None:
        self.client = openai.AsyncOpenAI(api_key=api_key, base_url=base_url)
        self.default_model = default_model

    async def generate(
        self,
        messages: list[ChatMessage],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Call OpenAI chat completions with structured output or tool parameters."""
        effective_model = model or self.default_model

        formatted_messages: list[dict[str, Any]] = []
        for msg in messages:
            msg_dict: dict[str, Any] = {
                "role": msg.role.value,
                "content": msg.content,
            }
            if msg.name:
                msg_dict["name"] = msg.name
            if msg.tool_call_id:
                msg_dict["tool_call_id"] = msg.tool_call_id
            if msg.tool_calls:
                msg_dict["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": tc.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ]
            formatted_messages.append(msg_dict)

        kwargs: dict[str, Any] = {
            "model": effective_model,
            "messages": formatted_messages,
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if tools:
            kwargs["tools"] = tools
        if response_format:
            kwargs["response_format"] = response_format

        response = await self.client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        content = choice.message.content or ""

        # Extract tool calls if returned
        tool_calls: list[ToolCallPayload] = []
        if choice.message.tool_calls:
            for tc in choice.message.tool_calls:
                tool_calls.append(
                    ToolCallPayload(
                        id=tc.id,
                        name=tc.function.name,
                        arguments=tc.function.arguments,
                    )
                )

        # Extract usage
        usage = TokenUsage()
        if response.usage:
            usage = TokenUsage.calculate(
                prompt_tokens=response.usage.prompt_tokens,
                completion_tokens=response.usage.completion_tokens,
            )

        return LLMResponse(
            content=content,
            model=effective_model,
            usage=usage,
            finish_reason=choice.finish_reason or "stop",
            tool_calls=tool_calls,
            raw_response=response.model_dump(mode="python"),
        )
