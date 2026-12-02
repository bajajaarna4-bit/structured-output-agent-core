"""Anthropic Claude LLM adapter supporting tool calling and system message separation."""

import json
from typing import Any

import anthropic

from structured_agent.llm.protocol import LLMClient
from structured_agent.llm.types import ChatMessage, LLMResponse, Role, TokenUsage, ToolCallPayload


class AnthropicAdapter(LLMClient):
    """Adapter for Anthropic models using official AsyncAnthropic client."""

    def __init__(
        self,
        api_key: str | None = None,
        default_model: str = "claude-3-5-sonnet-20241022",
    ) -> None:
        self.client = anthropic.AsyncAnthropic(api_key=api_key)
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
        """Call Anthropic messages API, extracting system messages into top-level parameter."""
        effective_model = model or self.default_model

        system_prompts: list[str] = []
        anthropic_messages: list[dict[str, Any]] = []

        for msg in messages:
            if msg.role == Role.SYSTEM:
                system_prompts.append(msg.content)
            elif msg.role == Role.TOOL:
                anthropic_messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": msg.tool_call_id or "tool_call",
                                "content": msg.content,
                            }
                        ],
                    }
                )
            elif msg.role == Role.ASSISTANT and msg.tool_calls:
                anthropic_messages.append(
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": tc.id,
                                "name": tc.name,
                                "input": tc.arguments,
                            }
                            for tc in msg.tool_calls
                        ],
                    }
                )
            else:
                anthropic_messages.append(
                    {
                        "role": "assistant" if msg.role == Role.ASSISTANT else "user",
                        "content": msg.content,
                    }
                )

        kwargs: dict[str, Any] = {
            "model": effective_model,
            "messages": anthropic_messages,
            "max_tokens": max_tokens or 4096,
        }
        if system_prompts:
            kwargs["system"] = "\n\n".join(system_prompts)
        if temperature is not None:
            kwargs["temperature"] = temperature
        if tools:
            # Format Anthropic tool definitions
            anthropic_tools = [
                {
                    "name": t["function"]["name"],
                    "description": t["function"].get("description", ""),
                    "input_schema": t["function"]["parameters"],
                }
                for t in tools
                if "function" in t
            ]
            kwargs["tools"] = anthropic_tools

        response = await self.client.messages.create(**kwargs)

        text_content = ""
        tool_calls: list[ToolCallPayload] = []
        for block in response.content:
            if block.type == "text":
                text_content += block.text
            elif block.type == "tool_use":
                tool_calls.append(
                    ToolCallPayload(
                        id=block.id,
                        name=block.name,
                        arguments=json.dumps(block.input),
                    )
                )

        usage = TokenUsage.calculate(
            prompt_tokens=response.usage.input_tokens,
            completion_tokens=response.usage.output_tokens,
        )

        return LLMResponse(
            content=text_content,
            model=effective_model,
            usage=usage,
            finish_reason=response.stop_reason or "stop",
            tool_calls=tool_calls,
            raw_response=response.model_dump(mode="python"),
        )
