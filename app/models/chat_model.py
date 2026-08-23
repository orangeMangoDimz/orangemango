from __future__ import annotations

import os
from collections.abc import AsyncIterator
from typing import Any, NoReturn, TypeVar

from dotenv import load_dotenv
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from openai import APIConnectionError, APITimeoutError
from pydantic import BaseModel

from app.config.const.chat import DEFAULT_MODEL, MAX_OUTPUT_TOKENS


class ChatConfigurationError(RuntimeError):
    """Raised when the configured chat model cannot be constructed."""


class LLMInvocationError(RuntimeError):
    """Raised when a model call fails without a retryable transport error."""


class LLMConnectionError(ConnectionError):
    """Retryable model connection failure."""


class LLMTimeoutError(TimeoutError):
    """Retryable model timeout failure."""


INTERNAL_SERVER_ERROR: str = "Internal server error."
ModelOutput = TypeVar("ModelOutput", bound=BaseModel)


def _max_tokens_from_env() -> int:
    value: str = os.getenv("OPENAI_MAX_TOKENS", "")
    if not value.strip():
        return MAX_OUTPUT_TOKENS

    try:
        max_tokens: int = int(value)
    except ValueError as exc:
        raise ChatConfigurationError(
            "OPENAI_MAX_TOKENS must be a positive integer"
        ) from exc

    if max_tokens < 1:
        raise ChatConfigurationError("OPENAI_MAX_TOKENS must be a positive integer")
    return max_tokens


class ChatModel:
    """Application-owned wrapper around the configured OpenAI chat model."""

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str,
        max_tokens: int,
    ) -> None:
        if not api_key.strip():
            raise ChatConfigurationError("OPENAI_API_KEY is not configured")
        if not model_name.strip():
            raise ChatConfigurationError("OPENAI_MODEL must not be blank")
        if max_tokens < 1:
            raise ChatConfigurationError("max_tokens must be positive")

        self._model_name = model_name
        self._client = ChatOpenAI(
            model=model_name,
            temperature=0,
            max_tokens=max_tokens,
            api_key=api_key,
        )

    @classmethod
    def from_env(cls) -> ChatModel:
        load_dotenv(override=False)
        return cls(
            api_key=os.getenv("OPENAI_API_KEY", ""),
            model_name=os.getenv("OPENAI_MODEL", DEFAULT_MODEL),
            max_tokens=_max_tokens_from_env(),
        )

    @staticmethod
    def _raise_invocation_error(exc: Exception) -> NoReturn:
        if isinstance(exc, (APITimeoutError, TimeoutError)):
            raise LLMTimeoutError(INTERNAL_SERVER_ERROR) from exc
        if isinstance(exc, (APIConnectionError, ConnectionError)):
            raise LLMConnectionError(INTERNAL_SERVER_ERROR) from exc
        raise LLMInvocationError(INTERNAL_SERVER_ERROR) from exc

    async def invoke_structured(
        self,
        schema: type[ModelOutput],
        model_input: Any,
        *,
        config: RunnableConfig | None = None,
    ) -> ModelOutput:
        """Invoke a structured model while normalizing provider exceptions."""
        try:
            return await self._client.with_structured_output(schema).ainvoke(
                model_input,
                config=config,
            )
        except Exception as exc:
            self._raise_invocation_error(exc)

    async def stream_response(
        self,
        model_input: Any,
        *,
        config: RunnableConfig | None = None,
    ) -> AsyncIterator[Any]:
        """Stream model output while normalizing provider exceptions."""
        try:
            async for chunk in self._client.astream(model_input, config=config):
                yield chunk
        except Exception as exc:
            self._raise_invocation_error(exc)

    def structured(self, schema: type[BaseModel]) -> Any:
        """Return the raw structured runnable for legacy graph compatibility."""
        return self._client.with_structured_output(schema)

    def response(self) -> ChatOpenAI:
        """Return the raw response runnable for legacy graph compatibility."""
        return self._client

    @property
    def provider(self) -> str:
        return "openai"

    @property
    def model_name(self) -> str:
        return self._model_name
