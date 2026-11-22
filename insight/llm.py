"""Chat model that writes the final answer."""

from __future__ import annotations

from typing import Protocol

from huggingface_hub import InferenceClient

Message = dict[str, str]


class LLMError(RuntimeError):
    """The language model could not produce an answer."""


class ChatModel(Protocol):
    def generate(self, messages: list[Message]) -> str:
        ...


class HuggingFaceChatModel:
    """Calls an instruction-tuned model through Hugging Face Inference Providers."""

    def __init__(self, token: str | None, model: str, max_tokens: int = 512,
                 temperature: float = 0.2, client: InferenceClient | None = None):
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._client = client or InferenceClient(token=token)

    def generate(self, messages: list[Message]) -> str:
        try:
            response = self._client.chat_completion(
                messages=messages,
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
        except Exception as error:  # network, auth, rate limit, model unavailable...
            raise LLMError(f"The model '{self.model}' could not answer: {error}") from error

        content = response.choices[0].message.content if response.choices else None
        if not content or not content.strip():
            raise LLMError(f"The model '{self.model}' returned an empty answer")
        return content.strip()
