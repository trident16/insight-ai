from types import SimpleNamespace

import pytest

from insight.llm import HuggingFaceChatModel, LLMError


def response(content):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


class StubClient:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.kwargs = None

    def chat_completion(self, **kwargs):
        self.kwargs = kwargs
        if self.error:
            raise self.error
        return self.result


def test_returns_stripped_answer_and_passes_settings():
    client = StubClient(result=response("  Hello [1].  "))
    model = HuggingFaceChatModel(token=None, model="org/model", max_tokens=100, temperature=0.1, client=client)

    assert model.generate([{"role": "user", "content": "hi"}]) == "Hello [1]."
    assert client.kwargs["model"] == "org/model"
    assert client.kwargs["max_tokens"] == 100
    assert client.kwargs["temperature"] == 0.1


def test_api_errors_become_llm_errors():
    client = StubClient(error=RuntimeError("401 Unauthorized"))

    with pytest.raises(LLMError, match="401 Unauthorized"):
        HuggingFaceChatModel(token=None, model="org/model", client=client).generate([])


def test_empty_answer_is_an_error():
    with pytest.raises(LLMError, match="empty answer"):
        HuggingFaceChatModel(token=None, model="m", client=StubClient(result=response("  "))).generate([])
