"""Smoke tests for the Streamlit UI using Streamlit's built-in test runner."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from insight.rag import RagPipeline
from tests.fakes import FakeChatModel, FakeEmbedder

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture(autouse=True)
def no_token(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr("insight.config.load_dotenv", lambda: None)


def test_asks_for_token_when_none_is_configured():
    app = AppTest.from_file(APP).run()

    assert not app.exception
    assert "Hugging Face token" in [t.label for t in app.text_input]
    assert "Add your Hugging Face token" in app.info[0].value


def test_question_is_answered_with_sources():
    pipeline = RagPipeline(FakeEmbedder(), FakeChatModel("Returns are accepted within 30 days [1]."),
                           min_score=0.1)
    pipeline.add_document("policy.txt", b"Customers may return products within 30 days for a refund.")

    app = AppTest.from_file(APP)
    app.session_state["pipeline"] = pipeline
    app.run()
    app.chat_input[0].set_value("How many days do I have to return a product?").run()

    assert not app.exception
    assert [m.name for m in app.chat_message] == ["user", "assistant"]
    assert "within 30 days [1]" in app.chat_message[1].markdown[0].value
    assert app.chat_message[1].expander[0].label == "Sources (1)"
