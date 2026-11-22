import pytest

from insight.prompts import MAX_HISTORY_TURNS, NOT_FOUND_ANSWER
from insight.rag import Answer, NoDocumentsError, RagPipeline
from tests.fakes import FakeChatModel, FakeEmbedder

POLICY = b"""Refund policy. Customers may return any product within 30 days of purchase for a full refund.

Shipping. Orders to Canada take five to seven business days. Express shipping costs 15 dollars.

Support hours. Our support team is available Monday to Friday, 9am to 5pm Pacific time."""


@pytest.fixture
def pipeline():
    llm = FakeChatModel(answer="You can return products within 30 days [1].")
    rag = RagPipeline(FakeEmbedder(), llm, top_k=2, min_score=0.2, chunk_size=120, chunk_overlap=20)
    rag.add_document("policy.txt", POLICY)
    return rag


def test_relevant_question_is_answered_from_retrieved_context(pipeline):
    answer = pipeline.ask("How many days do customers have to return a product for a refund?")

    assert answer.found
    assert answer.text == "You can return products within 30 days [1]."
    assert "30 days of purchase" in answer.sources[0].chunk.text

    prompt = pipeline.llm.received[0][-1]["content"]
    assert "[1] (policy.txt)" in prompt
    assert "30 days of purchase" in prompt
    assert prompt.endswith("Question: How many days do customers have to return a product for a refund?")


def test_unrelated_question_is_refused_without_calling_the_llm(pipeline):
    answer = pipeline.ask("What is the capital of Mongolia?")

    assert answer.text == NOT_FOUND_ANSWER
    assert not answer.found
    assert pipeline.llm.received == []


def test_llm_saying_not_found_returns_no_sources(pipeline):
    pipeline.llm.answer = NOT_FOUND_ANSWER

    answer = pipeline.ask("What does express shipping to Canada cost?")

    assert answer.text == NOT_FOUND_ANSWER
    assert answer.sources == []


def test_asking_before_uploading_is_an_error():
    rag = RagPipeline(FakeEmbedder(), FakeChatModel())

    with pytest.raises(NoDocumentsError):
        rag.ask("Anything?")


def test_same_file_is_not_indexed_twice(pipeline):
    chunks_before = len(pipeline.store)

    assert pipeline.add_document("policy.txt", POLICY) == 0
    assert len(pipeline.store) == chunks_before
    assert pipeline.documents == ["policy.txt"]


def test_multiple_documents_are_searchable(pipeline):
    pipeline.add_document("handbook.md", b"Vacation. Employees get 20 days of paid vacation per year.")

    answer = pipeline.ask("How many paid vacation days do employees get?")

    assert answer.sources[0].chunk.source == "handbook.md"
    assert pipeline.documents == ["handbook.md", "policy.txt"]


def test_recent_history_is_sent_for_follow_up_questions(pipeline):
    history = []
    for i in range(MAX_HISTORY_TURNS + 2):
        history += [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]

    pipeline.ask("Can customers return a product after 30 days for a refund?", history=history)

    sent = pipeline.llm.received[0]
    assert sent[0]["role"] == "system"
    assert len(sent) == 1 + MAX_HISTORY_TURNS * 2 + 1
    assert sent[1]["content"] == f"q{2}"  # oldest turns dropped


def test_follow_up_question_uses_previous_question_for_search(pipeline):
    history = [
        {"role": "user", "content": "How long does shipping to Canada take?"},
        {"role": "assistant", "content": "Five to seven business days [1]."},
    ]

    answer = pipeline.ask("And how much is express?", history=history)

    assert answer.found
    assert "Express shipping costs" in answer.sources[0].chunk.text


def test_cited_sources_only_include_cited_passages(pipeline):
    sources = pipeline.retrieve("refund shipping")
    assert len(sources) == 2

    assert Answer("See [2].", sources).cited_sources == [sources[1]]
    assert Answer("No citation.", sources).cited_sources == sources


def test_empty_question_is_rejected(pipeline):
    with pytest.raises(ValueError):
        pipeline.ask("   ")
