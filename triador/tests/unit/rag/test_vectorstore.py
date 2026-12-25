"""The store of medical texts, with the real database and a stand-in for the embedding model."""

import pytest

from src.core import RAGError
from src.rag import DuckDBVectorStore

TEXTS = [
    "Heart attack: severe chest pain, shortness of breath and sweating.",
    "Common cold: runny nose, sore throat and cough.",
    "Type 2 diabetes: increased thirst, frequent urination and fatigue.",
]


@pytest.fixture
def store(word_counter):
    with DuckDBVectorStore(":memory:") as store:
        yield store


def test_stores_and_finds_the_closest_text(store):
    store.add_documents(TEXTS, [{"topic": topic} for topic in ("heart", "cold", "diabetes")])

    first, second = store.similarity_search("severe chest pain", k=2)

    assert first["content"] == TEXTS[0]
    assert first["metadata"] == {"topic": "heart"}
    assert first["similarity_score"] > second["similarity_score"]


def test_every_text_gets_its_own_number(store):
    numbers = store.add_documents(TEXTS) + store.add_documents(TEXTS)

    assert len(set(numbers)) == 6
    assert store.get_document_count() == 6


def test_the_file_keeps_the_texts_and_goes_on_counting(word_counter, tmp_path):
    with DuckDBVectorStore(tmp_path / "store.db") as store:
        before = store.add_documents(TEXTS)

    with DuckDBVectorStore(tmp_path / "store.db") as store:
        after = store.add_documents(TEXTS)
        assert store.get_document_count() == 6

    assert not set(before) & set(after)


def test_looks_only_where_the_filter_allows(store):
    store.add_documents(TEXTS, [{"topic": topic} for topic in ("heart", "cold", "diabetes")])

    found = store.similarity_search("severe chest pain", filter_metadata={"topic": "cold"})

    assert [text["content"] for text in found] == [TEXTS[1]]


def test_deletes_by_the_name_of_the_document(store):
    store.add_documents(TEXTS, doc_ids=["heart", "cold", "diabetes"])

    assert store.delete_documents(["cold", "diabetes"]) == 2
    assert store.get_document_count() == 1


def test_a_closed_store_says_what_failed(store):
    store.close()

    with pytest.raises(RAGError, match="Failed to add documents"):
        store.add_documents(TEXTS)
