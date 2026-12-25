"""From a long text to an answer with its sources: splitting, storing, searching and asking."""

import pytest

from src.core import RAGError
from src.rag import DuckDBVectorStore, RAGPipeline

HEART = "Heart attack: severe chest pain, shortness of breath and sweating. Call an ambulance."
COLD = "Common cold: runny nose, sore throat and cough. It passes in about ten days."


def words(first, how_many):
    return " ".join(f"w{number}" for number in range(first, first + how_many))


@pytest.fixture
def rag(word_counter):
    with RAGPipeline(DuckDBVectorStore(":memory:")) as rag:
        yield rag


@pytest.mark.parametrize(
    "text",
    [
        words(0, 20),
        ". ".join(words(start, 8) for start in range(0, 480, 8)) + ".",
        "A short sentence. " + words(0, 300),
        ". ".join(words(start, 8) for start in range(0, 120, 8)) + ". " + words(200, 300),
        "\n".join(words(start, 8) for start in range(0, 480, 8)),
    ],
    ids=["short", "sentences", "short then long", "sentences then long", "lines"],
)
def test_splitting_ends_and_loses_no_word(rag, text):
    pieces = rag._chunk_text(text)

    kept = {word for piece in pieces for word in piece.split()}
    assert set(text.split()) <= kept
    assert all(len(piece) <= rag.settings.chunk_size for piece in pieces)


@pytest.mark.parametrize("size", [1, 120, 460, 499, 500])
def test_a_text_that_fits_stays_in_one_piece(rag, size):
    assert rag._chunk_text("x" * size) == ["x" * size]


def test_neighbours_share_the_end_and_the_beginning(rag):
    first, second = rag._chunk_text(words(0, 200))[:2]

    assert first[-40:] in second[:50]


def test_splitting_ends_even_with_more_overlap_than_text(rag, monkeypatch):
    monkeypatch.setattr(rag.settings, "chunk_size", 100)
    monkeypatch.setattr(rag.settings, "chunk_overlap", 500)

    assert len(rag._chunk_text(words(0, 300))) < 50


def test_an_empty_text_has_no_pieces(rag):
    assert rag._chunk_text("") == []
    assert rag._chunk_text(" \n ") == []


def test_what_goes_in_can_be_found(rag):
    stored = rag.ingest_document(HEART, metadata={"source": "textbook"}, doc_id="heart")
    rag.ingest_document(COLD, doc_id="cold")

    answer = rag.query("severe chest pain", k=1)

    assert stored["chunks_created"] == 1
    assert answer["contexts"] == [HEART]
    assert answer["results"][0]["doc_id"] == "heart_0"
    assert answer["results"][0]["metadata"] == {
        "source": "textbook",
        "chunk_index": 0,
        "total_chunks": 1,
        "source_doc_id": "heart",
    }


async def test_the_answer_comes_with_its_sources(rag):
    rag.ingest_document(HEART, doc_id="heart")
    rag.ingest_document(COLD, doc_id="cold")
    prompts = []

    async def model(prompt):
        prompts.append(prompt)
        return "It can be a heart attack."

    answer = await rag.generate_with_context("What does severe chest pain mean?", model, k=1)

    assert answer["response"] == "It can be a heart attack."
    assert [source["doc_id"] for source in answer["sources"]] == ["heart_0"]
    assert HEART in prompts[0] and COLD not in prompts[0]
    assert "What does severe chest pain mean?" in prompts[0]


async def test_a_model_that_fails_is_reported(rag):
    async def model(prompt):
        raise ConnectionError("down")

    with pytest.raises(RAGError, match="Failed to generate response") as failure:
        await rag.generate_with_context("What does chest pain mean?", model)

    assert failure.value.details["error"] == "down"
