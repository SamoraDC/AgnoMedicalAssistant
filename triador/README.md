# Triador

> **Status: paused.** This is the first project of the repository. The one in development is [Cuidado em Dia](../cuidado-em-dia/README.en.md), in the folder next to this one.

Somebody describes the symptoms, and a language model answers how urgent the case looks, why, and what to do next. That is the triage agent, the heart of the project. Two tools were written to serve it later, a search over medical texts and a reader of documents. Both work on their own, and neither is connected to it yet.

No health professional has reviewed it, nobody measured how often it is right, and here the model writes the advice itself. Use it to study, never to decide anything about somebody's health.

## What exists today

| Where | What it does | What is missing |
| --- | --- | --- |
| `src/agents/triador.py` | Takes the symptoms and, when known, the age, the gender, the history, how long and how strong. Returns one of four levels of urgency, the reasoning, the warning signs, the next steps and a confidence score, always in the same format | A test with real cases |
| `src/rag/` | Splits a text into pieces, keeps them in a DuckDB file and finds the ones closest to a question. It can also hand them to a model and ask for an answer | The agent does not use it |
| `src/ocr/` | Reads the text a PDF already has. When the pages are only pictures, it calls Tesseract | The agent does not use it |
| `src/api/app.py` | A FastAPI server with error handling and a health check at `/health` | Routes for triage, search and reading |
| `src/core/` | What every agent shares: the settings, the call to the model with up to three attempts and, when turned on, a record of each call in Langfuse | |
| `tests/` | Checks each of the pieces above, with a stand-in for the model | There is no login, audit trail or encryption, so the 20 tests about health privacy are only a list of what to write, and every run shows them as skipped |

The [`docs/`](docs/) folder is the plan of a much larger system, with several agents talking to each other. It was written before the code, and most of it was never built. When the two disagree, believe the code.

## How to run it

You need Git and [uv](https://docs.astral.sh/uv/), which takes care of the rest, Python included. The search uses PyTorch, so on Linux the installation takes about 6 GB of disk. The tests take about fifteen seconds and call no model.

```bash
git clone https://github.com/SamoraDC/CuidadoEmDia.git
cd CuidadoEmDia/triador
uv sync
uv run pytest
```

**Triage.** Create a key at [console.groq.com/keys](https://console.groq.com/keys), copy the example file and write the key in it, in `GROQ_API_KEY`. Git ignores the `.env`. The example runs two made-up cases, a likely heart attack and a cold.

```bash
cp config/.env.example .env
uv run python -m examples.basic_triage
```

**Search.** It needs no key. The first time, it downloads the embedding model, about 90 MB.

```bash
uv run python -m examples.rag_example
```

**Server.** The health check is at `http://localhost:8000/health` and the interactive documentation at `http://localhost:8000/api/docs`. Both need the `DEBUG=true` of the example file, because without it the server only answers to the domains written in `src/api/app.py`, which are placeholders.

```bash
uv run uvicorn src.api.app:app --reload
```

**Scanned documents.** They need Tesseract and Poppler, which uv does not install. On Ubuntu or Debian:

```bash
sudo apt-get install tesseract-ocr tesseract-ocr-por poppler-utils
```

## Usage examples

A triage, with the model written in `GROQ_MODEL`:

```python
import asyncio

from src.agents import TriadorAgent


async def main():
    async with TriadorAgent() as agent:
        result = await agent.process({
            "symptoms": "severe chest pain radiating to left arm",
            "age": 55,
            "symptom_duration": "30 minutes",
            "severity_rating": 9,
        })
    triage = result["triage_result"]
    print(triage["urgency_level"], triage["recommended_actions"])


asyncio.run(main())
```

A search:

```python
from src.rag import RAGPipeline

rag = RAGPipeline()
rag.ingest_document("The common cold usually goes away in 7 to 10 days.", doc_id="cold")
for found in rag.query("How long does a cold last?", k=3)["results"]:
    print(round(found["similarity_score"], 2), found["content"])
```

The text of a document:

```python
from src.ocr import OCRProcessor

report = OCRProcessor().process("report.pdf")
print(report.method, report.page_count, report.text)
```

## Settings

They come from the `.env`, and [`config/.env.example`](config/.env.example) lists them. A few belong to parts that were never built and change nothing today, such as the ones about login.

## Before a change goes in

GitHub runs the same three commands at every change in this folder.

```bash
uv run ruff check .
uv run mypy src
uv run pytest
```

## License

MIT, in [`LICENSE`](../LICENSE).
