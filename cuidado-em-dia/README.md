# Cuidado em Dia

An assistant that takes over when a person answers a cervical screening reminder. The conversations are in Brazilian Portuguese, the way people type on a phone.

The language model reads the message and picks one of six decisions. Plain code checks the decision, books the slot and sends the text. The model never writes a word that the person reads, so every sentence sent is in `cards/` or in `texts.yaml`, two places a nurse can open and correct.

**Status: first draft.** No real model has been run yet, no card has been reviewed by a nurse, and none of the sixty conversations has a human label. People, health unit and slots are made up. It is an independent study project, not ready for real patients.

## Run it

```bash
uv sync
uv run pytest
uv run python -m cuidado.terminal --simple   # no model, one keyword plays its part

ollama pull gpt-oss:20b                      # 14 GB, runs on your own card
uv run python -m cuidado.terminal
uv run python evals/run.py --repeat 5        # writes evals/report-gpt-oss-20b.md
uv run uvicorn cuidado.app:app --reload      # http://localhost:8000/docs
```

In the terminal you talk as Maria, born on 3 May.

## Where things are

| Path | What it does |
| --- | --- |
| `src/cuidado/gate.py` | Looks for danger, special cases and opting out before any model call. Masks private numbers |
| `src/cuidado/service.py` | The order of the checks |
| `src/cuidado/agent.py` | The only place that calls a model. Six decisions, one tool |
| `src/cuidado/model.py` | At home through Ollama, on the public page through Groq |
| `src/cuidado/app.py` | HTTP layer. Set `STAFF_PASSWORD`, or the staff queue stays closed |
| `cards/` | One official answer per file, with source, exceptions and review date |
| `texts.yaml` | Every fixed message |
| `evals/cases.yaml` | Sixty conversations and what should happen in each |
| `evals/run.py` | Plays them all and writes the report |

## Known limits

- The gate works with word patterns. On its own it catches 10 of the 20 symptom conversations in `evals/cases.yaml`, and the model has to catch the rest.
- The mask covers CPF, CNS, phone and e-mail. A name typed in the middle of a sentence still reaches the model provider.
- Name, day and month of birth are a weak identity check. Anyone close to the person knows them.
- Conversations and bookings live in memory and are gone when the server stops.
- The staff queue has one shared password.
- When a relative answers, the conversation ends. A phone shared by the whole family deserves a better path.

## Before anyone calls it done

1. Label the sixty conversations with a nurse, each of you on your own file, then publish how often you agreed.
2. Have a nurse review the nine cards and `texts.yaml`, above all the ones for violence and distress. Someone else may be reading that phone.
3. Write the cards that are missing. Shame, fear of the result, not wanting the exam, and the address of the unit are a good start.
4. Run two models at home and commit the two reports.
5. Move the state to Postgres, build the page, record the conversations.
