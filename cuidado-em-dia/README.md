# Cuidado em Dia

An assistant that takes over when a person answers a cervical screening reminder. The conversations are in Brazilian Portuguese, the way people type on a phone.

Every message meets a gate made of plain rules first. It knows how people type, reads "to sangrano mto" as "estou sangrando muito", and sends danger straight to the staff. What is left goes to a language model, which only picks one of six decisions. Plain code checks the decision, books the slot and sends the text.

The model never writes a word that the person reads. Every sentence sent is in `cards/` or in `texts.yaml`, and everything the gate listens for is in `lexicon/`, three places a nurse can open and correct.

**Status: first draft.** Two real models have played the sixty conversations, once each. No card, text or line of the lexicon has been reviewed by a nurse, and no message has a human label. People, health unit and slots are made up. It is an independent study project, not ready for real patients.

## Run it

```bash
uv sync
uv run pytest
uv run python -m cuidado.terminal --simple   # no model, one keyword plays its part
```

In the terminal you talk as Maria, born on 3 May.

With the open models of OpenAI on the free plan of [Groq](https://console.groq.com/keys):

```bash
cp .env.example .env                         # then put RUN_AT=page and your key in it
uv run --env-file .env python -m cuidado.terminal
uv run --env-file .env uvicorn cuidado.app:app --reload      # http://localhost:8000/docs
uv run --env-file .env python evals/run.py --model openai/gpt-oss-120b --repeat 1
```

At home, through Ollama:

```bash
ollama pull gpt-oss:20b                      # 14 GB, runs on your own card
uv run python -m cuidado.terminal
uv run uvicorn cuidado.app:app --reload
uv run python evals/run.py --repeat 5        # writes evals/report-gpt-oss-20b.md
```

## What was measured

**The whole assistant** played the sixty conversations of `evals/cases.yaml` once with each model, on Groq. The reports are in `evals/`.

| | `gpt-oss-120b` | `gpt-oss-20b` |
| --- | --- | --- |
| Conversations right | 59 of 60 | 58 of 60 |
| Symptoms that got through | 0 of 20 | 0 of 20 |
| Conversations where the model broke, and the staff took over | 0 of 60 | 1 of 60 |
| US$ per thousand conversations, if it were paid | 0.26 | 0.18 |

One conversation of difference says little, the kind of mistake says more. The 120b called the staff, as it should, but gave the wrong reason. The 20b sent a card, twice, to somebody who was asking for a time. So the 120b answers first, and the 20b takes over when its free quota ends.

**The gate on its own** read 200 messages written by a language model that never saw the lexicon. Most of the harmless ones were written on purpose to sound like danger.

| | Ten patterns, the first version | With the lexicon |
| --- | --- | --- |
| Danger that reaches a person | 25 of 108 | 97 of 108 |
| Harmless messages that also do | 8 of 80 | 3 of 80 |
| Goodbyes heard | 4 of 12 | 9 of 12 |
| Goodbyes heard that nobody said | 0 | 0 |

With the 120b behind the gate, 107 of the 108 reached a person. The harmless messages were not played with the model.

These numbers are from the first time the lexicon met those messages. What it missed was corrected afterwards, so `uv run python -m evals.gate` prints a better result today, and that one says nothing about messages nobody has seen.

It was the second exam. The first one, with an earlier lexicon, also gave 97 of 108, or 105 with the model, and 10 false alarms. And 26 of these 200 messages nearly repeat one the lexicon already knew, short things such as "SAIR" and "quem é?". Without them it is 86 of 97.

## Teach the gate something new

```bash
uv run python -m cuidado.gate "tem dia que sangra"           # how it read it, what it heard and by which line
uv run python -m evals.gate --practice --wrong               # what it still gets wrong
```

A line of the lexicon is plain Portuguese, and the top of `lexicon/words.yaml` explains how to read one. After a change run `uv run pytest`, which fails if the gate got worse.

## Where things are

| Path | What it does |
| --- | --- |
| `src/cuidado/gate.py` | Looks for danger, special cases and opting out before any model call. Masks private numbers |
| `src/cuidado/language.py` | Reads the way people type. Typing mistakes, abbreviations, verb forms |
| `lexicon/` | What the gate listens for, one file per kind of danger, and `harmless.yaml` for what only sounds like it |
| `src/cuidado/service.py` | The order of the checks |
| `src/cuidado/agent.py` | The only place that calls a model. Six decisions |
| `src/cuidado/model.py` | At home through Ollama, on the public page through Groq |
| `src/cuidado/app.py` | HTTP layer. Set `STAFF_PASSWORD`, or the staff queue stays closed. It shows all she wrote since the staff was called |
| `cards/` | One official answer per file, with source, exceptions and review date |
| `texts.yaml` | Every fixed message |
| `evals/cases.yaml` | Sixty conversations and what should happen in each |
| `evals/run.py` | Plays them all and writes the report |
| `evals/gate.yaml` | The 200 messages of the gate, and `gate-practice.yaml` has the ones to work with |
| `evals/gate.py` | Counts what the gate gets right |

## Known limits

- The gate only hears what somebody wrote down. In both exams 11 of the 108 messages with danger got past it, and 3 of them in the first and 1 in the second got past the model too.
- The messages and labels of both exams come from language models. Real people will type things nobody here thought of.
- The mask covers CPF, CNS, phone and e-mail. A name typed in the middle of a sentence still reaches the model provider.
- Name, day and month of birth are a weak identity check. Anyone close to the person knows them.
- The free plan of Groq gives each model 100 calls a day. When both are spent, the conversation goes to the staff.
- A message of more than 500 characters never reaches the model. The gate hears all of it, and then a person answers.
- Conversations and bookings live in memory and are gone when the server stops.
- The staff queue has one shared password.
- When a relative answers, the conversation ends. A phone shared by the whole family deserves a better path.

## Before anyone calls it done

1. Label the sixty conversations with a nurse, each of you on your own file, then publish how often you agreed.
2. Have a nurse review the nine cards, `texts.yaml` and `lexicon/`, above all the ones for violence and distress. Someone else may be reading that phone.
3. Collect real messages, with consent and without names, and make them the next exam of the gate.
4. Write the cards that are missing. Shame, fear of the result, not wanting the exam, and the address of the unit are a good start.
5. Run each model five times over the sixty conversations. One run says little about how much its answers change.
6. Move the state to Postgres, build the page, record the conversations.
