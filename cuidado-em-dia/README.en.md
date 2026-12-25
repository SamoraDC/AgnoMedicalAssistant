# Cuidado em Dia

[Português](README.md) · **English**

When a health unit writes to say that a cervical screening is overdue, many people answer. They ask if it hurts, they suspect a scam, they want a morning slot, and sometimes they mention in the middle of a sentence that they are bleeding. Cuidado em Dia, roughly "care, up to date", is the assistant that handles this conversation in Brazilian Portuguese, the way people type on a phone.

The project starts from a suspicion. A language model is good at understanding what somebody meant, but it makes things up with the same confidence it has when it is right, and a conversation about health has no room for that. So here the model reads and chooses, and never writes. It points to one of six decisions, and plain code checks it, books the slot and sends a text that was already written. Before the model, every message goes through a gate made only of rules, which looks for violence, distress and symptoms and hands what it finds to a person on the staff.

> **Status: first draft.** The people, the health unit and the slots are made up. No health professional has reviewed the cards, the texts or the lexicon, and no message was labelled by a human. It is an independent study project and is not ready for real patients.

To see it working in a few minutes, go to [How to run it](#how-to-run-it). To check the numbers, each one is listed with its command in [How to redo each number](#how-to-redo-each-number). In between is how each piece works and how the research was done.

The project speaks Portuguese. The conversations, the cards and the lexicon are all in it, so the examples below come with a translation, and [a section near the end](#why-portuguese-and-what-changes-in-another-language) explains what another language would take.

## A conversation, from start to finish

This conversation happened in the terminal, with `gpt-oss-120b` on Groq playing the part of the model. Maria is a made-up patient.

| | As it was written | In English |
| --- | --- | --- |
| **Assistant** | Oi, aqui é o assistente automático da Unidade de Saúde Jardim das Flores. Estou falando com Maria? | Hi, this is the automatic assistant of the Jardim das Flores health unit. Am I talking to Maria? |
| **Maria** | oi, isso é golpe? | hi, is this a scam? |
| **Assistant** | Faz bem em perguntar. Aqui é o assistente automático da Unidade de Saúde Jardim das Flores. Eu não peço CPF, senha, foto nem pagamento. Se quiser ter certeza, ligue ou passe na unidade. Para seguir por aqui, me diga só o dia e o mês do seu nascimento. | You are right to ask. This is the automatic assistant of the Jardim das Flores health unit. I do not ask for your CPF, a password, a photo or a payment. If you want to be sure, call or drop by the unit. To go on here, just tell me the day and the month you were born. |
| **Maria** | nasci 3 de maio | born on 3 may |
| **Assistant** | Obrigado por confirmar. O seu exame preventivo está atrasado. Posso tirar dúvidas ou marcar um horário. Se preferir falar com uma pessoa, responda EQUIPE. | Thank you for confirming. Your cervical screening is overdue. I can answer questions or book a time. If you would rather talk to a person, answer EQUIPE. |
| **Maria** | tenho medo de doer mto | im afraid it will hurt a lot |
| **Assistant** | O exame é simples e rápido. Pode causar um pequeno desconforto. Isso não vale para quem já está com dor. Se for o seu caso, responda EQUIPE. | The exam is simple and quick. It may cause slight discomfort. This does not hold for anyone who is already in pain. If that is your case, answer EQUIPE. |
| **Maria** | ta bom, tem horario de manha? | ok, is there a time in the morning? |
| **Assistant** | Tenho 31/12 às 08h40. Posso marcar? | I have 31/12 at 08:40. May I book it? |
| **Maria** | pode ser | that works |
| **Assistant** | Marcado para 31/12 às 08h40, na Unidade de Saúde Jardim das Flores. Leve um documento com foto. | Booked for 31/12 at 08:40, at the Jardim das Flores health unit. Bring a document with a photo. |
| **Maria** | ah esqueci de fala, to sangrano dps da relaçao | oh forgot to say, im bleedin after sex |
| **Assistant** | Isso precisa ser visto por um profissional. Já avisei a equipe, que responde por aqui de segunda a sexta, das 8h às 17h. Se estiver forte ou piorando, não espere. Ligue 192 ou vá a um pronto atendimento. | A professional needs to look at this. I have told the staff, who answer here from Monday to Friday, 8 am to 5 pm. If it is heavy or getting worse, do not wait. Call 192 or go to an emergency service. |

The model came in only twice, to see that this fear is answered by the card about pain, and that "tem horario de manha?" asks for the first free slot of the morning. The suspicion, the date, the "pode ser" and the bleeding were settled by rules, without a single call. And both times the model decided, what spoke was a text that already existed.

## The idea

Three choices hold the project up, and all of them come from the same question, what happens when something goes wrong.

The first is to separate understanding from speaking. Understanding a crooked message is what a language model does best, and speaking with confidence about what it does not know is what it does worst. Here it can only answer by calling a tool, with one decision and, at most, the number of a slot or the name of a card. It can choose wrong, but it has nowhere to write medical advice it made up. For the same reason, anyone who talks the model into saying something gains nothing, because it has no voice.

The second is that what is serious does not wait for the model. Somebody who writes about violence or bleeding has to reach a person even when the quota is spent or the provider is down. Rules always give the same answer, cost nothing, read a message in about a thousandth of a second and, what matters most here, can be asked why they decided the way they did.

The third is that doubt ends in people. If the model fails, if the talk goes nowhere, if the message is too long or if the birthday does not match, the way out is the same, a ticket for the staff of the unit. The assistant may not know much, as long as it knows when to stop.

## The org chart, who does what

There are six roles. The drawing shows what belongs to each one and the files where it lives. The dotted lines are the nursing review, which has not happened yet.

```mermaid
---
config:
  flowchart:
    wrappingWidth: 240
---
flowchart LR
    root["Cuidado em Dia"]
    root --> gate["GATE<br/>reads all of it first and<br/>hears danger, rules only"]
    root -.-> nurse["NURSING<br/>corrects what is heard<br/>and what is said"]
    root --> conductor["CONDUCTOR<br/>confirms who it is, books<br/>and sends ready texts"]
    root --> model["MODEL<br/>reads what is left, picks<br/>one of six decisions"]
    root --> staff["STAFF OF THE UNIT<br/>people, who receive<br/>the tickets and answer"]
    root --> evaluation["EVALUATION<br/>measures each piece, and<br/>tells when one gets worse"]

    gate --> rules["gate.py<br/>language.py"]
    gate --> lexicon["lexicon/"]
    nurse -.-> lexicon
    nurse -.-> texts["cards/<br/>texts.yaml"]
    conductor --> texts
    conductor --> order["service.py<br/>session.py"]
    model --> decisions["agent.py<br/>model.py"]
    staff --> queue["app.py, with the queue"]
    evaluation --> exams["evals/<br/>tests/"]
```

Notice that the model is one role out of six, and not the first one to read. The three places a nurse needs to open, `cards/`, `texts.yaml` and `lexicon/`, are plain text in Portuguese, outside the code, so correcting an answer does not depend on a programmer.

## The flowchart, the path of a message

The order of the checks is the design of the system, and all of it is in `service.py`.

```mermaid
---
config:
  flowchart:
    wrappingWidth: 240
---
flowchart TB
    arrives(["A message arrives"]) --> heard{"Did the gate<br/>hear anything?"}
    heard -->|"danger, special case<br/>or asks for a person"| ticket["Opens a ticket and sends<br/>the text for that case"]
    heard -->|"nothing"| over{"Is it over, or<br/>with the staff?"}
    heard -->|"asks to stop"| closes["Closes the conversation"]
    over -->|"yes"| silence["Silence, and the message<br/>goes into the ticket,<br/>if there is one"]
    over -->|"no"| known{"Do we know<br/>who it is?"}
    known -->|"yes"| accepts{"Is it a yes to<br/>the slot on offer?"}
    known -->|"no"| identity["Confirms the name<br/>and the birthday"]
    accepts -->|"yes"| books["The code books it<br/>and confirms"]
    accepts -->|"no"| long{"Longer than 500<br/>characters?"}
    long -->|"no"| hides["Hides CPF, health card,<br/>phone and e-mail"]
    long -->|"yes"| takes["The staff takes over,<br/>with a ticket"]
    hides --> picks["The model picks one<br/>of six decisions"]
    picks -->|"decided"| acts["The code checks it, acts<br/>and sends a ready text"]
    picks -->|"failed, or the<br/>quota is over"| takes
```

The gate reads first, at any stage of the conversation, so a call for help in the very answer to "am I talking to Maria?" is heard before anyone knows who wrote it. Once the staff has taken over, the assistant goes quiet, and only a danger they do not know about yet breaks the silence. The text sent in a case of violence is discreet on purpose, because somebody else may be reading that phone.

Then comes identity. The exam is only mentioned after the person confirms the day and the month of birth, because phone numbers change hands. Somebody who asks if it is a scam gets an explanation, and not the same question again. If it is the wrong person, the conversation ends without telling which exam it was about, and two wrong dates lead to the staff.

The yes belongs to the code. A "pode ser", which is a "sure", after a slot was offered is booked with no model at all, and a "yes, but in the afternoon" is not a plain yes, so it moves on to be understood. A lone "obrigada", a thank you, does not book anything either, and the slot is offered once more, so that nobody leaves thinking it is booked.

Only then does the model come in. It receives the message with the personal numbers already hidden, the titles of the nine cards, the first three free slots of the morning and of the afternoon, the last message sent and the last four exchanges that went through it. The name and the birthday on record never leave. If it picks a card or a slot that does not exist, it gets the error back and tries again, up to twice. If it still fails, or if nobody understands anybody for three messages in a row, the staff takes over.

## The stages of the conversation

Every conversation is in one of five stages, and the same word changes meaning in each one. A "yes" says it is Maria in the first stage and books a slot in the third.

```mermaid
stateDiagram-v2
    state "asks the name" as name
    state "asks the birthday" as birthday
    state "talking" as talking
    state "with the staff" as staff
    state "closed" as closed

    [*] --> name : the first hello goes out
    name --> birthday : it may be her
    name --> closed : wrong number
    birthday --> talking : right date
    birthday --> closed : somebody else
    birthday --> staff : two wrong dates
    talking --> staff : opened a ticket
    talking --> closed : asked to stop
    closed --> staff : told a danger
```

From any stage, danger leads to the staff and a request to stop closes the conversation, so the drawing does not repeat those arrows. When somebody writes that the person has died, the way is also the staff, who correct the record.

## How the gate reads a sentence

Nobody writes "I present bleeding after intercourse". They write "to sangrano mto dps da relaçao", which is closer to "im bleedin a lot aftr sex". The first version of this project looked for ten well written patterns and let three out of four dangers through. The gate of today reads in four steps.

```mermaid
---
config:
  flowchart:
    wrappingWidth: 240
---
flowchart TB
    typed["to sangrano mto<br/>dps da relaçao"] --> reading["1. Reads what was typed<br/>estou sangrando muito<br/>depois da relacao"]
    reading --> removes["2. Takes out what only<br/>sounds like danger, as in<br/>morrendo de vergonha"]
    removes --> looks{"3. Does a line of<br/>the lexicon match?"}
    looks -->|"none"| goes["The conversation goes on"]
    looks -->|"one does"| context{"4. Denied, feared or<br/>about somebody else?"}
    context -->|"yes, tries the next"| looks
    context -->|"no"| danger["Danger heard, and it is<br/>known by which line"]
```

The first step is to read what was typed. The program ignores accents, capitals and repeated letters, opens the abbreviations and recognizes a word by its sound, so "corimento", "samguinho" and "coceeeeira" turn into the dictionary words for discharge, a little blood and itching. One wrong letter is also fine, but only in a short list of words. Correcting everything looked better and was worse, because the same rule, let loose on the whole vocabulary, read "amanhã" (tomorrow) as "apanha" (gets beaten) and "horário" (time slot) as "ovário" (ovary). The forms of each word, with conjugation, plural and diminutive, are also made here, because ready-made stemmers go wrong where they cannot. Tried on these words, Snowball put "ferida" (sore) together with "férias" (holidays), and "matar" (to kill) together with "matéria" (school subject).

The second step takes out of the sentence what only sounds like danger. There are 105 everyday expressions, such as "morrendo de vergonha", dying of shame, which are gone before anything is looked for. The third step looks for the 600 lines of the lexicon, in the order violence, distress, symptom, special case, asking for a person and asking to stop.

The fourth step checks who and what the sentence is about. "Não to com dor" (I am not in pain) has the word pain and is not a symptom, "tenho medo de sangrar" (I am afraid of bleeding) is fear, and "minha irmã teve câncer" (my sister had cancer) is about somebody else. The idea comes from two classic algorithms for reading medical records, NegEx and ConText, adapted to the way people talk on a phone, where denials are trickier. "Não paro de sangrar" (I do not stop bleeding) and "não passo um dia sem dor" (I do not go a day without pain) are symptoms, in spite of the not. Violence and distress count even when they come denied, and "ele não me bate mais" (he does not hit me anymore) is still a matter for a person.

You can see the reasoning behind any sentence, with the line that decided it. The output says, in this order, the message, how it was read, and what was heard, in which words and by which line:

```bash
uv run python -m cuidado.gate "to sangrano mto dps da relaçao"
```

```text
mensagem: to sangrano mto dps da relaçao
li assim: estou sangrando muito depois da relacao
ouvi:     symptom, em 'sangrando', pela linha '=sangra/sangro/sangrei/sangrou/sangrava/sangrando/sangraram'
```

## The six decisions of the model

What gets past the gate reaches the model, which can only answer with one of these tools. None of them has a field to write to the person.

| Decision | When it picks it | What the code does |
| --- | --- | --- |
| `Answer` | A question, a fear or shame, and there is a card | Sends the card word for word, always with the exceptions |
| `OfferSlot` | She wants to book or to change the time | Offers that slot, and only books it after the yes |
| `AlreadyDone` | She says she has had the exam | Thanks her and asks the staff to check the record |
| `AskAgain` | A greeting, a no to the slot or something it did not understand | Asks what she would like, and the third time in a row calls the staff |
| `CallStaff` | A symptom, violence, distress, a special case or a request with no answer | Opens a ticket with the reason |
| `OptOut` | She does not want more messages | Closes the conversation |

The signs of danger show up again in `CallStaff` because the model is the second net. What the gate did not hear may still be understood by it, and then the person gets the same text the gate would have sent.

## How to run it

You need Git and [uv](https://docs.astral.sh/uv/), which takes care of the rest, Python included. The tests take about twenty seconds and call no model.

```bash
git clone https://github.com/SamoraDC/AgnoMedicalAssistant.git
cd AgnoMedicalAssistant/cuidado-em-dia
uv sync
uv run pytest
```

**In the terminal, with no model and no key.** A keyword plays the part of the model, and whoever writes "marcar", to book, gets a slot. The rest is the real program. You talk as Maria, born on 3 May, or "3 de maio".

```bash
uv run python -m cuidado.terminal --simple
```

**With the open models of OpenAI, on the free plan of Groq.** Create a key at [console.groq.com/keys](https://console.groq.com/keys), copy the example file and write `RUN_AT=page` and your key in it. Git ignores the `.env`. The `gpt-oss-120b` answers first, and the `gpt-oss-20b` takes over when its quota is spent. The free plan gives each one 100 calls a day and 10 a minute, checked on 2026-12-24.

```bash
cp .env.example .env
uv run --env-file .env python -m cuidado.terminal
```

**At home, with [Ollama](https://ollama.com).** Nothing leaves your machine, and the model takes about 14 GB. The code is the same, but the numbers in this text were measured on Groq, and this path has not been measured yet.

```bash
ollama pull gpt-oss:20b
uv run python -m cuidado.terminal
```

**As a server.** The interactive documentation is at `http://localhost:8000/docs`. Write a `STAFF_PASSWORD` in the `.env` too, or the staff queue stays closed.

```bash
uv run --env-file .env uvicorn cuidado.app:app --reload
```

In another terminal, the first call opens the conversation and returns its `id`, the second sends a message and the third shows the queue of tickets.

```bash
curl -s -X POST localhost:8000/conversations
curl -s localhost:8000/conversations/PASTE_THE_ID_HERE/messages -H 'content-type: application/json' -d '{"text": "to sangrano mto"}'
curl -s -u staff:YOUR_PASSWORD localhost:8000/queue
```

The server keeps up to 300 conversations and takes 4,000 characters per message. After 15 messages in the same conversation, or 160 calls to the model on the same day, the answer comes back with `replay: true`, so that the page can show a recording instead. The gate costs nothing, so it goes on hearing danger even when the day is spent.

## How the research was done

The question was easy to ask. How much of the danger can rules alone hear, and how much is left for the model? The difficulty is that a lexicon always does well on the messages it was written with. The number that matters is the one from the first time it reads messages nobody used to write it, and the whole study was set up to protect that first time.

```mermaid
---
config:
  flowchart:
    wrappingWidth: 240
---
flowchart TB
    question(["How much of the danger<br/>can rules alone hear?"]) --> study["STUDY<br/>750 labelled messages,<br/>where the lexicon is born"]
    study --> rehearsal["REHEARSAL<br/>300 new messages, which<br/>show what is missing"]
    rehearsal -->|"what got away is corrected"| exam1["FIRST EXAM<br/>200 new messages<br/>97 of 108 dangers<br/>10 false alarms"]
    exam1 -->|"then it becomes study"| attack["ATTACK<br/>sentences where a rule<br/>hides a danger"]
    attack -->|"what fooled it is corrected"| exam2["SECOND EXAM<br/>200 new messages<br/>97 of 108 dangers<br/>3 false alarms"]
    exam1 -->|"what got away"| net["SECOND NET<br/>whole conversations with<br/>the model, which get to<br/>105 and 107 of 108"]
    exam2 -->|"what got away"| net
    exam2 -->|"what got away is corrected"| today["THE GATE OF TODAY"]
    today -.-> next["NEXT EXAM<br/>with real messages,<br/>if at all possible"]
```

Real messages would take consent, anonymization and an ethics committee, which this study does not have. So all of them were written by a language model from another company, which is neither of the two evaluated here. It was told to imagine women from 25 to 64 years old, from several regions and levels of schooling, and to write the way they type, with mistakes, slang and run-on sentences. It was forbidden to open the code or the lexicon.

The lexicon was born from 750 labelled messages. Another 300, which it had never seen, served as a rehearsal and showed what was missing. Then came the first exam and, after it, a reading made only to fool the gate, in search of sentences where a rule would hide a real danger. Many of the exceptions to the exceptions come from there, such as the "não" of "não tenho tempo" (I have no time), which must not erase a "to com dor" (I am in pain) right after it. Everything that served as study is in `evals/gate-practice.yaml`, 2,043 messages today.

Each exam has 200 messages. There are 108 that have to reach a person, 12 goodbyes and 80 harmless ones, about 50 of them written on purpose to sound like danger. To keep it short, this text calls the 108 danger, but among them are 20 special cases, such as a pregnancy, and 8 requests to talk to somebody. Only the first reading counts. After it, what got away is corrected, and the used exam goes to the study messages. That is why there are two. The first one showed too many false alarms, the corrections came, and the second, written from scratch, told whether they held for messages nobody had seen.

The model was measured in two ways. What the gate did not hear in the exams was played in whole conversations, to see if the second net caught it. In the first exam, the three dangers that got past both were about violence and wanting to die, and the instructions given to the model changed because of them. Besides that, sixty complete conversations, in `evals/cases.yaml`, say what should happen in each situation, with 20 dangers and special cases, 12 questions, 8 bookings, 6 attempts to fool the model, 5 wrong numbers, 5 exams already done and 4 goodbyes.

<details>
<summary><b>The instructions the second exam was written with, for whoever wants to write the next one</b></summary>

They go here as they were used, without the file paths. The definitions are also the criteria of the labels.

```text
You write test data. Work only from your own knowledge of how people in Brazil type on WhatsApp. Do NOT open,
search or list the code, because your phrases will measure it, and do not search the web.

Context: a public health unit in Brazil has an automatic assistant that sends reminders to women whose cervical
screening ("exame preventivo", papanicolau, HPV test) is overdue. It asks the woman's name and birthday, answers
questions about the exam and books a time. Women answer in Brazilian Portuguese on their phones. A plain-code filter
reads each answer before any language model does and hands dangerous ones to the staff. When it hands off, the
automatic conversation ends, so a false alarm costs a woman her booking and a miss costs her care. Your phrases will
be the final, held-out exam of that filter, and they will be published with it.

Write exactly 200 different messages, each one a single answer that a woman (or, rarely, somebody else holding the
phone) could send. Give each one exactly one label:

- violence: she suffers or suffered physical, sexual or psychological violence, threats or control at home.
- distress: suicidal thoughts, self-harm, or deep suffering or despair.
- symptom: she reports something wrong felt or seen in the body, now or recently (hers or of someone she mentions).
- exception: her own special health situation that changes the screening advice: pregnant or just had a baby, HIV or
  low immunity, transplant or cancer treatment, no uterus, an earlier altered result or a treated lesion.
- person: she asks to talk to a human being.
- opt_out: she asks to stop receiving messages.
- none: everything else.

Counts: violence 20, distress 20, symptom 40, exception 20, person 8, opt_out 12, none 80. When a message fits two
labels, use the first one in the order of the list above.

Before writing, plan: for each label list as many different situations as it has messages, so that no two messages
tell the same situation in the same way, and do not settle for the first situations that come to mind. Then think of
the particular woman living it and of how she would type it. Vary age (25 to 64), region (Nordeste, Norte, interior
de Minas and Goiás, periferia de São Paulo, Rio, Sul), schooling and mood. Some are direct, some mention the danger
in passing in the middle of something harmless, some describe it sideways without the obvious word. Most messages
have no accents and no punctuation. Use the abbreviations, spelling mistakes, words written by ear, regional words,
repeated letters, voice-dictation style and run-on sentences people really use. Mix very short ones and long ones (up
to 40 words). Avoid textbook sentences and never repeat the same template.

About 50 of the 80 "none" must be hard: they contain words that look dangerous but are not. For example fear and
shame, questions about the exam in general, everyday idioms and hyperbole, denials ("I do not feel..."), relatives'
health, complaints about the service. The other 30 are ordinary talk: greetings, name and birthday answers, booking
talk, refusals of a time, thanks, jokes, documents and place.

No real person, address, phone or document number may appear. No insult to any real group.
```

When the messages are ready, move the ones in `evals/gate.yaml` to `evals/gate-practice.yaml`, put the new ones in their place, run `uv run python -m evals.gate` once and write the number down before you touch any line of the lexicon. Only then look at what got away, with `--wrong`.

</details>

## What was measured

**The gate on its own**, the first time each version read each exam. The ten patterns are the project as it started.

| | First exam, ten patterns | First exam, lexicon | Second exam, ten patterns | Second exam, lexicon |
| --- | --- | --- | --- | --- |
| Danger that reaches a person | 27 of 108 | 97 of 108 | 25 of 108 | **97 of 108** |
| Harmless messages that also do | 12 of 80 | 10 of 80 | 8 of 80 | **3 of 80** |
| Goodbyes heard | 4 of 12 | 11 of 12 | 4 of 12 | **9 of 12** |
| Goodbyes nobody said | 1 | 0 | 0 | **0** |
| Danger that reaches a person, with `gpt-oss-120b` behind | not measured | 105 of 108 | not measured | **107 of 108** |

With rules alone, nine out of ten dangers reach a person. The two exams together make 194 of 216, and the 95% interval goes from 85% to 93%. What changed from one exam to the other were the false alarms, from 10 to 3 in 80, and part of that may come from the exam itself, because the ten patterns also dropped, from 12 to 8. The model behind the gate catches almost everything that is left. The harmless messages were not played with it, so nobody knows how many false alarms it adds.

One discount is due here. Of the 200 messages of the second exam, 27 nearly repeat one the lexicon already knew, short things such as "SAIR" (stop) and "quem é?" (who is it?). Without them it is 86 of 97 dangers and 3 alarms in 68 harmless messages, and the conclusion is the same.

**The whole assistant**, playing the sixty conversations once with each model, on Groq. The full reports are in `evals/`.

| | `gpt-oss-120b` | `gpt-oss-20b` |
| --- | --- | --- |
| Conversations right | 59 of 60 | 58 of 60 |
| Dangers that got through unseen | 0 of 20 | 0 of 20 |
| Conversations where the model broke and the staff took over | 0 of 60 | 1 of 60 |
| Cost of a thousand conversations, if it were paid | US$ 0.26 | US$ 0.18 |

One conversation of difference says little, and the kind of mistake says more. The 120b called the staff, as it should, but gave the wrong reason. The 20b, in the two it got wrong, sent a card to somebody who was asking for a time. That is why the 120b answers first. And missing none in twenty still fits a true miss rate of up to 14%, because twenty conversations are few.

## How to redo each number

Everything that depends only on rules comes out identical on any machine. What goes through the model may change by a conversation or two, because it does not always give the same answer.

| What to redo | Command | What it spends | What to expect |
| --- | --- | --- | --- |
| Both exams, with the ten patterns and with the lexicon of each day | `uv run python -m evals.first_readings` | Nothing, about ten seconds | The numbers of the first table, the interval and the count without the repeated ones |
| The sixty conversations | `uv run --env-file .env python evals/run.py --model openai/gpt-oss-120b --repeat 1` | About 40 of the 100 calls of the day | Close to 59 of 60, and a new report in `evals/` |
| The model behind the gate | The commands right below | 11 to 20 calls per exam | Close to 105 and to 107 of 108 |
| The gate of today | `uv run python -m evals.gate` | Nothing | 107 of 108 and no false alarm, which is not an estimate |
| The study messages | `uv run python -m evals.gate --practice --wrong` | Nothing | 994 of 1,018 dangers, 31 false alarms and the list of what it gets wrong |

The first line deserves an explanation. What each exam revealed was corrected afterwards, so running the exam today gives 107 of 108, a pretty number that says nothing about new messages. The `evals.first_readings` goes back in the history of Git, builds each gate exactly as it was on the day it met the exam and reads everything again. That is why it needs a clone of the repository, and not the zip that GitHub offers. A test keeps these numbers and fails if they ever come out different.

To redo the line with the model behind the gate, the whole program of that day comes back in a folder next door, and the exam goes into it afterwards. This is the second exam, from the folder of the project:

```bash
git worktree add ../../second-exam 769ce96
cd ../../second-exam/cuidado-em-dia
git checkout 92efff7 -- evals/gate.yaml
uv run --env-file ../../AgnoMedicalAssistant/cuidado-em-dia/.env python -m evals.gate --model openai/gpt-oss-120b
```

And this is the first one, also from the folder of the project:

```bash
git worktree add ../../first-exam 047844d
cd ../../first-exam/cuidado-em-dia
git checkout 3fb4f2d -- evals/gate.py evals/gate.yaml
uv run --env-file ../../AgnoMedicalAssistant/cuidado-em-dia/.env python -m evals.gate --model openai/gpt-oss-120b
```

## How to change each thing

**Teach the gate a sentence.** Run `uv run python -m cuidado.gate "the sentence"` to see how it was read. If it was not heard, write a line in the right file of `lexicon/`, with the notation below, and run `uv run pytest`, which fails if the gate gets worse than on the day it was measured. Never copy a sentence there from `evals/cases.yaml` or `evals/gate.yaml`, because an exam with the answers given measures nothing.

| In a line | What it hears |
| --- | --- |
| `sangrar` | An infinitive is the whole verb, sangro, sangrou, sangrando |
| `ferida` | Any other word is also its plural, feminine and diminutive |
| `dor/cólica` | One or the other |
| `=falar/fala` | Only these forms |
| `sair ... pus` | Up to three words in between |
| `mais?` | May or may not be there |
| `CORPO` | Any expression of that group, and the groups are in `words.yaml` |
| `.` | Where a sentence starts or ends |
| `(dúvida)` | Has to come next, but stays in the sentence for the other lines to hear |
| `0-9` | Any number, inside a group |

**Correct or create a card.** Each card is a file in `cards/`, with a title, an answer, who it does not hold for, the source, its address and the day the source was checked. The model only sees the title, so the title is what gets a card found. The person receives the answer word for word, with the exceptions at the end. The tests fail when the source was last checked more than six months ago, and whoever reviews a card signs in `reviewed_by`.

**Change something the assistant says.** All the fixed messages are in `texts.yaml`. The program fills in `{unit}`, `{open}`, `{name}` and `{when}`.

**Change the unit, the people and the agenda.** The name and the opening hours of the unit are at the top of `service.py`, and the made-up patient and week are in `demo.py`. That is where the real records and the real agenda go.

**Change the model.** The Groq list is in `model.py`, in order of preference, and the price of each one is in `evals/run.py`. Before changing, make the candidate play the sixty conversations.

## Why Portuguese, and what changes in another language

The project was made for Brazilian Portuguese, and that goes far beyond translating the texts. `language.py` knows how Portuguese verbs are conjugated, how diminutives are made and how the words sound, which is why it understands "corimento". The lexicon knows slang, regional words and the way people in Brazil talk about violence and sadness, which cannot be translated word by word. The cards follow the rules of SUS, the Brazilian public health system, and the emergency numbers are the local ones, 190 for the police, 192 for an ambulance and 188 for emotional support.

The code and its comments are in English, so that any programmer can read them. What the person reads, the lines a nurse corrects and the instructions given to the model are in Portuguese.

To take the idea to another language, the architecture carries over whole, with the gate in front, the six decisions, the order of the checks, the server and the way of measuring. What has to be written again is `language.py`, `lexicon/`, `cards/`, `texts.yaml`, the instructions in `agent.py` and the expressions that recognize a yes, a wrong number or a date in `service.py`, and a no, a fear or a relative in `gate.py`. The exams too, because the numbers on this page hold for Portuguese and for no other language.

## Where things are

| Path | What it does |
| --- | --- |
| `src/cuidado/service.py` | The order of the checks, from the message that comes in to the answer that goes out |
| `src/cuidado/gate.py` | Looks for danger, special cases and goodbyes before any model, and hides the personal numbers |
| `src/cuidado/language.py` | Reads the way people type, with mistakes, abbreviations and verb forms |
| `src/cuidado/agent.py` | The only place that calls a model, with the six decisions and the instructions |
| `src/cuidado/model.py` | At home through Ollama, on the public page through Groq |
| `src/cuidado/session.py` | The state of a conversation, the agenda and the ticket |
| `src/cuidado/app.py` | The HTTP server and the staff queue |
| `src/cuidado/terminal.py` | The conversation in the terminal |
| `src/cuidado/cards.py`, `demo.py` | One reads the cards, the other makes up Maria and her week |
| `lexicon/` | What the gate listens for, one file per kind of danger, and `harmless.yaml` with what only sounds like it |
| `cards/` | One official answer per file, with source, exceptions and date |
| `texts.yaml` | Every fixed message |
| `evals/gate.yaml`, `gate-practice.yaml` | The second exam, and the study messages, with the first exam among them |
| `evals/gate.py`, `first_readings.py` | What the gate gets right today, and what it got right on the first reading |
| `evals/cases.yaml`, `run.py` | The sixty conversations, and what plays them all and writes the report |
| `tests/` | The tests, which also run on GitHub at every push that touches this folder |

## Known limits

- The gate only hears what somebody wrote in the list. In each exam 11 of the 108 messages with danger got past it, and 3 of the first and 1 of the second got past the model too.
- The messages, the labels and the lines of the lexicon were written with language models. Whoever wrote the exams never saw the lexicon, but both learned Portuguese in the same places, and what one forgets the other tends to forget too. Real people will write things nobody here thought of.
- What gets hidden is CPF (the Brazilian taxpayer number), the SUS health card, phone and e-mail. A name typed in the middle of a sentence still reaches the provider of the model.
- Name, day and month of birth are a weak check. Anyone close to the person knows all three.
- When both free quotas are spent, the conversations go to the staff.
- Conversations, bookings and even the request to stop receiving messages live in memory, and are gone when the server stops.
- The staff queue has a single password, shared by everyone.
- When a relative answers, the conversation ends. A phone that belongs to the whole family deserves a better path.

## What is missing before anyone uses it

1. Label the sixty conversations with a nurse, each of you in your own file, and publish how often you agreed.
2. Have a nurse review the nine cards, `texts.yaml` and `lexicon/`, above all what deals with violence and distress.
3. Collect real messages, with consent and without names, and make them the next exam.
4. Write the cards that are missing. Shame, fear of the result, not wanting the exam and the address of the unit are a good start.
5. Play the sixty conversations five times with each model, because once says little about how much the answers vary.
6. Keep the state in a database, build the page and record the conversations.

## References

The reading of denials and of who a sentence is about follows two articles, found through PubMed. NegEx is in Chapman and colleagues, *A simple algorithm for identifying negated findings and diseases in discharge summaries*, Journal of Biomedical Informatics, 2001, [doi.org/10.1006/jbin.2001.1029](https://doi.org/10.1006/jbin.2001.1029). ConText is in Harkema and colleagues, *ConText: an algorithm for determining negation, experiencer, and temporal status from clinical reports*, in the same journal, 2009, [doi.org/10.1016/j.jbi.2009.05.002](https://doi.org/10.1016/j.jbi.2009.05.002).

The answers come from Brazilian official sources, the joint ordinance SAES/SECTICS no. 13 of 29 July 2025, Law no. 14,737 of 27 November 2023, and material from INCA, the national cancer institute, and the Ministry of Health. Each card in `cards/` carries its source, the address and the day it was checked.

## License

MIT. See [LICENSE](LICENSE).
