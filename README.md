# Cuidado em Dia

**Português** · [English](#in-english)

Quando a unidade de saúde avisa que o exame preventivo está atrasado, muita gente responde. Pergunta se dói, desconfia que é golpe, pede um horário de manhã, conta no meio da frase que está sangrando. O Cuidado em Dia é o assistente que conduz essa conversa em português do Brasil, do jeito que as pessoas digitam no celular.

Nele o modelo de linguagem lê e escolhe, e nunca escreve. Toda mensagem passa primeiro por um portão feito só de regras, que procura violência, sofrimento e sintoma e entrega o que encontra a uma pessoa da equipe. O resto vai para o modelo, que aponta uma entre seis decisões, e código comum confere, marca o horário e envia um texto que já estava pronto. Na dúvida, quem responde é gente.

O portão foi medido em duas provas, com mensagens que ele nunca tinha lido. Sozinho, fez chegar a uma pessoa 194 das 216 que precisavam chegar, e o modelo atrás dele pegou quase tudo o que sobrou.

> **Estado: primeiro rascunho.** As pessoas, a unidade, os horários e as mensagens são inventados, e nenhum profissional de saúde revisou o projeto. É um estudo independente e não está pronto para pacientes de verdade.

Para conversar com ele não é preciso chave nem modelo, só o Git e o [uv](https://docs.astral.sh/uv/). Você fala como Maria, nascida em 3 de maio, e uma palavra-chave faz o papel do modelo.

```bash
git clone https://github.com/SamoraDC/CuidadoEmDia.git
cd CuidadoEmDia/cuidado-em-dia
uv sync
uv run python -m cuidado.terminal --simple
```

| Pasta | O que é |
| --- | --- |
| [`cuidado-em-dia/`](cuidado-em-dia/README.md) | O projeto, com a explicação completa de como cada peça funciona, de como a pesquisa foi feita e de como refazer cada número |
| [`triador/`](triador/README.md) | O primeiro projeto deste repositório, um agente que estima a urgência de um caso pelos sintomas. Está pausado |

## In English

When a health unit writes to say that a cervical screening is overdue, many people answer. They ask if it hurts, they suspect a scam, they want a morning slot, and sometimes they mention in the middle of a sentence that they are bleeding. Cuidado em Dia, roughly "care, up to date", is the assistant that handles this conversation in Brazilian Portuguese, the way people type on a phone.

In it the language model reads and chooses, and never writes. Every message goes first through a gate made only of rules, which looks for violence, distress and symptoms and hands what it finds to a person on the staff. The rest goes to the model, which points to one of six decisions, and plain code checks it, books the slot and sends a text that was already written. When in doubt, a person answers.

The gate was measured in two exams, with messages it had never read. On its own it brought to a person 194 of the 216 that had to get there, and the model behind it caught almost all of the rest.

> **Status: first draft.** The people, the health unit, the slots and the messages are made up, and no health professional has reviewed the project. It is an independent study and is not ready for real patients.

The four commands above are enough to talk to it, with no key and no model. You talk as Maria, born on "3 de maio", and a keyword plays the part of the model.

| Folder | What it is |
| --- | --- |
| [`cuidado-em-dia/`](cuidado-em-dia/README.en.md) | The project, with the full explanation of how each piece works, how the research was done and how to redo each number |
| [`triador/`](triador/README.md) | The first project of this repository, an agent that estimates how urgent a case is from the symptoms. It is paused |

## Licença / License

MIT, em / in [`LICENSE`](LICENSE).
