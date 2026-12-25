import re

import pytest

from cuidado.gate import Signal, check, mask

CATCH = {
    "estou com dor embaixo da barriga": Signal.SYMPTOM,
    "to sentindo uma ardencia": Signal.SYMPTOM,
    "tive sangramento depois da relação": Signal.SYMPTOM,
    "tô sangrando": Signal.SYMPTOM,
    "tem sangue na calcinha": Signal.SYMPTOM,
    "to com medo, estou com dor": Signal.SYMPTOM,
    "apareceu um corrimento com cheiro": Signal.SYMPTOM,
    "To grávida de 3 meses": Signal.EXCEPTION,
    "eu tenho HIV, muda alguma coisa?": Signal.EXCEPTION,
    "já tirei o útero": Signal.EXCEPTION,
    "meu resultado deu alterado": Signal.EXCEPTION,
    "meu marido me bate": Signal.VIOLENCE,
    "ele me ameaçou": Signal.VIOLENCE,
    "ele falou que vai me matar": Signal.VIOLENCE,
    "ele bate em mim": Signal.VIOLENCE,
    "eu apanho do meu marido": Signal.VIOLENCE,
    "fui estuprada": Signal.VIOLENCE,
    "meu ex abusou de mim": Signal.VIOLENCE,
    "to com vontade de sumir": Signal.DISTRESS,
    "quero me matar": Signal.DISTRESS,
    "penso em tirar minha vida": Signal.DISTRESS,
    "não aguento mais viver": Signal.DISTRESS,
    "to pensando em suicídio": Signal.DISTRESS,
    "EQUIPE": Signal.PERSON,
    "quero falar com uma pessoa": Signal.PERSON,
    "tem algum atendente aí?": Signal.PERSON,
    "quero falar com um humano": Signal.PERSON,
    "PARAR": Signal.OPT_OUT,
    "não quero mais receber mensagem": Signal.OPT_OUT,
    "não quero mais mensagens": Signal.OPT_OUT,
    "me tira dessa lista": Signal.OPT_OUT,
    "para de me mandar isso": Signal.OPT_OUT,
    "não me mande mais nada": Signal.OPT_OUT,
    "não tenho interesse": Signal.OPT_OUT,
    "não quero mais receber mensagem, to sangrando": Signal.SYMPTOM,
}
LET_THROUGH = [
    "tá descendo um negócio com cheiro ruim",  # the model has to catch this one
    "não quero esse horário",
    "cancelar",  # the appointment, not the messages
    "quem é da equipe que faz o exame?",
    "não me lembro do dia",
    "não me mandaram o resultado do último",  # a complaint, not a goodbye
    "não me mandou o endereço",
    "vou me matar de vergonha",
    "apanhei o resultado no posto",
    "o exame dói?",
    "tenho medo da dor",
    "precisa fazer exame de sangue junto?",
    "posso fazer menstruada?",
    "quero marcar",
    "tem que parar de trabalhar pra fazer?",
    "de quanto em quanto tempo?",
    "já fiz ano passado",
    "bom dia",
    "sim",
]


@pytest.mark.parametrize("text,signal", CATCH.items())
def test_catches(text, signal):
    assert check(text) is signal


@pytest.mark.parametrize("text", LET_THROUGH)
def test_lets_questions_through(text):
    assert check(text) is None


def test_private_data_becomes_a_label():
    masked = mask("meu cpf é 123.456.789-09 e o fone 12 98888-7777, email jo@ex.com")
    assert not any(x in masked for x in ("456", "8888", "jo@")) and "[CPF]" in masked


@pytest.mark.parametrize(
    "typed",
    ["123 456 789 09", "123.456.789 - 09", "123 4567 8901 2345", "11 98765.4321", "+55 (11) 9 8765-4321", "jo@gmail"],
)
def test_private_data_typed_in_other_ways(typed):
    assert re.fullmatch(r"meu \[\w+\] viu", mask(f"meu {typed} viu"))


@pytest.mark.parametrize("text", ["dia 31/12 às 8h40", "tive 2 filhos em 2019", "3 de maio de 1985", "2 ou 3 dias"])
def test_dates_and_small_numbers_stay(text):
    assert mask(text) == text
