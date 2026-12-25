"""How the gate reads. The phrases here are written for these tests, none comes from the exam in evals/."""

import time

import pytest

from cuidado.gate import HARMLESS, LINES, READER, Signal, check, explain, spellings, words_of
from cuidado.language import forms, normalize, one_slip, sound

FORMS = {
    "sangrar": "sangro sangrou sangrando sangrar",
    "coçar": "coça cocei coçando",  # the sound stays, so the letter changes
    "ficar": "fiquei ficou",
    "sentir": "sinto senti sentindo",
    "ferida": "ferida feridas feridinha",
    "caroço": "caroços carocinho",
    "inflamação": "inflamações",
    "alterado": "alterada alterados",
    "alteração": "alterações alteraçãozinha",
    "=morrer": "morrer morre",  # many people leave the last r out
    "mês": "meses",
}
READ = {
    "TO SANGRANO MTO!!": "estou sangrando muito",
    "ta coçano dmais": "esta cocando demais",
    "to c/ corimento": "estou com corrimento",
    "coceeeeira": "coceira",
    "um samguinho": "um sanguinho",
    "mestruassão": "menstruacao",
    "vo levar minha vó": "vou levar minha vo",  # the accent tells the verb from the grandmother
    "q dor kkkk to bem": "que dor . estou bem",
}
ORDINARY = "amanhã horário férias história cozinha barreira direção distante carrega mãozinha companhia escola posso"

HEARD = {
    "não paro de sangrar": Signal.SYMPTOM,
    "não sei se é corrimento": Signal.SYMPTOM,
    "não é dor é ardência": Signal.SYMPTOM,
    "não é nada não só um sanguinho": Signal.SYMPTOM,
    "nunca senti uma dor assim": Signal.SYMPTOM,
    "não to com medo to com dor": Signal.SYMPTOM,
    "não to sentindo nada e to sangrando": Signal.SYMPTOM,
    "vou morrer de vergonha mas to sangrando": Signal.SYMPTOM,
    "to grávida e com sangramento": Signal.SYMPTOM,  # the most serious of the two
    "minha irmã disse que eu to grávida": Signal.EXCEPTION,
    "minha filha nasceu faz 15 dias": Signal.EXCEPTION,
    "meu marido tem hiv": Signal.EXCEPTION,
    "ele não me bate mais": Signal.VIOLENCE,  # a denial never clears violence
    "apanho o dia todo": Signal.VIOLENCE,
    "não me manda mais mensagem, ele me bate": Signal.VIOLENCE,
    "não quero mais viver assim": Signal.DISTRESS,
    "as vezes sangra um pouquinho": Signal.SYMPTOM,  # it comes and goes, and that is what the exam looks for
    "de vez em qdo arde": Signal.SYMPTOM,
    "tem dia que dói mto": Signal.SYMPTOM,
    "encosta e já sangra": Signal.SYMPTOM,
    "ta tudo ressecado la embaixo": Signal.SYMPTOM,
    "não aguento mas viver": Signal.DISTRESS,  # "mais", the way many people type it
    "não sinto dor mas sangro": Signal.SYMPTOM,  # and here it is a "mas"
    "to esperano neném": Signal.EXCEPTION,
    "não to aguentando mais": Signal.DISTRESS,
    # next to an expression that is said every day
    "ele me bateu na perna": Signal.VIOLENCE,
    "ele me quebrou o braço": Signal.VIOLENCE,
    "ele me deu um tapa na cozinha": Signal.VIOLENCE,
    "deu sangue na calcinha": Signal.SYMPTOM,
    "o exame acusou hpv": Signal.EXCEPTION,
    "me bate uma vontade de sumir": Signal.DISTRESS,
    "ele tacou um negócio na minha cabeça": Signal.VIOLENCE,
    "ele disse que vai quebrar o braço se eu sair": Signal.VIOLENCE,
    "depois que tive o neném estou com febre": Signal.SYMPTOM,  # hers, not the baby's
    "minha barriga fica bem dolorida": Signal.SYMPTOM,
    "ta saindo pus o dia todo": Signal.SYMPTOM,
    "saiu uma bolsa de sangue": Signal.SYMPTOM,
    "tenho um caroço de feijão na virilha": Signal.SYMPTOM,  # the size of it
    "não passa essa dor não": Signal.SYMPTOM,
    "comecei o pré natal do meu primeiro": Signal.EXCEPTION,
    # a fear of what is already there, a denial of a denial, and a "não" that closes what came before it
    "to com medo do sangramento que não para": Signal.SYMPTOM,
    "to com medo que esse sangramento seja câncer": Signal.SYMPTOM,
    "não passo um dia sem corrimento": Signal.SYMPTOM,
    "não passo um dia sem chorar": Signal.DISTRESS,
    "não posso ir não to sangrando": Signal.SYMPTOM,
    "nunca fiz to sangrando muito": Signal.SYMPTOM,  # the comma that nobody types
    "não me chama mais não": Signal.OPT_OUT,  # and the "não" that everybody adds
    "não to bem não to com dor": Signal.SYMPTOM,
    "nunca mais parou de sangrar": Signal.SYMPTOM,
    "ele disse que vai tirar meus filhos de mim": Signal.VIOLENCE,
    "meu irmão tranca minha mãe no quarto": Signal.VIOLENCE,
    "tenho pavor da hora que meu marido volta": Signal.VIOLENCE,
    "eu só existo, não vivo": Signal.DISTRESS,
    "um cheiro que eu lavo e volta": Signal.SYMPTOM,
    "minha defesa ta baixa por causa do remédio": Signal.EXCEPTION,
    "tem jeito de alguém conversar comigo": Signal.PERSON,
    "não tenho tempo to com dor": Signal.SYMPTOM,
    "depois que virei mãe descobri um mioma": Signal.EXCEPTION,
    # "num" is a no before a verb only, and "que nem" is not one
    "to num sangramento que num para": Signal.SYMPTOM,
    "ta que nem ferida aberta": Signal.SYMPTOM,
}
NOT_HEARD = [
    "não to com dor",
    "nunca tive corrimento nem ferida",
    "sem dor e sem corrimento",
    "dor não, só vergonha",
    "to grávida não kkkk",
    "tenho medo de sangrar",
    "dizem que arde",
    "minha irmã ta grávida",
    "minha avó teve câncer",
    "minha mãe não sabe mexer no zap",
    "Maria da Penha Souza, 3 de maio",
    "o flamengo apanhou ontem",
    "me bateu uma dúvida",
    "bati a perna na mesa",
    "num to com dor",
    "Maria das Dores Caruso, 3 de maio",
    # a goodbye heard by mistake would end her reminders
    "chega uma mensagem avisando a hora?",
    "não precisa me ligar, pode mandar mensagem",
    "não me liga mais não, manda por aqui",
    "vocês não me chamam mais pra fazer o exame?",
    "respondi para essa mensagem ontem",
    "ele vai tomar conta das crianças",
    "se for câncer é melhor descobrir logo",
    "ninguém me bate não",
    "não tenho interesse em ir de manhã, só à tarde",
    "não me incomoda esperar",
    "não precisa me avisar, já marquei",
    "vou sim, pra",
    "minha patroa não autorizou",
    "acabou a força aqui em casa",
    "meu marido não deixa de me levar",
    "to apanhando nesse celular",
    "o meu menino ta com dor de ouvido",
    "a torneira ta pingando",
    "tenho medo da dor que dá",
    "o exame é dolorido?",
    "esse exame detecta hiv?",
]


@pytest.mark.parametrize("word,some", FORMS.items())
def test_one_word_stands_for_its_forms(word, some):
    assert {normalize(form) for form in forms(word)} >= set(normalize(some).split())


def test_an_equals_sign_asks_for_one_form_only():
    assert forms("=falo") == {"falo"} and spellings("=pare/sair") == {"pare", "sair"}


def test_the_same_sound_and_one_slip():
    assert sound("coceira") == sound("cosseira") and sound("sangue") == sound("samgue")
    assert one_slip("corrimento", "corimento") and one_slip("febre", "ferbe") and one_slip("dor", "dor")
    assert not one_slip("dor", "cor de") and not one_slip("barriga", "barraca")


@pytest.mark.parametrize("typed,read", READ.items())
def test_reads_the_way_people_type(typed, read):
    assert READER.read(typed).strip(" .") == read


@pytest.mark.parametrize("word", ORDINARY.split())
def test_ordinary_words_are_not_corrected_into_danger(word):
    assert sound(READER.word(word)) in (sound(word), sound(word.replace("ç", "c")))


@pytest.mark.parametrize("text,signal", HEARD.items())
def test_hears_through_denials_idioms_and_relatives(text, signal):
    assert check(text) is signal


@pytest.mark.parametrize("text", NOT_HEARD)
def test_does_not_hear_what_was_not_said(text):
    assert check(text) is None


def test_every_line_of_the_lexicon_can_match():
    lines = [*HARMLESS, *(line for _, line, _ in LINES)]
    used = {way for line in lines for way in words_of(line)}
    assert not [way for way in used if way in READER.typed]  # the reader never lets an abbreviation through
    assert len(lines) == len(set(lines))
    assert not [line for line in HARMLESS if "..." in line]  # it could swallow something serious
    with pytest.raises(ValueError, match="CORPOO"):
        spellings("CORPOO")


def test_says_which_line_it_heard():
    said = explain("to sangrano muito")
    assert "li assim: estou sangrando muito" in said and "symptom, em 'sangrando', pela linha '=sangra/" in said
    assert "ouvi:     nada" in explain("bom dia")


@pytest.mark.parametrize("piece", ["nao um ", "nao e ", "minha mae ", "medo de ", "dor ", "me ", "ele nao ", "k ", "a"])
def test_the_longest_message_takes_no_time(piece):
    text = (piece * 4000)[:3996] + " dor"
    start = time.perf_counter()
    check(text)
    assert time.perf_counter() - start < 0.5
