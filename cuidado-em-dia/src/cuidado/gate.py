"""Safety gate. Plain code, runs before any model call, costs nothing.

What it listens for is in lexicon/, in plain Portuguese. To see what it makes of a sentence, run
uv run python -m cuidado.gate "to sangrano muito"
"""

import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import yaml

from .language import Reader, forms, normalize


class Signal(StrEnum):
    """In the order they are looked for. Danger first, or a symptom next to a goodbye would be lost."""

    VIOLENCE = "violence"
    DISTRESS = "distress"
    SYMPTOM = "symptom"
    EXCEPTION = "exception"
    PERSON = "person"
    OPT_OUT = "opt_out"


DANGER = {Signal.VIOLENCE, Signal.DISTRESS, Signal.SYMPTOM}


def lexicon(name: str):
    return yaml.safe_load((Path(__file__).parents[2] / f"lexicon/{name}.yaml").read_text(encoding="utf-8"))


WORDS = lexicon("words")
GROUPS = {name: [way.strip() for way in ways.split(",")] for name, ways in WORDS["groups"].items()}


def spellings(element: str) -> set[str]:
    """Every way to write one element of a line. The expressions of two words in a group are taken as they are."""
    exact, found = element[0] if element[0] == "=" else "", set[str]()
    for way in element.removeprefix("=").split("/"):
        if way.isupper() and way not in GROUPS:
            raise ValueError(f"lexicon/words.yaml has no group called {way}")
        if way in GROUPS:
            found.update(*(spellings(each) for each in GROUPS[way]))
        else:
            found.update([way] if " " in way else forms(exact + way))
    return found


NO = "nao|nunca|(?<!que )nem|sem|jamais"  # "que nem" is "like"
SAID = "_"  # what is left of a harmless expression
GAP = rf"(?:(?!(?:\.|{SAID}|medo|{NO}) )\S+ ){{0,3}}"  # up to three words, but not across a stop, a "não" or a fear


def pattern(line: str, start: str = r"(?<!\S)") -> re.Pattern[str]:
    pieces, elements = [start], line.split()
    for position, element in enumerate(elements, 1):
        if element in ("...", "."):
            end = position == len(elements)  # looked at but not taken, the next sentence starts there
            pieces.append(GAP if element == "..." else r"(?=\. )" if end else r"\. ")
            continue
        ways = {r"\d+" if way == "0-9" else re.escape(normalize(way)) for way in spellings(element.strip("()?"))}
        start, end = "(?=" if element[0] == "(" else "(?:", "?" if element[-1] == "?" else ""
        pieces.append(f"{start}(?:{'|'.join(sorted(ways, key=len, reverse=True))}) ){end}")
    return re.compile("".join(pieces))


def words_of(line: str) -> set[str]:
    elements = [element.strip("()?") for element in line.split() if element.strip(".")]
    return {word for element in elements for way in spellings(element) for word in way.split()}


LINES = [(signal, line, pattern(line)) for signal in Signal for line in lexicon(signal)]
HARMLESS = {line: pattern(line, r"(?<!\S)(?<!\bme )(?<!\bmim )") for line in lexicon("harmless")}
KNOWN = {word for line in [*GROUPS, *HARMLESS, *(line for _, line, _ in LINES)] for word in words_of(line)}
READER = Reader(
    KNOWN.union(WORDS["not_typos"].split()),
    WORDS["typed"],
    same_sound=WORDS["same_sound"].split(),
    one_letter_off=WORDS["one_letter_off"].split(),
)


def any_of(*names: str) -> str:
    return "|".join(sorted({normalize(way) for name in names for way in spellings(name)}, key=len, reverse=True))


# "não to com dor", "nunca tive corrimento nem ferida". Only small words may stand between the no and the symptom, so
# "não paro de sangrar", "não sei se é corrimento" and "não é dor é ardência" are still heard. A second verb is fine in
# "não estou sentindo", but in "nunca fiz to sangrando" it starts another sentence.
DENIED = re.compile(
    rf"(?<!\S)(?:{NO}) (?:e )?(?:(?:{any_of('PEQUENA')}) )*"
    rf"(?:(?:{any_of('ESTADO')}) (?:(?!(?:estou|estava|tenho|sinto) )(?:{any_of('ESTADO')}) )?)?"
    rf"(?:(?:{any_of('PEQUENA', 'ACHADO')}) )*$"
)
HALF_DENIED = re.compile(  # "nunca senti uma dor assim", "não dói toda hora"
    r"(?:[^\s.]+ ){0,2}(?:assim|tao|tanto|tanta|igual|desse|dessa|como|sempre|todo|toda|direto) "
)
FEARED = re.compile(rf"(?<!\S)medo (?:de|da|do|que) (?:(?:{any_of('PEQUENA', 'ESTADO')}) )*$")
ALREADY_THERE = re.compile(  # "medo do sangramento que não para", "medo que a ferida seja câncer"
    r"(?:\S+ ){1,3}?(?:que (?:nao|estou|esta|eu estou|tenho|sinto|apareceu|saiu|veio|desceu|voltou|comecou)"
    r"|seja (?:algo|alguma|cancer|coisa|doenca|grave|serio|sinal|um|uma)|nao (?:para|passa|parar|passar)) "
)
# "minha irmã tá grávida" is not about her, and "minha irmã disse que eu to grávida" is.
HER_AGAIN = "eu|estou|tenho|sou|fiz|tive|tirei|minha|minhas|meu|meus|nasceu"
SOMEONE_ELSE = re.compile(  # but not in "virei mãe"
    rf"(?<!\S)(?<!sou )(?<!virei )(?<!ser )(?:{any_of('PARENTE')}) (?!do corpo )(?:(?!(?:{HER_AGAIN}) )\S+ )*$"
)
# And in "fui com minha irmã" the sister only came along.
COMPANY = re.compile(rf"(?<!\S)(?:fui|vou|ia|vim) com (?:[ao] )?(?:meu |minha )?(?:{any_of('PARENTE')}) ")
# A goodbye ends everything, so when she also says how or when she wants to be reached it is left to the model.
STAYS = re.compile(rf"(?<!\S)(?<!nao )(?:{any_of('CONTINUA')}) ")


@dataclass
class Heard:
    signal: Signal
    line: str  # the line of the lexicon that matched
    words: str  # what matched it in the message


def understand(text: str) -> str:
    """The message in plain words, without the expressions that only sound like danger."""
    clean = READER.read(text)
    for idiom in HARMLESS.values():
        clean = idiom.sub(f"{SAID} ", clean)
    return clean


def matches(rule: re.Pattern[str], clean: str) -> Iterator[re.Match[str]]:
    """Also the ones inside another. In "não tenho tempo to com dor", "tenho ... dor" is denied and "com dor" is not."""
    found = rule.search(clean)
    while found:
        yield found
        found = rule.search(clean, found.start() + 1)


def hear(text: str) -> Heard | None:
    clean = understand(text)
    for signal, line, rule in LINES:
        for found in matches(rule, clean):
            sentence = clean[: found.start()].rpartition(". ")[2]
            before = " ".join([*sentence.split()[-12:], ""])  # what comes before the match, not too far
            if signal in (Signal.SYMPTOM, Signal.EXCEPTION, Signal.PERSON):
                if DENIED.search(before) and not HALF_DENIED.match(clean, found.end()):
                    continue
            if signal is Signal.SYMPTOM and FEARED.search(before):
                if not ALREADY_THERE.match(clean, found.start()):
                    continue
            if signal is Signal.OPT_OUT and STAYS.search(clean):
                continue
            if signal in (Signal.EXCEPTION, Signal.PERSON) and SOMEONE_ELSE.search(COMPANY.sub("", before + found[0])):
                continue
            return Heard(signal, line, found[0].strip())
    return None


def check(text: str) -> Signal | None:
    heard = hear(text)
    return heard.signal if heard else None


PRIVATE = [
    (r"\b\d{3}[ .-]*\d{3}[ .-]*\d{3}[ .-]*\d{2}\b", "[CPF]"),
    (r"\b\d{3}[ .-]*\d{4}[ .-]*\d{4}[ .-]*\d{4}\b", "[CNS]"),
    (r"(?:\+?55[ .-]*)?(?:\(?\b\d{2}\)?[ .-]*)?(?:9[ .-]*)?\d{4}[ .-]*\d{4}\b", "[TELEFONE]"),
    (r"[\w.+-]+@[\w-]+(?:\.\w+)*", "[EMAIL]"),
]


def mask(text: str) -> str:
    """Runs before anything leaves for a model provider. It does not catch a name typed mid-sentence."""
    for rule, label in PRIVATE:
        text = re.sub(rule, label, text)
    return text


def explain(message: str) -> str:
    heard = hear(message)
    found = f"{heard.signal}, em '{heard.words}', pela linha '{heard.line}'" if heard else "nada"
    return f"mensagem: {message}\nli assim: {understand(message).strip(' .')}\nouvi:     {found}\n"


if __name__ == "__main__":
    print("\n".join(explain(message) for message in sys.argv[1:]))
