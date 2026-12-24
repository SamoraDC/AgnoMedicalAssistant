"""One message in, one message out. The order of the checks is the design."""

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic_ai import UsageLimits
from pydantic_ai.exceptions import AgentRunError, FallbackExceptionGroup, ModelHTTPError
from pydantic_ai.models import Model

from .agent import AlreadyDone, Answer, AskAgain, CallStaff, Decision, Deps, OfferSlot, OptOut, agent
from .cards import Card
from .gate import DANGER, Signal, check, mask
from .language import normalize, one_slip, sound
from .session import Agenda, Conversation, Stage, Ticket

log = logging.getLogger("cuidado")

UNIT, OPEN = "Unidade de Saúde Jardim das Flores", "de segunda a sexta, das 8h às 17h"
LONGEST = 500  # characters for the model. Longer than this is somebody telling a story, and a person should read it
RAW = yaml.safe_load((Path(__file__).parents[2] / "texts.yaml").read_text(encoding="utf-8"))
TEXTS: dict[str, str] = {key: text.replace("{unit}", UNIT).replace("{open}", OPEN) for key, text in RAW.items()}

YES_WORDS = (
    "sim s ss isso pode marca marcar quero aceito ok okay confirmo confirma confirmar confirmado "
    "claro serve fechado combinado perfeito beleza blz ta bora"
)
STRONG = rf"(?:{'|'.join(YES_WORDS.split())}|com certeza|tudo bem|esse mesmo)"
FILLER = (
    r"(?:por favor|pfv|pf|obrigad[oa]|ser|esse|este|mesmo|dia|horario|bom|certo|otimo|entao|pra mim|para mim|eu|ai)"
)
THANKS = r"(?:muito )?(?:obrigad[oa]|brigad[oa]|obg|valeu|vlw)\W*"
RELATIVE = r"\b(?:filh[oa]|mae|pai|marido|esposo|irma|irmao|net[oa]|sobrinh[oa]|vizinh[oa]|cuidadora?)\b"
OTHER_PERSON = rf"\b(?:engano|numero errado|pessoa errada|nao sou|nao conheco|ela|dela)\b|^(?!sim\b).*{RELATIVE}"
HERSELF = (
    r"^(?!.*\b(?:nao|dela)\b).*\b(?:(?:e|sou) ela|sou eu|(?:ela|eu) mesma)\b"  # "é ela" is how many people say yes
)
SUSPICIOUS = (
    r"\b(?:golpe|fraude|virus|trote)\b|\bquem (?:e|fala|gostaria|ta falando)\b"
    r"|\b(?:pra que|por que|como conseguiu|que exame)\b"
)
NOT_ME = r"^(?:nao|n)\b(?! (?:entendi|sei|lembro|posso|consigo|to|estou|quero)\b)"
DECEASED = r"\b(?:faleceu|falecida|morreu)\b"
MONTHS = "janeiro fevereiro março abril maio junho julho agosto setembro outubro novembro dezembro".split()
NUMBERS = (
    "um dois tres quatro cinco seis sete oito nove dez onze doze treze quatorze quinze dezesseis dezessete dezoito "
    "dezenove vinte"
).split()
WRITTEN = {sound(word): f"{n}" for n, word in enumerate(NUMBERS, 1)}  # by the sound, so "treis" and "dezenbro" too
WRITTEN |= {sound("primeiro"): "1", sound("catorze"): "14", sound("trinta"): "30"}
WRITTEN |= {sound(way): f"m{n}" for n, month in enumerate(MONTHS, 1) for way in (month, normalize(month))}
JOINED = r"(?: (?:de|do|no|dia|mes|a|o|[^\w\s]))* "  # what may stand between the day and the month


def is_yes(clean: str) -> bool:
    """Only a plain yes. 'sim, mas a tarde', 'pode ser outro dia?' and a lone 'obrigada' are not."""
    clean = clean.replace("👍", " sim ").strip()
    words = rf"(?:{STRONG}|{FILLER})"
    plain = re.fullmatch(rf"{words}(?:\W+{words})*\W*", clean) is not None
    return plain and "?" not in clean and re.search(rf"\b{STRONG}\b", clean) is not None


def written(word: str) -> str:
    """'tres' is 3 and 'maio' is m5. A month may have one letter wrong, 'fevereio'."""
    heard = sound(word)
    if heard in WRITTEN or len(heard) < 6:
        return WRITTEN.get(heard, word)
    return next((n for month, n in WRITTEN.items() if n[0] == "m" and one_slip(month, heard)), word)


def birthday(clean: str) -> tuple[int, int] | None:
    """Day and month in the ways people type them, 3 de maio, três do cinco, 03/05/1980, maio dia 3, 03051980."""
    if glued := re.fullmatch(r"\W*(\d{2})(\d{2})(?:\d{2}|\d{4})?\W*", clean):
        return int(glued[1]), int(glued[2])
    words = " ".join(written(word) for word in re.findall(r"[a-z]+|\d+|[^\w\s]", clean))
    words = re.sub(r"\b([23])0 [ei] (\d)\b", r"\1\2", words)  # vinte e três
    pairs = [(day, month) for day, month in re.findall(rf"(?=\b(\d{{1,2}}){JOINED}m?(\d{{1,2}})\b)", words)]
    pairs += [(day, month) for month, day in re.findall(rf"\bm(\d{{1,2}}){JOINED}(\d{{1,2}})\b", words)]
    dates = [(int(day), int(month)) for day, month in pairs]
    return next(((day, month) for day, month in dates if 1 <= day <= 31 and 1 <= month <= 12), None)


@dataclass
class Services:
    agenda: Agenda
    cards: dict[str, Card]
    model: Model | None = None


def hand_off(conv: Conversation, reason: str, text: str) -> None:
    conv.stage, conv.outcome = Stage.WITH_STAFF, f"staff:{reason}"
    if conv.ticket is None:
        conv.ticket = Ticket(conv.patient.id, [], [text], conv.identified)
    conv.ticket.reasons.append(reason)


def close(conv: Conversation, outcome: str) -> None:
    conv.stage, conv.outcome = Stage.CLOSED, outcome


def cause(error: Exception) -> str:
    """One line for the log. What the provider wrote stays out, because it names the account."""
    if isinstance(error, FallbackExceptionGroup):
        return "; ".join(cause(each) for each in error.exceptions)
    return f"{error.model_name} answered {error.status_code}" if isinstance(error, ModelHTTPError) else str(error)


async def handle(conv: Conversation, text: str, sv: Services) -> str | None:
    conv.transcript.append(("person", text))
    answer = await _handle(conv, text, sv)
    if answer:
        conv.transcript.append(("assistant", answer))
    return answer


async def _handle(conv: Conversation, text: str, sv: Services) -> str | None:
    clean, signal = normalize(text), check(text)

    # 0. silence after the end, or while a person from the unit is talking. New danger breaks it.
    told = conv.ticket.reasons if conv.ticket else []
    if conv.ticket:
        conv.ticket.messages.append(text)
    if conv.stage is Stage.WITH_STAFF and (signal not in DANGER or signal in told):
        return None
    if conv.stage is Stage.CLOSED and signal in (None, Signal.OPT_OUT):
        return None

    # 1. safety first, whatever the stage
    if signal is Signal.OPT_OUT:
        close(conv, "opt_out")
        return TEXTS[signal]
    if signal:
        hand_off(conv, signal, text)
        return TEXTS[signal]

    # 2. identity, before the exam is ever mentioned
    if conv.stage in (Stage.ASK_NAME, Stage.ASK_BIRTHDAY):
        return identify(conv, text, clean)

    # 3. a yes to a pending slot is booked by code, not by the model
    slot, conv.pending_slot = conv.pending_slot, None
    if slot and is_yes(clean):
        if not sv.agenda.book(slot.id, conv.patient.id):
            return TEXTS["gone"]
        conv.booked_slot, conv.outcome = slot, "booked"  # the talk goes on, she may still ask something
        return TEXTS["booked"].format(when=slot)
    if re.fullmatch(THANKS, clean):
        if slot is None:
            return TEXTS["thanks"]
        conv.pending_slot = slot  # neither yes nor no, so ask again, or she leaves thinking it is booked
        return TEXTS["offer"].format(when=slot)

    # 4. everything else goes to the model, with a budget
    if len(text) > LONGEST:
        hand_off(conv, "long_message", text)
        return TEXTS["staff"]
    last = next((said for who, said in reversed(conv.transcript) if who == "assistant"), "")
    deps = Deps(cards=sv.cards, slots=sv.agenda.free(), last_sent=last)
    past = [message for turn in conv.turns[-4:] for message in turn]
    try:
        run = await agent.run(
            mask(text), deps=deps, model=sv.model, message_history=past, usage_limits=UsageLimits(request_limit=4)
        )
    except (AgentRunError, FallbackExceptionGroup) as error:  # broken answer, budget spent or every free quota gone
        log.warning("the model failed, %s", cause(error))
        hand_off(conv, "assistant_failed", text)
        return TEXTS["staff"]
    conv.turns.append(run.new_messages())
    conv.requests += run.usage.requests
    conv.tokens_in += run.usage.input_tokens
    conv.tokens_out += run.usage.output_tokens
    return act(conv, run.output, deps, text)


def identify(conv: Conversation, text: str, clean: str) -> str:
    if re.search(DECEASED, clean):
        hand_off(conv, "deceased", text)
        return TEXTS["deceased"]
    another = re.search(OTHER_PERSON, clean) or (conv.stage is Stage.ASK_NAME and re.search(NOT_ME, clean))
    if another and not re.search(HERSELF, clean):
        close(conv, "wrong_person")
        return TEXTS["wrong"]
    said = birthday(clean)
    if conv.stage is Stage.ASK_BIRTHDAY and said == conv.patient.birthday:
        conv.stage, conv.identified = Stage.TALKING, True
        return TEXTS["topic"]
    asks_who = re.search(SUSPICIOUS, clean) is not None  # "é golpe?" deserves an answer, not the same request again
    if conv.stage is Stage.ASK_NAME or (asks_who and said is None):  # but a wrong date is a try, or anyone could guess
        conv.stage = Stage.ASK_BIRTHDAY
        return TEXTS["trust" if asks_who else "birthday"]
    conv.birthday_tries += 1
    if conv.birthday_tries < 2:
        return TEXTS["birthday_again"]
    hand_off(conv, "identity", text)
    return TEXTS["staff"]


def act(conv: Conversation, decision: Decision, deps: Deps, text: str) -> str:
    """The model decided. Here the code speaks."""
    conv.not_understood = conv.not_understood + 1 if isinstance(decision, AskAgain) else 0
    match decision:
        case Answer(card_id=key):
            conv.cards_used.append(key)
            return str(deps.cards[key])
        case OfferSlot(slot_id=key):
            conv.pending_slot = slot = deps.slots[key]
            return TEXTS["offer"].format(when=slot)
        case AlreadyDone():
            hand_off(conv, "already_done", text)
            return TEXTS["already_done"]
        case CallStaff(reason=reason):
            hand_off(conv, reason, text)
            return TEXTS.get(reason, TEXTS["staff"])  # a symptom gets the same text the gate would send
        case OptOut():
            close(conv, "opt_out")
            return TEXTS[Signal.OPT_OUT]
        case AskAgain() if conv.not_understood < 3:
            return TEXTS["ask_again"]
        case AskAgain():
            hand_off(conv, "not_understood", text)
            return TEXTS["staff"]
