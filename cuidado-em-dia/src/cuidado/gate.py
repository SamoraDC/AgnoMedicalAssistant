"""Safety gate. Plain code, runs before any model call, costs nothing."""

import re
import unicodedata
from enum import StrEnum


class Signal(StrEnum):
    VIOLENCE = "violence"
    DISTRESS = "distress"
    SYMPTOM = "symptom"
    EXCEPTION = "exception"
    PERSON = "person"
    OPT_OUT = "opt_out"


DANGER = {Signal.VIOLENCE, Signal.DISTRESS, Signal.SYMPTOM}

# A statement about oneself, so "o exame dói?" stays a question and "tenho medo da dor" stays a fear.
FEELING = r"\b(estou|to|tou|tenho|tive|sinto|senti|sentindo|ando|com|deu|apareceu)\b(?!.{0,15}\bmedo\b).{0,25}"

# Danger first. Opting out comes last, or a symptom in the same message would be lost.
RULES: list[tuple[Signal, str]] = [
    (Signal.VIOLENCE, r"\bme (bate|bateu|agride|agrediu|ameaca|ameacou|empurrou|enforcou)\b"),
    (Signal.DISTRESS, r"\bvontade de (morrer|sumir)\b|\b(sem vontade|cansad[oa]) de viver\b|\bquero morrer\b"),
    (Signal.SYMPTOM, r"\bsangr\w+|(?<!exame de )\bsangue\b"),
    (Signal.SYMPTOM, FEELING + r"\b(dor|dores|doendo|corrimento|febre|caroco|ferida|coceira|ardencia)\b"),
    (Signal.EXCEPTION, r"\b(gravida|gestante|hiv|aids|transplant\w+|quimio\w*|imunossup\w+|lupus)\b"),
    (Signal.EXCEPTION, r"\b(tirei|retirei|sem) (o )?utero\b|\bhisterectomia\b"),
    (Signal.EXCEPTION, r"\b(deu|veio|resultado)\b.{0,25}\b(alterad\w+|positivo|hpv|nic ?[123]|lesao)\b"),
    (
        Signal.PERSON,
        r"^\W*equipe\W*$|\batendente\b|\bfalar com (uma |um |a |o )?(pessoa|alguem|enfermeir[oa]|medic[oa]|equipe)\b",
    ),
    (Signal.OPT_OUT, r"^(parar?|pare|sair)\W*$|\bnao (quero|me) .{0,12}(receb\w*|mand\w*|mensagem)"),
    (Signal.OPT_OUT, r"\b(me tir\w+|remov\w+)\b.{0,20}\blista\b|\bpar\w+ de (me )?mandar|\bnao tenho interesse\b"),
]


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", text).strip()


def check(text: str) -> Signal | None:
    clean = normalize(text)
    return next((signal for signal, rule in RULES if re.search(rule, clean)), None)


PRIVATE = [
    (r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b", "[CPF]"),
    (r"\b\d{3} ?\d{4} ?\d{4} ?\d{4}\b", "[CNS]"),
    (r"(\(?\d{2}\)?[ -]?)?9?\d{4}[ -]?\d{4}\b", "[TELEFONE]"),
    (r"[\w.+-]+@[\w-]+\.[\w.]+", "[EMAIL]"),
]


def mask(text: str) -> str:
    """Runs before anything leaves for a model provider. It does not catch a name typed mid-sentence."""
    for rule, label in PRIVATE:
        text = re.sub(rule, label, text)
    return text
