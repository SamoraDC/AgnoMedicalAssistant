"""Reads Portuguese the way people type it on a phone. Only rules, so the same words always get the same answer."""

import re
import unicodedata
from collections.abc import Iterable, Mapping
from functools import cache

STOP = "."  # where a sentence starts or ends, and nothing is matched across it
MORE = r"(?<!\S)mas (?=(?:\.|receber|mensagem|mensagens|lembrete|lembretes|aviso|avisos|nada|viver|sofrer) )"  # "mais"
JOINTS = r"(?<!\S)(?:mas|porem|so que|entao|porque|pois) |(?<= nada nao )"  # "não é nada não é só um sangramento"
SLASHED = {"c": "com ", "s": "sem ", "p": "pra "}
SPOKEN = {"me": "mim", "para": "pra"}  # "ele mim bate". The verb is "=para", so a lone "pra" is not a goodbye
LAUGHTER = r"\b(?:k{2,}|(?:rs){2,}s?|(?:h[aeiu]){2,}h?)\b"  # as good as a full stop

ENDINGS = {
    "ar": "ar o a as amos am ei ou aram ava avam ando ado ada ados adas aria asse e em es",
    "er": "er o e es emos em i eu eram ia iam endo ido ida idos idas eria esse a am",
    "ir": "ir o e es imos em i iu iram ia iam indo ido ida idos idas iria isse a am",
}
# Verbs that do not follow the rule, written out. The other ones are close enough to it.
IRREGULAR = {
    "agredir": "agride agridem agredi agrediu agrediram agredia agredindo agredido agredida agredidas",
    "cair": "caio cai caem caiu caíram caía caindo caído caída",
    "conseguir": "consigo consegue conseguem consegui conseguiu conseguia conseguindo consiga",
    "dar": "dou dá dão dei deu deram dava dando dado der",
    "dizer": "digo diz dizem disse disseram dizia dizendo dito",
    "doer": "dói doem doeu doeram doía doíam doendo doa",
    "dormir": "durmo dorme dormi dormiu dormia dormindo durma",
    "estar": "estou está estamos estão estava estavam estive esteve estiver estando",
    "fazer": "faço faz fazem fiz fez fizeram fazia fazendo feito feita fizer faze",
    "ir": "vou vai vão fui foi foram ia indo",
    "poder": "posso pode podem podemos pude podia podiam podendo possa puder",
    "perder": "perco perde perdem perdi perdeu perdia perdendo perdido",
    "perseguir": "persegue perseguem perseguiu perseguia perseguindo perseguida",
    "querer": "quero quer querem queria queriam quis queira querendo",
    "saber": "sei sabe sabem sabemos soube sabia sabendo saiba souber",
    "sair": "saio sai saem saí saiu saíram saía saindo",
    "sentir": "sinto sente sentem senti sentiu sentia sentindo sinta",
    "ser": "sou é são era eram fui foi foram sendo sido seja",
    "sumir": "sumo some somem sumi sumiu sumia sumindo sumido sumida suma sumisse",
    "ter": "tenho tem têm temos tinha tinham tive teve tiveram tiver tendo tido tenha",
    "ver": "vejo vê vi viu viram via vendo visto",
    "vir": "venho vem vêm vim veio vieram vinha vindo vier",
}
OFTEN_DENIED = "achar aguentar chegar deixar falar gostar levantar mandar morrer parar passar precisar viver"
# How a word sounds, in order. Two spellings with the same sound are the same word, sanguinho and samguiño.
SOUNDS = [
    (r"ch|sh", "x"),
    (r"g(?=[ei])", "j"),
    (r"gu(?=[ei])", "g"),
    (r"ç|s?c(?=[ei])|xc(?=[ei])|z", "s"),
    (r"qu|[qck]", "k"),
    (r"(?<![ln])h", ""),
    (r"m(?![aeiou])", "n"),
    (r"l(?![aeiouh])", "u"),
    (r"ou", "o"),
    (r"ei", "e"),
    (r"ndo$", "no"),
    (r"i", "e"),
    (r"u", "o"),
    (r"([^r])\1+", r"\1"),
]


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", text).strip()


@cache
def sound(word: str) -> str:
    word = "ç".join(normalize(part) for part in word.split("ç"))  # the only accent that changes the consonant
    for spelling, letter in SOUNDS:
        word = re.sub(spelling, letter, word)
    return word


def soften(stem: str) -> str:
    """The spelling that keeps the same sound before e and i. Ficar, fiquei. Verruga, verruguinha. Caroço, carocinho."""
    for hard, soft in (("ç", "c"), ("c", "qu"), ("g", "gu")):
        if stem.endswith(hard):
            return stem.removesuffix(hard) + soft
    return stem


def conjugate(verb: str) -> set[str]:
    if verb in IRREGULAR:
        return {verb, *IRREGULAR[verb].split()}
    stem, kind = verb[:-2], verb[-2:]
    before_e = soften(stem) if kind == "ar" else stem
    before_a = stem if kind == "ar" else re.sub("c$", "ç", stem)
    return {(before_e if end[0] in "ei" else before_a) + end for end in ENDINGS[kind].split()}


# "Num sei" and "num quero" are a no, "num sangramento" is "em um".
DENIES = "|".join({normalize(form) for verb in [*IRREGULAR, *OFTEN_DENIED.split()] for form in conjugate(verb)})
NUM = rf"(?<!\S)num (?=(?:{DENIES}|me|se) )"
# "Não posso ir não to sangrando", the second "não" only closes what she cannot do.
CLOSED = (
    r"(?<!\S)((?:nao|nem) (?:posso|vou|quero|consigo|aguento|sei|da|pude|fui|estou bem) (?:[^\s.]+ ){0,2}?nao )"
    r"(?=(?:eu )?(?:estou|esta|tenho|sinto) )"
)
# "Não me liga mais não" is "não me liga mais", many people deny twice.
TWICE = r"(?<!\S)((?:nao|nunca|nem|ninguem) (?:[^\s.]+ )+)nao (?=\. )"
# "Não passo um dia sem dor", "nunca mais fiquei sem chorar". It never stops.
LASTS = "|".join({normalize(form) for verb in ("ficar", "passar", "estar", "ter", "viver") for form in conjugate(verb)})
WITHOUT = (
    rf"(?<!\S)(?:nao|nunca|jamais) (?:mais )?(?:{LASTS}) "
    r"(?:(?:um|uma|mais|so|nem|unico|dia|semana|mes|hora|noite) )*sem "
)


def inflect(word: str) -> set[str]:
    """Plural, feminine and diminutive."""
    if len(word) < 3 and word[-1] != "o":
        return {word}
    same = {word, word[:-1] + "a"} if word[-1] == "o" and word[-2:] != "ão" else {word}
    many = {re.sub("l$", "i", re.sub("m$", "n", w)) + ("es" if w[-1] in "rz" else "s") for w in same if w[-1] != "s"}
    if word.endswith("ês"):
        many = {word + "es"}
    if word.endswith("ão"):
        many = {word[:-2] + "ões", word[:-2] + "ãos"}
    if len(word) < 3:
        return same | many
    short = word[-1] in "aeo" and not word.endswith("ão")  # feridinha, but alteraçãozinha and dorzinha
    stem = soften(word[:-1]) + "inh" if short else re.sub("m$", "n", word) + "zinh"
    return same | many | {stem + end for end in ("o", "a", "os", "as")}


@cache
def forms(word: str) -> frozenset[str]:
    """An infinitive stands for the whole verb, any other word for its plural, feminine and diminutive."""
    if word.startswith("="):  # "vontade de sumi", many people leave the last r out
        return frozenset({word[1:], word[1:-1] if len(word) > 5 and word[-2:] in ENDINGS else word[1:]})
    if word in SPOKEN:
        return frozenset({word, SPOKEN[word]})
    return frozenset(inflect(word) | (conjugate(word) if word[-2:] in ENDINGS else set()))


def one_slip(a: str, b: str) -> bool:
    """One letter missing, one too many, one wrong, or two in the wrong order."""
    same = next((n for n, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))
    a, b = a[same:], b[same:]
    return a[1:] == b[1:] or a[1:] == b or a == b[1:] or (a[:2] == b[1::-1] and a[2:] == b[2:])


class Reader:
    """Turns a message into plain words, with the abbreviations opened and the misspelled words that matter corrected.

    Only the words listed as such are ever corrected. Tried on the whole vocabulary, the same rules read "amanhã" as
    "apanha" and "horário" as "ovário".
    """

    def __init__(
        self,
        known: Iterable[str],
        typed: Mapping[str, str],
        same_sound: Iterable[str],
        one_letter_off: Iterable[str],
    ):
        self.known = {normalize(word) for word in known}
        self.typed = {way: normalize(word) for word, ways in typed.items() for way in ways.split()}
        long = {form for word in one_letter_off for form in forms(word)}
        self.sounds = self.by_sound(long.union(*(forms(word) for word in same_sound)), shortest=5)
        self.long_sounds = self.by_sound(long, shortest=7)

    @staticmethod
    def by_sound(words: Iterable[str], shortest: int) -> dict[str, str]:
        ways = ((spelled, word) for word in sorted(words) for spelled in (word, normalize(word)))  # with and without ç
        return {sound(spelled): normalize(word) for spelled, word in ways if len(sound(spelled)) >= shortest}

    def word(self, typed: str) -> str:
        plain, heard = normalize(typed), sound(typed)
        if typed in self.typed:  # as it was typed, "vo" is "vou" and "vó" is somebody
            return self.typed[typed]
        if plain in self.known:
            return plain
        if plain in self.typed:
            return self.typed[plain]
        if heard in self.sounds:
            return self.sounds[heard]
        if (short := re.sub(r"(.)\1$", r"\1", plain)) in self.known:  # vivaa
            return short
        if len(plain) > 4 and plain[-2:] == "no" and plain[:-1] + "do" in self.known:  # esperano, saino
            return plain[:-1] + "do"
        if len(heard) < 6:
            return plain
        return next((word for other, word in self.long_sounds.items() if one_slip(other, heard)), plain)

    def read(self, text: str) -> str:
        """Words with one space after each, and a stop at both ends. "TO SANGRANO!!" becomes ". estou sangrando . "."""
        text = re.sub(LAUGHTER, " . ", unicodedata.normalize("NFC", text.lower()))
        text = re.sub(r"([^\W\d])\1{2,}", r"\1", text)  # coceeeeira
        text = re.sub(r"\b([csp])/", lambda short: SLASHED[short[1]], text)  # c/ dor
        text = re.sub(r"(?<=\w)-(?=\w)", " ", text)  # pré-natal
        found = re.findall(r"[^\W\d_]+|\d+|[^\w\s]|\n", text)
        words = [self.word(piece) if piece[0].isalnum() else STOP for piece in found]
        text = re.sub(NUM, "nao ", " ".join([STOP, *words, STOP, ""]))
        text = re.sub(WITHOUT, "so com ", re.sub(CLOSED, rf"\1{STOP} ", text))
        text = re.sub(TWICE, r"\1", re.sub(JOINTS, f"{STOP} ", re.sub(MORE, "mais ", text)))
        return re.sub(r"(?:\. ){2,}", ". ", text)
