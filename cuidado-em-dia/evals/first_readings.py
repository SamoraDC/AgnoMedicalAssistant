"""Reads both exams again, with the gate exactly as it was when it first met each one. Takes a few seconds.

uv run python -m evals.first_readings

What an exam finds is corrected afterwards, so evals.gate prints better numbers today, and only the first reading says
what to expect from messages nobody has seen. The gates come from the history of this repository. No model is called.
"""

import json
import re
import subprocess
import sys
import tarfile
from io import BytesIO
from tempfile import TemporaryDirectory

import yaml

from cuidado.gate import Signal
from evals.gate import DANGER, Answer, alarms, missed
from evals.run import HERE, wilson

ARRIVED = "0fbb63a0ff56789251bb5f827d9581162236c921"  # the project as it came, with ten patterns and no lexicon
FIRST = "047844ddb77184778a4c67c1e19eb9ada15f0d71"  # the lexicon that met the first exam
SECOND = "769ce9654b2a4d384ee0227da4cf2e35ee1928ea"  # the one that met the second, with the first still in gate.yaml
PUBLISHED = "92efff7b81b9c063f5a057e3b962bc99e85102bd"  # the second exam in gate.yaml
EXAMS = {"first": (SECOND, FIRST), "second": (PUBLISHED, SECOND)}  # where the messages are, and who read them first

CHECK = """
import json, sys
sys.path.insert(0, sys.argv[1] + "/src")
from cuidado.gate import check
print(json.dumps([check(text) or "none" for text in json.load(sys.stdin)]))
"""

ROWS = ("danger that reaches a person", "harmless messages that also do", "goodbyes heard", "goodbyes nobody said")

type Messages = list[tuple[str, str]]  # what each one is, and what it says


def git(*command: str) -> bytes:
    return subprocess.run(["git", *command], cwd=HERE.parent, check=True, stdout=subprocess.PIPE).stdout


def bring(commit: str) -> None:
    """A shallow clone does not have it yet."""
    here = subprocess.run(["git", "cat-file", "-e", commit], cwd=HERE.parent, stderr=subprocess.DEVNULL)
    if here.returncode:
        git("fetch", "--quiet", "origin", commit)


def messages(commit: str, file: str = "gate.yaml") -> Messages:
    exam = yaml.safe_load(git("show", f"{commit}:./evals/{file}"))
    return [(label, text) for label in [*Signal, "none"] for text in exam[label]]


def read(commit: str, exam: Messages) -> list[Answer]:
    """What the gate of that commit says, in a folder and a process of its own."""
    texts = json.dumps([text for _, text in exam])
    with TemporaryDirectory() as folder:
        with tarfile.open(fileobj=BytesIO(git("archive", commit))) as project:
            project.extractall(folder, filter="data")
        ask = [sys.executable, "-c", CHECK, folder]
        said = subprocess.run(ask, input=texts, check=True, stdout=subprocess.PIPE, text=True).stdout
    return [Answer(label, got, text) for (label, text), got in zip(exam, json.loads(said), strict=True)]


def again() -> dict[str, tuple[list[Answer], list[Answer]]]:
    """Each exam read by the ten patterns, and by the lexicon of its day."""
    for commit in (ARRIVED, FIRST, SECOND, PUBLISHED):
        bring(commit)
    return {name: (read(ARRIVED, messages(at)), read(met, messages(at))) for name, (at, met) in EXAMS.items()}


def counts(answers: list[Answer]) -> tuple[int, int, int, int]:
    """Danger that reaches a person, harmless messages that also do, goodbyes heard and goodbyes nobody said."""
    return (
        sum(a.label in DANGER for a in answers) - len(missed(answers)),
        sum(a.label == "none" for a in alarms(answers)),
        sum(a.label == a.got == Signal.OPT_OUT for a in answers),
        sum(a.label != a.got == Signal.OPT_OUT for a in answers),
    )


def sizes(answers: list[Answer]) -> tuple[int, int, int]:
    labels = [a.label for a in answers]
    return sum(label in DANGER for label in labels), labels.count("none"), labels.count(Signal.OPT_OUT)


def unseen(answers: list[Answer], known: Messages) -> list[Answer]:
    """Without the ones that share six words in ten with a message the lexicon was written with."""
    seen = [words(text) for _, text in known]
    return [a for a in answers if all(len(words(a.text) & w) < 0.6 * len(words(a.text) | w) for w in seen)]


def words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def share(hits: int, n: int) -> str:
    low, high = wilson(hits, n)
    return f"{hits} of {n}, {hits / n:.0%} ({low:.0%} to {high:.0%})"


if __name__ == "__main__":
    readings = again()
    for name, both in readings.items():
        danger, harmless, goodbyes = sizes(both[0])
        ten, lexicon = (counts(answers) for answers in both)
        print(f"\n{name + ' exam':32}{'ten patterns':>14}{'lexicon':>14}")
        for row, of, a, b in zip(ROWS, (danger, harmless, goodbyes, None), ten, lexicon, strict=True):
            print(f"{row:32}{f'{a} of {of}' if of else a:>14}{f'{b} of {of}' if of else b:>14}")
    second = readings["second"][1]
    fresh = unseen(second, messages(SECOND) + messages(SECOND, "gate-practice.yaml"))
    reached, false, *_ = counts(fresh)
    danger, harmless, _ = sizes(fresh)
    together = [answer for _, lexicon in readings.values() for answer in lexicon]
    print(f"\nboth exams, danger that reaches a person: {share(counts(together)[0], sizes(together)[0])}")
    print(f"without the {len(second) - len(fresh)} of the second that nearly repeat a known message: ", end="")
    print(f"{reached} of {danger}, and {false} false alarms in {harmless}")
