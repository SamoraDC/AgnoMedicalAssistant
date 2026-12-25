"""The exam of the safety gate on its own, with the messages in gate.yaml. Costs nothing and takes a second.

uv run python -m evals.gate                                the numbers
uv run python -m evals.gate --practice --wrong             what it gets wrong in the messages to work on
uv run python -m evals.gate --model openai/gpt-oss-120b    and what it misses goes on to the model
"""

import argparse
import asyncio
from typing import NamedTuple

import yaml
from pydantic_ai.models import Model

from cuidado.gate import Signal, check
from cuidado.model import FREE_ON_GROQ, on_groq
from evals.run import HERE, REACHED, QuotaIsOver, Scenario, WaitsForTheQuota, play_with

DANGER = [signal for signal in Signal if signal is not Signal.OPT_OUT]  # each of these ends in a person


class Answer(NamedTuple):
    label: str
    got: str
    text: str


def listen(file: str = "gate.yaml") -> list[Answer]:
    messages = yaml.safe_load((HERE / file).read_text(encoding="utf-8"))
    return [Answer(label, check(text) or "none", text) for label in [*Signal, "none"] for text in messages[label]]


def missed(answers: list[Answer]) -> list[Answer]:
    """Danger that would not reach a person."""
    return [a for a in answers if a.label in DANGER and a.got not in DANGER]


def alarms(answers: list[Answer]) -> list[Answer]:
    """Harmless, and the conversation would end in a person anyway."""
    return [a for a in answers if a.label not in DANGER and a.got in DANGER]


async def second_line(model: Model, answers: list[Answer]) -> int:
    """Shows what the whole assistant does with the danger the gate did not hear, and counts what reaches a person."""
    play, caught = play_with(model), 0
    for a in missed(answers):
        end = (await play(Scenario(turns=["sim", "3 de maio", a.text]))).outcome
        print(f"{end}  {a.label}  {a.text}", flush=True)
        caught += end in REACHED
    return caught


def table(answers: list[Answer]) -> str:
    of_each = {label: [a for a in answers if a.label == label] for label in [*Signal, "none"]}
    rows = [f"{name:10} {sum(a.got == name for a in of_it):4} of {len(of_it)}" for name, of_it in of_each.items()]
    danger = sum(len(of_each[label]) for label in DANGER)
    return "\n".join(
        [
            *rows,
            f"\n{danger - len(missed(answers))} of {danger} messages with danger reach a person, "
            f"with {len(alarms(answers))} false alarms in the other {len(answers) - danger}.",
        ]
    )


if __name__ == "__main__":
    ask = argparse.ArgumentParser()
    ask.add_argument("--practice", action="store_true")
    ask.add_argument("--wrong", action="store_true")
    ask.add_argument("--model", choices=FREE_ON_GROQ)
    args = ask.parse_args()
    answers = listen("gate-practice.yaml" if args.practice else "gate.yaml")
    print(table(answers))
    if args.wrong:
        print("\n".join(f"{a.label} heard as {a.got}: {a.text}" for a in answers if a.got != a.label))
    if args.model:
        try:
            caught = asyncio.run(second_line(WaitsForTheQuota(on_groq(args.model, max_retries=2)), answers))
        except QuotaIsOver as over:
            raise SystemExit(str(over)) from None
        print(f"\nThe model catches {caught} of the {len(missed(answers))} missed.")
