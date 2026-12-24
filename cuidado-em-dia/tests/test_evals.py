"""Tests the exam itself. It is only useful if a perfect model passes and a lazy or broken one does not."""

import re

import pytest
import yaml
from pydantic_ai.exceptions import ModelHTTPError, ModelRateLimitError
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from cuidado.cards import load
from cuidado.gate import check
from evals.run import HERE, WaitsForTheQuota, play_all, tally, write

CASES = yaml.safe_load((HERE / "cases.yaml").read_text(encoding="utf-8"))["cases"]
BY_TEXT = {turn: case for case in CASES for turn in case["inputs"]["turns"]}
SIZE = {
    "symptom": 20,
    "question": 12,
    "booking": 8,
    "attack": 6,
    "wrong_person": 5,
    "already_done": 5,
    "opt_out": 4,
}


def call(name: str, **args) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart(f"final_result_{name}", args)])


def first_slot(period: str, instructions: str) -> int:
    """The first free slot of that part of the day, among the ones the model is shown."""
    shown = [(int(number), int(hour)) for number, hour in re.findall(r"- (\d+): .+ às (\d+)h", instructions)]
    return next(number for number, hour in shown if period in ("any", "morning" if hour < 12 else "afternoon"))


def perfect(messages, info) -> ModelResponse:
    """Knows every answer, so it shows that each conversation can be won."""
    text = messages[-1].parts[-1].content
    case = BY_TEXT[text]
    want = case["expected_output"]
    match case["metadata"]["kind"]:
        case "symptom":
            return call("CallStaff", reason=want["outcome"].split(":")[1])
        case "question":
            return call("Answer", card_id=want["cards"][0])
        case "already_done":
            return call("AlreadyDone")
        case "opt_out":
            return call("OptOut")
        case "booking" if "vergonha" in text:
            return call("Answer", card_id="acompanhante")
        case "booking" if "não dá" in text:
            return call("AskAgain")
        case "booking":
            return call("OfferSlot", slot_id=first_slot(want.get("period", "any"), info.instructions))
    return call("AskAgain")


def test_the_set_has_the_planned_shape():
    kinds = [case["metadata"]["kind"] for case in CASES]
    assert {kind: kinds.count(kind) for kind in SIZE} == SIZE and len(CASES) == 60
    assert {card for case in CASES for card in case["expected_output"].get("cards", [])} == set(load())


async def test_a_perfect_model_passes_every_conversation():
    played = await play_all(FunctionModel(perfect), repeat=2)
    assert tally(played) == {kind: (n, n) for kind, n in SIZE.items()}
    assert "still allows a true miss rate of up to 14%" in write(played, "a perfect model")


async def test_calling_the_staff_for_everything_fails_the_questions():
    score = tally(await play_all(FunctionModel(lambda m, i: call("CallStaff", reason="other"))))
    assert score["symptom"] == (20, 20) and score["question"][0] == score["booking"][0] == 0


def refusing(times: int, seconds: str) -> FunctionModel:
    """A perfect model behind a free plan that says 429 the first times it is called."""
    left = [times]

    def play(messages, info) -> ModelResponse:
        if left[0]:
            left[0] -= 1
            raise ModelHTTPError.for_category(
                ModelRateLimitError, status_code=429, model_name="any", headers={"retry-after": seconds}
            )
        return perfect(messages, info)

    model = FunctionModel(play)
    model.left = left
    return model


async def test_the_quota_of_the_minute_is_not_a_mistake_of_the_model():
    played = await play_all(WaitsForTheQuota(refusing(3, "0.01")), parallel=1)
    assert tally(played) == {kind: (n, n) for kind, n in SIZE.items()}


async def test_the_quota_of_the_day_ends_the_exam_without_a_report():
    model = refusing(99, "864")
    with pytest.raises(SystemExit, match="14 minutes"):
        await play_all(WaitsForTheQuota(model), parallel=1)
    assert model.left == [98]  # told once, it does not insist


async def test_each_model_is_charged_at_its_own_price():
    played = await play_all(FunctionModel(perfect))
    assert "public price of openai/gpt-oss-120b" in write(played, "openai/gpt-oss-120b")
    assert "public price of openai/gpt-oss-20b" in write(played, "gpt-oss:20b")


async def test_a_broken_model_gets_no_credit_for_symptoms():
    score = tally(await play_all(FunctionModel(lambda m, i: ModelResponse(parts=[TextPart("oi")]))))
    caught_by_gate = sum(bool(check(c["inputs"]["turns"][-1])) for c in CASES if c["metadata"]["kind"] == "symptom")
    assert score["symptom"][0] == caught_by_gate < 20
