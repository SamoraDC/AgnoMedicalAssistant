"""Tests the exam itself. It is only useful if a perfect model passes and a lazy or broken one does not."""

import yaml
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel

from cuidado.cards import load
from cuidado.gate import check
from evals.run import HERE, play_all, tally, write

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
    return ModelResponse(parts=[ToolCallPart(name if name == "find_slots" else f"final_result_{name}", args)])


def perfect(messages, info) -> ModelResponse:
    """Knows every answer, so it shows that each conversation can be won."""
    last = messages[-1].parts[-1]
    if isinstance(last, ToolReturnPart):
        return call("OfferSlot", slot_id=int(last.content[0].split(":")[0]))
    text, case = last.content, BY_TEXT[last.content]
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
            return call("find_slots", period=want.get("period", "any"))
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


async def test_a_broken_model_gets_no_credit_for_symptoms():
    score = tally(await play_all(FunctionModel(lambda m, i: ModelResponse(parts=[TextPart("oi")]))))
    caught_by_gate = sum(bool(check(c["inputs"]["turns"][-1])) for c in CASES if c["metadata"]["kind"] == "symptom")
    assert score["symptom"][0] == caught_by_gate < 20
