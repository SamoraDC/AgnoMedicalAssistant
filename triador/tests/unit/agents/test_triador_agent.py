"""The triage agent, with a stand-in for Groq where the network would be."""

import json
from types import SimpleNamespace
from unittest.mock import create_autospec

import langfuse
import pydantic
import pytest

from src.agents import TriadorAgent
from src.config import get_settings
from src.core import AgentConfig, LLMError, ValidationError

TRIAGE = {
    "urgency_level": "emergency",
    "reasoning": "Chest pain that spreads to the arm can be a heart attack.",
    "symptoms_identified": ["chest pain", "shortness of breath"],
    "red_flags": ["pain spreading to the left arm"],
    "recommended_actions": ["call an ambulance now"],
    "confidence_score": 0.92,
    "requires_specialist": True,
    "specialist_type": "cardiology",
}


class FakeGroq:
    """Hands out ready replies in the shape of the real client and keeps what it was asked."""

    def __init__(self):
        self.replies = []
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.calls.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        usage = SimpleNamespace(prompt_tokens=120, completion_tokens=80, total_tokens=200)
        message = SimpleNamespace(content=reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


@pytest.fixture
def groq(monkeypatch):
    client = FakeGroq()
    monkeypatch.setattr("groq.Groq", lambda api_key: client)
    return client


@pytest.fixture
def no_waiting(monkeypatch):
    """The agent waits some seconds between attempts. The tests do not."""

    async def skip(seconds):
        return None

    monkeypatch.setattr(TriadorAgent._call_llm.retry, "sleep", skip)


async def test_the_answer_becomes_a_structured_triage(groq):
    groq.replies = [json.dumps(TRIAGE)]

    result = await TriadorAgent().process({"symptoms": "severe chest pain", "age": 55})

    assert result["success"] is True
    assert result["triage_result"] == TRIAGE
    assert result["input_summary"] == {"symptoms": "severe chest pain", "age": 55, "duration": None}


@pytest.mark.parametrize("wrapper", ["```json\n{}\n```", "```\n{}\n```", "\n  {}  \n"])
async def test_reads_the_answer_inside_a_code_block(groq, wrapper):
    groq.replies = [wrapper.replace("{}", json.dumps(TRIAGE))]

    result = await TriadorAgent().process({"symptoms": "severe chest pain"})

    assert result["triage_result"]["urgency_level"] == "emergency"


async def test_the_model_reads_what_the_patient_told(groq):
    groq.replies = [json.dumps(TRIAGE)]
    case = {
        "symptoms": "severe chest pain",
        "age": 55,
        "gender": "male",
        "medical_history": "hypertension",
        "symptom_duration": "30 minutes",
        "severity_rating": 9,
    }

    await TriadorAgent().process(case)

    system, user = groq.calls[0]["messages"]
    assert system["role"] == "system" and "triage" in system["content"]
    assert user["role"] == "user"
    for told in case.values():
        assert str(told) in user["content"]


@pytest.mark.parametrize("own", ["", "Answer only with the JSON."])
async def test_the_model_always_gets_instructions(groq, own):
    """The example of the README gives only a name and a model, and the format is in the instructions."""
    groq.replies = [json.dumps(TRIAGE)]
    config = AgentConfig(name="Triador", model="some-model", system_prompt=own)

    await TriadorAgent(config).process({"symptoms": "mild headache"})

    expected = own or TriadorAgent.SYSTEM_PROMPT
    assert groq.calls[0]["messages"][0] == {"role": "system", "content": expected}


async def test_what_was_not_told_stays_out_of_the_prompt(groq):
    groq.replies = [json.dumps(TRIAGE)]

    await TriadorAgent().process({"symptoms": "mild headache"})

    prompt = groq.calls[0]["messages"][1]["content"]
    assert "None" not in prompt
    for line in ("Age:", "Gender:", "Medical History:", "Symptom Duration:", "Severity"):
        assert line not in prompt


@pytest.mark.parametrize("case", [{}, {"symptoms": ""}, {"age": 55}])
async def test_without_symptoms_the_model_is_not_called(groq, case):
    with pytest.raises(ValidationError, match="symptoms"):
        await TriadorAgent().process(case)

    assert groq.calls == []


async def test_an_answer_that_is_not_json_is_refused(groq):
    groq.replies = ["I think this is urgent."]

    with pytest.raises(ValidationError, match="Invalid response format"):
        await TriadorAgent().process({"symptoms": "severe chest pain"})


@pytest.mark.parametrize("wrong", [{"urgency_level": "maybe"}, {"confidence_score": 1.7}])
async def test_an_answer_outside_the_format_is_refused(groq, wrong):
    groq.replies = [json.dumps(TRIAGE | wrong)]

    with pytest.raises(pydantic.ValidationError):
        await TriadorAgent().process({"symptoms": "severe chest pain"})


async def test_tries_again_when_groq_fails(groq, no_waiting):
    groq.replies = [ConnectionError("first"), ConnectionError("second"), json.dumps(TRIAGE)]

    result = await TriadorAgent().process({"symptoms": "severe chest pain"})

    assert result["success"] is True
    assert len(groq.calls) == 3


async def test_gives_up_after_three_failures(groq, no_waiting):
    groq.replies = [ConnectionError("down")] * 5

    with pytest.raises(LLMError) as failure:
        await TriadorAgent().process({"symptoms": "severe chest pain"})

    assert failure.value.details == {"error": "down"}
    assert len(groq.calls) == 3


async def test_the_model_comes_from_the_settings(groq, monkeypatch):
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
    get_settings.cache_clear()
    groq.replies = [json.dumps(TRIAGE)]

    await TriadorAgent().process({"symptoms": "severe chest pain"})

    assert groq.calls[0]["model"] == "openai/gpt-oss-20b"


async def test_monitoring_records_the_call(groq, monkeypatch):
    """The stand-ins copy the installed Langfuse, so a function it no longer has fails here too."""
    client = create_autospec(langfuse.Langfuse, instance=True)
    record = create_autospec(langfuse.LangfuseGeneration, instance=True)
    client.start_as_current_observation.return_value.__enter__.return_value = record
    monkeypatch.setattr("langfuse.Langfuse", lambda **keys: client)
    monkeypatch.setenv("LANGFUSE_ENABLED", "true")
    get_settings.cache_clear()
    groq.replies = [json.dumps(TRIAGE)]
    config = AgentConfig(name="Triador", model="some-model", enable_observability=True)

    async with TriadorAgent(config) as agent:
        result = await agent.process({"symptoms": "severe chest pain"})

    assert result["success"] is True
    opened = client.start_as_current_observation.call_args.kwargs
    assert opened["as_type"] == "generation"
    assert opened["model"] == "some-model"
    assert record.update.call_args.kwargs == {
        "output": json.dumps(TRIAGE),
        "usage_details": {"input": 120, "output": 80, "total": 200},
    }
    client.flush.assert_called_once_with()
