import pytest

from src.llm import LLMUnavailableError, MockProvider, OpenAIProvider, run_llm
from src.schemas import parse_answer, validate_evidence


CONTEXT = {"mode": "B", "claims": [{"claim_id": "C01", "text": "Факт"}]}
VALID = {
    "answer": "Подтверждено.", "status": "entailed", "confidence": 0.9,
    "evidence_ids": ["C01"], "counterevidence_ids": [], "explanation": "Есть прямое утверждение."
}


def test_malformed_json_is_rejected():
    with pytest.raises(ValueError):
        parse_answer('{"status": ')


def test_unknown_evidence_id_is_rejected():
    answer = parse_answer({**VALID, "evidence_ids": ["C99"]})
    with pytest.raises(ValueError, match="Unknown evidence"):
        validate_evidence(answer, CONTEXT)


def test_both_without_counterevidence_is_rejected():
    with pytest.raises(ValueError, match="requires evidence and counterevidence"):
        parse_answer({**VALID, "status": "both"})


def test_insufficient_with_categorical_answer_is_rejected():
    with pytest.raises(ValueError, match="insufficient"):
        parse_answer({**VALID, "status": "insufficient", "answer": "София виновата."})


def test_insufficient_null_answer_is_valid():
    answer = parse_answer({**VALID, "status": "insufficient", "answer": None, "evidence_ids": []})
    assert answer.answer is None


def test_mock_provider_runs_without_api_key():
    answer = run_llm("Вопрос?", CONTEXT, provider=MockProvider(VALID))
    assert answer.status.value == "entailed"
    assert answer.evidence_ids == ["C01"]


def test_openai_provider_reports_missing_key():
    with pytest.raises(LLMUnavailableError, match="OPENAI_API_KEY"):
        OpenAIProvider(api_key="")
