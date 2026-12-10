"""Validated response schema and evidence-reference checks."""
from __future__ import annotations

import json
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator


class AnswerStatus(str, Enum):
    ENTAILED = "entailed"
    CONTRADICTED = "contradicted"
    BOTH = "both"
    INSUFFICIENT = "insufficient"


class DetectiveAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str | None = None
    status: AnswerStatus
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_ids: list[str] = Field(default_factory=list)
    counterevidence_ids: list[str] = Field(default_factory=list)
    explanation: str = Field(min_length=1, max_length=1200)

    @field_validator("evidence_ids", "counterevidence_ids")
    @classmethod
    def unique_ids(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("Claim IDs must not contain duplicates")
        return value

    @model_validator(mode="after")
    def check_status_consistency(self) -> "DetectiveAnswer":
        if self.status == AnswerStatus.BOTH:
            if not self.evidence_ids or not self.counterevidence_ids:
                raise ValueError("Status 'both' requires evidence and counterevidence")
        if self.status == AnswerStatus.INSUFFICIENT:
            if self.answer not in (None, "Недостаточно данных"):
                raise ValueError("For 'insufficient', answer must be null or 'Недостаточно данных'")
        return self


def parse_answer(raw: str | dict[str, Any]) -> DetectiveAnswer:
    """Parse JSON returned by an LLM. Invalid JSON/schema raises ValueError."""
    try:
        payload = json.loads(raw) if isinstance(raw, str) else raw
        return DetectiveAnswer.model_validate(payload)
    except (json.JSONDecodeError, ValidationError, TypeError) as exc:
        raise ValueError(f"Invalid LLM response: {exc}") from exc


def context_claim_ids(context: dict[str, Any]) -> set[str]:
    claims = list(context.get("claims", []))
    for group in context.get("groups", []):
        claims.extend(group.get("claims", []))
    return {str(claim["claim_id"]) for claim in claims if "claim_id" in claim}


def validate_evidence(answer: DetectiveAnswer, context: dict[str, Any]) -> DetectiveAnswer:
    """Reject evidence references that were not supplied to this mode."""
    allowed = context_claim_ids(context)
    referenced = set(answer.evidence_ids) | set(answer.counterevidence_ids)
    unknown = referenced - allowed
    if unknown:
        raise ValueError(f"Unknown evidence claim IDs for this context: {sorted(unknown)}")
    return answer
