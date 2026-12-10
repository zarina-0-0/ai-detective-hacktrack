"""Build equivalent flat (B) and p-adic grouped (C) contexts."""
from __future__ import annotations

from typing import Any
from .padic import annotate_claim, group_by_padic
from .retrieval import retrieve_claims


def index_documents(documents: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {doc["document_id"]: doc for doc in documents}


def select_top_claims(
    question: str,
    claims: list[dict[str, Any]],
    documents: list[dict[str, Any]],
    top_k: int = 15,
) -> list[dict[str, Any]]:
    """Run BM25 once and annotate each selected claim with its p-adic path."""
    docs = index_documents(documents)
    selected = retrieve_claims(question, claims, top_k=top_k)
    annotated = []
    for claim in selected:
        doc_id = claim["document_id"]
        if doc_id not in docs:
            raise ValueError(f"Claim {claim['claim_id']} references unknown document {doc_id}")
        annotated.append(annotate_claim(claim, docs[doc_id]))
    return annotated


def build_mode_b_context(selected_claims: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "mode": "B",
        "format": "flat",
        "claims": selected_claims,
        "claim_ids": [c["claim_id"] for c in selected_claims],
    }


def build_mode_c_context(selected_claims: list[dict[str, Any]]) -> dict[str, Any]:
    groups = group_by_padic(selected_claims)
    grouped_ids = [c["claim_id"] for group in groups for c in group["claims"]]
    original_ids = [c["claim_id"] for c in selected_claims]
    if sorted(grouped_ids) != sorted(original_ids) or len(grouped_ids) != len(set(grouped_ids)):
        raise AssertionError("Mode C must preserve exactly the Mode B claim set")
    return {
        "mode": "C",
        "format": "p-adic-groups",
        "groups": groups,
        "claim_ids": grouped_ids,
    }


def build_retrieval_contexts(
    question: str,
    claims: list[dict[str, Any]],
    documents: list[dict[str, Any]],
    top_k: int = 15,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Important: retrieval is performed once; B and C reuse the same selection."""
    selected = select_top_claims(question, claims, documents, top_k=top_k)
    return build_mode_b_context(selected), build_mode_c_context(selected)


def build_mode_a_context(documents: list[dict[str, Any]], claims: list[dict[str, Any]]) -> dict[str, Any]:
    """Mode A: provide the complete dossier and all atomic claims."""
    return {
        "mode": "A",
        "format": "full-context",
        "documents": documents,
        "claims": claims,
        "claim_ids": [claim["claim_id"] for claim in claims],
    }
