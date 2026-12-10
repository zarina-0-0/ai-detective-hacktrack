import json
from pathlib import Path

from src.padic import encode_path, decode_code, padic_distance, annotate_claim
from src.retrieval import retrieve_claims
from src.context_builder import build_retrieval_contexts

ROOT = Path(__file__).resolve().parents[1]

def load_jsonl(name):
    with open(ROOT / "data" / name, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def test_encode_decode_roundtrip():
    for a0 in range(3):
        for a1 in range(3):
            for a2 in range(3):
                path = (a0, a1, a2)
                assert decode_code(encode_path(path)) == path

def test_identical_paths_distance_zero():
    assert padic_distance((1, 0, 2), (1, 0, 2)) == 0

def test_distance_changes_at_each_level():
    assert padic_distance((0, 1, 2), (1, 1, 2)) == 1
    assert padic_distance((0, 1, 2), (0, 2, 2)) == 1/3
    assert padic_distance((0, 1, 2), (0, 1, 1)) == 1/9

def test_ultrametric_inequality():
    a, b, c = (0, 0, 0), (0, 1, 0), (1, 2, 2)
    assert padic_distance(a, c) <= max(padic_distance(a, b), padic_distance(b, c))

def test_invalid_path_rejected():
    import pytest
    with pytest.raises(ValueError):
        encode_path((0, 1, 3))

def test_bm25_returns_at_most_15():
    claims = load_jsonl("claims.jsonl")
    result = retrieve_claims("Как произошло обновление ветки main?", claims, top_k=100)
    assert len(result) <= 15

def test_b_and_c_have_identical_claim_ids():
    docs = load_jsonl("documents.jsonl")
    claims = load_jsonl("claims.jsonl")
    b, c = build_retrieval_contexts("Почему main стала содержать два файла?", claims, docs)
    assert set(b["claim_ids"]) == set(c["claim_ids"])
    assert len(b["claim_ids"]) == len(c["claim_ids"])

def test_no_duplicate_claims_in_grouped_context():
    docs = load_jsonl("documents.jsonl")
    claims = load_jsonl("claims.jsonl")
    b, c = build_retrieval_contexts("Почему main стала содержать два файла?", claims, docs)
    flat_ids = [claim_id for group in c["groups"] for claim_id in [x["claim_id"] for x in group["claims"]]]
    assert len(flat_ids) == len(set(flat_ids))
    assert set(flat_ids) == set(b["claim_ids"])
