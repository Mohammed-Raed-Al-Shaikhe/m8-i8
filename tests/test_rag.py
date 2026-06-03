"""Learner-written tests for the RAG pipeline.

Replace each `pytest.fail("Not implemented...")` body with a real test that
uses `assert` statements. The autograder includes an AST meta-check
(test_learner_tests_complete) that verifies (a) at least 3 test functions
exist, (b) each has at least 1 ast.Assert node, and (c) no `pass` body and
no `pytest.fail("Not implemented")` placeholder remain.

Hint: import the functions you want to test from rag_service. The Weaviate
service must be running locally (the autograder workflow brings it up; for
local runs, `docker run` Weaviate first and `python ingest.py`).
"""

import os
import sys
import pytest
from rag_service import (
    retrieve,
    build_prompt,
    groundedness_score,
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def test_retrieve_returns_k_or_fewer():
    """retrieve(query, k=N) should return at most N items, each a dict."""
    
    results = retrieve("git rebase", k=5)

    assert isinstance(results, list)
    assert len(results) <= 5

    for item in results:
        assert isinstance(item, dict)
        assert "doc_id" in item
        assert "title" in item
        assert "answer_text" in item


def test_build_prompt_includes_context():
    """build_prompt(query, contexts) should include all context titles in the
    rendered prompt and the literal string 'Question:' before the query."""
    
    contexts = [
        {
            "doc_id": str(i),
            "title": f"Title {i}",
            "answer_text": f"Answer text {i}",
        }
        for i in range(1, 6)
    ]

    prompt = build_prompt(
        "What is Git?",
        contexts,
    )

    assert (
        'Answer the question using only the context. '
        'If the context does not contain the answer, '
        'say "I don\'t know."'
        in prompt
    )

    assert "[1] Title 1:" in prompt
    assert "[2] Title 2:" in prompt
    assert "[3] Title 3:" in prompt
    assert "[4] Title 4:" in prompt
    assert "[5] Title 5:" in prompt

    assert "Question: What is Git?" in prompt
    assert prompt.endswith("Answer:")


def test_groundedness_zero_for_unrelated_answer():
    """groundedness_score(unrelated_answer, contexts) should be ~ 0.0."""

    contexts = [
        {
            "answer_text":
            "the quick brown fox jumps over the lazy dog"
        }
    ]

    score = groundedness_score(
        "xyzzy plugh quux",
        contexts,
    )

    assert score <= 0.1