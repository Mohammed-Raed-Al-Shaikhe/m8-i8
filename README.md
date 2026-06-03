# Module 8 Integration — RAG Service

## Overview

This project implements a Retrieval-Augmented Generation (RAG) pipeline using Weaviate and FLAN-T5 Base. The system retrieves the top-k most relevant documents using hybrid search, constructs a context-aware prompt, generates an answer using FLAN-T5, and evaluates performance using keyword recall, groundedness, and abstention metrics.

The pipeline follows the assignment methodology exactly: hybrid retrieval with alpha=0.5, top-k=5, answer_text-based context construction, and greedy decoding with google/flan-t5-base.

---

## Setup

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Start Weaviate

```bash
docker ps
curl http://localhost:18080/v1/.well-known/ready
```

### Ingest the Corpus

```bash
python ingest.py
```

The ingestion helper is idempotent and can be run multiple times safely.

---

## How to Run

Run a single query:

```python
from rag_service import rag_pipeline

result = rag_pipeline(
    "How do I squash commits in git?"
)

print(result)
```

Returned structure:

```python
{
    "query": "...",
    "answer": "...",
    "contexts": [...],
    "prompt": "..."
}
```

Run evaluation:

```python
from rag_service import evaluate_rag

results = evaluate_rag("data/rag_eval.jsonl")
print(results)
```

---

## Eval Output

Example structure returned by evaluate_rag():

```python
{
    "answer_keyword_recall_main": 0.0,
    "borderline_abstain_rate": 0.8,
    "mean_groundedness_main": 0.634,
    "mean_groundedness_borderline": 0.733
}
```

Replace these values with your actual evaluation results before final submission.

Example per-question entry:

```python
{
    "row_index": 0,
    "difficulty": "single_fact",
    "question": "...",
    "answer": "...",
    "groundedness": 0.75,
    "matched_keywords": ["git"]
}
```

---

## Interpretation of Results

- FLAN-T5 Base heavily abstains under the canonical prompt, leading to near-zero answer keyword recall even when relevant context is retrieved correctly.

- Groundedness remains moderate because the retrieval component successfully returns partially relevant documents, resulting in lexical overlap even when the generated answers are incorrect or uninformative.

## Known Limitations

1. The canonical FLAN-T5 Base configuration tends to over-abstain, resulting in low answer_keyword_recall_main values even when retrieval succeeds.

2. FLAN-T5 Base is limited to a 512-token input window, which may truncate some retrieved context.

3. The groundedness metric uses token overlap and cannot recognize paraphrases or semantic equivalence.

4. The stopword list is English-only and may not generalize to other languages.

5. Retrieval quality depends on the quality of the indexed corpus and hybrid search results.

---
