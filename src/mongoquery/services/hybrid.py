"""Hybrid mode: memory of verified queries in front of the four step-by-step agents.

    0. Memory     the same question was verified before         -> reuse its query (0 LLM calls)
                  similar verified questions exist              -> offered to the user to reuse (0 LLM calls),
                                                                   or the user continues with the steps
    1-4. Steps    intent -> collections -> columns -> query, reviewed by the user (see ui/chat.py).
                  Before the collections agent runs, a local embedding search shortlists the collections
                  that could be relevant (0 LLM calls); the closest verified examples guide the query writer.

The agents choose the collections and columns each question needs: there is no fixed number.
"""

from dataclasses import dataclass
from typing import Any

from mongoquery.retrieval import CollectionShortlist, ExampleStore

# Saved questions at least this similar (cosine, bge-small) are offered for reuse before running the steps.
# The same question with another year or state scores ~0.95, so the user sees the saved wording and decides.
SIMILAR_OFFER = 0.83
# Examples at least this similar are shown to the query writer as guidance.
EXAMPLE_MIN_SIMILARITY = 0.70
MAX_EXAMPLES = 2


@dataclass
class HybridResources:
    store: ExampleStore
    shortlist: CollectionShortlist


def check_memory(question: str, store: ExampleStore) -> dict[str, Any]:
    """{"exact": saved example or None, "similar": [offers to reuse], "examples": [guidance for the query writer]}."""
    exact = store.exact_match(question)
    similar = store.similar(question, k=3)
    offers = [
        {"question": ex["question"], "plan": ex["plan"], "source": ex["source"], "similarity": round(score, 3)}
        for score, ex in similar
        if score >= SIMILAR_OFFER and not (exact and ex["question"] == exact["question"])
    ]
    examples = [ex for score, ex in similar if score >= EXAMPLE_MIN_SIMILARITY][:MAX_EXAMPLES]
    return {"exact": exact, "similar": offers, "examples": examples}
