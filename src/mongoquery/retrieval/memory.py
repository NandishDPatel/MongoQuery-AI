"""Verified question -> query examples, searched by meaning.

Seed examples (data/examples/olist_examples.json) were checked by hand against the database.
Examples the user marks as good in the app are added to data/examples/learned.json.

Two uses:
- exact_match: the same question was answered before -> reuse its query, no LLM call at all.
- similar: the closest examples are shown to the query writer, which mostly just has to adapt one.
"""

import json
import re
import threading
from datetime import datetime, timezone

import numpy as np

from mongoquery.config import EXAMPLES_DIR
from mongoquery.query import parse_plan, plan_to_json

SEED_FILE = EXAMPLES_DIR / "olist_examples.json"
LEARNED_FILE = EXAMPLES_DIR / "learned.json"

# Words that don't change what a question asks for. Everything else must match for a memory hit.
STOPWORDS = {
    "a", "an", "the", "of", "for", "in", "on", "at", "to", "by", "with", "and", "me", "show", "list", "give",
    "find", "get", "please", "what", "which", "are", "is", "do", "does", "can", "you", "all", "i", "want", "see",
    "tell", "about", "there", "that", "were", "was", "our", "my",
}


def content_words(question: str) -> frozenset[str]:
    """Lower-case words minus filler and plural 's', so 'Show me the top 10 sellers' == 'top 10 seller'."""
    words = re.findall(r"[a-z0-9_']+", question.lower())
    return frozenset(w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if w not in STOPWORDS)


class ExampleStore:
    def __init__(self, embedder, seed_file=SEED_FILE, learned_file=LEARNED_FILE):
        self.embedder = embedder
        self.learned_file = learned_file
        self._lock = threading.Lock()
        self.examples = self._load(seed_file, "seed") + self._load(learned_file, "learned")
        self.vectors = embedder.embed([e["question"] for e in self.examples]) if self.examples else None

    @staticmethod
    def _load(path, source):
        if not path.exists():
            return []
        examples = []
        for item in json.loads(path.read_text()):
            plan = parse_plan(json.dumps(item["plan"]))  # re-checked like any model output
            examples.append({"question": item["question"], "plan": plan, "source": source})
        return examples

    def exact_match(self, question: str) -> dict | None:
        words = content_words(question)
        for example in reversed(self.examples):  # newest first: learned ones win
            if content_words(example["question"]) == words:
                return example
        return None

    def similar(self, question: str, k: int = 3) -> list[tuple[float, dict]]:
        if self.vectors is None:
            return []
        sims = self.vectors @ self.embedder.embed([question])[0]
        best = sims.argsort()[::-1][:k]
        return [(float(sims[i]), self.examples[i]) for i in best]

    def add(self, question: str, plan: dict) -> bool:
        """Remember a query the user confirmed. Returns False if this question is already known."""
        with self._lock:
            if self.exact_match(question):
                return False
            example = {"question": question, "plan": plan, "source": "learned"}
            vector = self.embedder.embed([question])
            self.examples.append(example)
            self.vectors = vector if self.vectors is None else np.vstack([self.vectors, vector])
            saved = json.loads(self.learned_file.read_text()) if self.learned_file.exists() else []
            saved.append({"question": question, "plan": json.loads(plan_to_json(plan)),
                          "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
            self.learned_file.parent.mkdir(parents=True, exist_ok=True)
            self.learned_file.write_text(json.dumps(saved, indent=2, ensure_ascii=False) + "\n")
            return True
