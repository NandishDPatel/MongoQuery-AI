"""Shortlist the collections that could be relevant to a question, by meaning, without an LLM.

Every collection description and every field description in data/metadata/ is embedded once. A question is
compared with all of them; each collection gets a score from its best matches. Every collection scoring within
SHORTLIST_MARGIN of the best one is kept: there is no fixed number, and the margin is generous on purpose.

The shortlist only narrows what the collections agent reads (which matters with hundreds of collections).
The agent makes the final choice from it, and the user can still add any collection.
"""

from dataclasses import dataclass

from mongoquery.metadata import collection_names, field_description, leaf_paths, load_collection_metadata

# Measured on Olist with bge-small: needed collections score up to ~0.16 below the best one, unrelated ones
# ~0.2-0.3 below. A wide margin drops only collections that are clearly unrelated.
SHORTLIST_MARGIN = 0.20


@dataclass
class Shortlist:
    collections: list[str]    # shortlisted, best first
    scores: dict[str, float]  # every collection -> score


class CollectionShortlist:
    def __init__(self, embedder):
        self.embedder = embedder
        self.entries = []  # (collection, text)
        for name in collection_names():
            meta = load_collection_metadata(name)
            self.entries.append((name, f"{name}: {meta['description']}"))
            self.entries += [(name, f"{name}.{path}: {field_description(name, path)}") for path in leaf_paths(name)]
        self.vectors = embedder.embed([text for _, text in self.entries])

    def shortlist(self, question: str) -> Shortlist:
        sims = self.vectors @ self.embedder.embed([question])[0]
        by_collection: dict[str, list[float]] = {}
        for (name, _), sim in zip(self.entries, sims):
            by_collection.setdefault(name, []).append(float(sim))
        # Best match and the average of the top 3, so one lucky field doesn't decide alone.
        scores = {}
        for name, values in by_collection.items():
            top3 = sorted(values, reverse=True)[:3]
            scores[name] = round(0.5 * top3[0] + 0.5 * sum(top3) / len(top3), 3)
        best = max(scores.values())
        kept = sorted((n for n in scores if scores[n] >= best - SHORTLIST_MARGIN), key=scores.get, reverse=True)
        return Shortlist(kept, scores)
